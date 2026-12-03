"""RFC 8693 OBO token exchange, SPIFFE mTLS binding, and Ed25519 JWT verification.

Implements end-to-end cryptographic identity propagation across the LLM request
path (Application -> AI Gateway -> Inference Engine -> RAG Retriever -> MCP
Tool Servers) with strict monotonic scope, TTL, and classification attenuation.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

# Classification hierarchy: strictly ordered confidentiality lattice.
# Downstream hops may maintain or raise classification (e.g. when joining with
# restricted RAG context), never downgrade it.
CLASSIFICATION_RANK: Dict[str, int] = {
    "PUBLIC": 0,
    "INTERNAL": 1,
    "CONFIDENTIAL": 2,
    "EU_RESTRICTED": 3,
    "CLINICAL_PHI": 4,
}


class IdentityError(Exception):
    """Base error for identity verification and delegation failures."""


class TokenVerificationError(IdentityError):
    """Raised when signature, expiry, audience, replay, or cnf binding fails."""


class ScopeEscalationError(IdentityError):
    """Raised when an OBO exchange requests scopes beyond the attenuated set."""


class DelegationPolicyError(IdentityError):
    """Raised when delegation depth, classification, or SVID constraints fail."""


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + pad)


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class SPIFFESVID:
    """SPIFFE X.509-SVID representation for mTLS workload identity.

    The certificate thumbprint ``cert_sha256_b64u`` corresponds to the RFC 8705
    ``cnf.x5t#S256`` claim used to bind OBO access tokens to the presenting
    workload's TLS client certificate.
    """

    spiffe_id: str
    trust_domain: str
    namespace: str
    service_account: str
    cert_sha256_b64u: str
    issued_at: float
    expires_at: float

    @classmethod
    def issue(
        cls,
        trust_domain: str,
        namespace: str,
        service_account: str,
        now: Optional[float] = None,
        ttl_s: float = 3600.0,
        seed_material: Optional[str] = None,
    ) -> "SPIFFESVID":
        ts = time.time() if now is None else float(now)
        spiffe_id = f"spiffe://{trust_domain}/ns/{namespace}/sa/{service_account}"
        material = (
            f"{spiffe_id}|{ts:.3f}|{seed_material}"
            if seed_material is not None
            else f"{spiffe_id}|{ts:.6f}|{secrets.token_hex(16)}"
        )
        digest = hashlib.sha256(material.encode("utf-8")).digest()
        return cls(
            spiffe_id=spiffe_id,
            trust_domain=trust_domain,
            namespace=namespace,
            service_account=service_account,
            cert_sha256_b64u=_b64u_encode(digest),
            issued_at=ts,
            expires_at=ts + ttl_s,
        )

    def validate(
        self,
        now: Optional[float] = None,
        expected_trust_domain: Optional[str] = None,
        max_clock_skew_s: float = 5.0,
    ) -> None:
        ts = time.time() if now is None else float(now)
        prefix = f"spiffe://{self.trust_domain}/"
        if not self.spiffe_id.startswith(prefix):
            raise DelegationPolicyError(
                f"Malformed SPIFFE ID {self.spiffe_id!r} for trust domain {self.trust_domain!r}"
            )
        if expected_trust_domain and self.trust_domain != expected_trust_domain:
            raise DelegationPolicyError(
                f"Untrusted SPIFFE trust domain {self.trust_domain!r}; expected {expected_trust_domain!r}"
            )
        if ts < self.issued_at - max_clock_skew_s:
            raise TokenVerificationError("SPIFFE SVID not yet valid")
        if ts > self.expires_at + max_clock_skew_s:
            raise TokenVerificationError("SPIFFE SVID expired")


@dataclass(frozen=True)
class ActorClaim:
    """Nested RFC 8693 Section 4.1 ``act`` claim preserving delegation lineage."""

    sub: str
    hop_name: str
    issued_at: float
    act: Optional["ActorClaim"] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "sub": self.sub,
            "hop_name": self.hop_name,
            "iat": round(self.issued_at, 3),
        }
        if self.act is not None:
            payload["act"] = self.act.to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ActorClaim":
        nested = cls.from_dict(data["act"]) if "act" in data and data["act"] is not None else None
        return cls(
            sub=str(data["sub"]),
            hop_name=str(data.get("hop_name", "unknown")),
            issued_at=float(data.get("iat", 0.0)),
            act=nested,
        )

    def flatten(self) -> List[str]:
        """Return actor SPIFFE IDs ordered from earliest hop to current actor."""
        if self.act is None:
            return [self.sub]
        return self.act.flatten() + [self.sub]

    def depth(self) -> int:
        return 1 + (0 if self.act is None else self.act.depth())


@dataclass(frozen=True)
class IdentityTokenClaims:
    """Structured identity context propagated across the LLM request path."""

    iss: str
    sub: str
    aud: str
    jti: str
    iat: float
    nbf: float
    exp: float
    tenant_id: str
    data_classification: str
    purpose: str
    scopes: FrozenSet[str]
    roles: FrozenSet[str] = field(default_factory=frozenset)
    groups: FrozenSet[str] = field(default_factory=frozenset)
    region: str = "IN"
    act: Optional[ActorClaim] = None
    cnf_x5t_s256: Optional[str] = None
    human_confirmed: bool = False
    delegation_depth: int = 0

    def to_jwt_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "iss": self.iss,
            "sub": self.sub,
            "aud": self.aud,
            "jti": self.jti,
            "iat": round(self.iat, 3),
            "nbf": round(self.nbf, 3),
            "exp": round(self.exp, 3),
            "tenant_id": self.tenant_id,
            "data_classification": self.data_classification,
            "purpose": self.purpose,
            "scope": " ".join(sorted(self.scopes)),
            "roles": sorted(self.roles),
            "groups": sorted(self.groups),
            "region": self.region,
            "human_confirmed": self.human_confirmed,
            "delegation_depth": self.delegation_depth,
        }
        if self.act is not None:
            payload["act"] = self.act.to_dict()
        if self.cnf_x5t_s256 is not None:
            payload["cnf"] = {"x5t#S256": self.cnf_x5t_s256}
        return payload

    @classmethod
    def from_jwt_payload(cls, payload: Dict[str, Any]) -> "IdentityTokenClaims":
        raw_scope = payload.get("scope", "")
        scopes = frozenset(s for s in raw_scope.split(" ") if s) if isinstance(raw_scope, str) else frozenset(raw_scope)
        act_obj = ActorClaim.from_dict(payload["act"]) if payload.get("act") else None
        cnf_obj = payload.get("cnf")
        x5t = cnf_obj.get("x5t#S256") if isinstance(cnf_obj, dict) else None
        return cls(
            iss=str(payload["iss"]),
            sub=str(payload["sub"]),
            aud=str(payload["aud"]),
            jti=str(payload["jti"]),
            iat=float(payload["iat"]),
            nbf=float(payload["nbf"]),
            exp=float(payload["exp"]),
            tenant_id=str(payload["tenant_id"]),
            data_classification=str(payload["data_classification"]),
            purpose=str(payload["purpose"]),
            scopes=scopes,
            roles=frozenset(payload.get("roles", [])),
            groups=frozenset(payload.get("groups", [])),
            region=str(payload.get("region", "IN")),
            act=act_obj,
            cnf_x5t_s256=x5t,
            human_confirmed=bool(payload.get("human_confirmed", False)),
            delegation_depth=int(payload.get("delegation_depth", 0)),
        )

    @property
    def actor_chain(self) -> List[str]:
        return [] if self.act is None else self.act.flatten()

    @property
    def is_delegated(self) -> bool:
        return self.act is not None


class KeyRing:
    """Ed25519 signing and verification keyring supporting deterministic seeds and rotation."""

    def __init__(self) -> None:
        self._private: Dict[str, Ed25519PrivateKey] = {}
        self._public: Dict[str, Ed25519PublicKey] = {}
        self._active_kid: Optional[str] = None

    def generate_key(self, kid: str, seed_label: Optional[str] = None) -> str:
        if seed_label is not None:
            seed_bytes = hashlib.sha256(seed_label.encode("utf-8")).digest()
            priv = Ed25519PrivateKey.from_private_bytes(seed_bytes)
        else:
            priv = Ed25519PrivateKey.generate()
        self._private[kid] = priv
        self._public[kid] = priv.public_key()
        self._active_kid = kid
        return kid

    def register_public_key(self, kid: str, pub: Ed25519PublicKey) -> None:
        self._public[kid] = pub

    @property
    def active_kid(self) -> str:
        if self._active_kid is None:
            raise IdentityError("KeyRing has no active signing key")
        return self._active_kid

    def sign(self, message: bytes, kid: Optional[str] = None) -> Tuple[str, bytes]:
        use_kid = self.active_kid if kid is None else kid
        if use_kid not in self._private:
            raise IdentityError(f"Signing key {use_kid!r} not found")
        return use_kid, self._private[use_kid].sign(message)

    def verify(self, kid: str, message: bytes, signature: bytes) -> None:
        if kid not in self._public:
            raise TokenVerificationError(f"Unknown key id {kid!r}")
        try:
            self._public[kid].verify(signature, message)
        except InvalidSignature as exc:
            raise TokenVerificationError(f"Invalid EdDSA signature for kid={kid!r}") from exc

    def export_jwks_public_bytes(self) -> Dict[str, bytes]:
        return {
            kid: pub.public_bytes(Encoding.Raw, PublicFormat.Raw)
            for kid, pub in self._public.items()
        }

    def export_private_bytes(self, kid: str) -> bytes:
        return self._private[kid].private_bytes(
            Encoding.Raw, PrivateFormat.Raw, NoEncryption()
        )


class TokenAuthority:
    """Issues and verifies compact EdDSA JWTs with audience, clock-skew, revocation, and mTLS cnf checks."""

    def __init__(
        self,
        issuer: str,
        keyring: KeyRing,
        max_clock_skew_s: float = 5.0,
    ) -> None:
        self.issuer = issuer
        self.keyring = keyring
        self.max_clock_skew_s = max_clock_skew_s
        self._revoked_jtis: set[str] = set()

    def revoke(self, jti: str) -> None:
        self._revoked_jtis.add(jti)

    def is_revoked(self, jti: str) -> bool:
        return jti in self._revoked_jtis

    def issue_token(
        self,
        claims: IdentityTokenClaims,
        kid: Optional[str] = None,
    ) -> str:
        if claims.data_classification not in CLASSIFICATION_RANK:
            raise DelegationPolicyError(
                f"Unknown data_classification {claims.data_classification!r}"
            )
        use_kid = self.keyring.active_kid if kid is None else kid
        header = {"alg": "EdDSA", "typ": "at+jwt", "kid": use_kid}
        signing_input = (
            f"{_b64u_encode(_canonical_json(header))}."
            f"{_b64u_encode(_canonical_json(claims.to_jwt_payload()))}"
        )
        _, sig = self.keyring.sign(signing_input.encode("ascii"), kid=use_kid)
        return f"{signing_input}.{_b64u_encode(sig)}"

    def verify_token(
        self,
        token: str,
        expected_audience: str,
        now: Optional[float] = None,
        peer_svid: Optional[SPIFFESVID] = None,
        require_mtls_binding: bool = False,
        expected_issuer: Optional[str] = None,
    ) -> IdentityTokenClaims:
        ts = time.time() if now is None else float(now)
        parts = token.split(".")
        if len(parts) != 3:
            raise TokenVerificationError("Malformed compact JWS: expected 3 segments")
        header_b64, payload_b64, sig_b64 = parts
        try:
            header = json.loads(_b64u_decode(header_b64))
            payload = json.loads(_b64u_decode(payload_b64))
            signature = _b64u_decode(sig_b64)
        except Exception as exc:
            raise TokenVerificationError(f"Failed to decode JWT segments: {exc}") from exc

        if header.get("alg") != "EdDSA":
            raise TokenVerificationError(f"Unsupported or disallowed alg={header.get('alg')!r}")
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise TokenVerificationError("Missing kid in JWT header")

        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        self.keyring.verify(kid, signing_input, signature)

        claims = IdentityTokenClaims.from_jwt_payload(payload)
        exp_iss = self.issuer if expected_issuer is None else expected_issuer
        if claims.iss != exp_iss:
            raise TokenVerificationError(
                f"Untrusted issuer {claims.iss!r}; expected {exp_iss!r}"
            )
        if claims.aud != expected_audience:
            raise TokenVerificationError(
                f"Audience mismatch: token aud={claims.aud!r}, expected {expected_audience!r}"
            )
        if ts < claims.nbf - self.max_clock_skew_s:
            raise TokenVerificationError("Token not yet valid (nbf)")
        if ts > claims.exp + self.max_clock_skew_s:
            raise TokenVerificationError("Token expired (exp)")
        if self.is_revoked(claims.jti):
            raise TokenVerificationError(f"Token jti={claims.jti!r} has been revoked")

        if require_mtls_binding:
            if claims.cnf_x5t_s256 is None:
                raise TokenVerificationError(
                    "Token lacks RFC 8705 cnf.x5t#S256 mTLS sender-constraint binding"
                )
            if peer_svid is None:
                raise TokenVerificationError(
                    "mTLS peer SPIFFE SVID required to verify sender-constrained token"
                )
            peer_svid.validate(now=ts, max_clock_skew_s=self.max_clock_skew_s)
            if claims.cnf_x5t_s256 != peer_svid.cert_sha256_b64u:
                raise TokenVerificationError(
                    "mTLS sender-constraint mismatch: presented SPIFFE SVID thumbprint "
                    "does not match token cnf.x5t#S256 (possible bearer token replay)"
                )

        return claims


@dataclass(frozen=True)
class ExchangeResult:
    """Output of an RFC 8693 On-Behalf-Of token exchange."""

    access_token: str
    claims: IdentityTokenClaims
    attenuated_scopes: FrozenSet[str]
    dropped_scopes: FrozenSet[str]
    latency_us: float


class TokenExchangeService:
    """RFC 8693 Security Token Service (STS) enforcing monotonic attenuation.

    Properties enforced on every hop exchange:
    1. Identity invariance: ``sub`` and ``tenant_id`` never change.
    2. Monotonic scope attenuation: ``S_child = S_parent ∩ S_actor_cap ∩ S_requested``.
       Requesting a scope outside ``S_parent ∩ S_actor_cap`` raises ``ScopeEscalationError``.
    3. Monotonic TTL attenuation: ``exp_child = min(exp_parent, now + hop_ttl_s)``.
    4. Monotonic classification: ``rank(class_child) >= rank(class_parent)``.
    5. Provenance chaining: wraps previous ``act`` inside new ``ActorClaim(sub=actor_svid.spiffe_id)``.
    6. Sender constraint: binds new token ``cnf.x5t#S256`` to the actor's SPIFFE X.509-SVID.
    """

    def __init__(
        self,
        authority: TokenAuthority,
        trusted_domain: str,
        max_delegation_depth: int = 4,
        default_hop_ttl_s: float = 120.0,
    ) -> None:
        self.authority = authority
        self.trusted_domain = trusted_domain
        self.max_delegation_depth = max_delegation_depth
        self.default_hop_ttl_s = default_hop_ttl_s
        self._jti_counter = 0

    def _next_jti(self, prefix: str) -> str:
        self._jti_counter += 1
        return f"{prefix}-{self._jti_counter:06d}"

    def exchange_obo(
        self,
        subject_token: str,
        expected_subject_audience: str,
        actor_svid: SPIFFESVID,
        hop_name: str,
        target_audience: str,
        actor_max_scopes: Iterable[str],
        requested_scopes: Optional[Iterable[str]] = None,
        hop_ttl_s: Optional[float] = None,
        new_classification: Optional[str] = None,
        require_parent_mtls_binding: bool = False,
        parent_peer_svid: Optional[SPIFFESVID] = None,
        human_confirmed_override: Optional[bool] = None,
        now: Optional[float] = None,
    ) -> ExchangeResult:
        t0 = time.perf_counter()
        ts = time.time() if now is None else float(now)

        actor_svid.validate(
            now=ts,
            expected_trust_domain=self.trusted_domain,
            max_clock_skew_s=self.authority.max_clock_skew_s,
        )
        parent = self.authority.verify_token(
            token=subject_token,
            expected_audience=expected_subject_audience,
            now=ts,
            peer_svid=parent_peer_svid,
            require_mtls_binding=require_parent_mtls_binding,
        )

        next_depth = parent.delegation_depth + 1
        if next_depth > self.max_delegation_depth:
            raise DelegationPolicyError(
                f"Delegation depth {next_depth} exceeds maximum allowed {self.max_delegation_depth}"
            )

        # Prevent delegation cycles (same workload re-delegating to itself).
        if actor_svid.spiffe_id in parent.actor_chain:
            raise DelegationPolicyError(
                f"Delegation cycle detected: {actor_svid.spiffe_id!r} already in act chain"
            )

        actor_cap = frozenset(actor_max_scopes)
        effective_ceiling = parent.scopes & actor_cap

        if requested_scopes is None:
            granted = effective_ceiling
        else:
            req_set = frozenset(requested_scopes)
            excess = req_set - effective_ceiling
            if excess:
                raise ScopeEscalationError(
                    f"OBO scope escalation denied at hop {hop_name!r}: "
                    f"requested unauthorized scopes {sorted(excess)}"
                )
            granted = req_set

        if not granted:
            raise ScopeEscalationError(
                f"OBO attenuation at hop {hop_name!r} resulted in empty scope intersection"
            )

        # Classification can only stay equal or escalate upward (never downgrade).
        out_class = parent.data_classification if new_classification is None else new_classification
        if out_class not in CLASSIFICATION_RANK:
            raise DelegationPolicyError(f"Unknown classification {out_class!r}")
        if CLASSIFICATION_RANK[out_class] < CLASSIFICATION_RANK[parent.data_classification]:
            raise DelegationPolicyError(
                f"Classification downgrade forbidden: {parent.data_classification!r} -> {out_class!r}"
            )

        ttl = self.default_hop_ttl_s if hop_ttl_s is None else float(hop_ttl_s)
        if ttl <= 0:
            raise DelegationPolicyError("hop_ttl_s must be positive")
        child_exp = min(parent.exp, ts + ttl)
        if child_exp <= ts:
            raise TokenVerificationError("Parent token has insufficient remaining lifetime")

        # Human confirmation flag can only propagate or be explicitly dropped (never fabricated by an agent).
        if human_confirmed_override is True and not parent.human_confirmed:
            raise DelegationPolicyError(
                "Autonomous hop cannot fabricate human_confirmed=True without step-up human token"
            )
        out_human_confirmed = (
            parent.human_confirmed
            if human_confirmed_override is None
            else (parent.human_confirmed and human_confirmed_override)
        )

        new_act = ActorClaim(
            sub=actor_svid.spiffe_id,
            hop_name=hop_name,
            issued_at=ts,
            act=parent.act,
        )

        child_claims = IdentityTokenClaims(
            iss=self.authority.issuer,
            sub=parent.sub,
            aud=target_audience,
            jti=self._next_jti(f"obo-{hop_name}"),
            iat=ts,
            nbf=ts,
            exp=child_exp,
            tenant_id=parent.tenant_id,
            data_classification=out_class,
            purpose=parent.purpose,
            scopes=granted,
            roles=parent.roles,
            groups=parent.groups,
            region=parent.region,
            act=new_act,
            cnf_x5t_s256=actor_svid.cert_sha256_b64u,
            human_confirmed=out_human_confirmed,
            delegation_depth=next_depth,
        )

        encoded = self.authority.issue_token(child_claims)
        elapsed_us = (time.perf_counter() - t0) * 1e6
        return ExchangeResult(
            access_token=encoded,
            claims=child_claims,
            attenuated_scopes=granted,
            dropped_scopes=parent.scopes - granted,
            latency_us=elapsed_us,
        )
