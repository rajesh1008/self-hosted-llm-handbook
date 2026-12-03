"""Request-path identity trace auditor and tamper-evident SHA-256 hash-chained ledger."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from shlh.reqidentity.policy import PolicyDecision
from shlh.reqidentity.tokens import CLASSIFICATION_RANK, IdentityTokenClaims

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class HopRecord:
    """Single immutable hop record in a request-path identity audit trace."""

    request_id: str
    hop_index: int
    hop_name: str
    caller_spiffe_id: str
    callee_spiffe_id: str
    token_jti: str
    sub: str
    actor_chain: Tuple[str, ...]
    tenant_id: str
    data_classification: str
    purpose: str
    audience: str
    granted_scopes: Tuple[str, ...]
    exp: float
    cnf_verified: bool
    policy_effect: str
    policy_reason: str
    timestamp_utc: float
    latency_us: float
    prev_hash: str
    entry_hash: str

    def canonical_body(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "hop_index": self.hop_index,
            "hop_name": self.hop_name,
            "caller_spiffe_id": self.caller_spiffe_id,
            "callee_spiffe_id": self.callee_spiffe_id,
            "token_jti": self.token_jti,
            "sub": self.sub,
            "actor_chain": list(self.actor_chain),
            "tenant_id": self.tenant_id,
            "data_classification": self.data_classification,
            "purpose": self.purpose,
            "audience": self.audience,
            "granted_scopes": list(self.granted_scopes),
            "exp": round(self.exp, 3),
            "cnf_verified": self.cnf_verified,
            "policy_effect": self.policy_effect,
            "policy_reason": self.policy_reason,
            "timestamp_utc": round(self.timestamp_utc, 3),
            "prev_hash": self.prev_hash,
        }


def _hash_hop(body: Dict[str, Any]) -> str:
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class IdentityTrace:
    """Ordered hash-chained provenance trace for a single end-to-end LLM request."""

    request_id: str
    records: List[HopRecord] = field(default_factory=list)

    def append_hop(
        self,
        hop_name: str,
        caller_spiffe_id: str,
        callee_spiffe_id: str,
        claims: IdentityTokenClaims,
        cnf_verified: bool,
        decision: PolicyDecision,
        timestamp_utc: float,
        latency_us: float,
    ) -> HopRecord:
        prev_hash = self.records[-1].entry_hash if self.records else GENESIS_HASH
        hop_index = len(self.records)
        draft_body = {
            "request_id": self.request_id,
            "hop_index": hop_index,
            "hop_name": hop_name,
            "caller_spiffe_id": caller_spiffe_id,
            "callee_spiffe_id": callee_spiffe_id,
            "token_jti": claims.jti,
            "sub": claims.sub,
            "actor_chain": list(claims.actor_chain),
            "tenant_id": claims.tenant_id,
            "data_classification": claims.data_classification,
            "purpose": claims.purpose,
            "audience": claims.aud,
            "granted_scopes": sorted(claims.scopes),
            "exp": round(claims.exp, 3),
            "cnf_verified": cnf_verified,
            "policy_effect": decision.effect,
            "policy_reason": decision.reason_code,
            "timestamp_utc": round(timestamp_utc, 3),
            "prev_hash": prev_hash,
        }
        entry_hash = _hash_hop(draft_body)
        rec = HopRecord(
            request_id=self.request_id,
            hop_index=hop_index,
            hop_name=hop_name,
            caller_spiffe_id=caller_spiffe_id,
            callee_spiffe_id=callee_spiffe_id,
            token_jti=claims.jti,
            sub=claims.sub,
            actor_chain=tuple(claims.actor_chain),
            tenant_id=claims.tenant_id,
            data_classification=claims.data_classification,
            purpose=claims.purpose,
            audience=claims.aud,
            granted_scopes=tuple(sorted(claims.scopes)),
            exp=claims.exp,
            cnf_verified=cnf_verified,
            policy_effect=decision.effect,
            policy_reason=decision.reason_code,
            timestamp_utc=timestamp_utc,
            latency_us=latency_us,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self.records.append(rec)
        return rec


@dataclass(frozen=True)
class TraceAuditReport:
    """Verification result produced by IdentityTraceAuditor."""

    request_id: str
    hop_count: int
    valid: bool
    hash_chain_intact: bool
    subject_invariant: bool
    tenant_invariant: bool
    scopes_monotonic: bool
    ttl_monotonic: bool
    classification_monotonic: bool
    mtls_cnf_all_verified: bool
    actor_chain_monotonic: bool
    violations: Tuple[str, ...]
    final_hash: str


class IdentityTraceAuditor:
    """Audits an IdentityTrace for cryptographic integrity and zero-trust delegation invariants."""

    def audit(self, trace: IdentityTrace) -> TraceAuditReport:
        if not trace.records:
            return TraceAuditReport(
                request_id=trace.request_id,
                hop_count=0,
                valid=False,
                hash_chain_intact=False,
                subject_invariant=False,
                tenant_invariant=False,
                scopes_monotonic=False,
                ttl_monotonic=False,
                classification_monotonic=False,
                mtls_cnf_all_verified=False,
                actor_chain_monotonic=False,
                violations=("EMPTY_TRACE",),
                final_hash=GENESIS_HASH,
            )

        violations: List[str] = []
        hash_ok = True
        sub_ok = True
        tenant_ok = True
        scopes_ok = True
        ttl_ok = True
        class_ok = True
        cnf_ok = True
        act_ok = True

        first = trace.records[0]
        expected_prev = GENESIS_HASH
        prev_scopes: Optional[FrozenSet[str]] = None
        prev_exp: Optional[float] = None
        prev_class_rank: Optional[int] = None
        prev_actor_chain: Optional[Tuple[str, ...]] = None

        for idx, rec in enumerate(trace.records):
            # Hash chain check
            if rec.prev_hash != expected_prev:
                hash_ok = False
                violations.append(f"hop[{idx}]:prev_hash_mismatch")
            recomputed = _hash_hop(rec.canonical_body())
            if recomputed != rec.entry_hash:
                hash_ok = False
                violations.append(f"hop[{idx}]:entry_hash_tampered")
            expected_prev = rec.entry_hash

            # Identity invariants
            if rec.sub != first.sub:
                sub_ok = False
                violations.append(f"hop[{idx}]:sub_mutated({first.sub}->{rec.sub})")
            if rec.tenant_id != first.tenant_id:
                tenant_ok = False
                violations.append(f"hop[{idx}]:tenant_mutated({first.tenant_id}->{rec.tenant_id})")

            # mTLS cnf check on internal delegated hops (hop_index >= 1)
            if idx >= 1 and not rec.cnf_verified:
                cnf_ok = False
                violations.append(f"hop[{idx}]:missing_mtls_cnf_verification")

            # Scope monotonicity
            cur_scopes = frozenset(rec.granted_scopes)
            if prev_scopes is not None and not cur_scopes.issubset(prev_scopes):
                scopes_ok = False
                violations.append(
                    f"hop[{idx}]:scope_expansion({sorted(cur_scopes - prev_scopes)})"
                )
            prev_scopes = cur_scopes

            # TTL monotonicity
            if prev_exp is not None and rec.exp > prev_exp + 1e-6:
                ttl_ok = False
                violations.append(f"hop[{idx}]:ttl_extended({prev_exp}->{rec.exp})")
            prev_exp = rec.exp

            # Classification monotonicity
            cur_rank = CLASSIFICATION_RANK.get(rec.data_classification, -1)
            if prev_class_rank is not None and cur_rank < prev_class_rank:
                class_ok = False
                violations.append(
                    f"hop[{idx}]:classification_downgraded({rec.data_classification})"
                )
            prev_class_rank = cur_rank

            # Actor chain prefix monotonicity (each hop appends or preserves prefix)
            if prev_actor_chain is not None:
                if len(rec.actor_chain) < len(prev_actor_chain) or rec.actor_chain[: len(prev_actor_chain)] != prev_actor_chain:
                    act_ok = False
                    violations.append(f"hop[{idx}]:actor_chain_broken")
            prev_actor_chain = rec.actor_chain

        valid = (
            hash_ok
            and sub_ok
            and tenant_ok
            and scopes_ok
            and ttl_ok
            and class_ok
            and cnf_ok
            and act_ok
        )
        return TraceAuditReport(
            request_id=trace.request_id,
            hop_count=len(trace.records),
            valid=valid,
            hash_chain_intact=hash_ok,
            subject_invariant=sub_ok,
            tenant_invariant=tenant_ok,
            scopes_monotonic=scopes_ok,
            ttl_monotonic=ttl_ok,
            classification_monotonic=class_ok,
            mtls_cnf_all_verified=cnf_ok,
            actor_chain_monotonic=act_ok,
            violations=tuple(violations),
            final_hash=trace.records[-1].entry_hash,
        )
