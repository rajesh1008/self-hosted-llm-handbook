"""Framework 10: Fail-Closed Egress Policy Engine, Contractual Assertions & Caps.

Enforces signed egress policies combining zero-egress kill switches, endpoint
allowlists, zero-data-retention (ZDR) expiry checks, TLS SPKI pinning,
jurisdictional residency & legal compulsion-set gates, mandatory payload
sanitisation with quasi-identifier risk ceilings, per-workload token/spend
caps, and mandatory tamper-evident audit commits.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Tuple

from shlh.egress.audit import EgressAuditLedger
from shlh.egress.classifier import ClassificationResult, DataClass, DeterministicClassifier
from shlh.egress.vault import (
    EphemeralPseudonymVault,
    QuasiIdentifierRisk,
    TransformMode,
    redact_irreversibly,
    score_quasi_identifier_risk,
)


class EndpointLocality(str, Enum):
    """Network boundary classification of an inference endpoint."""

    LOCAL_AIRGAP = "LOCAL_AIRGAP"
    LOCAL_VPC = "LOCAL_VPC"
    EXTERNAL_REGIONAL = "EXTERNAL_REGIONAL"
    EXTERNAL_GLOBAL = "EXTERNAL_GLOBAL"


@dataclass(frozen=True)
class EndpointProfile:
    """Allowlisted inference destination with contractual and cryptographic assertions."""

    endpoint_id: str
    provider: str
    host: str
    locality: EndpointLocality
    region: str  # e.g., "EU-DE", "EU-FR", "IN-MUM", "US-EAST"
    compulsion_set: FrozenSet[str]  # Legal jurisdictions able to compel disclosure
    zdr_verified: bool
    zdr_attestation_id: str
    zdr_attestation_expiry: str  # ISO YYYY-MM-DD
    tls_pin_sha256: str
    max_allowed_class: DataClass
    price_per_mtok_in: float
    price_per_mtok_out: float

    @property
    def is_external(self) -> bool:
        return self.locality in (
            EndpointLocality.EXTERNAL_REGIONAL,
            EndpointLocality.EXTERNAL_GLOBAL,
        )


@dataclass(frozen=True)
class WorkloadEgressRule:
    """Per-workload egress ruleset inside a signed EgressPolicy."""

    workload_id: str
    allowed_endpoints: FrozenSet[str]
    allowed_tenants: FrozenSet[str]
    required_regions_by_tenant: Dict[str, FrozenSet[str]]
    forbidden_compulsion_jurisdictions: FrozenSet[str]
    compulsion_waiver_expiry: Optional[str]  # ISO YYYY-MM-DD if temporary waiver signed
    required_external_transform: TransformMode
    max_external_class: DataClass
    max_reid_probability: float
    population_size_for_qi: int
    max_request_tokens: int
    monthly_egress_token_cap: int
    monthly_egress_usd_cap: float
    block_raw_pii_external: bool = True


@dataclass(frozen=True)
class EgressPolicy:
    """Signed, versioned egress policy bundle."""

    policy_id: str
    policy_version: str
    organisation: str
    signed_by: Tuple[str, ...]
    valid_until: str  # ISO YYYY-MM-DD
    zero_egress_mode: bool
    endpoints: Dict[str, EndpointProfile]
    rules: Dict[str, WorkloadEgressRule]
    signature_hmac: str = ""

    def canonical_hash(self) -> str:
        """Compute deterministic SHA-256 digest of policy body (excluding signature)."""
        payload = {
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "organisation": self.organisation,
            "signed_by": list(self.signed_by),
            "valid_until": self.valid_until,
            "zero_egress_mode": self.zero_egress_mode,
            "endpoints": {
                k: {
                    "endpoint_id": v.endpoint_id,
                    "provider": v.provider,
                    "host": v.host,
                    "locality": v.locality.value,
                    "region": v.region,
                    "compulsion_set": sorted(v.compulsion_set),
                    "zdr_verified": v.zdr_verified,
                    "zdr_attestation_id": v.zdr_attestation_id,
                    "zdr_attestation_expiry": v.zdr_attestation_expiry,
                    "tls_pin_sha256": v.tls_pin_sha256,
                    "max_allowed_class": int(v.max_allowed_class),
                    "price_per_mtok_in": v.price_per_mtok_in,
                    "price_per_mtok_out": v.price_per_mtok_out,
                }
                for k, v in sorted(self.endpoints.items())
            },
            "rules": {
                k: {
                    "workload_id": r.workload_id,
                    "allowed_endpoints": sorted(r.allowed_endpoints),
                    "allowed_tenants": sorted(r.allowed_tenants),
                    "required_regions_by_tenant": {
                        tk: sorted(tv)
                        for tk, tv in sorted(r.required_regions_by_tenant.items())
                    },
                    "forbidden_compulsion_jurisdictions": sorted(
                        r.forbidden_compulsion_jurisdictions
                    ),
                    "compulsion_waiver_expiry": r.compulsion_waiver_expiry,
                    "required_external_transform": r.required_external_transform.value,
                    "max_external_class": int(r.max_external_class),
                    "max_reid_probability": r.max_reid_probability,
                    "population_size_for_qi": r.population_size_for_qi,
                    "max_request_tokens": r.max_request_tokens,
                    "monthly_egress_token_cap": r.monthly_egress_token_cap,
                    "monthly_egress_usd_cap": r.monthly_egress_usd_cap,
                    "block_raw_pii_external": r.block_raw_pii_external,
                }
                for k, r in sorted(self.rules.items())
            },
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def sign_policy(policy: EgressPolicy, policy_signing_key: bytes) -> EgressPolicy:
    """Return a copy of ``policy`` bearing a valid HMAC-SHA256 signature."""
    digest = policy.canonical_hash()
    sig = hmac.new(policy_signing_key, digest.encode("utf-8"), hashlib.sha256).hexdigest()
    return EgressPolicy(
        policy_id=policy.policy_id,
        policy_version=policy.policy_version,
        organisation=policy.organisation,
        signed_by=policy.signed_by,
        valid_until=policy.valid_until,
        zero_egress_mode=policy.zero_egress_mode,
        endpoints=policy.endpoints,
        rules=policy.rules,
        signature_hmac=sig,
    )


def verify_policy_signature(policy: EgressPolicy, policy_signing_key: bytes) -> bool:
    """Return True iff the policy carries a valid HMAC-SHA256 signature."""
    if not policy.signature_hmac or not policy.signed_by:
        return False
    expected = hmac.new(
        policy_signing_key,
        policy.canonical_hash().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, policy.signature_hmac)


@dataclass(frozen=True)
class EgressRequest:
    """Inbound inference request evaluated by the Framework 10 Egress Gate."""

    request_id: str
    timestamp_utc: str  # ISO 8601 UTC string e.g. "2027-03-15T10:00:00Z"
    workload_id: Optional[str]
    tenant_tag: Optional[str]
    caller_class: Optional[DataClass]
    target_endpoint_id: str
    prompt_text: str
    expected_output_tokens: int = 512
    observed_tls_pin_sha256: Optional[str] = None


@dataclass(frozen=True)
class EgressDecision:
    """Authoritative runtime decision emitted by the Egress Gate."""

    request_id: str
    allowed: bool
    action: str  # ALLOW_LOCAL | ALLOW_EGRESS_RAW | ALLOW_EGRESS_TRANSFORMED | DENY
    reason_code: str
    endpoint_id: str
    effective_class: DataClass
    transform_applied: TransformMode
    egress_payload: Optional[str]
    entities_detected: Dict[str, int]
    entities_masked: int
    qi_effective_bits: float
    k_eff: float
    reid_probability: float
    estimated_input_tokens: int
    estimated_total_tokens: int
    estimated_cost_usd: float
    audit_entry_hash: Optional[str]
    vault: Optional[EphemeralPseudonymVault]


class EgressQuotaTracker:
    """Tracks cumulative monthly external egress tokens and USD spend per workload."""

    def __init__(self) -> None:
        self._tokens_used: Dict[str, int] = {}
        self._usd_used: Dict[str, float] = {}

    def tokens_used(self, workload_id: str) -> int:
        return self._tokens_used.get(workload_id, 0)

    def usd_used(self, workload_id: str) -> float:
        return self._usd_used.get(workload_id, 0.0)

    def would_exceed(
        self,
        workload_id: str,
        add_tokens: int,
        add_usd: float,
        token_cap: int,
        usd_cap: float,
    ) -> Tuple[bool, Optional[str]]:
        if self.tokens_used(workload_id) + add_tokens > token_cap:
            return True, "DENY_TOKEN_CAP_EXCEEDED"
        if self.usd_used(workload_id) + add_usd > usd_cap + 1e-9:
            return True, "DENY_SPEND_CAP_EXCEEDED"
        return False, None

    def commit(self, workload_id: str, add_tokens: int, add_usd: float) -> None:
        self._tokens_used[workload_id] = self.tokens_used(workload_id) + add_tokens
        self._usd_used[workload_id] = round(self.usd_used(workload_id) + add_usd, 6)


def estimate_tokens_conservative(text: str) -> int:
    """Conservative UTF-8 token count estimator (ceil(bytes / 3.2)) for egress gating."""
    n_bytes = len(text.encode("utf-8"))
    if n_bytes == 0:
        return 0
    return max(1, math.ceil(n_bytes / 3.2))


def _parse_iso_date(date_str: str) -> date:
    return date.fromisoformat(date_str[:10])


class Framework10EgressGate:
    """Enforceable fail-closed Framework 10 runtime Egress Gate."""

    def __init__(
        self,
        *,
        policy: EgressPolicy,
        policy_signing_key: bytes,
        classifier: DeterministicClassifier,
        audit_ledger: EgressAuditLedger,
        quota_tracker: Optional[EgressQuotaTracker] = None,
    ) -> None:
        self.policy = policy
        self._policy_signing_key = policy_signing_key
        self.classifier = classifier
        self.audit_ledger = audit_ledger
        self.quota_tracker = quota_tracker if quota_tracker is not None else EgressQuotaTracker()
        self._policy_hash = policy.canonical_hash()

    def _commit_and_return(
        self,
        *,
        req: EgressRequest,
        allowed: bool,
        action: str,
        reason_code: str,
        effective_class: DataClass,
        transform_applied: TransformMode,
        egress_payload: Optional[str],
        entities_detected: Dict[str, int],
        entities_masked: int,
        qi_bits: float,
        k_eff: float,
        reid_prob: float,
        est_in_tok: int,
        est_tot_tok: int,
        est_cost: float,
        vault: Optional[EphemeralPseudonymVault],
    ) -> EgressDecision:
        prompt_hash = hashlib.sha256(req.prompt_text.encode("utf-8")).hexdigest()
        payload_hash = (
            hashlib.sha256(egress_payload.encode("utf-8")).hexdigest()
            if egress_payload is not None
            else None
        )
        try:
            rec = self.audit_ledger.append(
                timestamp_utc=req.timestamp_utc,
                request_id=req.request_id,
                tenant_tag=req.tenant_tag or "MISSING",
                workload_id=req.workload_id or "MISSING",
                endpoint_id=req.target_endpoint_id,
                policy_id=self.policy.policy_id,
                policy_hash=self._policy_hash,
                action=action,
                allowed=allowed,
                reason_code=reason_code,
                effective_class=effective_class.name,
                transform_applied=transform_applied.value,
                entities_detected=entities_detected,
                entities_masked=entities_masked,
                qi_effective_bits=qi_bits,
                k_eff=k_eff,
                reid_probability=reid_prob,
                estimated_tokens=est_tot_tok,
                estimated_cost_usd=est_cost,
                prompt_sha256=prompt_hash,
                egress_payload_sha256=payload_hash,
            )
        except Exception:
            # Stage 8 fail-closed: if audit logging fails, NEVER allow egress and zeroise vault
            if vault is not None:
                vault.destroy()
            return EgressDecision(
                request_id=req.request_id,
                allowed=False,
                action="DENY",
                reason_code="DENY_AUDIT_FAILURE",
                endpoint_id=req.target_endpoint_id,
                effective_class=effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=entities_detected,
                entities_masked=0,
                qi_effective_bits=qi_bits,
                k_eff=k_eff,
                reid_probability=reid_prob,
                estimated_input_tokens=est_in_tok,
                estimated_total_tokens=est_tot_tok,
                estimated_cost_usd=0.0,
                audit_entry_hash=None,
                vault=None,
            )

        return EgressDecision(
            request_id=req.request_id,
            allowed=allowed,
            action=action,
            reason_code=reason_code,
            endpoint_id=req.target_endpoint_id,
            effective_class=effective_class,
            transform_applied=transform_applied,
            egress_payload=egress_payload,
            entities_detected=entities_detected,
            entities_masked=entities_masked,
            qi_effective_bits=qi_bits,
            k_eff=k_eff,
            reid_probability=reid_prob,
            estimated_input_tokens=est_in_tok,
            estimated_total_tokens=est_tot_tok,
            estimated_cost_usd=est_cost,
            audit_entry_hash=rec.entry_hash,
            vault=vault,
        )

    def evaluate(self, req: EgressRequest) -> EgressDecision:
        """Execute all 8 fail-closed stages of Framework 10."""
        est_in = estimate_tokens_conservative(req.prompt_text)
        est_tot = est_in + max(0, req.expected_output_tokens)

        try:
            eval_date = _parse_iso_date(req.timestamp_utc)
        except Exception:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_INVALID_TIMESTAMP",
                effective_class=DataClass.SOVEREIGN_REGULATED,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected={},
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Stage 1: Policy cryptographic integrity and expiry
        if not verify_policy_signature(self.policy, self._policy_signing_key):
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_POLICY_INVALID",
                effective_class=DataClass.SOVEREIGN_REGULATED,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected={},
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        if eval_date > _parse_iso_date(self.policy.valid_until):
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_POLICY_EXPIRED",
                effective_class=DataClass.SOVEREIGN_REGULATED,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected={},
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Stage 2: Endpoint allowlist + Zero-Egress hard kill switch
        endpoint = self.policy.endpoints.get(req.target_endpoint_id)
        if endpoint is None:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_ENDPOINT_NOT_ALLOWLISTED",
                effective_class=DataClass.SOVEREIGN_REGULATED,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected={},
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        if self.policy.zero_egress_mode and endpoint.locality != EndpointLocality.LOCAL_AIRGAP:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_ZERO_EGRESS_LOCK",
                effective_class=DataClass.SOVEREIGN_REGULATED,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected={},
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Stage 4 (run early so classification is always recorded accurately):
        # Monotonic request-time classification
        cls_res: ClassificationResult = self.classifier.classify(
            req.prompt_text,
            caller_class=req.caller_class,
            tenant_tag=req.tenant_tag,
            workload_id=req.workload_id,
        )

        # Workload rule lookup (fail closed if missing)
        if not req.workload_id or req.workload_id not in self.policy.rules:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_WORKLOAD_UNREGISTERED",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        rule = self.policy.rules[req.workload_id]

        # Check endpoint allowed for this workload
        if endpoint.endpoint_id not in rule.allowed_endpoints:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_ENDPOINT_FORBIDDEN_FOR_WORKLOAD",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Check tenant authorised for this workload
        if not req.tenant_tag or req.tenant_tag not in rule.allowed_tenants:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_TENANT_UNAUTHORISED",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Fail closed on missing caller metadata for external egress
        if endpoint.is_external and cls_res.missing_metadata_fail_closed:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_MISSING_METADATA",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Compute estimated cost
        est_cost = (
            (est_in / 1_000_000.0) * endpoint.price_per_mtok_in
            + (max(0, req.expected_output_tokens) / 1_000_000.0) * endpoint.price_per_mtok_out
        )

        # Local (air-gap or private VPC) fast path after allowlist & workload checks
        if not endpoint.is_external:
            if cls_res.effective_class > endpoint.max_allowed_class:
                return self._commit_and_return(
                    req=req,
                    allowed=False,
                    action="DENY",
                    reason_code="DENY_CLASS_EXCEEDS_ENDPOINT",
                    effective_class=cls_res.effective_class,
                    transform_applied=TransformMode.NONE,
                    egress_payload=None,
                    entities_detected=cls_res.counts_by_type,
                    entities_masked=0,
                    qi_bits=0.0,
                    k_eff=1.0,
                    reid_prob=0.0,
                    est_in_tok=est_in,
                    est_tot_tok=est_tot,
                    est_cost=est_cost,
                    vault=None,
                )
            return self._commit_and_return(
                req=req,
                allowed=True,
                action="ALLOW_LOCAL",
                reason_code="OK_LOCAL_BOUNDARY",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=req.prompt_text,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=float(rule.population_size_for_qi),
                reid_prob=0.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=est_cost,
                vault=None,
            )

        # --- EXTERNAL EGRESS PATH: Stages 3, 5, 6, 7 ---

        # Stage 3: Contractual ZDR & TLS SPKI pin verification
        if not endpoint.zdr_verified or not endpoint.zdr_attestation_id:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_ZDR_UNVERIFIED",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        if eval_date > _parse_iso_date(endpoint.zdr_attestation_expiry):
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_ZDR_EXPIRED",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        if not endpoint.tls_pin_sha256:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_TLS_PIN_MISSING",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        if (
            req.observed_tls_pin_sha256 is not None
            and not hmac.compare_digest(req.observed_tls_pin_sha256, endpoint.tls_pin_sha256)
        ):
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_TLS_PIN_MISMATCH",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Stage 5: Regional pinning & legal compulsion-set verification
        required_regions = rule.required_regions_by_tenant.get(req.tenant_tag)
        if required_regions is not None and endpoint.region not in required_regions:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_JURISDICTION_VIOLATION",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        conflicting_compulsion = endpoint.compulsion_set.intersection(
            rule.forbidden_compulsion_jurisdictions
        )
        if conflicting_compulsion:
            waiver_active = (
                rule.compulsion_waiver_expiry is not None
                and eval_date <= _parse_iso_date(rule.compulsion_waiver_expiry)
            )
            if not waiver_active:
                return self._commit_and_return(
                    req=req,
                    allowed=False,
                    action="DENY",
                    reason_code="DENY_COMPULSION_CONFLICT",
                    effective_class=cls_res.effective_class,
                    transform_applied=TransformMode.NONE,
                    egress_payload=None,
                    entities_detected=cls_res.counts_by_type,
                    entities_masked=0,
                    qi_bits=0.0,
                    k_eff=1.0,
                    reid_prob=1.0,
                    est_in_tok=est_in,
                    est_tot_tok=est_tot,
                    est_cost=0.0,
                    vault=None,
                )

        # Sovereign-regulated data NEVER leaves to external endpoints
        if cls_res.effective_class >= DataClass.SOVEREIGN_REGULATED:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_SOVEREIGN_DATA_EXTERNAL",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Secrets / API keys NEVER leave to external endpoints even under masking
        if "API_KEY" in cls_res.counts_by_type:
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_SECRET_CREDENTIAL_DETECTED",
                effective_class=cls_res.effective_class,
                transform_applied=TransformMode.NONE,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=0,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Stage 6: Transformation + post-transform residual PII & QI risk verification
        transform_mode = rule.required_external_transform
        vault: Optional[EphemeralPseudonymVault] = None

        if transform_mode == TransformMode.NONE:
            if rule.block_raw_pii_external and cls_res.effective_class >= DataClass.RESTRICTED_PII:
                return self._commit_and_return(
                    req=req,
                    allowed=False,
                    action="DENY",
                    reason_code="DENY_RAW_PII_EXTERNAL",
                    effective_class=cls_res.effective_class,
                    transform_applied=TransformMode.NONE,
                    egress_payload=None,
                    entities_detected=cls_res.counts_by_type,
                    entities_masked=0,
                    qi_bits=0.0,
                    k_eff=1.0,
                    reid_prob=1.0,
                    est_in_tok=est_in,
                    est_tot_tok=est_tot,
                    est_cost=0.0,
                    vault=None,
                )
            outbound_text = req.prompt_text
            entities_masked = 0
        elif transform_mode == TransformMode.REDACT:
            rep = redact_irreversibly(req.prompt_text, cls_res.findings)
            outbound_text = rep.transformed_text
            entities_masked = rep.entities_masked
        else:
            vault = EphemeralPseudonymVault()
            rep = vault.pseudonymise(req.prompt_text, cls_res.findings)
            outbound_text = rep.transformed_text
            entities_masked = rep.entities_masked

        # Re-scan outbound payload to assert zero direct restricted identifiers survived
        post_findings = self.classifier.scan_text(outbound_text)
        residual_restricted = [
            f for f in post_findings if f.data_class >= DataClass.RESTRICTED_PII
        ]
        if residual_restricted:
            if vault is not None:
                vault.destroy()
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_POST_TRANSFORM_PII_RESIDUAL",
                effective_class=cls_res.effective_class,
                transform_applied=transform_mode,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=entities_masked,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Class ceiling check (after transformation, masked PII may downgrade to CONFIDENTIAL
        # ONLY if rule permits external transform AND workload/endpoint ceiling allows it)
        effective_outbound_class = cls_res.effective_class
        if transform_mode != TransformMode.NONE and effective_outbound_class == DataClass.RESTRICTED_PII:
            # Direct PII was masked; residual payload still carries CONFIDENTIAL context
            # unless the workload floor itself forbids externalisation.
            if rule.max_external_class >= DataClass.CONFIDENTIAL and endpoint.max_allowed_class >= DataClass.CONFIDENTIAL:
                effective_outbound_class = DataClass.CONFIDENTIAL

        if (
            effective_outbound_class > rule.max_external_class
            or effective_outbound_class > endpoint.max_allowed_class
        ):
            if vault is not None:
                vault.destroy()
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_CLASS_EXCEEDS_POLICY",
                effective_class=cls_res.effective_class,
                transform_applied=transform_mode,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=entities_masked,
                qi_bits=0.0,
                k_eff=1.0,
                reid_prob=1.0,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Quasi-identifier residual re-identification risk check
        qi_risk: QuasiIdentifierRisk = score_quasi_identifier_risk(
            outbound_text,
            population_size=rule.population_size_for_qi,
            max_reid_threshold=rule.max_reid_probability,
        )
        if qi_risk.exceeds_threshold:
            if vault is not None:
                vault.destroy()
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_RESIDUAL_QI_RISK",
                effective_class=cls_res.effective_class,
                transform_applied=transform_mode,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=entities_masked,
                qi_bits=qi_risk.effective_qi_bits,
                k_eff=qi_risk.k_eff,
                reid_prob=qi_risk.reid_probability,
                est_in_tok=est_in,
                est_tot_tok=est_tot,
                est_cost=0.0,
                vault=None,
            )

        # Stage 7: Per-request & cumulative monthly token/spend cap enforcement
        out_in_tokens = estimate_tokens_conservative(outbound_text)
        out_total_tokens = out_in_tokens + max(0, req.expected_output_tokens)
        out_cost = (
            (out_in_tokens / 1_000_000.0) * endpoint.price_per_mtok_in
            + (max(0, req.expected_output_tokens) / 1_000_000.0) * endpoint.price_per_mtok_out
        )

        if out_total_tokens > rule.max_request_tokens:
            if vault is not None:
                vault.destroy()
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code="DENY_REQUEST_TOKEN_CEILING",
                effective_class=cls_res.effective_class,
                transform_applied=transform_mode,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=entities_masked,
                qi_bits=qi_risk.effective_qi_bits,
                k_eff=qi_risk.k_eff,
                reid_prob=qi_risk.reid_probability,
                est_in_tok=out_in_tokens,
                est_tot_tok=out_total_tokens,
                est_cost=0.0,
                vault=None,
            )

        exceeded, cap_reason = self.quota_tracker.would_exceed(
            req.workload_id,
            out_total_tokens,
            out_cost,
            rule.monthly_egress_token_cap,
            rule.monthly_egress_usd_cap,
        )
        if exceeded:
            if vault is not None:
                vault.destroy()
            return self._commit_and_return(
                req=req,
                allowed=False,
                action="DENY",
                reason_code=cap_reason or "DENY_EGRESS_CAP_EXCEEDED",
                effective_class=cls_res.effective_class,
                transform_applied=transform_mode,
                egress_payload=None,
                entities_detected=cls_res.counts_by_type,
                entities_masked=entities_masked,
                qi_bits=qi_risk.effective_qi_bits,
                k_eff=qi_risk.k_eff,
                reid_prob=qi_risk.reid_probability,
                est_in_tok=out_in_tokens,
                est_tot_tok=out_total_tokens,
                est_cost=0.0,
                vault=None,
            )

        # Stage 8: Commit audit log first, then commit quota
        action_label = (
            "ALLOW_EGRESS_RAW"
            if transform_mode == TransformMode.NONE
            else "ALLOW_EGRESS_TRANSFORMED"
        )
        decision = self._commit_and_return(
            req=req,
            allowed=True,
            action=action_label,
            reason_code="OK_EXTERNAL_EGRESS_APPROVED",
            effective_class=cls_res.effective_class,
            transform_applied=transform_mode,
            egress_payload=outbound_text,
            entities_detected=cls_res.counts_by_type,
            entities_masked=entities_masked,
            qi_bits=qi_risk.effective_qi_bits,
            k_eff=qi_risk.k_eff,
            reid_prob=qi_risk.reid_probability,
            est_in_tok=out_in_tokens,
            est_tot_tok=out_total_tokens,
            est_cost=out_cost,
            vault=vault,
        )
        if decision.allowed:
            self.quota_tracker.commit(req.workload_id, out_total_tokens, out_cost)
        return decision
