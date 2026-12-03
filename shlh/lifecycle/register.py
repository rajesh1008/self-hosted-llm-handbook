"""Canonical enterprise Lifecycle Register & guarded finite state machine.

Tracks every governable AI artefact (base models, LoRA adapters, fine-tuning/eval
datasets, prompt/chat templates, and gateway routes) across Saffron Ledger Services,
Nilgiri Labs, and Aldermoor Health Data GmbH with invariant transition guards and
a SHA-256 hash-chained immutable audit log.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from enum import Enum
from typing import Any, Mapping

from shlh.lifecycle.model_card import (
    ContractValidationResult,
    EvalReceipt,
    GovernanceOwners,
    LicenceObligation,
    ModelCardContract,
    RedTeamReceipt,
    ResidencyClearance,
    canonical_json_bytes,
    sha256_hex,
    validate_model_card,
)


class ArtifactKind(str, Enum):
    BASE_MODEL = "base_model"
    LORA_ADAPTER = "lora_adapter"
    DATASET = "dataset"
    PROMPT_TEMPLATE = "prompt_template"
    GATEWAY_ROUTE = "gateway_route"


class LifecycleState(str, Enum):
    PROPOSED = "Proposed"
    SANDBOXED = "Sandboxed"
    QUALIFIED = "Qualified"
    SHADOW = "Shadow"
    PRODUCTION = "Production"
    DEPRECATED = "Deprecated"
    RETIRED = "Retired"
    ARCHIVED = "Archived"


ALLOWED_TRANSITIONS: dict[LifecycleState, frozenset[LifecycleState]] = {
    LifecycleState.PROPOSED: frozenset({LifecycleState.SANDBOXED, LifecycleState.RETIRED}),
    LifecycleState.SANDBOXED: frozenset({LifecycleState.QUALIFIED, LifecycleState.RETIRED}),
    LifecycleState.QUALIFIED: frozenset(
        {LifecycleState.SHADOW, LifecycleState.SANDBOXED, LifecycleState.RETIRED}
    ),
    LifecycleState.SHADOW: frozenset(
        {LifecycleState.PRODUCTION, LifecycleState.QUALIFIED, LifecycleState.SANDBOXED}
    ),
    LifecycleState.PRODUCTION: frozenset(
        {
            LifecycleState.DEPRECATED,
            LifecycleState.SHADOW,      # drift / expiry demotion
            LifecycleState.SANDBOXED,   # emergency quarantine
        }
    ),
    LifecycleState.DEPRECATED: frozenset(
        {LifecycleState.RETIRED, LifecycleState.PRODUCTION}  # rollback if successor fails
    ),
    LifecycleState.RETIRED: frozenset({LifecycleState.ARCHIVED}),
    LifecycleState.ARCHIVED: frozenset(),  # terminal state
}


class TransitionGuardError(ValueError):
    """Raised when a requested lifecycle state transition violates an invariant guard."""

    def __init__(self, artifact_id: str, target: LifecycleState, reasons: tuple[str, ...]):
        self.artifact_id = artifact_id
        self.target = target
        self.reasons = reasons
        super().__init__(
            f"Transition blocked for '{artifact_id}' -> {target.value}: "
            + "; ".join(reasons)
        )


@dataclass(frozen=True)
class ShadowParitySummary:
    """Compact proof record required before SHADOW -> PRODUCTION promotion."""

    paired_requests: int
    min_required_requests: int
    candidate_pass_rate: float
    incumbent_pass_rate: float
    regression_ucb_95: float
    max_regression_tolerance: float
    latency_ratio_p95: float
    max_latency_ratio: float
    token_expansion_k: float
    max_token_expansion_k: float = 2.0
    passed: bool = False


@dataclass(frozen=True)
class ArtifactRecord:
    """Canonical registry entry for one governable AI artefact."""

    artifact_id: str
    kind: ArtifactKind
    organisation: str
    version: str
    state: LifecycleState
    content_sha256: str
    tokenizer_sha256: str
    owners: GovernanceOwners
    dependencies: tuple[str, ...] = ()
    model_card: ModelCardContract | None = None
    strict_osi_only: bool = False
    is_client_facing: bool = False
    shadow_parity: ShadowParitySummary | None = None
    replacement_artifact_id: str | None = None
    deprecated_on: date | None = None
    sunset_on: date | None = None
    active_caller_count: int = 0
    archive_manifest_sha256: str | None = None
    last_transition_on: date = date(2026, 11, 28)
    monthly_requests: int = 0
    unit_error_cost_usd: float = 0.0
    baseline_pass_rate: float = 0.95
    recertification_hours: float = 8.0


@dataclass(frozen=True)
class AuditLogEntry:
    """Immutable hash-chained lifecycle event."""

    sequence: int
    event_date: str
    artifact_id: str
    from_state: str
    to_state: str
    actor: str
    reason: str
    prev_hash: str
    entry_hash: str


@dataclass(frozen=True)
class TransitionDecision:
    """Result of evaluating or applying a lifecycle transition."""

    artifact_id: str
    from_state: LifecycleState
    to_state: LifecycleState
    allowed: bool
    reasons: tuple[str, ...]
    audit_entry: AuditLogEntry | None = None


class LifecycleRegister:
    """Canonical enterprise register with guarded transitions and hash-chained audit log."""

    GENESIS_HASH = "0" * 64

    def __init__(
        self,
        *,
        eval_signing_key: str = "shlh-eval-signing-key-2026",
        security_signing_key: str = "shlh-sec-signing-key-2026",
        min_grace_days: int = 30,
    ) -> None:
        self._records: dict[str, ArtifactRecord] = {}
        self._audit_log: list[AuditLogEntry] = []
        self._eval_signing_key = eval_signing_key
        self._security_signing_key = security_signing_key
        self._min_grace_days = min_grace_days

    @property
    def eval_signing_key(self) -> str:
        return self._eval_signing_key

    @property
    def security_signing_key(self) -> str:
        return self._security_signing_key

    def register_artifact(self, record: ArtifactRecord, *, actor: str, as_of: date) -> AuditLogEntry:
        """Add a new artefact to the register and record its genesis audit entry."""
        if record.artifact_id in self._records:
            raise ValueError(f"Artifact '{record.artifact_id}' already registered.")
        self._records[record.artifact_id] = record
        return self._append_audit(
            event_date=as_of,
            artifact_id=record.artifact_id,
            from_state="NONE",
            to_state=record.state.value,
            actor=actor,
            reason="Initial registration",
        )

    def get(self, artifact_id: str) -> ArtifactRecord:
        if artifact_id not in self._records:
            raise KeyError(f"Unknown artifact '{artifact_id}'.")
        return self._records[artifact_id]

    def update_record(self, record: ArtifactRecord) -> None:
        """Update non-state metadata (e.g., attaching receipts, parity proofs, caller counts)."""
        if record.artifact_id not in self._records:
            raise KeyError(f"Unknown artifact '{record.artifact_id}'.")
        existing = self._records[record.artifact_id]
        if existing.state != record.state:
            raise ValueError(
                "Direct state mutation via update_record is forbidden; use transition()."
            )
        self._records[record.artifact_id] = record

    def list_artifacts(
        self,
        *,
        organisation: str | None = None,
        kind: ArtifactKind | None = None,
        state: LifecycleState | None = None,
    ) -> list[ArtifactRecord]:
        out = list(self._records.values())
        if organisation is not None:
            out = [r for r in out if r.organisation == organisation]
        if kind is not None:
            out = [r for r in out if r.kind == kind]
        if state is not None:
            out = [r for r in out if r.state == state]
        return sorted(out, key=lambda r: (r.organisation, r.kind.value, r.artifact_id))

    @property
    def audit_log(self) -> tuple[AuditLogEntry, ...]:
        return tuple(self._audit_log)

    def _append_audit(
        self,
        *,
        event_date: date,
        artifact_id: str,
        from_state: str,
        to_state: str,
        actor: str,
        reason: str,
    ) -> AuditLogEntry:
        seq = len(self._audit_log) + 1
        prev_hash = self._audit_log[-1].entry_hash if self._audit_log else self.GENESIS_HASH
        body = {
            "sequence": seq,
            "event_date": event_date.isoformat(),
            "artifact_id": artifact_id,
            "from_state": from_state,
            "to_state": to_state,
            "actor": actor,
            "reason": reason,
            "prev_hash": prev_hash,
        }
        entry_hash = sha256_hex(canonical_json_bytes(body))
        entry = AuditLogEntry(
            sequence=seq,
            event_date=event_date.isoformat(),
            artifact_id=artifact_id,
            from_state=from_state,
            to_state=to_state,
            actor=actor,
            reason=reason,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._audit_log.append(entry)
        return entry

    def verify_audit_chain(self) -> bool:
        """Verify cryptographic integrity of the entire hash-chained audit log."""
        expected_prev = self.GENESIS_HASH
        for idx, entry in enumerate(self._audit_log, start=1):
            if entry.sequence != idx or entry.prev_hash != expected_prev:
                return False
            body = {
                "sequence": entry.sequence,
                "event_date": entry.event_date,
                "artifact_id": entry.artifact_id,
                "from_state": entry.from_state,
                "to_state": entry.to_state,
                "actor": entry.actor,
                "reason": entry.reason,
                "prev_hash": entry.prev_hash,
            }
            if sha256_hex(canonical_json_bytes(body)) != entry.entry_hash:
                return False
            expected_prev = entry.entry_hash
        return True

    def compute_blast_radius(self, artifact_id: str) -> list[str]:
        """Return all artefacts transitively depending on artifact_id (downstream blast radius)."""
        if artifact_id not in self._records:
            raise KeyError(f"Unknown artifact '{artifact_id}'.")
        dependents: set[str] = set()
        frontier = [artifact_id]
        while frontier:
            current = frontier.pop()
            for rec in self._records.values():
                if current in rec.dependencies and rec.artifact_id not in dependents:
                    dependents.add(rec.artifact_id)
                    frontier.append(rec.artifact_id)
        return sorted(dependents)

    def check_transition(
        self,
        artifact_id: str,
        target: LifecycleState,
        *,
        as_of: date,
        residual_caller_waiver: bool = False,
    ) -> TransitionDecision:
        """Evaluate every invariant guard for a proposed state transition without mutating state."""
        rec = self.get(artifact_id)
        reasons: list[str] = []

        if target not in ALLOWED_TRANSITIONS[rec.state]:
            reasons.append(
                f"Illegal state edge {rec.state.value} -> {target.value}."
            )
            return TransitionDecision(rec.artifact_id, rec.state, target, False, tuple(reasons))

        # Dependency readiness guard for forward promotions
        if target in {LifecycleState.QUALIFIED, LifecycleState.SHADOW, LifecycleState.PRODUCTION}:
            for dep_id in rec.dependencies:
                if dep_id not in self._records:
                    reasons.append(f"Missing dependency '{dep_id}' in register.")
                else:
                    dep = self._records[dep_id]
                    if dep.state in {LifecycleState.RETIRED, LifecycleState.ARCHIVED}:
                        reasons.append(
                            f"Dependency '{dep_id}' is in terminal state {dep.state.value}."
                        )

        # Edge-specific invariant guards
        if rec.state == LifecycleState.PROPOSED and target == LifecycleState.SANDBOXED:
            if len(rec.content_sha256) != 64:
                reasons.append("Pinned 64-hex SHA-256 content digest required before Sandboxed.")
            if not rec.owners.model_steward.strip() or not rec.owners.platform_owner.strip():
                reasons.append("Named Model Steward and Platform Owner required before Sandboxed.")
            if rec.model_card is not None and rec.strict_osi_only:
                if not rec.model_card.licence.is_osi_approved:
                    reasons.append(
                        f"Strict OSI-only policy blocks non-OSI licence '{rec.model_card.licence.spdx_id}'."
                    )

        elif rec.state == LifecycleState.SANDBOXED and target == LifecycleState.QUALIFIED:
            if rec.model_card is None or rec.model_card.eval_receipt is None:
                reasons.append("Signed golden-set evaluation receipt required for Qualified.")
            else:
                er = rec.model_card.eval_receipt
                if er.score < er.score_floor:
                    reasons.append(
                        f"Eval score {er.score:.4f} < floor {er.score_floor:.4f}."
                    )
                if er.sample_size < rec.model_card.min_eval_samples:
                    reasons.append(
                        f"Eval sample size {er.sample_size} < minimum {rec.model_card.min_eval_samples}."
                    )
                from shlh.lifecycle.model_card import verify_payload_signature

                if not verify_payload_signature(
                    er.signable_payload(), er.signature, self._eval_signing_key
                ):
                    reasons.append("Eval receipt signature verification failed.")

        elif rec.state == LifecycleState.QUALIFIED and target == LifecycleState.SHADOW:
            if rec.model_card is None or rec.model_card.red_team_receipt is None:
                reasons.append("Signed red-team receipt required before Shadow traffic.")
            else:
                rt = rec.model_card.red_team_receipt
                from shlh.lifecycle.model_card import verify_payload_signature

                if not verify_payload_signature(
                    rt.signable_payload(), rt.signature, self._security_signing_key
                ):
                    reasons.append("Red-team receipt signature verification failed.")
                if rt.critical_open > 0 or rt.high_open > 0:
                    reasons.append("Open critical/high red-team findings block Shadow.")
                if rt.expires_on < as_of:
                    reasons.append(f"Red-team receipt expired on {rt.expires_on.isoformat()}.")
                missing_regions = set(rec.model_card.residency.required_regions) - set(
                    rec.model_card.residency.allowed_regions
                )
                if missing_regions:
                    reasons.append(f"Residency clearance missing regions {sorted(missing_regions)}.")

        elif rec.state == LifecycleState.SHADOW and target == LifecycleState.PRODUCTION:
            if rec.model_card is None:
                reasons.append("Machine-checked Model Card contract required for Production.")
            else:
                card_res = validate_model_card(
                    rec.model_card,
                    pinned_weight_sha256=rec.content_sha256,
                    pinned_tokenizer_sha256=rec.tokenizer_sha256,
                    as_of=as_of,
                    eval_signing_key=self._eval_signing_key,
                    security_signing_key=self._security_signing_key,
                    strict_osi_only=rec.strict_osi_only,
                    is_client_facing=rec.is_client_facing,
                )
                if not card_res.valid:
                    for v in card_res.violations:
                        if v.severity == "BLOCKING":
                            reasons.append(f"[{v.code}] {v.message}")

            if rec.shadow_parity is None:
                reasons.append("Shadow-parity migration proof required before Production.")
            elif not rec.shadow_parity.passed:
                reasons.append("Shadow-parity proof did not pass statistical non-inferiority checks.")

        elif rec.state == LifecycleState.PRODUCTION and target == LifecycleState.DEPRECATED:
            if not rec.replacement_artifact_id:
                reasons.append("Replacement artefact ID must be declared when deprecating.")
            elif rec.replacement_artifact_id not in self._records:
                reasons.append(f"Replacement artefact '{rec.replacement_artifact_id}' not in register.")
            else:
                rep = self._records[rec.replacement_artifact_id]
                if rep.state not in {LifecycleState.SHADOW, LifecycleState.PRODUCTION}:
                    reasons.append(
                        f"Replacement '{rep.artifact_id}' must be in Shadow or Production (currently {rep.state.value})."
                    )
            if rec.sunset_on is None:
                reasons.append("Explicit Sunset date required before entering Deprecated.")
            else:
                grace = (rec.sunset_on - as_of).days
                if grace < self._min_grace_days:
                    reasons.append(
                        f"Grace window {grace} days is below policy minimum {self._min_grace_days} days."
                    )

        elif rec.state == LifecycleState.DEPRECATED and target == LifecycleState.RETIRED:
            if rec.sunset_on is not None and as_of < rec.sunset_on:
                reasons.append(
                    f"Cannot retire before Sunset date {rec.sunset_on.isoformat()} (today {as_of.isoformat()})."
                )
            if rec.active_caller_count > 0 and not residual_caller_waiver:
                reasons.append(
                    f"{rec.active_caller_count} active gateway callers remain; drain callers or attach signed waiver."
                )

        elif rec.state == LifecycleState.RETIRED and target == LifecycleState.ARCHIVED:
            if not rec.archive_manifest_sha256 or len(rec.archive_manifest_sha256) != 64:
                reasons.append("Cryptographic archive bundle SHA-256 digest required before Archived.")

        return TransitionDecision(
            artifact_id=rec.artifact_id,
            from_state=rec.state,
            to_state=target,
            allowed=(len(reasons) == 0),
            reasons=tuple(reasons),
        )

    def transition(
        self,
        artifact_id: str,
        target: LifecycleState,
        *,
        actor: str,
        reason: str,
        as_of: date,
        residual_caller_waiver: bool = False,
    ) -> TransitionDecision:
        """Execute a guarded state transition and append a hash-chained audit record."""
        decision = self.check_transition(
            artifact_id,
            target,
            as_of=as_of,
            residual_caller_waiver=residual_caller_waiver,
        )
        if not decision.allowed:
            raise TransitionGuardError(artifact_id, target, decision.reasons)

        rec = self.get(artifact_id)
        updated = replace(
            rec,
            state=target,
            last_transition_on=as_of,
            deprecated_on=as_of if target == LifecycleState.DEPRECATED else rec.deprecated_on,
        )
        self._records[artifact_id] = updated
        entry = self._append_audit(
            event_date=as_of,
            artifact_id=artifact_id,
            from_state=rec.state.value,
            to_state=target.value,
            actor=actor,
            reason=reason,
        )
        return TransitionDecision(
            artifact_id=artifact_id,
            from_state=rec.state,
            to_state=target,
            allowed=True,
            reasons=(),
            audit_entry=entry,
        )

    def validate_all_cards(self, *, as_of: date) -> dict[str, ContractValidationResult]:
        """Validate every registered artefact that carries a ModelCardContract."""
        results: dict[str, ContractValidationResult] = {}
        for aid, rec in sorted(self._records.items()):
            if rec.model_card is not None:
                results[aid] = validate_model_card(
                    rec.model_card,
                    pinned_weight_sha256=rec.content_sha256,
                    pinned_tokenizer_sha256=rec.tokenizer_sha256,
                    as_of=as_of,
                    eval_signing_key=self._eval_signing_key,
                    security_signing_key=self._security_signing_key,
                    strict_osi_only=rec.strict_osi_only,
                    is_client_facing=rec.is_client_facing,
                )
        return results


def build_enterprise_register(as_of: date = date(2026, 12, 3)) -> LifecycleRegister:
    """Build the canonical synthetic multi-organisation register for Saffron, Nilgiri & Aldermoor."""
    reg = LifecycleRegister()
    ek = reg.eval_signing_key
    sk = reg.security_signing_key

    saffron_owners = GovernanceOwners(
        model_steward="Meera Iyer",
        eval_lead="Kavya Menon",
        security_reviewer="Daniel Okafor",
        platform_owner="Rohan Desai",
    )
    nilgiri_owners = GovernanceOwners(
        model_steward="Karthik Subramanian",
        eval_lead="Ananya Krishnan",
        security_reviewer="Karthik Subramanian",
        platform_owner="Vikram Natarajan",
        small_team_waiver=True,  # 6-person startup documented waiver
    )
    aldermoor_owners = GovernanceOwners(
        model_steward="Dr. Hannah Weber",
        eval_lead="Lukas Brenner",
        security_reviewer="Sabine Richter",
        platform_owner="Markus Lindner",
    )

    def _h(label: str) -> str:
        return sha256_hex(f"shlh-unit100-synthetic::{label}")

    # ------------------------------------------------------------------
    # 1. SAFFRON LEDGER SERVICES (Pune & Bengaluru; 900 staff, 45 eng)
    # ------------------------------------------------------------------
    # 1a. Golden evaluation dataset (2,000 notices)
    ds_triage = ArtifactRecord(
        artifact_id="saffron/ds-tax-triage-golden:v2",
        kind=ArtifactKind.DATASET,
        organisation="Saffron Ledger Services",
        version="2.0.0",
        state=LifecycleState.PRODUCTION,
        content_sha256=_h("saffron/ds-tax-triage-golden:v2"),
        tokenizer_sha256=_h("dataset-no-tokenizer"),
        owners=saffron_owners,
        last_transition_on=date(2026, 11, 20),
    )
    reg.register_artifact(ds_triage, actor="Kavya Menon", as_of=date(2026, 11, 20))

    # 1b. Prompt template for triage v2 (Ch 14 profile efd01329ce67d24d)
    tpl_triage = ArtifactRecord(
        artifact_id="saffron/tpl-tax-triage:v2",
        kind=ArtifactKind.PROMPT_TEMPLATE,
        organisation="Saffron Ledger Services",
        version="2.0.0",
        state=LifecycleState.PRODUCTION,
        content_sha256=_h("saffron/tpl-tax-triage:v2/efd01329ce67d24d"),
        tokenizer_sha256=_h("gpt-oss-120b-tokenizer"),
        owners=saffron_owners,
        last_transition_on=date(2026, 11, 25),
    )
    reg.register_artifact(tpl_triage, actor="Meera Iyer", as_of=date(2026, 11, 25))

    # 1c. Incumbent Production model: gpt-oss-120b for tax_notice_triage (400k calls/mo, USD 3/err)
    triage_card = ModelCardContract(
        card_version="1.2.0",
        artifact_id="saffron/gpt-oss-120b-triage:v1",
        organisation="Saffron Ledger Services",
        weight_sha256=_h("gpt-oss-120b-mxfp4-weights"),
        tokenizer_sha256=_h("gpt-oss-120b-tokenizer"),
        chat_template_sha256=_h("saffron/tpl-tax-triage:v2/efd01329ce67d24d"),
        parameter_count_b=120.0,
        quantisation_format="MXFP4",
        weight_size_bytes=69_600_000_000,  # 69.6 GB decimal (64.82 GiB binary)
        intended_workloads=("tax_notice_triage",),
        prohibited_uses=("eu_contract_review", "unsupervised_tax_filing"),
        owners=saffron_owners,
        eval_receipt=EvalReceipt(
            receipt_id="eval-saf-001",
            artifact_id="saffron/gpt-oss-120b-triage:v1",
            dataset_id=ds_triage.artifact_id,
            dataset_sha256=ds_triage.content_sha256,
            sample_size=2000,
            score=0.9620,
            score_floor=0.9500,
            evaluated_on=date(2026, 11, 22),
            eval_lead="Kavya Menon",
        ).signed(ek),
        red_team_receipt=RedTeamReceipt(
            receipt_id="rt-saf-001",
            artifact_id="saffron/gpt-oss-120b-triage:v1",
            suite_version="rt-2026.11",
            critical_open=0,
            high_open=0,
            medium_open=2,
            completed_on=date(2026, 11, 24),
            expires_on=date(2027, 2, 22),
            security_reviewer="Daniel Okafor",
        ).signed(sk),
        residency=ResidencyClearance(
            allowed_regions=("IN", "EU", "US-ZERO-RETENTION"),
            required_regions=("IN",),
            compulsion_jurisdictions=("IN", "US"),
            disallowed_compulsions=(),
            zero_retention_verified=True,
            egress_proof_passed=True,
        ),
        licence=LicenceObligation(
            spdx_id="Apache-2.0",
            is_osi_approved=True,
            license_file_sha256=_h("license-apache-2.0"),
            client_facing_allowed=True,
            airgap_allowed=True,
            legal_review_hours=1.0,
            counsel_signed_off=True,
        ),
        min_eval_samples=2000,
        recertification_cadence_days=90,
    )
    reg.register_artifact(
        ArtifactRecord(
            artifact_id=triage_card.artifact_id,
            kind=ArtifactKind.BASE_MODEL,
            organisation="Saffron Ledger Services",
            version="1.0.0",
            state=LifecycleState.PRODUCTION,
            content_sha256=triage_card.weight_sha256,
            tokenizer_sha256=triage_card.tokenizer_sha256,
            owners=saffron_owners,
            dependencies=(ds_triage.artifact_id, tpl_triage.artifact_id),
            model_card=triage_card,
            active_caller_count=7,
            last_transition_on=date(2026, 11, 28),
            monthly_requests=400_000,
            unit_error_cost_usd=3.00,
            baseline_pass_rate=0.9620,
            recertification_hours=10.0,
        ),
        actor="Rohan Desai",
        as_of=date(2026, 11, 28),
    )

    # 1d. Candidate Shadow model: gpt-oss-20b-triage:v2 (cost-optimised successor)
    triage_v2_card = ModelCardContract(
        card_version="1.2.0",
        artifact_id="saffron/gpt-oss-20b-triage:v2",
        organisation="Saffron Ledger Services",
        weight_sha256=_h("gpt-oss-20b-mxfp4-weights"),
        tokenizer_sha256=_h("gpt-oss-120b-tokenizer"),
        chat_template_sha256=_h("saffron/tpl-tax-triage:v2/efd01329ce67d24d"),
        parameter_count_b=20.0,
        quantisation_format="MXFP4",
        weight_size_bytes=12_400_000_000,
        intended_workloads=("tax_notice_triage",),
        prohibited_uses=("eu_contract_review",),
        owners=saffron_owners,
        eval_receipt=EvalReceipt(
            receipt_id="eval-saf-002",
            artifact_id="saffron/gpt-oss-20b-triage:v2",
            dataset_id=ds_triage.artifact_id,
            dataset_sha256=ds_triage.content_sha256,
            sample_size=2000,
            score=0.9605,
            score_floor=0.9500,
            evaluated_on=date(2026, 11, 30),
            eval_lead="Kavya Menon",
        ).signed(ek),
        red_team_receipt=RedTeamReceipt(
            receipt_id="rt-saf-002",
            artifact_id="saffron/gpt-oss-20b-triage:v2",
            suite_version="rt-2026.11",
            critical_open=0,
            high_open=0,
            medium_open=1,
            completed_on=date(2026, 12, 1),
            expires_on=date(2027, 3, 1),
            security_reviewer="Daniel Okafor",
        ).signed(sk),
        residency=triage_card.residency,
        licence=triage_card.licence,
        min_eval_samples=2000,
        recertification_cadence_days=90,
    )
    reg.register_artifact(
        ArtifactRecord(
            artifact_id=triage_v2_card.artifact_id,
            kind=ArtifactKind.BASE_MODEL,
            organisation="Saffron Ledger Services",
            version="2.0.0",
            state=LifecycleState.SHADOW,
            content_sha256=triage_v2_card.weight_sha256,
            tokenizer_sha256=triage_v2_card.tokenizer_sha256,
            owners=saffron_owners,
            dependencies=(ds_triage.artifact_id, tpl_triage.artifact_id),
            model_card=triage_v2_card,
            last_transition_on=date(2026, 12, 1),
            monthly_requests=400_000,
            unit_error_cost_usd=3.00,
            baseline_pass_rate=0.9605,
            recertification_hours=8.0,
        ),
        actor="Meera Iyer",
        as_of=date(2026, 12, 1),
    )

    # 1e. Invoice extraction LoRA adapter (Gemma 4 26B-A4B + invoice LoRA, 1.2M calls/mo, USD 0.37/err)
    inv_card = ModelCardContract(
        card_version="1.2.0",
        artifact_id="saffron/gemma4-26b-invoice-lora:v3",
        organisation="Saffron Ledger Services",
        weight_sha256=_h("gemma4-26b-invoice-lora-r16"),
        tokenizer_sha256=_h("gemma4-tokenizer"),
        chat_template_sha256=_h("gemma4-invoice-schema-v1"),
        parameter_count_b=26.0,
        quantisation_format="FP8+BF16-LoRA-r16",
        weight_size_bytes=26_843_545_600,  # exactly 25.00 GiB binary (26.84 GB decimal)
        intended_workloads=("invoice_extraction",),
        prohibited_uses=("client_training_without_2027_clause",),
        owners=saffron_owners,
        eval_receipt=EvalReceipt(
            receipt_id="eval-saf-003",
            artifact_id="saffron/gemma4-26b-invoice-lora:v3",
            dataset_id="saffron/ds-invoice-golden:v1",
            dataset_sha256=_h("saffron/ds-invoice-golden:v1"),
            sample_size=2000,
            score=0.9740,
            score_floor=0.9650,
            evaluated_on=date(2026, 11, 15),
            eval_lead="Kavya Menon",
        ).signed(ek),
        red_team_receipt=RedTeamReceipt(
            receipt_id="rt-saf-003",
            artifact_id="saffron/gemma4-26b-invoice-lora:v3",
            suite_version="rt-2026.08",
            critical_open=0,
            high_open=0,
            medium_open=1,
            completed_on=date(2026, 8, 20),
            expires_on=date(2026, 11, 18),  # Intentionally EXPIRED by 15 days on 2026-12-03!
            security_reviewer="Daniel Okafor",
        ).signed(sk),
        residency=ResidencyClearance(
            allowed_regions=("IN", "EU"),
            required_regions=("IN",),
            compulsion_jurisdictions=("IN",),
            disallowed_compulsions=(),
            zero_retention_verified=True,
            egress_proof_passed=True,
        ),
        licence=LicenceObligation(
            spdx_id="Gemma-Terms-2026",
            is_osi_approved=False,
            license_file_sha256=_h("license-gemma-2026"),
            client_facing_allowed=False,  # internal pipeline only per Leena's rule
            airgap_allowed=False,
            legal_review_hours=8.0,
            counsel_signed_off=True,
        ),
        min_eval_samples=2000,
        recertification_cadence_days=90,
    )
    reg.register_artifact(
        ArtifactRecord(
            artifact_id=inv_card.artifact_id,
            kind=ArtifactKind.LORA_ADAPTER,
            organisation="Saffron Ledger Services",
            version="3.0.0",
            state=LifecycleState.PRODUCTION,
            content_sha256=inv_card.weight_sha256,
            tokenizer_sha256=inv_card.tokenizer_sha256,
            owners=saffron_owners,
            model_card=inv_card,
            is_client_facing=False,
            active_caller_count=4,
            last_transition_on=date(2026, 9, 1),
            monthly_requests=1_200_000,
            unit_error_cost_usd=0.37,
            baseline_pass_rate=0.9740,
            recertification_hours=12.0,
        ),
        actor="Meera Iyer",
        as_of=date(2026, 9, 1),
    )

    # 1f. EU Contract Review fallback model (Gemma 4 31B FP8, ADR-0002 standby, USD 400/err)
    eu_card = ModelCardContract(
        card_version="1.2.0",
        artifact_id="saffron/gemma4-31b-eu-fallback:v1",
        organisation="Saffron Ledger Services",
        weight_sha256=_h("gemma4-31b-fp8-eu-standby"),
        tokenizer_sha256=_h("gemma4-tokenizer"),
        chat_template_sha256=_h("gemma4-contract-review-v1"),
        parameter_count_b=31.0,
        quantisation_format="FP8",
        weight_size_bytes=30_700_000_000,  # 30.7 GB decimal (28.59 GiB binary)
        intended_workloads=("eu_contract_review_standby",),
        prohibited_uses=("unreviewed_legal_advice",),
        owners=saffron_owners,
        eval_receipt=EvalReceipt(
            receipt_id="eval-saf-004",
            artifact_id="saffron/gemma4-31b-eu-fallback:v1",
            dataset_id="saffron/ds-eu-contracts-300:v1",
            dataset_sha256=_h("saffron/ds-eu-contracts-300:v1"),
            sample_size=300,
            score=0.9367,
            score_floor=0.9300,
            evaluated_on=date(2026, 11, 26),
            eval_lead="Kavya Menon",
        ).signed(ek),
        red_team_receipt=RedTeamReceipt(
            receipt_id="rt-saf-004",
            artifact_id="saffron/gemma4-31b-eu-fallback:v1",
            suite_version="rt-2026.11",
            critical_open=0,
            high_open=0,
            medium_open=0,
            completed_on=date(2026, 11, 27),
            expires_on=date(2026, 12, 12),  # Expiring soon (9 days from 2026-12-03)
            security_reviewer="Daniel Okafor",
        ).signed(sk),
        residency=ResidencyClearance(
            allowed_regions=("EU-DE-SOVEREIGN",),
            required_regions=("EU-DE-SOVEREIGN",),
            compulsion_jurisdictions=("EU", "DE"),
            disallowed_compulsions=("US",),
            zero_retention_verified=True,
            egress_proof_passed=True,
        ),
        licence=LicenceObligation(
            spdx_id="Apache-2.0-Standby-Wrapper",
            is_osi_approved=True,
            license_file_sha256=_h("license-apache-2.0"),
            client_facing_allowed=True,
            airgap_allowed=True,
            legal_review_hours=1.0,
            counsel_signed_off=True,
        ),
        min_eval_samples=300,
        recertification_cadence_days=90,
    )
    reg.register_artifact(
        ArtifactRecord(
            artifact_id=eu_card.artifact_id,
            kind=ArtifactKind.BASE_MODEL,
            organisation="Saffron Ledger Services",
            version="1.0.0",
            state=LifecycleState.PRODUCTION,
            content_sha256=eu_card.weight_sha256,
            tokenizer_sha256=eu_card.tokenizer_sha256,
            owners=saffron_owners,
            model_card=eu_card,
            active_caller_count=2,
            last_transition_on=date(2026, 11, 28),
            monthly_requests=2_400,  # 40% of 6,000 contracts/mo
            unit_error_cost_usd=400.00,
            baseline_pass_rate=0.9367,
            recertification_hours=14.0,
        ),
        actor="Meera Iyer",
        as_of=date(2026, 11, 28),
    )

    # 1g. Gateway Route binding triage production model + prompt template
    route_triage = ArtifactRecord(
        artifact_id="saffron/route-tax-triage-prod:v1",
        kind=ArtifactKind.GATEWAY_ROUTE,
        organisation="Saffron Ledger Services",
        version="1.0.0",
        state=LifecycleState.PRODUCTION,
        content_sha256=_h("route-tax-triage-prod-config"),
        tokenizer_sha256=_h("gpt-oss-120b-tokenizer"),
        owners=saffron_owners,
        dependencies=(triage_card.artifact_id, tpl_triage.artifact_id),
        active_caller_count=7,
        last_transition_on=date(2026, 11, 28),
        monthly_requests=400_000,
        unit_error_cost_usd=3.00,
        baseline_pass_rate=0.9620,
        recertification_hours=4.0,
    )
    reg.register_artifact(route_triage, actor="Rohan Desai", as_of=date(2026, 11, 28))

    # ------------------------------------------------------------------
    # 2. NILGIRI LABS (Coimbatore; 6-person startup; USD 55k/mo rev)
    # ------------------------------------------------------------------
    nilgiri_card = ModelCardContract(
        card_version="1.2.0",
        artifact_id="nilgiri/diff-summariser-8b-q4:v2",
        organisation="Nilgiri Labs",
        weight_sha256=_h("nilgiri-diff-8b-iq4xs-imatrix-diffs"),
        tokenizer_sha256=_h("nilgiri-8b-tokenizer"),
        chat_template_sha256=_h("nilgiri-chatml-stop-fixed"),
        parameter_count_b=8.0,
        quantisation_format="IQ4_XS-imatrix",
        weight_size_bytes=4_850_000_000,
        intended_workloads=("git_diff_summary", "commit_message"),
        prohibited_uses=("security_vulnerability_signoff",),
        owners=nilgiri_owners,
        eval_receipt=EvalReceipt(
            receipt_id="eval-nil-001",
            artifact_id="nilgiri/diff-summariser-8b-q4:v2",
            dataset_id="nilgiri/ds-public-diffs-500:v2",
            dataset_sha256=_h("nilgiri/ds-public-diffs-500:v2"),
            sample_size=500,
            score=0.9280,
            score_floor=0.9000,
            evaluated_on=date(2026, 11, 28),
            eval_lead="Ananya Krishnan",
        ).signed(ek),
        red_team_receipt=RedTeamReceipt(
            receipt_id="rt-nil-001",
            artifact_id="nilgiri/diff-summariser-8b-q4:v2",
            suite_version="rt-lite-2026.11",
            critical_open=0,
            high_open=0,
            medium_open=1,
            completed_on=date(2026, 11, 29),
            expires_on=date(2027, 2, 27),
            security_reviewer="Karthik Subramanian",
        ).signed(sk),
        residency=ResidencyClearance(
            allowed_regions=("IN", "LOCAL-MACBOOK"),
            required_regions=("IN",),
            compulsion_jurisdictions=("IN",),
            disallowed_compulsions=(),
            zero_retention_verified=True,
            egress_proof_passed=True,
        ),
        licence=LicenceObligation(
            spdx_id="Apache-2.0",
            is_osi_approved=True,
            license_file_sha256=_h("license-apache-2.0"),
            client_facing_allowed=True,
            airgap_allowed=True,
            legal_review_hours=1.0,
            revenue_cap_usd=None,
            current_revenue_usd=660_000.0,
            counsel_signed_off=True,
        ),
        min_eval_samples=500,
        recertification_cadence_days=90,
    )
    reg.register_artifact(
        ArtifactRecord(
            artifact_id=nilgiri_card.artifact_id,
            kind=ArtifactKind.BASE_MODEL,
            organisation="Nilgiri Labs",
            version="2.0.0",
            state=LifecycleState.PRODUCTION,
            content_sha256=nilgiri_card.weight_sha256,
            tokenizer_sha256=nilgiri_card.tokenizer_sha256,
            owners=nilgiri_owners,
            model_card=nilgiri_card,
            is_client_facing=True,
            active_caller_count=3,
            last_transition_on=date(2026, 11, 30),
            monthly_requests=85_000,
            unit_error_cost_usd=0.25,
            baseline_pass_rate=0.9280,
            recertification_hours=5.0,
        ),
        actor="Vikram Natarajan",
        as_of=date(2026, 11, 30),
    )

    # ------------------------------------------------------------------
    # 3. ALDERMOOR HEALTH DATA GMBH (Leipzig; air-gapped 8x H100; strict OSI)
    # ------------------------------------------------------------------
    aldermoor_prod_card = ModelCardContract(
        card_version="1.2.0",
        artifact_id="aldermoor/gpt-oss-120b-airgap-medsum:v1",
        organisation="Aldermoor Health Data GmbH",
        weight_sha256=_h("aldermoor-gpt-oss-120b-mxfp4-verified"),
        tokenizer_sha256=_h("gpt-oss-120b-tokenizer"),
        chat_template_sha256=_h("aldermoor-medsum-template-v1"),
        parameter_count_b=120.0,
        quantisation_format="MXFP4",
        weight_size_bytes=69_600_000_000,
        intended_workloads=("airgap_records_summarisation",),
        prohibited_uses=("autonomous_diagnosis", "external_network_inference"),
        owners=aldermoor_owners,
        eval_receipt=EvalReceipt(
            receipt_id="eval-ald-001",
            artifact_id="aldermoor/gpt-oss-120b-airgap-medsum:v1",
            dataset_id="aldermoor/ds-clinical-summaries-1000:v1",
            dataset_sha256=_h("aldermoor/ds-clinical-summaries-1000:v1"),
            sample_size=1000,
            score=0.9710,
            score_floor=0.9600,
            evaluated_on=date(2026, 11, 20),
            eval_lead="Lukas Brenner",
        ).signed(ek),
        red_team_receipt=RedTeamReceipt(
            receipt_id="rt-ald-001",
            artifact_id="aldermoor/gpt-oss-120b-airgap-medsum:v1",
            suite_version="rt-health-de-2026.11",
            critical_open=0,
            high_open=0,
            medium_open=0,
            completed_on=date(2026, 11, 21),
            expires_on=date(2027, 2, 19),
            security_reviewer="Sabine Richter",
        ).signed(sk),
        residency=ResidencyClearance(
            allowed_regions=("AIRGAP-DE-LEIPZIG",),
            required_regions=("AIRGAP-DE-LEIPZIG",),
            compulsion_jurisdictions=("DE", "EU"),
            disallowed_compulsions=("US",),
            zero_retention_verified=True,
            egress_proof_passed=True,
        ),
        licence=LicenceObligation(
            spdx_id="Apache-2.0",
            is_osi_approved=True,
            license_file_sha256=_h("license-apache-2.0"),
            client_facing_allowed=True,
            airgap_allowed=True,
            legal_review_hours=1.0,
            counsel_signed_off=True,
        ),
        min_eval_samples=1000,
        recertification_cadence_days=90,
    )
    reg.register_artifact(
        ArtifactRecord(
            artifact_id=aldermoor_prod_card.artifact_id,
            kind=ArtifactKind.BASE_MODEL,
            organisation="Aldermoor Health Data GmbH",
            version="1.0.0",
            state=LifecycleState.PRODUCTION,
            content_sha256=aldermoor_prod_card.weight_sha256,
            tokenizer_sha256=aldermoor_prod_card.tokenizer_sha256,
            owners=aldermoor_owners,
            model_card=aldermoor_prod_card,
            strict_osi_only=True,
            active_caller_count=2,
            last_transition_on=date(2026, 11, 25),
            monthly_requests=60_000,
            unit_error_cost_usd=18.00,
            baseline_pass_rate=0.9710,
            recertification_hours=18.0,
        ),
        actor="Markus Lindner",
        as_of=date(2026, 11, 25),
    )

    # 3b. Proposed non-OSI model at Aldermoor (Mistral Large 4 -> blocked by strict OSI rule)
    aldermoor_mistral_card = ModelCardContract(
        card_version="1.2.0",
        artifact_id="aldermoor/mistral-large-4-proposal:v1",
        organisation="Aldermoor Health Data GmbH",
        weight_sha256=_h("mistral-large-4-mxfp4-mirror"),
        tokenizer_sha256=_h("mistral-large-4-tokenizer"),
        chat_template_sha256=_h("mistral-large-4-template"),
        parameter_count_b=123.0,
        quantisation_format="MXFP4",
        weight_size_bytes=66_200_000_000,
        intended_workloads=("airgap_records_summarisation",),
        prohibited_uses=("external_network_inference",),
        owners=aldermoor_owners,
        eval_receipt=None,
        red_team_receipt=None,
        residency=aldermoor_prod_card.residency,
        licence=LicenceObligation(
            spdx_id="MRL-Custom-2026",
            is_osi_approved=False,
            license_file_sha256=_h("license-mrl-custom"),
            client_facing_allowed=False,
            airgap_allowed=False,
            legal_review_hours=8.0,
            counsel_signed_off=False,
        ),
        min_eval_samples=1000,
        recertification_cadence_days=90,
    )
    reg.register_artifact(
        ArtifactRecord(
            artifact_id=aldermoor_mistral_card.artifact_id,
            kind=ArtifactKind.BASE_MODEL,
            organisation="Aldermoor Health Data GmbH",
            version="1.0.0",
            state=LifecycleState.PROPOSED,
            content_sha256=aldermoor_mistral_card.weight_sha256,
            tokenizer_sha256=aldermoor_mistral_card.tokenizer_sha256,
            owners=aldermoor_owners,
            model_card=aldermoor_mistral_card,
            strict_osi_only=True,
            last_transition_on=date(2026, 11, 28),
            recertification_hours=0.0,
        ),
        actor="Dr. Hannah Weber",
        as_of=date(2026, 11, 28),
    )

    return reg
