"""Decision Framework 12 promotion-gate state machine and release manifest models.

Models the full five-stage LLM rollout lifecycle (Gate 1 offline evaluation,
Gate 2 dark-launch shadow teeing, Gate 3 session-sticky progressive canary
across 1% -> 5% -> 25% -> 50% -> 100%, Gate 4 blue/green warm-standby cutover,
and atomic rollback with versioned model aliases and cache-epoch invalidation).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
from typing import Dict, List, Optional, Tuple


class RolloutState(str, Enum):
    """Finite states of the Decision Framework 12 rollout state machine."""

    DRAFT = "DRAFT"
    GATE1_OFFLINE = "GATE1_OFFLINE"
    GATE2_SHADOW = "GATE2_SHADOW"
    GATE3_CANARY_1 = "GATE3_CANARY_1"
    GATE3_CANARY_5 = "GATE3_CANARY_5"
    GATE3_CANARY_25 = "GATE3_CANARY_25"
    GATE3_CANARY_50 = "GATE3_CANARY_50"
    GATE4_BLUE_GREEN = "GATE4_BLUE_GREEN"
    PROMOTED = "PROMOTED"
    BLOCKED = "BLOCKED"
    ROLLED_BACK = "ROLLED_BACK"


CANARY_STAGE_ORDER: Tuple[Tuple[RolloutState, int], ...] = (
    (RolloutState.GATE3_CANARY_1, 1),
    (RolloutState.GATE3_CANARY_5, 5),
    (RolloutState.GATE3_CANARY_25, 25),
    (RolloutState.GATE3_CANARY_50, 50),
)


@dataclass(frozen=True)
class ReleaseArtifact:
    """Immutable descriptor pinning every mutable LLM serving surface."""

    release_id: str
    model_alias: str
    base_weights_sha256: str
    quantisation_spec: str
    adapter_sha256: Optional[str]
    chat_template_sha256: str
    generation_profile_id: str
    engine_version: str
    cuda_runtime_version: str
    cache_epoch: int
    kv_bytes_per_token: int
    weights_gib: float

    def composite_digest(self) -> str:
        """Return a deterministic SHA-256 digest of the entire serving bundle."""
        payload = {
            "base_weights_sha256": self.base_weights_sha256,
            "quantisation_spec": self.quantisation_spec,
            "adapter_sha256": self.adapter_sha256 or "",
            "chat_template_sha256": self.chat_template_sha256,
            "generation_profile_id": self.generation_profile_id,
            "engine_version": self.engine_version,
            "cuda_runtime_version": self.cuda_runtime_version,
            "kv_bytes_per_token": self.kv_bytes_per_token,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:16]


@dataclass(frozen=True)
class ChangeSurfaceAssessment:
    """Risk analysis of every silent change surface between incumbent and candidate."""

    changed_surfaces: Tuple[str, ...]
    semantic_drift_risk: bool
    structural_schema_risk: bool
    kv_footprint_delta_pct: float
    weights_delta_gib: float
    prefix_cache_invalidated: bool
    stop_token_hazard: bool
    requires_full_gate1_to_4: bool
    recommended_cache_epoch: int


def assess_change_surface(
    incumbent: ReleaseArtifact,
    candidate: ReleaseArtifact,
) -> ChangeSurfaceAssessment:
    """Classify silent LLM rollout risks between an incumbent and candidate bundle."""
    changed: List[str] = []
    if incumbent.base_weights_sha256 != candidate.base_weights_sha256:
        changed.append("base_weights")
    if incumbent.quantisation_spec != candidate.quantisation_spec:
        changed.append("quantisation")
    if (incumbent.adapter_sha256 or "") != (candidate.adapter_sha256 or ""):
        changed.append("lora_adapter")
    if incumbent.chat_template_sha256 != candidate.chat_template_sha256:
        changed.append("chat_template")
    if incumbent.generation_profile_id != candidate.generation_profile_id:
        changed.append("generation_profile")
    if incumbent.engine_version != candidate.engine_version:
        changed.append("engine_version")
    if incumbent.cuda_runtime_version != candidate.cuda_runtime_version:
        changed.append("cuda_runtime")

    semantic_risk = bool(
        {"base_weights", "quantisation", "lora_adapter", "chat_template", "generation_profile"}
        & set(changed)
    )
    structural_risk = bool(
        {"base_weights", "quantisation", "lora_adapter", "chat_template", "engine_version"}
        & set(changed)
    )
    # Prefix caches are keyed on exact token IDs and KV tensor layouts; weights,
    # quantisation, adapters, chat template, or engine/KV layout changes invalidate them.
    kv_delta_pct = (
        ((candidate.kv_bytes_per_token - incumbent.kv_bytes_per_token) / incumbent.kv_bytes_per_token) * 100.0
        if incumbent.kv_bytes_per_token > 0
        else 0.0
    )
    weights_delta_gib = candidate.weights_gib - incumbent.weights_gib
    prefix_invalidated = bool(
        {"base_weights", "quantisation", "lora_adapter", "chat_template", "engine_version"}
        & set(changed)
    ) or (candidate.kv_bytes_per_token != incumbent.kv_bytes_per_token)
    stop_hazard = bool({"base_weights", "chat_template", "engine_version"} & set(changed))
    requires_full = bool(changed)
    next_epoch = (
        max(incumbent.cache_epoch, candidate.cache_epoch) + 1
        if prefix_invalidated
        else incumbent.cache_epoch
    )

    return ChangeSurfaceAssessment(
        changed_surfaces=tuple(changed),
        semantic_drift_risk=semantic_risk,
        structural_schema_risk=structural_risk,
        kv_footprint_delta_pct=round(kv_delta_pct, 3),
        weights_delta_gib=round(weights_delta_gib, 3),
        prefix_cache_invalidated=prefix_invalidated,
        stop_token_hazard=stop_hazard,
        requires_full_gate1_to_4=requires_full,
        recommended_cache_epoch=next_epoch,
    )


@dataclass(frozen=True)
class Gate1Evidence:
    """Offline evaluation evidence required to clear Gate 1."""

    golden_set_size: int
    golden_pass_rate: float
    judge_score_delta: float
    redteam_asr_delta: float  # Attack Success Rate delta (positive = worse)
    schema_valid_rate: float
    ttft_p95_ms: float
    tpot_p95_ms: float
    peak_kv_gib: float
    replay_decision_agreement: float


@dataclass(frozen=True)
class Gate2Evidence:
    """Dark-launch shadow-traffic evidence required to clear Gate 2."""

    shadow_samples: int
    primary_p99_overhead_ms: float
    schema_violation_delta: float
    judge_score_delta: float
    refusal_rate_delta: float
    stop_token_leak_rate: float
    token_length_ratio: float
    shadow_drop_rate: float


@dataclass(frozen=True)
class Gate3StageEvidence:
    """Progressive canary telemetry evaluated at each canary stage."""

    stage_pct: int
    requests_observed: int
    rollback_triggered: bool
    trigger_reason: Optional[str]
    error_5xx_rate: float
    ttft_burn_rate: float
    tpot_burn_rate: float
    schema_violation_rate: float
    judge_score_delta: float
    refusal_rate_delta: float
    session_stickiness_rate: float


@dataclass(frozen=True)
class Gate4Evidence:
    """Blue/green warm-standby readiness evidence for Gate 4 cutover."""

    cuda_graphs_warmed: bool
    kv_pool_preallocated: bool
    top_prefixes_prewarmed: bool
    health_probe_pass_rate: float
    standby_capacity_ratio: float
    drain_timeout_s: float
    cutover_latency_ms: float


@dataclass(frozen=True)
class GatePolicy:
    """Configurable Decision Framework 12 thresholds for promotion and rollback."""

    min_golden_set_size: int = 1_000
    min_golden_pass_rate: float = 0.94
    min_judge_delta_g1: float = -0.015
    max_redteam_asr_delta: float = 0.005
    min_schema_valid_g1: float = 0.995
    max_ttft_p95_ms: float = 450.0
    max_tpot_p95_ms: float = 35.0
    max_kv_gib: float = 40.0
    min_replay_agreement: float = 0.985

    min_shadow_samples: int = 2_000
    max_primary_p99_overhead_ms: float = 5.0
    max_schema_violation_delta_g2: float = 0.005
    min_judge_delta_g2: float = -0.015
    max_refusal_delta_g2: float = 0.010
    max_stop_leak_rate: float = 0.001
    max_length_ratio_deviation: float = 0.20
    max_shadow_drop_rate: float = 0.05

    max_5xx_rate_g3: float = 0.005
    max_burn_rate_g3: float = 2.0
    max_schema_violation_g3: float = 0.010
    min_judge_delta_g3: float = -0.020
    max_refusal_delta_g3: float = 0.015
    min_session_stickiness: float = 0.995

    min_health_probe_rate: float = 0.999
    min_standby_capacity_ratio: float = 1.0
    max_cutover_latency_ms: float = 250.0


@dataclass(frozen=True)
class TransitionRecord:
    """Immutable audit trail entry for every state transition."""

    step: int
    from_state: str
    to_state: str
    decision: str
    active_alias_target: str
    active_cache_epoch: int
    reasons: Tuple[str, ...]


@dataclass
class AliasRegistry:
    """Versioned model alias pointer with atomic rollback and cache-epoch tracking."""

    alias: str
    active_release_id: str
    active_digest: str
    previous_release_id: Optional[str]
    previous_digest: Optional[str]
    cache_epoch: int

    def point_to(self, artifact: ReleaseArtifact, bump_epoch: bool = True) -> None:
        """Atomically move the alias pointer to a new immutable artifact digest."""
        self.previous_release_id = self.active_release_id
        self.previous_digest = self.active_digest
        self.active_release_id = artifact.release_id
        self.active_digest = artifact.composite_digest()
        if bump_epoch:
            self.cache_epoch += 1

    def rollback_to_incumbent(self, incumbent: ReleaseArtifact, bump_epoch: bool = True) -> None:
        """Atomically restore the incumbent digest and invalidate downstream prefix caches."""
        self.previous_release_id = self.active_release_id
        self.previous_digest = self.active_digest
        self.active_release_id = incumbent.release_id
        self.active_digest = incumbent.composite_digest()
        if bump_epoch:
            self.cache_epoch += 1


class RolloutStateMachine:
    """Decision Framework 12 rollout gate controller."""

    def __init__(
        self,
        incumbent: ReleaseArtifact,
        candidate: ReleaseArtifact,
        policy: Optional[GatePolicy] = None,
    ) -> None:
        self.incumbent = incumbent
        self.candidate = candidate
        self.policy = policy or GatePolicy()
        self.assessment = assess_change_surface(incumbent, candidate)
        self.state = RolloutState.DRAFT
        self.registry = AliasRegistry(
            alias=incumbent.model_alias,
            active_release_id=incumbent.release_id,
            active_digest=incumbent.composite_digest(),
            previous_release_id=None,
            previous_digest=None,
            cache_epoch=incumbent.cache_epoch,
        )
        self.history: List[TransitionRecord] = []
        self._step = 0

    def _record(
        self,
        new_state: RolloutState,
        decision: str,
        reasons: Tuple[str, ...],
    ) -> TransitionRecord:
        self._step += 1
        rec = TransitionRecord(
            step=self._step,
            from_state=self.state.value,
            to_state=new_state.value,
            decision=decision,
            active_alias_target=f"{self.registry.active_release_id}@{self.registry.active_digest}",
            active_cache_epoch=self.registry.cache_epoch,
            reasons=reasons,
        )
        self.state = new_state
        self.history.append(rec)
        return rec

    def start(self) -> TransitionRecord:
        """Begin Gate 1 evaluation from DRAFT."""
        if self.state != RolloutState.DRAFT:
            raise ValueError(f"Cannot start rollout from state {self.state.value}")
        return self._record(
            RolloutState.GATE1_OFFLINE,
            "START_GATE1",
            (f"changed_surfaces={','.join(self.assessment.changed_surfaces) or 'none'}",),
        )

    def evaluate_gate1(self, ev: Gate1Evidence) -> TransitionRecord:
        """Evaluate offline golden-set, red-team, schema, and latency/memory predicates."""
        if self.state != RolloutState.GATE1_OFFLINE:
            raise ValueError(f"Expected GATE1_OFFLINE, got {self.state.value}")
        p = self.policy
        failures: List[str] = []
        if ev.golden_set_size < p.min_golden_set_size:
            failures.append(f"golden_set_size {ev.golden_set_size} < {p.min_golden_set_size}")
        if ev.golden_pass_rate < p.min_golden_pass_rate:
            failures.append(f"golden_pass_rate {ev.golden_pass_rate:.4f} < {p.min_golden_pass_rate:.4f}")
        if ev.judge_score_delta < p.min_judge_delta_g1:
            failures.append(f"judge_score_delta {ev.judge_score_delta:.4f} < {p.min_judge_delta_g1:.4f}")
        if ev.redteam_asr_delta > p.max_redteam_asr_delta:
            failures.append(f"redteam_asr_delta {ev.redteam_asr_delta:.4f} > {p.max_redteam_asr_delta:.4f}")
        if ev.schema_valid_rate < p.min_schema_valid_g1:
            failures.append(f"schema_valid_rate {ev.schema_valid_rate:.4f} < {p.min_schema_valid_g1:.4f}")
        if ev.ttft_p95_ms > p.max_ttft_p95_ms:
            failures.append(f"ttft_p95_ms {ev.ttft_p95_ms:.1f} > {p.max_ttft_p95_ms:.1f}")
        if ev.tpot_p95_ms > p.max_tpot_p95_ms:
            failures.append(f"tpot_p95_ms {ev.tpot_p95_ms:.1f} > {p.max_tpot_p95_ms:.1f}")
        if ev.peak_kv_gib > p.max_kv_gib:
            failures.append(f"peak_kv_gib {ev.peak_kv_gib:.2f} > {p.max_kv_gib:.2f}")
        if ev.replay_decision_agreement < p.min_replay_agreement:
            failures.append(
                f"replay_decision_agreement {ev.replay_decision_agreement:.4f} < {p.min_replay_agreement:.4f}"
            )

        if failures:
            return self._record(RolloutState.BLOCKED, "BLOCK_GATE1", tuple(failures))
        return self._record(RolloutState.GATE2_SHADOW, "PASS_GATE1", ("all_gate1_predicates_passed",))

    def evaluate_gate2(self, ev: Gate2Evidence) -> TransitionRecord:
        """Evaluate dark-launch shadow teeing evidence before exposing any live user."""
        if self.state != RolloutState.GATE2_SHADOW:
            raise ValueError(f"Expected GATE2_SHADOW, got {self.state.value}")
        p = self.policy
        failures: List[str] = []
        if ev.shadow_samples < p.min_shadow_samples:
            failures.append(f"shadow_samples {ev.shadow_samples} < {p.min_shadow_samples}")
        if ev.primary_p99_overhead_ms > p.max_primary_p99_overhead_ms:
            failures.append(
                f"primary_p99_overhead_ms {ev.primary_p99_overhead_ms:.2f} > {p.max_primary_p99_overhead_ms:.2f}"
            )
        if ev.schema_violation_delta > p.max_schema_violation_delta_g2:
            failures.append(
                f"schema_violation_delta {ev.schema_violation_delta:.4f} > {p.max_schema_violation_delta_g2:.4f}"
            )
        if ev.judge_score_delta < p.min_judge_delta_g2:
            failures.append(f"judge_score_delta {ev.judge_score_delta:.4f} < {p.min_judge_delta_g2:.4f}")
        if ev.refusal_rate_delta > p.max_refusal_delta_g2:
            failures.append(f"refusal_rate_delta {ev.refusal_rate_delta:.4f} > {p.max_refusal_delta_g2:.4f}")
        if ev.stop_token_leak_rate > p.max_stop_leak_rate:
            failures.append(f"stop_token_leak_rate {ev.stop_token_leak_rate:.4f} > {p.max_stop_leak_rate:.4f}")
        if abs(ev.token_length_ratio - 1.0) > p.max_length_ratio_deviation:
            failures.append(
                f"token_length_ratio {ev.token_length_ratio:.3f} deviates > {p.max_length_ratio_deviation:.2f}"
            )
        if ev.shadow_drop_rate > p.max_shadow_drop_rate:
            failures.append(f"shadow_drop_rate {ev.shadow_drop_rate:.4f} > {p.max_shadow_drop_rate:.4f}")

        if failures:
            return self._record(RolloutState.BLOCKED, "BLOCK_GATE2", tuple(failures))
        return self._record(RolloutState.GATE3_CANARY_1, "PASS_GATE2", ("all_gate2_predicates_passed",))

    def evaluate_gate3_stage(self, ev: Gate3StageEvidence) -> TransitionRecord:
        """Evaluate a progressive canary stage (1% -> 5% -> 25% -> 50% -> Gate 4)."""
        stage_map: Dict[RolloutState, Tuple[int, RolloutState]] = {
            RolloutState.GATE3_CANARY_1: (1, RolloutState.GATE3_CANARY_5),
            RolloutState.GATE3_CANARY_5: (5, RolloutState.GATE3_CANARY_25),
            RolloutState.GATE3_CANARY_25: (25, RolloutState.GATE3_CANARY_50),
            RolloutState.GATE3_CANARY_50: (50, RolloutState.GATE4_BLUE_GREEN),
        }
        if self.state not in stage_map:
            raise ValueError(f"Not in a Gate 3 canary state: {self.state.value}")
        expected_pct, next_state = stage_map[self.state]
        if ev.stage_pct != expected_pct:
            raise ValueError(f"Expected canary stage {expected_pct}%, got {ev.stage_pct}%")

        p = self.policy
        failures: List[str] = []
        if ev.rollback_triggered:
            failures.append(f"msprt_auto_rollback:{ev.trigger_reason or 'unspecified'}")
        if ev.error_5xx_rate > p.max_5xx_rate_g3:
            failures.append(f"error_5xx_rate {ev.error_5xx_rate:.4f} > {p.max_5xx_rate_g3:.4f}")
        if ev.ttft_burn_rate > p.max_burn_rate_g3:
            failures.append(f"ttft_burn_rate {ev.ttft_burn_rate:.2f} > {p.max_burn_rate_g3:.2f}")
        if ev.tpot_burn_rate > p.max_burn_rate_g3:
            failures.append(f"tpot_burn_rate {ev.tpot_burn_rate:.2f} > {p.max_burn_rate_g3:.2f}")
        if ev.schema_violation_rate > p.max_schema_violation_g3:
            failures.append(
                f"schema_violation_rate {ev.schema_violation_rate:.4f} > {p.max_schema_violation_g3:.4f}"
            )
        if ev.judge_score_delta < p.min_judge_delta_g3:
            failures.append(f"judge_score_delta {ev.judge_score_delta:.4f} < {p.min_judge_delta_g3:.4f}")
        if ev.refusal_rate_delta > p.max_refusal_delta_g3:
            failures.append(f"refusal_rate_delta {ev.refusal_rate_delta:.4f} > {p.max_refusal_delta_g3:.4f}")
        if ev.session_stickiness_rate < p.min_session_stickiness:
            failures.append(
                f"session_stickiness_rate {ev.session_stickiness_rate:.4f} < {p.min_session_stickiness:.4f}"
            )

        if failures:
            self.registry.rollback_to_incumbent(
                self.incumbent,
                bump_epoch=self.assessment.prefix_cache_invalidated,
            )
            return self._record(RolloutState.ROLLED_BACK, f"ROLLBACK_CANARY_{expected_pct}", tuple(failures))

        return self._record(
            next_state,
            f"PASS_CANARY_{expected_pct}",
            (f"canary_{expected_pct}pct_cleared_n={ev.requests_observed}",),
        )

    def evaluate_gate4_cutover(self, ev: Gate4Evidence) -> TransitionRecord:
        """Execute Gate 4 blue/green atomic cutover to 100% after warm-standby checks."""
        if self.state != RolloutState.GATE4_BLUE_GREEN:
            raise ValueError(f"Expected GATE4_BLUE_GREEN, got {self.state.value}")
        p = self.policy
        failures: List[str] = []
        if not ev.cuda_graphs_warmed:
            failures.append("cuda_graphs_not_warmed")
        if not ev.kv_pool_preallocated:
            failures.append("kv_pool_not_preallocated")
        if self.assessment.prefix_cache_invalidated and not ev.top_prefixes_prewarmed:
            failures.append("top_prefixes_not_prewarmed_for_cache_invalidating_release")
        if ev.health_probe_pass_rate < p.min_health_probe_rate:
            failures.append(f"health_probe_pass_rate {ev.health_probe_pass_rate:.4f} < {p.min_health_probe_rate:.4f}")
        if ev.standby_capacity_ratio < p.min_standby_capacity_ratio:
            failures.append(
                f"standby_capacity_ratio {ev.standby_capacity_ratio:.2f} < {p.min_standby_capacity_ratio:.2f}"
            )
        if ev.cutover_latency_ms > p.max_cutover_latency_ms:
            failures.append(f"cutover_latency_ms {ev.cutover_latency_ms:.1f} > {p.max_cutover_latency_ms:.1f}")

        if failures:
            self.registry.rollback_to_incumbent(
                self.incumbent,
                bump_epoch=self.assessment.prefix_cache_invalidated,
            )
            return self._record(RolloutState.ROLLED_BACK, "ROLLBACK_GATE4", tuple(failures))

        self.registry.point_to(
            self.candidate,
            bump_epoch=self.assessment.prefix_cache_invalidated,
        )
        return self._record(RolloutState.PROMOTED, "PROMOTE_100PCT", ("blue_green_cutover_verified",))

    def emergency_rollback(self, reason: str) -> TransitionRecord:
        """Trigger an immediate post-promotion or mid-rollout atomic alias rollback."""
        if self.state in (RolloutState.DRAFT, RolloutState.BLOCKED, RolloutState.ROLLED_BACK):
            raise ValueError(f"Cannot emergency-rollback from state {self.state.value}")
        self.registry.rollback_to_incumbent(
            self.incumbent,
            bump_epoch=True,
        )
        return self._record(RolloutState.ROLLED_BACK, "EMERGENCY_ROLLBACK", (reason,))

    def to_summary_dict(self) -> Dict[str, object]:
        """Serialize the state machine outcome and audit log for machine-readable reporting."""
        return {
            "final_state": self.state.value,
            "incumbent_id": self.incumbent.release_id,
            "incumbent_digest": self.incumbent.composite_digest(),
            "candidate_id": self.candidate.release_id,
            "candidate_digest": self.candidate.composite_digest(),
            "active_alias": self.registry.alias,
            "active_release_id": self.registry.active_release_id,
            "active_digest": self.registry.active_digest,
            "active_cache_epoch": self.registry.cache_epoch,
            "change_surface": asdict(self.assessment),
            "transitions": [asdict(t) for t in self.history],
        }
