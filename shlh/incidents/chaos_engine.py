"""Steady-state Chaos Engineering engine for self-hosted LLM clusters.

Simulates deterministic Tier T0 fault-injection game days with pre-flight blast-radius
containment checks and real-time automatic abort guards across six canonical LLM failure modes:
1. gpu_xid79_drop       - Fatal NVIDIA Xid 79 GPU-fell-off-the-bus fault on TP=4 replica
2. nvlink_degradation   - Silent NVLink lane drop forcing PCIe fallback (TPOT 3.4x spike)
3. midstream_pod_eviction - Spot/OOM eviction killing an active SSE streaming pod
4. az_network_partition - Asymmetric AZ split isolating serving pods from gateway & RAG
5. weight_mirror_outage - Internal S3/OCI model mirror failure during autoscale-out
6. expired_mtls_cert    - Expired SPIFFE mTLS leaf cert causing immediate TLS 503 cliff
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class SteadyStateHypothesis:
    """Quantitative steady-state predicates for an LLM inference cluster."""

    max_p99_ttft_ms: float = 850.0
    max_p99_tpot_ms: float = 35.0
    max_error_rate_pct: float = 0.5
    min_throughput_tok_s: float = 1_800.0
    min_golden_pass_rate: float = 0.98
    max_kv_cache_util_pct: float = 85.0


@dataclass(frozen=True)
class BlastRadiusBudget:
    """Pre-flight safety envelope gating whether a chaos experiment may execute."""

    target_traffic_fraction: float  # fraction of production traffic exposed (e.g. 0.05 = 5%)
    max_allowed_traffic_fraction: float = 0.10
    monthly_error_budget_remaining_pct: float = 65.0
    min_required_error_budget_pct: float = 25.0
    active_sev1_or_sev2: bool = False
    has_verified_rollback: bool = True
    business_peak_freeze_active: bool = False


@dataclass(frozen=True)
class AbortGuardPolicy:
    """Automatic abort thresholds evaluated on every telemetry tick."""

    abort_error_rate_pct: float = 5.0
    abort_p99_ttft_ms: float = 2_500.0
    abort_p99_tpot_ms: float = 85.0
    abort_min_golden_pass_rate: float = 0.94
    consecutive_breach_ticks: int = 3
    tick_seconds: int = 5


@dataclass(frozen=True)
class TickTelemetry:
    """Single 5-second telemetry snapshot during a chaos game day."""

    tick_index: int
    time_s: int
    phase: str  # baseline | injected | mitigated | aborted | recovered
    p99_ttft_ms: float
    p99_tpot_ms: float
    error_rate_pct: float
    throughput_tok_s: float
    golden_pass_rate: float
    kv_cache_util_pct: float
    gpu_util_pct: float
    steady_state_ok: bool
    guard_tripped: bool


@dataclass(frozen=True)
class ChaosScenarioSpec:
    """Deterministic fault-injection profile for one LLM cluster game day."""

    scenario_id: str
    title: str
    fault_layer: str  # hardware | interconnect | kubernetes | network | storage | security
    inject_start_tick: int
    inject_end_tick: int
    total_ticks: int
    peak_p99_ttft_ms: float
    peak_p99_tpot_ms: float
    peak_error_rate_pct: float
    trough_throughput_tok_s: float
    trough_golden_pass_rate: float
    peak_kv_cache_util_pct: float
    observed_gpu_util_pct: float
    auto_mitigation_tick_offset: int | None  # ticks after injection when cluster self-heals
    mitigated_p99_ttft_ms: float
    mitigated_p99_tpot_ms: float
    mitigated_error_rate_pct: float
    mitigated_throughput_tok_s: float
    expected_learning: str


@dataclass(frozen=True)
class ChaosExperimentResult:
    """Complete deterministic output of one chaos game-day run."""

    scenario_id: str
    title: str
    fault_layer: str
    preflight_allowed: bool
    preflight_reasons: Tuple[str, ...]
    outcome: str  # BLOCKED_PREFLIGHT | PASSED_RESILIENT | ABORTED_BY_GUARD | STEADY_STATE_DEGRADED
    aborted: bool
    abort_time_s: int | None
    abort_reason: str | None
    peak_p99_ttft_ms: float
    peak_p99_tpot_ms: float
    peak_error_rate_pct: float
    min_throughput_tok_s: float
    estimated_impacted_requests_pct: float  # scaled by blast radius
    steady_state_breach_seconds: int
    telemetry: Tuple[TickTelemetry, ...]


def evaluate_preflight_guards(budget: BlastRadiusBudget) -> Tuple[bool, Tuple[str, ...]]:
    """Verify blast-radius containment and operational safety before injecting any fault."""
    reasons: List[str] = []
    if not (0.0 < budget.target_traffic_fraction <= 1.0):
        reasons.append("target_traffic_fraction must be in (0, 1].")
    if budget.target_traffic_fraction > budget.max_allowed_traffic_fraction:
        reasons.append(
            f"Blast-radius violation: target traffic {budget.target_traffic_fraction * 100:.1f}% "
            f"exceeds cap {budget.max_allowed_traffic_fraction * 100:.1f}%."
        )
    if budget.monthly_error_budget_remaining_pct < budget.min_required_error_budget_pct:
        reasons.append(
            f"Error-budget freeze: remaining budget {budget.monthly_error_budget_remaining_pct:.1f}% "
            f"< minimum {budget.min_required_error_budget_pct:.1f}%."
        )
    if budget.active_sev1_or_sev2:
        reasons.append("Active SEV1/SEV2 incident in progress; chaos injection prohibited.")
    if not budget.has_verified_rollback:
        reasons.append("No verified automated rollback handle attached to experiment.")
    if budget.business_peak_freeze_active:
        reasons.append("Month-end compliance peak freeze active; reschedule to approved window.")

    return (len(reasons) == 0), tuple(reasons)


def _check_steady_state(
    ttft: float,
    tpot: float,
    err: float,
    tps: float,
    golden: float,
    kv: float,
    hyp: SteadyStateHypothesis,
) -> bool:
    return (
        ttft <= hyp.max_p99_ttft_ms
        and tpot <= hyp.max_p99_tpot_ms
        and err <= hyp.max_error_rate_pct
        and tps >= hyp.min_throughput_tok_s
        and golden >= hyp.min_golden_pass_rate
        and kv <= hyp.max_kv_cache_util_pct
    )


def _check_abort_guard(
    ttft: float,
    tpot: float,
    err: float,
    golden: float,
    policy: AbortGuardPolicy,
) -> Tuple[bool, str | None]:
    if err >= policy.abort_error_rate_pct:
        return True, f"error_rate {err:.2f}% >= {policy.abort_error_rate_pct:.2f}%"
    if ttft >= policy.abort_p99_ttft_ms:
        return True, f"p99_ttft {ttft:.0f} ms >= {policy.abort_p99_ttft_ms:.0f} ms"
    if tpot >= policy.abort_p99_tpot_ms:
        return True, f"p99_tpot {tpot:.1f} ms >= {policy.abort_p99_tpot_ms:.1f} ms"
    if golden < policy.abort_min_golden_pass_rate:
        return True, f"golden_pass_rate {golden:.3f} < {policy.abort_min_golden_pass_rate:.3f}"
    return False, None


def run_chaos_experiment(
    scenario: ChaosScenarioSpec,
    hypothesis: SteadyStateHypothesis | None = None,
    budget: BlastRadiusBudget | None = None,
    guard: AbortGuardPolicy | None = None,
) -> ChaosExperimentResult:
    """Run a deterministic tick-by-tick chaos experiment with automatic abort guards."""
    hyp = hypothesis or SteadyStateHypothesis()
    bud = budget or BlastRadiusBudget(target_traffic_fraction=0.05)
    pol = guard or AbortGuardPolicy()

    allowed, reasons = evaluate_preflight_guards(bud)
    if not allowed:
        return ChaosExperimentResult(
            scenario_id=scenario.scenario_id,
            title=scenario.title,
            fault_layer=scenario.fault_layer,
            preflight_allowed=False,
            preflight_reasons=reasons,
            outcome="BLOCKED_PREFLIGHT",
            aborted=False,
            abort_time_s=None,
            abort_reason=None,
            peak_p99_ttft_ms=0.0,
            peak_p99_tpot_ms=0.0,
            peak_error_rate_pct=0.0,
            min_throughput_tok_s=0.0,
            estimated_impacted_requests_pct=0.0,
            steady_state_breach_seconds=0,
            telemetry=(),
        )

    # Nominal steady-state baseline for Saffron Ledger 4-GPU Mumbai cluster (synthetic)
    base_ttft = 320.0
    base_tpot = 21.5
    base_err = 0.08
    base_tps = 2_650.0
    base_golden = 0.994
    base_kv = 58.0
    base_gpu = 74.0

    ticks: List[TickTelemetry] = []
    consec_guard = 0
    aborted = False
    abort_time_s: int | None = None
    abort_reason: str | None = None
    abort_tick: int | None = None

    for idx in range(scenario.total_ticks):
        time_s = idx * pol.tick_seconds

        if idx < scenario.inject_start_tick:
            phase = "baseline"
            ttft, tpot, err, tps, golden, kv, gpu = (
                base_ttft,
                base_tpot,
                base_err,
                base_tps,
                base_golden,
                base_kv,
                base_gpu,
            )
        elif aborted:
            # Fast exponential recovery back to baseline after rollback (2 ticks)
            ticks_since_abort = idx - (abort_tick or idx)
            decay = max(0.0, 1.0 - 0.5 * ticks_since_abort)
            phase = "aborted" if ticks_since_abort <= 1 else "recovered"
            ttft = base_ttft + (scenario.peak_p99_ttft_ms - base_ttft) * decay * 0.4
            tpot = base_tpot + (scenario.peak_p99_tpot_ms - base_tpot) * decay * 0.4
            err = base_err + (scenario.peak_error_rate_pct - base_err) * decay * 0.25
            tps = base_tps - (base_tps - scenario.trough_throughput_tok_s) * decay * 0.3
            golden = base_golden
            kv = base_kv + (scenario.peak_kv_cache_util_pct - base_kv) * decay * 0.3
            gpu = base_gpu
        elif idx <= scenario.inject_end_tick:
            offset = idx - scenario.inject_start_tick
            if (
                scenario.auto_mitigation_tick_offset is not None
                and offset >= scenario.auto_mitigation_tick_offset
            ):
                phase = "mitigated"
                ttft = scenario.mitigated_p99_ttft_ms
                tpot = scenario.mitigated_p99_tpot_ms
                err = scenario.mitigated_error_rate_pct
                tps = scenario.mitigated_throughput_tok_s
                golden = max(base_golden - 0.002, scenario.trough_golden_pass_rate)
                kv = min(82.0, scenario.peak_kv_cache_util_pct)
                gpu = max(65.0, scenario.observed_gpu_util_pct - 6.0)
            else:
                phase = "injected"
                # Ramp quickly over first 2 ticks to peak fault impact
                ramp = min(1.0, (offset + 1) / 2.0)
                ttft = base_ttft + (scenario.peak_p99_ttft_ms - base_ttft) * ramp
                tpot = base_tpot + (scenario.peak_p99_tpot_ms - base_tpot) * ramp
                err = base_err + (scenario.peak_error_rate_pct - base_err) * ramp
                tps = base_tps - (base_tps - scenario.trough_throughput_tok_s) * ramp
                golden = base_golden - (base_golden - scenario.trough_golden_pass_rate) * ramp
                kv = base_kv + (scenario.peak_kv_cache_util_pct - base_kv) * ramp
                gpu = scenario.observed_gpu_util_pct
        else:
            phase = "recovered"
            ttft, tpot, err, tps, golden, kv, gpu = (
                base_ttft,
                base_tpot,
                base_err,
                base_tps,
                base_golden,
                base_kv,
                base_gpu,
            )

        ss_ok = _check_steady_state(ttft, tpot, err, tps, golden, kv, hyp)
        guard_hit, hit_reason = _check_abort_guard(ttft, tpot, err, golden, pol)

        if phase == "injected" and guard_hit:
            consec_guard += 1
            if consec_guard >= pol.consecutive_breach_ticks:
                aborted = True
                abort_time_s = time_s
                abort_reason = hit_reason
                abort_tick = idx
        else:
            consec_guard = 0

        ticks.append(
            TickTelemetry(
                tick_index=idx,
                time_s=time_s,
                phase=phase,
                p99_ttft_ms=round(ttft, 1),
                p99_tpot_ms=round(tpot, 2),
                error_rate_pct=round(err, 2),
                throughput_tok_s=round(tps, 1),
                golden_pass_rate=round(golden, 4),
                kv_cache_util_pct=round(kv, 1),
                gpu_util_pct=round(gpu, 1),
                steady_state_ok=ss_ok,
                guard_tripped=guard_hit,
            )
        )

    peak_ttft = max(t.p99_ttft_ms for t in ticks)
    peak_tpot = max(t.p99_tpot_ms for t in ticks)
    peak_err = max(t.error_rate_pct for t in ticks)
    min_tps = min(t.throughput_tok_s for t in ticks)
    breach_ticks = sum(1 for t in ticks if not t.steady_state_ok)
    breach_sec = breach_ticks * pol.tick_seconds

    # Fleet-wide effective request impact = average error during window * blast-radius traffic fraction
    avg_err = sum(t.error_rate_pct for t in ticks) / len(ticks)
    fleet_impact_pct = round(avg_err * bud.target_traffic_fraction, 4)

    if aborted:
        outcome = "ABORTED_BY_GUARD"
    elif all(t.steady_state_ok for t in ticks if t.phase in ("mitigated", "recovered")) and breach_sec <= 20:
        outcome = "PASSED_RESILIENT"
    else:
        outcome = "STEADY_STATE_DEGRADED"

    return ChaosExperimentResult(
        scenario_id=scenario.scenario_id,
        title=scenario.title,
        fault_layer=scenario.fault_layer,
        preflight_allowed=True,
        preflight_reasons=(),
        outcome=outcome,
        aborted=aborted,
        abort_time_s=abort_time_s,
        abort_reason=abort_reason,
        peak_p99_ttft_ms=peak_ttft,
        peak_p99_tpot_ms=peak_tpot,
        peak_error_rate_pct=peak_err,
        min_throughput_tok_s=min_tps,
        estimated_impacted_requests_pct=fleet_impact_pct,
        steady_state_breach_seconds=breach_sec,
        telemetry=tuple(ticks),
    )


def default_chaos_scenarios() -> Tuple[ChaosScenarioSpec, ...]:
    """Six canonical LLM cluster fault-injection game days (300 s window = 60 x 5 s ticks)."""
    return (
        ChaosScenarioSpec(
            scenario_id="gpu_xid79_drop",
            title="GPU Xid 79 drop (GPU fell off the bus on TP=4 replica)",
            fault_layer="hardware",
            inject_start_tick=10,
            inject_end_tick=45,
            total_ticks=60,
            peak_p99_ttft_ms=1_480.0,
            peak_p99_tpot_ms=34.0,
            peak_error_rate_pct=3.8,
            trough_throughput_tok_s=1_920.0,
            trough_golden_pass_rate=0.993,
            peak_kv_cache_util_pct=81.0,
            observed_gpu_util_pct=62.0,
            auto_mitigation_tick_offset=3,  # NPD taints node + gateway drains in 15 s
            mitigated_p99_ttft_ms=640.0,
            mitigated_p99_tpot_ms=26.5,
            mitigated_error_rate_pct=0.22,
            mitigated_throughput_tok_s=2_080.0,
            expected_learning="Verify NPD Xid-79 taint + gateway health check drains dead replica within 15 s.",
        ),
        ChaosScenarioSpec(
            scenario_id="nvlink_degradation",
            title="NVLink lane degradation forcing NCCL AllReduce PCIe fallback",
            fault_layer="interconnect",
            inject_start_tick=10,
            inject_end_tick=45,
            total_ticks=60,
            peak_p99_ttft_ms=1_320.0,
            peak_p99_tpot_ms=92.4,  # 4.3x decode slowdown; trips TPOT abort guard at 85 ms!
            peak_error_rate_pct=0.15,  # HTTP 200 stays almost 100%!
            trough_throughput_tok_s=1_140.0,
            trough_golden_pass_rate=0.994,
            peak_kv_cache_util_pct=79.0,
            observed_gpu_util_pct=91.5,  # Classic Chapter 94 mirage: 91.5% GPU-Util while stalled
            auto_mitigation_tick_offset=None,
            mitigated_p99_ttft_ms=1_320.0,
            mitigated_p99_tpot_ms=92.4,
            mitigated_error_rate_pct=0.15,
            mitigated_throughput_tok_s=1_140.0,
            expected_learning="Prove HTTP-200-only alerts miss NVLink degradation; TPOT + DCGM NVLink guard aborts safely.",
        ),
        ChaosScenarioSpec(
            scenario_id="midstream_pod_eviction",
            title="Mid-stream pod eviction during active SSE token streaming",
            fault_layer="kubernetes",
            inject_start_tick=10,
            inject_end_tick=40,
            total_ticks=60,
            peak_p99_ttft_ms=790.0,
            peak_p99_tpot_ms=27.0,
            peak_error_rate_pct=1.4,  # brief truncated SSE streams before graceful drain completes
            trough_throughput_tok_s=2_150.0,
            trough_golden_pass_rate=0.991,
            peak_kv_cache_util_pct=71.0,
            observed_gpu_util_pct=76.0,
            auto_mitigation_tick_offset=2,  # PodDisruptionBudget + 45s SIGTERM drain + client retry
            mitigated_p99_ttft_ms=480.0,
            mitigated_p99_tpot_ms=23.2,
            mitigated_error_rate_pct=0.14,
            mitigated_throughput_tok_s=2_410.0,
            expected_learning="Validate PodDisruptionBudget, preStop drain > max stream length, and non-commit on truncated SSE.",
        ),
        ChaosScenarioSpec(
            scenario_id="az_network_partition",
            title="Asymmetric AZ network partition isolating serving pods from RAG",
            fault_layer="network",
            inject_start_tick=10,
            inject_end_tick=45,
            total_ticks=60,
            peak_p99_ttft_ms=2_180.0,  # RAG timeout fallback adds ~1.5 s until circuit trips
            peak_p99_tpot_ms=24.8,
            peak_error_rate_pct=4.1,
            trough_throughput_tok_s=1_960.0,
            trough_golden_pass_rate=0.985,
            peak_kv_cache_util_pct=68.0,
            observed_gpu_util_pct=70.0,
            auto_mitigation_tick_offset=4,  # Gateway reroutes to healthy AZ in 20 s
            mitigated_p99_ttft_ms=610.0,
            mitigated_p99_tpot_ms=24.2,
            mitigated_error_rate_pct=0.25,
            mitigated_throughput_tok_s=2_190.0,
            expected_learning="Confirm quorum health checks avoid split-brain and reroute within 20 s without cascading retries.",
        ),
        ChaosScenarioSpec(
            scenario_id="weight_mirror_outage",
            title="Internal S3/OCI model weight mirror outage during scale-out",
            fault_layer="storage",
            inject_start_tick=10,
            inject_end_tick=45,
            total_ticks=60,
            peak_p99_ttft_ms=1_120.0,  # scale-out pods fail to pull; existing pods run hotter
            peak_p99_tpot_ms=31.0,
            peak_error_rate_pct=0.42,
            trough_throughput_tok_s=1_890.0,
            trough_golden_pass_rate=0.994,
            peak_kv_cache_util_pct=84.5,  # near ceiling without scale-out
            observed_gpu_util_pct=86.0,
            auto_mitigation_tick_offset=6,  # failover to secondary NVMe read-through mirror after 30 s
            mitigated_p99_ttft_ms=590.0,
            mitigated_p99_tpot_ms=24.0,
            mitigated_error_rate_pct=0.12,
            mitigated_throughput_tok_s=2_380.0,
            expected_learning="Prove local node NVMe cache prevents immediate outage and read-through mirror failover restores autoscale.",
        ),
        ChaosScenarioSpec(
            scenario_id="expired_mtls_cert",
            title="Expired SPIFFE mTLS leaf certificate on gateway-to-engine path",
            fault_layer="security",
            inject_start_tick=10,
            inject_end_tick=45,
            total_ticks=60,
            peak_p99_ttft_ms=420.0,
            peak_p99_tpot_ms=21.5,
            peak_error_rate_pct=34.0,  # immediate TLS handshake 503 cliff!
            trough_throughput_tok_s=1_740.0,
            trough_golden_pass_rate=0.994,
            peak_kv_cache_util_pct=41.0,
            observed_gpu_util_pct=48.0,
            auto_mitigation_tick_offset=None,
            mitigated_p99_ttft_ms=420.0,
            mitigated_p99_tpot_ms=21.5,
            mitigated_error_rate_pct=34.0,
            mitigated_throughput_tok_s=1_740.0,
            expected_learning="Demonstrate immediate abort-guard trip (15 s) bounding fleet-wide impact under 0.15% during game day.",
        ),
    )


def run_full_gameday_suite(
    budget: BlastRadiusBudget | None = None,
    hypothesis: SteadyStateHypothesis | None = None,
    guard: AbortGuardPolicy | None = None,
) -> Dict[str, ChaosExperimentResult]:
    """Run all six canonical LLM chaos game-day scenarios deterministically."""
    return {
        spec.scenario_id: run_chaos_experiment(
            spec,
            hypothesis=hypothesis,
            budget=budget,
            guard=guard,
        )
        for spec in default_chaos_scenarios()
    }
