"""Event 1: The 8:00 AM SEV-1 Outage, MTTR/RTO & Error-Budget Simulator.

Models Saffron Ledger Services' Pune/Bengaluru morning ramp colliding with:
  1. NVIDIA Xid 79 (GPU fallen off the bus) + NVLink TP=4 collective abort,
  2. Consistent-hash prefix-cache thrash across surviving replicas, and
  3. Kubernetes/vLLM cold-start autoscaler lag.

All calculations are deterministic, stdlib-only, Tier T0 CPU simulations.
Explicitly separates decimal GB (10^9 B) from binary GiB (2^30 B).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

BYTES_PER_GB = 1_000_000_000
BYTES_PER_GIB = 1_073_741_824  # 1024**3


def gb_to_gib(gb: float) -> float:
    """Convert decimal gigabytes (10^9 B) to binary gibibytes (2^30 B)."""
    return gb * BYTES_PER_GB / BYTES_PER_GIB


def gib_to_gb(gib: float) -> float:
    """Convert binary gibibytes (2^30 B) to decimal gigabytes (10^9 B)."""
    return gib * BYTES_PER_GIB / BYTES_PER_GB


@dataclass(frozen=True)
class ClusterHardwareSpec:
    """Physical and serving parameters for Saffron's Pune primary TP=4 cluster."""

    cluster_name: str = "inf-pune-h100"
    initial_replicas: int = 3
    gpus_per_replica: int = 4  # TP=4 NVLink4 SXM5
    vram_per_gpu_gb: float = 80.0  # H100 SXM5 nominal 80 GB (~74.506 GiB)
    gpu_memory_utilization: float = 0.90
    model_weights_gb: float = 72.4  # 70B-class FP8 weights + KV/norm metadata
    runtime_overhead_gib_per_gpu: float = 3.2  # CUDA graphs, activations, PyTorch
    kv_bytes_per_token_model: int = 163_840  # 80 layers * 2 (K,V) * 8 kv_heads * 128 head_dim * 1 B (FP8 KV)
    prefill_tok_s_per_replica: float = 25_400.0  # Effective FP8 prefill throughput per TP=4 H100 replica (~45% MFU)
    decode_tok_s_per_replica: float = 4_800.0  # Aggregate FP8 decode throughput per TP=4 H100 replica
    nominal_prefix_hit_rate: float = 0.62
    mean_prompt_tokens: int = 4_800
    mean_output_tokens: int = 320
    # Cold-start autoscaler breakdown (seconds)
    autoscale_detect_s: int = 60
    node_provision_s: int = 180
    image_pull_mount_s: int = 65
    weight_load_gb_s: float = 1.20  # NVMe/local mirror read speed (decimal GB/s)
    cuda_graph_warmup_s: int = 85
    readiness_stabilise_s: int = 120

    @property
    def vram_per_gpu_gib(self) -> float:
        return gb_to_gib(self.vram_per_gpu_gb)

    @property
    def usable_vram_per_replica_gib(self) -> float:
        return self.gpus_per_replica * self.vram_per_gpu_gib * self.gpu_memory_utilization

    @property
    def weights_per_replica_gib(self) -> float:
        return gb_to_gib(self.model_weights_gb)

    @property
    def kv_pool_per_replica_gib(self) -> float:
        kv_gib = (
            self.usable_vram_per_replica_gib
            - self.weights_per_replica_gib
            - self.gpus_per_replica * self.runtime_overhead_gib_per_gpu
        )
        return max(kv_gib, 0.0)

    @property
    def kv_capacity_tokens_per_replica(self) -> int:
        kv_bytes = self.kv_pool_per_replica_gib * BYTES_PER_GIB
        return int(kv_bytes // self.kv_bytes_per_token_model)

    @property
    def weight_load_s(self) -> float:
        return self.model_weights_gb / self.weight_load_gb_s

    @property
    def total_autoscale_lag_s(self) -> float:
        return (
            self.autoscale_detect_s
            + self.node_provision_s
            + self.image_pull_mount_s
            + self.weight_load_s
            + self.cuda_graph_warmup_s
            + self.readiness_stabilise_s
        )


@dataclass(frozen=True)
class OutageScenarioConfig:
    """Parameters governing the 8:00 AM IST SEV-1 outage simulation."""

    start_minute: int = -5  # 07:55 IST (t = 0 is 08:00 IST)
    end_minute: int = 40  # 08:40 IST
    fault_minute: int = 0  # 08:00 IST Xid 79 fires
    mttd_minutes: int = 1  # 08:01 IST page received
    mtti_minutes: int = 3  # 08:03 IST DCGM Xid 79 + vLLM preemption root cause isolated
    load_shed_minute: int = 4  # 08:04 IST Tier-3 shed + Tier-2 compact prompt
    failover_minute: int = 6  # 08:06 IST 25% overflow routed to standby pool
    replacement_ready_minute: int = 11  # 08:11 IST new H100 replica joins (~9.5 min after detect at t=1)
    restore_full_minute: int = 16  # 08:16 IST load shedding lifted after bounded-load warmup
    rto_target_minutes: float = 15.0
    ttft_slo_s: float = 2.0
    # Traffic profile (requests/s across all tiers during morning Pune/Bengaluru ramp)
    base_rps_0755: float = 8.4
    peak_rps_0805: float = 16.4
    steady_rps_0820: float = 14.6
    # Mitigation effectiveness
    tier3_shed_fraction: float = 0.20  # Batch/eval/email regenerations shed (HTTP 429 + Retry-After)
    tier2_compact_token_reduction: float = 0.12  # Compact prompt + reasoning off reduces load
    standby_failover_fraction: float = 0.25  # Overflow routed to pre-warmed standby endpoint
    unmitigated_retry_amplification: float = 0.18  # Client timeout retries without Retry-After
    # Monthly SLO budget parameters (30-day rolling window, Year-1 expanded volume incl. Saffron Ask)
    monthly_slo_target: float = 0.999  # 99.90% availability / goodput SLO
    monthly_window_minutes: float = 43_200.0  # 30 * 24 * 60
    monthly_tier12_requests: int = 3_600_000


@dataclass(frozen=True)
class MinuteSample:
    """One-minute telemetry snapshot during the outage window."""

    minute_offset: int  # relative to 08:00 IST
    clock_ist: str
    active_replicas: int
    incoming_rps: float
    admitted_local_rps: float
    shed_rps: float
    failover_rps: float
    prefix_hit_rate: float
    effective_prefill_tok_s_per_replica: float
    kv_cache_usage_frac: float
    waiting_queue_depth: int
    ttft_p99_s: float
    goodput_ratio: float
    slo_breached: bool
    event_note: str


@dataclass(frozen=True)
class ErrorBudgetReport:
    """30-day error-budget consumption and MWMBR alert analysis."""

    slo_target: float
    monthly_budget_minutes: float
    monthly_budget_requests: float
    breach_minutes: int
    bad_requests_total: int
    budget_consumed_minutes_pct: float
    budget_consumed_requests_pct: float
    peak_burn_rate_5m: float
    mwmbr_1h_threshold_burn_rate: float
    mwmbr_6h_threshold_burn_rate: float
    release_freeze_triggered: bool


@dataclass(frozen=True)
class OutageSimulationResult:
    """Full result of a mitigated or unmitigated 8:00 AM SEV-1 simulation."""

    mode: str  # "mitigated" or "unmitigated"
    hardware_derived: dict[str, Any]
    timeline: list[MinuteSample]
    mttd_minutes: int
    mtti_minutes: int
    rto_minutes: float | None
    mttr_minutes: float | None
    rto_met: bool
    peak_ttft_p99_s: float
    peak_queue_depth: int
    peak_kv_usage_frac: float
    lowest_prefix_hit_rate: float
    total_incoming_requests: int
    total_shed_tier3_requests: int
    total_failover_requests: int
    error_budget: ErrorBudgetReport


def _format_ist_clock(minute_offset: int) -> str:
    total_minutes = 8 * 60 + minute_offset
    hh = (total_minutes // 60) % 24
    mm = total_minutes % 60
    return f"{hh:02d}:{mm:02d} IST"


def morning_ramp_rps(minute_offset: int, cfg: OutageScenarioConfig) -> float:
    """Deterministic Pune/Bengaluru morning login ramp (07:55-08:40 IST)."""
    if minute_offset <= -5:
        return cfg.base_rps_0755
    if minute_offset < 5:
        # Smooth logistic-like ramp from 07:55 to 08:05 IST
        frac = (minute_offset + 5) / 10.0
        s = frac * frac * (3.0 - 2.0 * frac)
        return cfg.base_rps_0755 + s * (cfg.peak_rps_0805 - cfg.base_rps_0755)
    if minute_offset <= 15:
        # Peak plateau slightly tapering
        frac = (minute_offset - 5) / 10.0
        return cfg.peak_rps_0805 - frac * (cfg.peak_rps_0805 - cfg.steady_rps_0820) * 0.5
    if minute_offset <= 25:
        frac = (minute_offset - 15) / 10.0
        mid = cfg.peak_rps_0805 - (cfg.peak_rps_0805 - cfg.steady_rps_0820) * 0.5
        return mid - frac * (mid - cfg.steady_rps_0820)
    return cfg.steady_rps_0820


def compute_burn_rate(observed_error_rate: float, slo_target: float) -> float:
    """Compute SRE error-budget burn rate B = e_obs / (1 - SLO)."""
    allowed = 1.0 - slo_target
    if allowed <= 0.0:
        raise ValueError("slo_target must be strictly less than 1.0")
    return observed_error_rate / allowed


def mwmbr_threshold(budget_fraction: float, window_hours: float, monthly_hours: float = 720.0) -> float:
    """Compute burn-rate threshold that consumes budget_fraction over window_hours."""
    if budget_fraction <= 0.0 or window_hours <= 0.0:
        raise ValueError("budget_fraction and window_hours must be positive")
    return budget_fraction * (monthly_hours / window_hours)


def simulate_8am_outage(
    hw: ClusterHardwareSpec | None = None,
    cfg: OutageScenarioConfig | None = None,
    *,
    mitigated: bool = True,
) -> OutageSimulationResult:
    """Simulate the 8:00 AM SEV-1 outage minute-by-minute.

    When mitigated=True:
      - Priority load shedding activates at t=+4 min,
      - Standby failover activates at t=+6 min,
      - Replacement replica joins at t=+11 min with bounded-load prefix warmup,
      - Full nominal service resumes at t=+16 min.

    When mitigated=False:
      - No load shedding, no standby failover, naive consistent-hash ring
        causes a secondary cache-thrash bump when the replacement node joins
        at t=+11 min, and queue drain takes until t=+24 min.
    """
    hw = hw or ClusterHardwareSpec()
    cfg = cfg or OutageScenarioConfig()

    if hw.initial_replicas < 2:
        raise ValueError("initial_replicas must be >= 2 for N+1 resilience")

    hardware_derived = {
        "vram_per_gpu_gb": hw.vram_per_gpu_gb,
        "vram_per_gpu_gib": round(hw.vram_per_gpu_gib, 3),
        "usable_vram_per_replica_gib": round(hw.usable_vram_per_replica_gib, 3),
        "weights_per_replica_gib": round(hw.weights_per_replica_gib, 3),
        "kv_pool_per_replica_gib": round(hw.kv_pool_per_replica_gib, 3),
        "kv_capacity_tokens_per_replica": hw.kv_capacity_tokens_per_replica,
        "weight_load_s": round(hw.weight_load_s, 2),
        "total_autoscale_lag_s": round(hw.total_autoscale_lag_s, 2),
        "total_autoscale_lag_min": round(hw.total_autoscale_lag_s / 60.0, 2),
    }

    timeline: list[MinuteSample] = []
    queue_depth = 0.0
    rto_minutes: float | None = None
    mttr_minutes: float | None = None
    breached_once = False

    total_incoming = 0
    total_shed = 0
    total_failover = 0
    total_bad_requests = 0
    breach_minutes = 0
    peak_ttft = 0.0
    peak_q = 0
    peak_kv = 0.0
    lowest_hit = 1.0

    # Track per-minute error rates for 5-min peak burn rate
    minute_error_rates: list[float] = []

    for t in range(cfg.start_minute, cfg.end_minute + 1):
        incoming = morning_ramp_rps(t, cfg)
        note = "Nominal steady ramp"

        # Active replicas (unmitigated cold cloud node without warm pool adds +3 min provision delay)
        effective_ready_min = (
            cfg.replacement_ready_minute if mitigated else cfg.replacement_ready_minute + 3
        )
        if t < cfg.fault_minute:
            replicas = hw.initial_replicas
        elif t < effective_ready_min:
            replicas = hw.initial_replicas - 1
        else:
            replicas = hw.initial_replicas

        # Mitigation controls
        shed_rps = 0.0
        failover_rps = 0.0
        token_scale = 1.0

        if t == cfg.fault_minute:
            note = "Xid 79 on inf-pune-h100-01 GPU 3; NVLink TP=4 collective abort (-1 replica)"
        elif t == cfg.mttd_minutes:
            note = "DCGM_FI_DEV_XID_ERRORS=79 & MWMBR 14.4x alert page on-call (MTTD=1m)"
        elif t == cfg.mtti_minutes:
            note = "DCGM+vLLM triage isolates Xid 79 + prefix-cache thrash + autoscale lag (MTTI=3m)"

        if mitigated:
            if cfg.load_shed_minute <= t < cfg.restore_full_minute:
                shed_rps = incoming * cfg.tier3_shed_fraction
                token_scale = 1.0 - cfg.tier2_compact_token_reduction
                if t == cfg.load_shed_minute:
                    note = "Priority load shedding active: Tier-3 429 shed, Tier-2 compact prompt"
            if cfg.failover_minute <= t < cfg.restore_full_minute:
                remaining = incoming - shed_rps
                failover_rps = remaining * cfg.standby_failover_fraction
                if t == cfg.failover_minute:
                    note = "Graceful failover: 25% overflow routed to pre-warmed standby pool"
            if t == effective_ready_min:
                note = "Replacement H100 replica ready (autoscale lag 9.5m); bounded-load warmup"
            if t == cfg.restore_full_minute:
                note = "Load shedding & failover lifted; full nominal capacity restored (MTTR=16m)"
        else:
            # Without Retry-After shedding, client timeout retries amplify demand during saturation
            if queue_depth > 150.0:
                incoming = incoming * (1.0 + cfg.unmitigated_retry_amplification)
            if t == effective_ready_min:
                note = "Cold-boot H100 replica ready (+14m); naive ring rebalance triggers mini-thrash"

        admitted_local_rps = max(incoming - shed_rps - failover_rps, 0.0)

        # Prefix-cache hit rate dynamics
        if t < cfg.fault_minute:
            hit_rate = hw.nominal_prefix_hit_rate
        elif t == cfg.fault_minute:
            hit_rate = 0.34
        elif t < cfg.load_shed_minute:
            # Severe consistent-hash eviction thrash across 2 surviving replicas
            hit_rate = 0.185 if t in (1, 2) else 0.21
        elif t < effective_ready_min:
            if mitigated:
                # Shedding batch traffic lets Tier-1 shared prefixes rebuild in KV cache
                progress = (t - cfg.load_shed_minute + 1) / max(
                    effective_ready_min - cfg.load_shed_minute, 1
                )
                hit_rate = 0.24 + 0.30 * progress
            else:
                # Thrashing persists under saturation
                hit_rate = 0.19
        elif t < cfg.restore_full_minute:
            if mitigated:
                # Bounded-load gradual warmup avoids second thrash
                progress = (t - effective_ready_min) / max(
                    cfg.restore_full_minute - effective_ready_min, 1
                )
                hit_rate = 0.52 + 0.10 * progress
            else:
                # Naive hash rebalance causes secondary thrash dip then slow climb
                dt = t - effective_ready_min
                hit_rate = 0.24 if dt < 2 else min(hw.nominal_prefix_hit_rate, 0.24 + 0.06 * (dt - 1))
        else:
            if mitigated:
                hit_rate = hw.nominal_prefix_hit_rate
            else:
                dt = t - effective_ready_min
                hit_rate = 0.24 if dt < 2 else min(hw.nominal_prefix_hit_rate, 0.24 + 0.06 * (dt - 1))

        # Effective prefill & decode token demand per surviving replica
        uncached_prompt_tokens = hw.mean_prompt_tokens * (1.0 - hit_rate) * token_scale
        output_tokens = hw.mean_output_tokens * token_scale
        rps_per_replica = admitted_local_rps / replicas
        prefill_demand_per_replica = rps_per_replica * uncached_prompt_tokens
        decode_demand_per_replica = rps_per_replica * output_tokens

        # Effective service capacity in req/s per replica (bottlenecked by prefill or decode)
        max_rps_prefill = hw.prefill_tok_s_per_replica / max(uncached_prompt_tokens, 1.0)
        max_rps_decode = hw.decode_tok_s_per_replica / max(output_tokens, 1.0)
        # Joint utilisation penalty (chunked prefill shares SM compute with decode)
        service_rps_per_replica = 1.0 / (1.0 / max_rps_prefill + 0.65 / max_rps_decode)
        cluster_service_rps = service_rps_per_replica * replicas

        # Fluid queue update (1 minute = 60 seconds)
        net_arrival_per_min = (admitted_local_rps - cluster_service_rps) * 60.0
        queue_depth = max(0.0, queue_depth + net_arrival_per_min)
        # Cap queue at gateway timeout limit (unbounded queues fail after 30 s client timeout)
        max_queued_before_timeout = 340.0
        timeout_dropped = 0.0
        if queue_depth > max_queued_before_timeout:
            timeout_dropped = queue_depth - max_queued_before_timeout
            queue_depth = max_queued_before_timeout

        # KV-cache usage fraction (active in-flight tokens + prefix cache footprint)
        # Active concurrent requests ~ admitted_local_rps * mean_latency + queued prefill reserve
        in_flight_per_replica = (rps_per_replica * 3.8) + (queue_depth / replicas) * 0.25
        active_kv_tokens = in_flight_per_replica * (hw.mean_prompt_tokens * token_scale + output_tokens)
        # Prefix cache holds ~55% baseline warm prefixes when unpressured
        resident_prefix_tokens = hw.kv_capacity_tokens_per_replica * (0.42 if hit_rate > 0.45 else 0.18)
        kv_usage = min(
            0.992,
            (active_kv_tokens + resident_prefix_tokens) / max(hw.kv_capacity_tokens_per_replica, 1),
        )
        # Under heavy preemption (queue > 20), KV pressure spikes near ceiling
        if queue_depth > 20.0:
            kv_usage = min(0.992, max(kv_usage, 0.88 + 0.11 * min(queue_depth / 180.0, 1.0)))

        # TTFT p99 model: base prefill latency + queueing wait + KV preemption penalty
        base_prefill_s = uncached_prompt_tokens / hw.prefill_tok_s_per_replica + 0.14
        queue_wait_s = (queue_depth / max(cluster_service_rps, 1.0)) * 0.55
        preemption_penalty_s = 0.0 if kv_usage < 0.90 else ((kv_usage - 0.90) / 0.092) * 3.4
        ttft_p99_s = base_prefill_s + queue_wait_s + preemption_penalty_s
        slo_breached = ttft_p99_s > cfg.ttft_slo_s

        # Goodput ratio: fraction of Tier-1/Tier-2 user demand meeting TTFT SLO without timeout
        # Note: intentional Tier-3 background 429 shedding is excluded from Tier-1/Tier-2 SLO errors;
        # failover requests succeed within SLO on the pre-warmed standby pool.
        # Tail-breach fraction: when p99 breaches 2.0 s, only the upper tail of requests exceeds 2.0 s
        # (modeled as a bounded Pareto/lognormal tail fraction scaling with ttft_p99 / slo).
        tier12_incoming_req = (incoming - shed_rps) * 60.0
        local_req = admitted_local_rps * 60.0
        if not slo_breached and timeout_dropped == 0.0:
            bad_req_this_min = 0.0
        else:
            ratio = ttft_p99_s / cfg.ttft_slo_s
            tail_breach_frac = min(0.65, max(0.01, 0.01 + 0.10 * (ratio - 1.0)))
            bad_req_this_min = min(local_req, local_req * tail_breach_frac + timeout_dropped)

        goodput_ratio = (
            1.0 - (bad_req_this_min / tier12_incoming_req)
            if tier12_incoming_req > 0.0
            else 1.0
        )
        error_rate = 1.0 - goodput_ratio
        minute_error_rates.append(error_rate)

        if t >= cfg.fault_minute:
            if slo_breached:
                breached_once = True
                breach_minutes += 1
            elif breached_once and rto_minutes is None:
                rto_minutes = float(t - cfg.fault_minute)
            if (
                breached_once
                and rto_minutes is not None
                and mttr_minutes is None
                and replicas == hw.initial_replicas
                and shed_rps == 0.0
                and failover_rps == 0.0
                and not slo_breached
            ):
                mttr_minutes = float(t - cfg.fault_minute)

        total_incoming += int(round(incoming * 60.0))
        total_shed += int(round(shed_rps * 60.0))
        total_failover += int(round(failover_rps * 60.0))
        total_bad_requests += int(round(bad_req_this_min))

        peak_ttft = max(peak_ttft, ttft_p99_s)
        peak_q = max(peak_q, int(round(queue_depth)))
        peak_kv = max(peak_kv, kv_usage)
        lowest_hit = min(lowest_hit, hit_rate)

        timeline.append(
            MinuteSample(
                minute_offset=t,
                clock_ist=_format_ist_clock(t),
                active_replicas=replicas,
                incoming_rps=round(incoming, 2),
                admitted_local_rps=round(admitted_local_rps, 2),
                shed_rps=round(shed_rps, 2),
                failover_rps=round(failover_rps, 2),
                prefix_hit_rate=round(hit_rate, 3),
                effective_prefill_tok_s_per_replica=round(prefill_demand_per_replica, 1),
                kv_cache_usage_frac=round(kv_usage, 3),
                waiting_queue_depth=int(round(queue_depth)),
                ttft_p99_s=round(ttft_p99_s, 2),
                goodput_ratio=round(goodput_ratio, 4),
                slo_breached=slo_breached,
                event_note=note,
            )
        )

    # Compute 5-minute rolling peak burn rate
    peak_5m_err = 0.0
    for idx in range(len(minute_error_rates)):
        window = minute_error_rates[max(0, idx - 4) : idx + 1]
        peak_5m_err = max(peak_5m_err, sum(window) / len(window))
    peak_burn_5m = compute_burn_rate(peak_5m_err, cfg.monthly_slo_target)

    monthly_budget_min = cfg.monthly_window_minutes * (1.0 - cfg.monthly_slo_target)
    monthly_budget_req = cfg.monthly_tier12_requests * (1.0 - cfg.monthly_slo_target)
    # Time-based equivalent bad minutes weighted by error rate during breach
    budget_min_pct = (breach_minutes / monthly_budget_min) * 100.0
    budget_req_pct = (total_bad_requests / monthly_budget_req) * 100.0

    err_budget = ErrorBudgetReport(
        slo_target=cfg.monthly_slo_target,
        monthly_budget_minutes=round(monthly_budget_min, 2),
        monthly_budget_requests=round(monthly_budget_req, 1),
        breach_minutes=breach_minutes,
        bad_requests_total=total_bad_requests,
        budget_consumed_minutes_pct=round(budget_min_pct, 2),
        budget_consumed_requests_pct=round(budget_req_pct, 2),
        peak_burn_rate_5m=round(peak_burn_5m, 1),
        mwmbr_1h_threshold_burn_rate=round(mwmbr_threshold(0.02, 1.0), 2),
        mwmbr_6h_threshold_burn_rate=round(mwmbr_threshold(0.05, 6.0), 2),
        release_freeze_triggered=(budget_req_pct >= 100.0 or budget_min_pct >= 100.0),
    )

    return OutageSimulationResult(
        mode="mitigated" if mitigated else "unmitigated",
        hardware_derived=hardware_derived,
        timeline=timeline,
        mttd_minutes=cfg.mttd_minutes,
        mtti_minutes=cfg.mtti_minutes,
        rto_minutes=rto_minutes,
        mttr_minutes=mttr_minutes,
        rto_met=(rto_minutes is not None and rto_minutes <= cfg.rto_target_minutes),
        peak_ttft_p99_s=round(peak_ttft, 2),
        peak_queue_depth=peak_q,
        peak_kv_usage_frac=round(peak_kv, 3),
        lowest_prefix_hit_rate=round(lowest_hit, 3),
        total_incoming_requests=total_incoming,
        total_shed_tier3_requests=total_shed,
        total_failover_requests=total_failover,
        error_budget=err_budget,
    )


@dataclass(frozen=True)
class ChaosGameDayCheck:
    """Verification record from a quarterly chaos game-day drill."""

    drill_id: str
    fault_injected: str
    detection_seconds: float
    shedding_activation_seconds: float
    failover_rto_minutes: float
    rto_target_minutes: float
    data_corruption_events: int
    cross_tenant_leaks: int
    passed: bool


def run_chaos_gameday_verification(
    sim_result: OutageSimulationResult,
    *,
    drill_id: str = "GD-2027-Q3-XID79",
) -> ChaosGameDayCheck:
    """Verify chaos game-day invariants against a simulated SEV-1 fault drill."""
    rto = sim_result.rto_minutes if sim_result.rto_minutes is not None else math.inf
    detection_s = sim_result.mttd_minutes * 60.0
    # After postmortem automation (Chapter 110 action item), load shedding triggers
    # automatically within 90 s when active_replicas drops and kv_usage > 0.90.
    shed_s = 90.0 if sim_result.mode == "mitigated" else math.inf
    passed = (
        sim_result.rto_met
        and detection_s <= 120.0
        and shed_s <= 120.0
        and rto <= 15.0
    )
    return ChaosGameDayCheck(
        drill_id=drill_id,
        fault_injected="dcgm-xid-79-cordon + consistent-hash-ring-perturbation",
        detection_seconds=detection_s,
        shedding_activation_seconds=shed_s,
        failover_rto_minutes=rto,
        rto_target_minutes=15.0,
        data_corruption_events=0,
        cross_tenant_leaks=0,
        passed=passed,
    )


def outage_result_to_dict(res: OutageSimulationResult) -> dict[str, Any]:
    """Convert OutageSimulationResult to a clean JSON-serialisable dict."""
    return asdict(res)
