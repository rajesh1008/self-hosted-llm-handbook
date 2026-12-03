"""Ref Arch 14 (Multi-Tenant AI Gateway + GAIE/llm-d EPP Routing) and
Ref Arch 16 (Hybrid Cloud + On-Premises Capacity Bursting under Data-Residency Bounds).

Deterministic CPU Tier T0 discrete-event simulator and 720-hour hybrid economics model
for Saffron Ledger Services' three onboarding business units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import hashlib
import math
import random


@dataclass(frozen=True)
class BusinessUnitSpec:
    """Tenant profile for one Saffron Ledger internal business unit."""

    bu_id: str
    name: str
    workloads: Tuple[str, ...]
    model_pool: str
    residency_class: str  # "IN-CONFIDENTIAL" | "IN-INTERNAL" | "EU-RESTRICTED"
    criticality: str  # "Critical" | "Standard" | "Sheddable"
    monthly_calls: int
    mean_prompt_tokens: int
    shared_prefix_tokens: int
    prefix_repeat_prob: float
    mean_output_tokens: int
    month_end_multiplier: float
    commercial_api_monthly_usd: float
    tpm_quota: int
    rpm_quota: int


SAFFRON_BUS: Tuple[BusinessUnitSpec, ...] = (
    BusinessUnitSpec(
        bu_id="bu-tax-ops",
        name="Tax & Audit Operations",
        workloads=("invoice_extraction", "tax_notice_triage"),
        model_pool="pool-mid-vision-fp8",
        residency_class="IN-CONFIDENTIAL",
        criticality="Critical",
        monthly_calls=1_600_000,
        mean_prompt_tokens=1_625,
        shared_prefix_tokens=575,
        prefix_repeat_prob=0.72,
        mean_output_tokens=295,
        month_end_multiplier=1.78,
        commercial_api_monthly_usd=10_420.00,
        tpm_quota=4_200_000,
        rpm_quota=1_800,
    ),
    BusinessUnitSpec(
        bu_id="bu-advisory",
        name="Knowledge & Advisory Practice",
        workloads=("knowledge_assistant", "email_drafting"),
        model_pool="pool-rag-32b-fp8",
        residency_class="IN-INTERNAL",
        criticality="Standard",
        monthly_calls=305_100,
        mean_prompt_tokens=6_800,
        shared_prefix_tokens=3_200,
        prefix_repeat_prob=0.68,
        mean_output_tokens=940,
        month_end_multiplier=1.30,
        commercial_api_monthly_usd=28_394.30,
        tpm_quota=2_800_000,
        rpm_quota=600,
    ),
    BusinessUnitSpec(
        bu_id="bu-eng-legal",
        name="Engineering & Legal Compliance",
        workloads=("coding_assistant", "contract_review_eu_standby"),
        model_pool="pool-code-legal-fp8",
        residency_class="EU-RESTRICTED",
        criticality="Standard",
        monthly_calls=206_520,
        mean_prompt_tokens=14_500,
        shared_prefix_tokens=10_800,
        prefix_repeat_prob=0.80,
        mean_output_tokens=820,
        month_end_multiplier=1.15,
        commercial_api_monthly_usd=18_940.00,
        tpm_quota=3_600_000,
        rpm_quota=450,
    ),
)


@dataclass(frozen=True)
class InferenceRequest:
    """Synthetic request processed by the GAIE/llm-d multi-tenant routing simulator."""

    req_id: int
    arrival_s: float
    tenant_id: str
    criticality: str  # "Critical" | "Standard" | "Sheddable"
    prefix_group: str
    prompt_tokens: int
    shared_prefix_tokens: int
    output_tokens: int
    lora_adapter: str


def salted_prefix_key(tenant_id: str, model_id: str, prefix_group: str) -> str:
    """Compute tenant-salted KV prefix cache key to prevent cross-tenant side-channel sharing."""
    raw = f"{tenant_id}::{model_id}::{prefix_group}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class PodRuntimeState:
    """Simulated vLLM pod state inside a GAIE InferencePool."""

    pod_id: str
    kv_capacity_tokens: int
    prefill_tok_s: float
    decode_tok_s_base: float
    kv_used_tokens: int = 0
    queue_depth: int = 0
    active_requests: int = 0
    free_at_s: float = 0.0
    cached_prefixes: Dict[str, float] = None  # key -> last_used_s
    loaded_lora: str = ""
    max_cached_prefixes: int = 10

    def __post_init__(self) -> None:
        if self.cached_prefixes is None:
            self.cached_prefixes = {}

    @property
    def kv_utilisation(self) -> float:
        return min(1.0, self.kv_used_tokens / max(1, self.kv_capacity_tokens))

    def record_prefix(self, key: str, now_s: float) -> None:
        self.cached_prefixes[key] = now_s
        if len(self.cached_prefixes) > self.max_cached_prefixes:
            oldest_key = min(self.cached_prefixes, key=self.cached_prefixes.get)
            del self.cached_prefixes[oldest_key]


@dataclass(frozen=True)
class EppWeights:
    """Composite Endpoint Picker (EPP) scoring weights."""

    w_prefix: float = 1.35
    w_lora: float = 0.30
    w_kv: float = 1.75
    w_queue: float = 1.65
    q_max_norm: float = 6.0
    shed_kv_threshold: float = 0.80
    shed_queue_threshold: int = 5


@dataclass(frozen=True)
class RoutingStrategySummary:
    """Aggregate KPIs from simulating one routing algorithm across a multi-tenant trace."""

    strategy: str
    total_requests: int
    served_requests: int
    shed_total: int
    shed_critical: int
    shed_standard: int
    shed_sheddable: int
    prefix_cache_hit_rate_pct: float
    cross_tenant_cache_leaks: int
    mean_ttft_ms: float
    p95_ttft_ms: float
    p95_itl_ms: float
    p95_e2e_ms: float
    critical_p95_ttft_ms: float
    per_tenant_p95_ttft_ms: Dict[str, float]
    per_tenant_hit_rate_pct: Dict[str, float]


def generate_multitenant_trace(num_requests: int = 2400, seed: int = 20270201) -> List[InferenceRequest]:
    """Generate a deterministic multi-tenant request trace across Saffron's 3 BUs + eval traffic."""
    rng = random.Random(seed)
    reqs: List[InferenceRequest] = []
    t = 0.0

    # Traffic mix: 42% bu-tax-ops (Critical), 30% bu-advisory (Standard),
    # 18% bu-eng-legal (Standard), 10% staging-eval (Sheddable)
    # Realistic midday peak surge between requests 900 and 1500
    for i in range(num_requests):
        surge = 900 <= i < 1500
        mean_interarrival = 0.072 if surge else 0.135
        t += rng.expovariate(1.0 / mean_interarrival)

        u = rng.random()
        if u < 0.42:
            tenant = "bu-tax-ops"
            crit = "Critical"
            prefix_grp = f"gst-schema-{rng.randint(1, 3)}"
            prompt_toks = int(rng.gauss(2200, 200))
            shared_toks = 1100
            out_toks = int(rng.gauss(210, 30))
            lora = "lora-tax-v2"
        elif u < 0.72:
            tenant = "bu-advisory"
            crit = "Standard"
            prefix_grp = f"policy-pack-{rng.randint(1, 3)}"
            prompt_toks = int(rng.gauss(8600, 600))
            shared_toks = 5400
            out_toks = int(rng.gauss(420, 60))
            lora = "lora-rag-v1"
        elif u < 0.90:
            tenant = "bu-eng-legal"
            crit = "Standard"
            prefix_grp = f"repo-ctx-{rng.randint(1, 3)}"
            prompt_toks = int(rng.gauss(12400, 800))
            shared_toks = 9400
            out_toks = int(rng.gauss(320, 50))
            lora = "lora-code-v1"
        else:
            tenant = "bu-eval-replay"
            crit = "Sheddable"
            # Deliberately reuses a prefix name identical to bu-advisory to prove tenant salting!
            prefix_grp = f"policy-pack-{rng.randint(1, 3)}"
            prompt_toks = int(rng.gauss(9000, 450))
            shared_toks = 5400
            out_toks = int(rng.gauss(420, 55))
            lora = "lora-rag-v1"

        prompt_toks = max(shared_toks + 120, prompt_toks)
        out_toks = max(32, out_toks)
        reqs.append(
            InferenceRequest(
                req_id=i,
                arrival_s=t,
                tenant_id=tenant,
                criticality=crit,
                prefix_group=prefix_grp,
                prompt_tokens=prompt_toks,
                shared_prefix_tokens=shared_toks,
                output_tokens=out_toks,
                lora_adapter=lora,
            )
        )
    return reqs


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def score_epp_pod(
    req: InferenceRequest,
    pod: PodRuntimeState,
    salted_key: str,
    weights: EppWeights,
) -> float:
    """Compute GAIE Endpoint Picker composite routing score for candidate pod.

    Note: queue penalty is intentionally uncapped so severe pod backlog always overrides
    prefix stickiness, preventing hotspot collapse under skewed tenant bursts.
    """
    s_prefix = 1.0 if salted_key in pod.cached_prefixes else 0.0
    s_lora = 1.0 if pod.loaded_lora == req.lora_adapter else 0.0
    u_kv = pod.kv_utilisation
    q_norm = pod.queue_depth / max(1.0, weights.q_max_norm)
    return (
        weights.w_prefix * s_prefix
        + weights.w_lora * s_lora
        - weights.w_kv * u_kv
        - weights.w_queue * q_norm
    )


def simulate_gaie_routing(
    requests: Sequence[InferenceRequest],
    strategy: str,
    num_pods: int = 6,
    salted_cache: bool = True,
    weights: EppWeights = EppWeights(),
    model_id: str = "saffron-shared-pool-v1",
) -> RoutingStrategySummary:
    """Simulate round_robin, least_queue, or gaie_epp_prefix_aware over a multi-tenant trace.

    Tracks per-pod KV occupancy, true prefill-engine serialisation, tenant-salted prefix hits,
    criticality-based shedding, and TTFT/ITL/E2E latency distributions.
    """
    if strategy not in {"round_robin", "least_queue", "gaie_epp_prefix_aware"}:
        raise ValueError(f"Unsupported strategy: {strategy}")

    pods = [
        PodRuntimeState(
            pod_id=f"vllm-pod-{idx}",
            kv_capacity_tokens=196_608,  # ~192k KV tokens per H100 FP8 replica
            prefill_tok_s=14_500.0,
            decode_tok_s_base=58.0,
            max_cached_prefixes=4,  # Realistic LRU radix capacity per replica before eviction
        )
        for idx in range(num_pods)
    ]

    # Active completions queue per pod: list of (finish_s, kv_tokens_held)
    active_jobs: Dict[str, List[Tuple[float, int]]] = {p.pod_id: [] for p in pods}
    # Prefill engine busy-until timestamp per pod (models head-of-line prefill blocking!)
    prefill_free_s: Dict[str, float] = {p.pod_id: 0.0 for p in pods}

    ttfts_all: List[float] = []
    itls_all: List[float] = []
    e2es_all: List[float] = []
    crit_ttfts: List[float] = []
    per_tenant_ttft: Dict[str, List[float]] = {}
    per_tenant_hits: Dict[str, List[int]] = {}

    hits = 0
    served = 0
    shed_crit = 0
    shed_std = 0
    shed_shed = 0
    cross_tenant_leaks = 0
    rr_cursor = 0

    # Track owner tenant of each cache key to detect any cross-tenant leak if unsalted
    key_owner: Dict[Tuple[str, str], str] = {}

    for req in requests:
        now = req.arrival_s
        # Release finished jobs across all pods
        for p in pods:
            remaining: List[Tuple[float, int]] = []
            kv_used = 0
            for fin_s, kv_tok in active_jobs[p.pod_id]:
                if fin_s > now:
                    remaining.append((fin_s, kv_tok))
                    kv_used += kv_tok
            active_jobs[p.pod_id] = remaining
            p.kv_used_tokens = kv_used
            p.active_requests = len(remaining)
            # Queue depth reflects both pending prefill wait and waiting batch slots
            prefill_backlog = max(0.0, prefill_free_s[p.pod_id] - now)
            p.queue_depth = max(0, p.active_requests - 6) + int(prefill_backlog / 0.12)

        cache_key = (
            salted_prefix_key(req.tenant_id, model_id, req.prefix_group)
            if salted_cache
            else hashlib.sha256(f"{model_id}::{req.prefix_group}".encode("utf-8")).hexdigest()[:16]
        )

        # GAIE criticality-aware load shedding during peak pressure
        if strategy == "gaie_epp_prefix_aware" and req.criticality == "Sheddable":
            avg_kv = sum(p.kv_utilisation for p in pods) / len(pods)
            hot_pods = sum(
                1
                for p in pods
                if (p.kv_utilisation >= weights.shed_kv_threshold)
                or (p.queue_depth >= weights.shed_queue_threshold)
            )
            if hot_pods >= max(2, len(pods) // 2) or avg_kv >= 0.72:
                shed_shed += 1
                continue

        # Hard admission cap for extreme overload (prevents OOM on all strategies)
        available_pods = [p for p in pods if p.kv_used_tokens + req.prompt_tokens <= p.kv_capacity_tokens]
        if not available_pods:
            if req.criticality == "Critical":
                shed_crit += 1
            elif req.criticality == "Standard":
                shed_std += 1
            else:
                shed_shed += 1
            continue

        if strategy == "round_robin":
            chosen = available_pods[rr_cursor % len(available_pods)]
            rr_cursor += 1
        elif strategy == "least_queue":
            chosen = min(available_pods, key=lambda p: (p.queue_depth, p.kv_utilisation, p.pod_id))
        else:
            chosen = max(
                available_pods,
                key=lambda p: (score_epp_pod(req, p, cache_key, weights), -p.queue_depth, -p.kv_utilisation),
            )

        # Prefix hit check and cross-tenant leak check
        prefix_hit = cache_key in chosen.cached_prefixes
        if prefix_hit:
            hits += 1
            prev_owner = key_owner.get((chosen.pod_id, cache_key))
            if prev_owner is not None and prev_owner != req.tenant_id:
                cross_tenant_leaks += 1
        key_owner[(chosen.pod_id, cache_key)] = req.tenant_id
        chosen.record_prefix(cache_key, now)

        lora_switch_ms = 0.0 if chosen.loaded_lora == req.lora_adapter else 14.0
        chosen.loaded_lora = req.lora_adapter

        uncached_prompt = (
            req.prompt_tokens - req.shared_prefix_tokens if prefix_hit else req.prompt_tokens
        )
        uncached_prompt = max(64, uncached_prompt)

        # True prefill-engine serialisation: cache misses on long prompts block queued requests!
        prefill_dur_s = uncached_prompt / chosen.prefill_tok_s
        prefill_start_s = max(now, prefill_free_s[chosen.pod_id])
        prefill_wait_ms = (prefill_start_s - now) * 1000.0
        prefill_free_s[chosen.pod_id] = prefill_start_s + prefill_dur_s

        kv_pressure_ms = 180.0 * max(0.0, chosen.kv_utilisation - 0.75)
        ttft_ms = 12.0 + lora_switch_ms + prefill_wait_ms + (prefill_dur_s * 1000.0) + kv_pressure_ms

        # Decode ITL degrades smoothly under concurrent batching + KV bandwidth load
        effective_decode_tok_s = chosen.decode_tok_s_base / (
            1.0 + 0.032 * chosen.active_requests + 0.22 * chosen.kv_utilisation
        )
        itl_ms = 1000.0 / max(10.0, effective_decode_tok_s)
        e2e_ms = ttft_ms + itl_ms * max(1, req.output_tokens - 1)

        finish_s = now + (e2e_ms / 1000.0)
        kv_alloc = req.prompt_tokens + req.output_tokens
        active_jobs[chosen.pod_id].append((finish_s, kv_alloc))

        served += 1
        ttfts_all.append(ttft_ms)
        itls_all.append(itl_ms)
        e2es_all.append(e2e_ms)
        if req.criticality == "Critical":
            crit_ttfts.append(ttft_ms)

        per_tenant_ttft.setdefault(req.tenant_id, []).append(ttft_ms)
        per_tenant_hits.setdefault(req.tenant_id, []).append(1 if prefix_hit else 0)

    shed_total = shed_crit + shed_std + shed_shed
    hit_rate_pct = (100.0 * hits / served) if served else 0.0

    return RoutingStrategySummary(
        strategy=strategy,
        total_requests=len(requests),
        served_requests=served,
        shed_total=shed_total,
        shed_critical=shed_crit,
        shed_standard=shed_std,
        shed_sheddable=shed_shed,
        prefix_cache_hit_rate_pct=round(hit_rate_pct, 2),
        cross_tenant_cache_leaks=cross_tenant_leaks,
        mean_ttft_ms=round(sum(ttfts_all) / max(1, len(ttfts_all)), 2),
        p95_ttft_ms=round(_percentile(ttfts_all, 95.0), 2),
        p95_itl_ms=round(_percentile(itls_all, 95.0), 2),
        p95_e2e_ms=round(_percentile(e2es_all, 95.0), 2),
        critical_p95_ttft_ms=round(_percentile(crit_ttfts, 95.0), 2),
        per_tenant_p95_ttft_ms={
            k: round(_percentile(v, 95.0), 2) for k, v in sorted(per_tenant_ttft.items())
        },
        per_tenant_hit_rate_pct={
            k: round(100.0 * sum(v) / max(1, len(v)), 2) for k, v in sorted(per_tenant_hits.items())
        },
    )


# ---------------------------------------------------------------------------
# Reference Architecture 16: Hybrid Cloud + On-Premises Residency-Bounded Burst
# ---------------------------------------------------------------------------

RESIDENCY_ALLOWED_POOLS: Dict[str, Tuple[str, ...]] = {
    "IN-CONFIDENTIAL": ("onprem-pune-dc", "cloud-in-mumbai-sovereign"),
    "IN-INTERNAL": ("onprem-pune-dc", "cloud-in-mumbai-sovereign"),
    "EU-RESTRICTED": ("cloud-eu-frankfurt-sovereign",),
    "AIRGAP-PHI": ("onprem-leipzig-airgap",),
}


@dataclass(frozen=True)
class ResidencyDecision:
    """Result of policy-checking a candidate routing target for a data classification."""

    residency_class: str
    target_pool: str
    allowed: bool
    http_status: int
    reason: str


def check_residency_policy(residency_class: str, target_pool: str) -> ResidencyDecision:
    """Enforce Ref Arch 16 hard jurisdiction boundaries."""
    allowed_pools = RESIDENCY_ALLOWED_POOLS.get(residency_class, ())
    if target_pool in allowed_pools:
        return ResidencyDecision(
            residency_class=residency_class,
            target_pool=target_pool,
            allowed=True,
            http_status=200,
            reason=f"Permitted: {target_pool} is authorised for {residency_class}",
        )
    return ResidencyDecision(
        residency_class=residency_class,
        target_pool=target_pool,
        allowed=False,
        http_status=451,
        reason=(
            f"BLOCKED (HTTP 451 residency_violation): {residency_class} cannot route to "
            f"{target_pool}; authorised pools={list(allowed_pools)}"
        ),
    )


@dataclass(frozen=True)
class HybridSimulationResult:
    """30-day (720-hour) Ref Arch 16 hybrid capacity, cost, utilisation & chargeback result."""

    hours_simulated: int
    onprem_gpu_count: int
    onprem_peak_sized_gpu_count: int
    total_gpu_hours_demanded: float
    onprem_gpu_hours_served: float
    cloud_in_burst_gpu_hours: float
    cloud_eu_sovereign_gpu_hours: float
    onprem_avg_utilisation_pct: float
    onprem_peak_sized_utilisation_pct: float
    cloud_burst_share_pct: float
    residency_violations: int
    blocked_misconfig_attempts: int
    # Monthly costs (USD)
    commercial_api_monthly_usd: float
    onprem_peak_sized_monthly_usd: float
    hybrid_total_monthly_usd: float
    hybrid_onprem_amortised_usd: float
    hybrid_cloud_burst_usd: float
    hybrid_eu_sovereign_usd: float
    hybrid_platform_fte_and_ops_usd: float
    monthly_savings_vs_api_usd: float
    monthly_savings_vs_peak_onprem_usd: float
    monthly_savings_vs_api_inr_lakh: float
    bu_chargeback_usd: Dict[str, float]
    hourly_demand_gpus: Tuple[float, ...]
    hourly_onprem_served_gpus: Tuple[float, ...]
    hourly_burst_gpus: Tuple[float, ...]


def simulate_ref16_hybrid_burst(
    onprem_gpus: int = 6,
    onprem_gpu_amortised_monthly_usd: float = 1_380.0,
    cloud_in_burst_hourly_usd: float = 3.45,
    cloud_eu_sovereign_hourly_usd: float = 3.95,
    eu_standby_base_monthly_usd: float = 100.40,
    platform_fte_count: float = 2.0,
    fte_monthly_usd: float = 2_829.0,
    control_plane_obs_monthly_usd: float = 1_450.0,
    inr_per_usd: float = 90.0,
) -> HybridSimulationResult:
    """Simulate 720 hours (30 days) of Saffron's 3-BU demand with diurnal + month-end surges.

    Compares:
      1. Commercial API baseline across the 3 onboarding BUs (USD 57,754.30/mo)
      2. 100% On-Premises sized for month-end peak-of-peaks
      3. Ref Arch 16 Hybrid (6× on-prem H100-class base + Mumbai India burst + EU sovereign pool)
    """
    hours = 720  # 30 days × 24 hours
    hourly_in_demand: List[float] = []
    hourly_onprem_served: List[float] = []
    hourly_burst: List[float] = []

    total_eu_gpu_hours = 0.0
    residency_violations = 0
    blocked_misconfig = 0

    # Negative-test probe: verify EU-RESTRICTED -> onprem-pune-dc and AIRGAP-PHI -> cloud are blocked
    for bad_cls, bad_pool in (
        ("EU-RESTRICTED", "onprem-pune-dc"),
        ("EU-RESTRICTED", "cloud-in-mumbai-sovereign"),
        ("IN-CONFIDENTIAL", "cloud-us-east-public"),
        ("AIRGAP-PHI", "cloud-eu-frankfurt-sovereign"),
    ):
        dec = check_residency_policy(bad_cls, bad_pool)
        if not dec.allowed:
            blocked_misconfig += 1
        else:
            residency_violations += 1

    # Hourly demand curve across India workloads (BU-1 + BU-2 + BU-3 India coding)
    # and a 48-hour ADR-0002 EU fallback drill (days 18-19)
    for h in range(hours):
        day = h // 24  # 0..29
        hour_of_day = h % 24  # IST hour
        weekday = (day % 7) < 5  # Mon-Fri

        # Diurnal curve (IST office hours 09:00-19:00 + EU morning overlap 13:00-18:00)
        if not weekday:
            diurnal = 0.42 + 0.18 * math.sin(math.pi * max(0, hour_of_day - 8) / 12.0) if 8 <= hour_of_day <= 20 else 0.32
        else:
            if 9 <= hour_of_day <= 18:
                # Smooth office-hour bell peaking at 14:00-16:00 IST
                diurnal = 0.96 + 0.44 * math.exp(-((hour_of_day - 14.5) ** 2) / 10.5)
            elif 7 <= hour_of_day < 9 or 18 < hour_of_day <= 21:
                diurnal = 0.68
            else:
                diurnal = 0.44  # Overnight batch invoice OCR + scheduled eval replays

        # Month-end GST/audit filing surge from day 25 onward (days 24..29 in 0-indexed)
        month_end_mult = 1.92 if day >= 24 else 1.00

        # Base India steady-state demand = 5.20 equivalent GPUs
        in_demand = 5.20 * diurnal * month_end_mult

        # Policy-checked placement
        onprem_dec = check_residency_policy("IN-CONFIDENTIAL", "onprem-pune-dc")
        burst_dec = check_residency_policy("IN-CONFIDENTIAL", "cloud-in-mumbai-sovereign")
        if not onprem_dec.allowed or not burst_dec.allowed:
            residency_violations += 1

        served_onprem = min(float(onprem_gpus), in_demand)
        burst_in = max(0.0, in_demand - float(onprem_gpus))

        hourly_in_demand.append(round(in_demand, 3))
        hourly_onprem_served.append(round(served_onprem, 3))
        hourly_burst.append(round(burst_in, 3))

        # EU-RESTRICTED contract_review fallback drill (48 hours on days 18-19) + regular EU validation
        if day in (17, 18) and 11 <= hour_of_day <= 20:
            eu_dec = check_residency_policy("EU-RESTRICTED", "cloud-eu-frankfurt-sovereign")
            if eu_dec.allowed:
                total_eu_gpu_hours += 1.6  # 2× H100 active during EU business hours
            else:
                residency_violations += 1

    peak_in_demand = max(hourly_in_demand)
    # 100% On-prem sized for peak-of-peaks + N+2 redundancy node margin (rounded up to even node count)
    onprem_peak_sized_gpus = int(math.ceil(peak_in_demand / 2.0) * 2) + 2

    total_in_gpu_hours = sum(hourly_in_demand)
    onprem_gpu_hours = sum(hourly_onprem_served)
    burst_in_gpu_hours = sum(hourly_burst)

    onprem_util_pct = 100.0 * onprem_gpu_hours / (onprem_gpus * hours)
    peak_sized_util_pct = 100.0 * total_in_gpu_hours / (onprem_peak_sized_gpus * hours)
    burst_share_pct = 100.0 * burst_in_gpu_hours / max(1e-9, total_in_gpu_hours)

    # Monthly cost reconciliation (Framework 11)
    commercial_api_usd = sum(bu.commercial_api_monthly_usd for bu in SAFFRON_BUS)
    platform_ops_usd = platform_fte_count * fte_monthly_usd + control_plane_obs_monthly_usd

    hybrid_onprem_usd = onprem_gpus * onprem_gpu_amortised_monthly_usd
    hybrid_burst_usd = burst_in_gpu_hours * cloud_in_burst_hourly_usd
    hybrid_eu_usd = eu_standby_base_monthly_usd + total_eu_gpu_hours * cloud_eu_sovereign_hourly_usd
    hybrid_total_usd = hybrid_onprem_usd + hybrid_burst_usd + hybrid_eu_usd + platform_ops_usd

    # 100% On-prem peak-sized (still requires EU sovereign standby for legal compliance)
    onprem_peak_total_usd = (
        onprem_peak_sized_gpus * onprem_gpu_amortised_monthly_usd
        + hybrid_eu_usd
        + platform_ops_usd
    )

    savings_vs_api = commercial_api_usd - hybrid_total_usd
    savings_vs_peak = onprem_peak_total_usd - hybrid_total_usd
    savings_inr_lakh = (savings_vs_api * inr_per_usd) / 100_000.0

    # Per-BU proportional chargeback (42% BU-1, 35% BU-2, 23% BU-3 on shared India pool + EU direct to BU-3)
    shared_india_pool_usd = hybrid_onprem_usd + hybrid_burst_usd + platform_ops_usd
    bu_chargeback = {
        "bu-tax-ops": round(0.42 * shared_india_pool_usd, 2),
        "bu-advisory": round(0.35 * shared_india_pool_usd, 2),
        "bu-eng-legal": round(0.23 * shared_india_pool_usd + hybrid_eu_usd, 2),
    }

    return HybridSimulationResult(
        hours_simulated=hours,
        onprem_gpu_count=onprem_gpus,
        onprem_peak_sized_gpu_count=onprem_peak_sized_gpus,
        total_gpu_hours_demanded=round(total_in_gpu_hours + total_eu_gpu_hours, 2),
        onprem_gpu_hours_served=round(onprem_gpu_hours, 2),
        cloud_in_burst_gpu_hours=round(burst_in_gpu_hours, 2),
        cloud_eu_sovereign_gpu_hours=round(total_eu_gpu_hours, 2),
        onprem_avg_utilisation_pct=round(onprem_util_pct, 2),
        onprem_peak_sized_utilisation_pct=round(peak_sized_util_pct, 2),
        cloud_burst_share_pct=round(burst_share_pct, 2),
        residency_violations=residency_violations,
        blocked_misconfig_attempts=blocked_misconfig,
        commercial_api_monthly_usd=round(commercial_api_usd, 2),
        onprem_peak_sized_monthly_usd=round(onprem_peak_total_usd, 2),
        hybrid_total_monthly_usd=round(hybrid_total_usd, 2),
        hybrid_onprem_amortised_usd=round(hybrid_onprem_usd, 2),
        hybrid_cloud_burst_usd=round(hybrid_burst_usd, 2),
        hybrid_eu_sovereign_usd=round(hybrid_eu_usd, 2),
        hybrid_platform_fte_and_ops_usd=round(platform_ops_usd, 2),
        monthly_savings_vs_api_usd=round(savings_vs_api, 2),
        monthly_savings_vs_peak_onprem_usd=round(savings_vs_peak, 2),
        monthly_savings_vs_api_inr_lakh=round(savings_inr_lakh, 2),
        bu_chargeback_usd=bu_chargeback,
        hourly_demand_gpus=tuple(hourly_in_demand),
        hourly_onprem_served_gpus=tuple(hourly_onprem_served),
        hourly_burst_gpus=tuple(hourly_burst),
    )
