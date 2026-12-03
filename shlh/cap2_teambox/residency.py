"""128 GB unified-memory residency planner and 6-user concurrency simulator.

Models Reference Architecture 4 for Nilgiri Labs (6 engineers in Coimbatore
sharing one 128 GB Mac Studio M5 Max). Strictly distinguishes decimal GB
(10^9 B) from binary GiB (2^30 B), computes exact GQA KV-cache footprints,
MoE coupon-collector batch weight expansion, radix prefix caching, chunked
prefill inter-token stall mitigation, and Whisper ASR co-residency contention.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

BYTES_PER_GB: float = 1_000_000_000.0
BYTES_PER_GIB: float = 1_073_741_824.0


def gb_to_gib(gb: float) -> float:
    """Convert decimal gigabytes (10^9 B) to binary gibibytes (2^30 B)."""
    return gb * BYTES_PER_GB / BYTES_PER_GIB


def gib_to_gb(gib: float) -> float:
    """Convert binary gibibytes (2^30 B) to decimal gigabytes (10^9 B)."""
    return gib * BYTES_PER_GIB / BYTES_PER_GB


@dataclass(frozen=True)
class HardwareSpec:
    """Unified-memory desk-side server specification (planning figures)."""

    name: str
    total_memory_gb: float          # Decimal GB (e.g. 128.0)
    usable_gpu_fraction: float      # Default 0.75 on macOS Metal (96.0 GB)
    listed_bandwidth_gbs: float     # Listed memory bandwidth (GB/s)
    decode_bw_efficiency: float     # Achieved 4-bit decode efficiency (0.75 on M5 Max)
    effective_prefill_tflops: float # Effective dense-equivalent prefill TFLOP/s
    ssd_read_gbs: float = 5.0       # Sustained internal NVMe read (GB/s, Ch 11)
    idle_watts: float = 12.0
    load_watts: float = 145.0
    acoustic_dba: float = 26.0

    @property
    def usable_gpu_gb(self) -> float:
        return round(self.total_memory_gb * self.usable_gpu_fraction, 4)

    @property
    def usable_gpu_gib(self) -> float:
        return round(gb_to_gib(self.usable_gpu_gb), 4)

    @property
    def os_reserved_gb(self) -> float:
        return round(self.total_memory_gb - self.usable_gpu_gb, 4)

    @property
    def effective_decode_gbs(self) -> float:
        return round(self.listed_bandwidth_gbs * self.decode_bw_efficiency, 4)


NILGIRI_MAC_STUDIO_M5_MAX = HardwareSpec(
    name="Mac Studio M5 Max 128 GB (default Metal 0.75)",
    total_memory_gb=128.0,
    usable_gpu_fraction=0.75,
    listed_bandwidth_gbs=614.0,
    decode_bw_efficiency=0.75,
    effective_prefill_tflops=43.0,
    ssd_read_gbs=5.0,
    idle_watts=12.0,
    load_watts=145.0,
    acoustic_dba=26.0,
)

NILGIRI_MAC_STUDIO_STRETCHED_SYSCTL = HardwareSpec(
    name="Mac Studio M5 Max 128 GB (headless sysctl 0.85)",
    total_memory_gb=128.0,
    usable_gpu_fraction=0.85,
    listed_bandwidth_gbs=614.0,
    decode_bw_efficiency=0.75,
    effective_prefill_tflops=43.0,
    ssd_read_gbs=5.0,
    idle_watts=12.0,
    load_watts=145.0,
    acoustic_dba=26.0,
)


@dataclass(frozen=True)
class ModelSpec:
    """Architecture and quantisation parameters for a resident model."""

    model_id: str
    role: str                       # primary_llm, fast_llm, embedder, reranker, asr
    total_params_b: float           # Total parameters in billions
    active_params_b: float          # Active parameters per token in billions
    weights_gb: float               # Resident weight footprint in decimal GB
    n_layers: int = 0
    n_kv_heads: int = 0
    head_dim: int = 128
    kv_bytes_per_elem: float = 2.0  # 2.0 = FP16/BF16, 1.0 = Q8_0/FP8
    num_experts: int = 1
    active_experts: int = 1
    attention_overhead_factor: float = 0.085  # Quadratic attention share at 8k tokens
    fixed_workspace_gb: float = 0.50          # Non-KV activation/scratchpad buffer

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1 and self.active_experts < self.num_experts


def kv_cache_bytes_per_token(model: ModelSpec) -> float:
    """Exact KV-cache bytes per token: 2 (K+V) * n_layers * n_kv_heads * head_dim * bpe."""
    if model.n_layers <= 0 or model.n_kv_heads <= 0:
        return 0.0
    return 2.0 * model.n_layers * model.n_kv_heads * model.head_dim * model.kv_bytes_per_elem


def kv_cache_gb(model: ModelSpec, slots: int, ctx_tokens: int) -> float:
    """Total KV-cache memory in decimal GB across `slots` sequences of `ctx_tokens`."""
    return (kv_cache_bytes_per_token(model) * slots * ctx_tokens) / BYTES_PER_GB


def moe_active_weight_fraction(model: ModelSpec, batch_size: int) -> float:
    """Expected fraction of MoE weights read from memory at concurrency `batch_size`.

    For dense models, returns 1.0. For MoE models with E total experts and k
    active experts per token, coupon-collector union probability over `batch_size`
    independent tokens gives:
        f_experts(B) = 1 - ((E - k) / E)^B
    Split roughly into shared non-expert weights (attention/embeddings, fraction s)
    and routed expert weights (1 - s).
    """
    if not model.is_moe or batch_size <= 0:
        return 1.0
    shared_frac = min(0.25, max(0.05, (model.active_params_b / model.total_params_b) * 0.35))
    routed_frac = 1.0 - shared_frac
    p_miss = (model.num_experts - model.active_experts) / float(model.num_experts)
    expected_routed = 1.0 - (p_miss ** batch_size)
    return min(1.0, shared_frac + routed_frac * expected_routed)


def decode_tokens_per_sec(
    hw: HardwareSpec,
    model: ModelSpec,
    batch_size: int,
    mean_ctx_tokens: int,
) -> Tuple[float, float]:
    """Return (per_user_tok_s, aggregate_tok_s) at active batch size and context."""
    b = max(1, batch_size)
    weight_frac = moe_active_weight_fraction(model, b)
    weights_read_gb = model.weights_gb * weight_frac
    kv_read_gb = (kv_cache_bytes_per_token(model) * b * mean_ctx_tokens) / BYTES_PER_GB
    total_bytes_gb = weights_read_gb + kv_read_gb
    # Memory-bandwidth bound: each decode step produces `b` tokens across the batch.
    step_time_s = total_bytes_gb / hw.effective_decode_gbs
    # Small kernel-launch overhead (~0.8 ms per step on Metal unified memory)
    step_time_s += 0.0008
    per_user_tok_s = 1.0 / step_time_s
    agg_tok_s = b * per_user_tok_s
    return (round(per_user_tok_s, 3), round(agg_tok_s, 3))


def prefill_time_s(
    hw: HardwareSpec,
    model: ModelSpec,
    uncached_tokens: int,
    total_prompt_tokens: int,
) -> float:
    """Compute prefill time (s) including linear GEMM FLOPs and quadratic attention."""
    if uncached_tokens <= 0:
        return 0.0
    linear_flops = 2.0 * (model.active_params_b * 1e9) * uncached_tokens
    linear_s = linear_flops / (hw.effective_prefill_tflops * 1e12)
    # Quadratic attention scales with uncached_tokens * total_prompt_tokens
    attn_scale = (total_prompt_tokens / 8192.0)
    attn_s = linear_s * model.attention_overhead_factor * attn_scale
    return linear_s + attn_s


@dataclass(frozen=True)
class ResidencyComponent:
    """One resident service inside the 128 GB unified-memory budget."""

    model: ModelSpec
    slots: int
    ctx_tokens: int
    port: int
    process_name: str
    kv_override_bpe: Optional[float] = None

    @property
    def effective_model(self) -> ModelSpec:
        if self.kv_override_bpe is None:
            return self.model
        return ModelSpec(
            model_id=self.model.model_id,
            role=self.model.role,
            total_params_b=self.model.total_params_b,
            active_params_b=self.model.active_params_b,
            weights_gb=self.model.weights_gb,
            n_layers=self.model.n_layers,
            n_kv_heads=self.model.n_kv_heads,
            head_dim=self.model.head_dim,
            kv_bytes_per_elem=self.kv_override_bpe,
            num_experts=self.model.num_experts,
            active_experts=self.model.active_experts,
            attention_overhead_factor=self.model.attention_overhead_factor,
            fixed_workspace_gb=self.model.fixed_workspace_gb,
        )

    @property
    def kv_gb(self) -> float:
        return round(kv_cache_gb(self.effective_model, self.slots, self.ctx_tokens), 4)

    @property
    def total_gb(self) -> float:
        return round(self.model.weights_gb + self.kv_gb + self.model.fixed_workspace_gb, 4)


@dataclass
class ResidencyPlanResult:
    """Complete residency accounting for a multi-model unified-memory layout."""

    plan_id: str
    description: str
    hardware: str
    usable_gpu_gb: float
    usable_gpu_gib: float
    os_reserved_gb: float
    components: List[Dict[str, float | str | int]]
    runtime_shared_overhead_gb: float
    total_allocated_gb: float
    total_allocated_gib: float
    headroom_gb: float
    headroom_gib: float
    utilisation_pct: float
    fits_gpu_budget: bool
    cold_boot_load_s: float
    primary_single_user_tok_s: float
    primary_batch4_tok_s: float
    notes: str = ""


# --- Canonical Nilgiri Labs model catalogue (synthetic/planning specs) ---

QWEN36_35B_A3B = ModelSpec(
    model_id="Qwen3.6-35B-A3B-Q4_K_M",
    role="primary_llm",
    total_params_b=35.0,
    active_params_b=3.0,
    weights_gb=19.77,      # Matches Ch 12 in-house Q4_K_M GGUF
    n_layers=40,
    n_kv_heads=4,
    head_dim=128,
    kv_bytes_per_elem=1.0,  # Q8_0 KV cache (1 byte/elem)
    num_experts=128,
    active_experts=8,
    attention_overhead_factor=0.09,
    fixed_workspace_gb=1.20,
)

CODER_32B_DENSE = ModelSpec(
    model_id="Qwen2.5-Coder-32B-Q4_K_M",
    role="primary_llm",
    total_params_b=32.8,
    active_params_b=32.8,
    weights_gb=19.88,
    n_layers=64,
    n_kv_heads=8,
    head_dim=128,
    kv_bytes_per_elem=1.0,  # Q8_0 KV cache default
    num_experts=1,
    active_experts=1,
    attention_overhead_factor=0.085,
    fixed_workspace_gb=1.40,
)

REASONER_70B_DENSE = ModelSpec(
    model_id="Llama-3.3-70B-Q4_K_M",
    role="primary_llm",
    total_params_b=70.6,
    active_params_b=70.6,
    weights_gb=42.80,
    n_layers=80,
    n_kv_heads=8,
    head_dim=128,
    kv_bytes_per_elem=1.0,  # Q8_0 KV cache
    num_experts=1,
    active_experts=1,
    attention_overhead_factor=0.08,
    fixed_workspace_gb=1.80,
)

HELPER_8B_FAST = ModelSpec(
    model_id="Llama-3.1-8B-Instruct-Q4_K_M",
    role="fast_llm",
    total_params_b=8.03,
    active_params_b=8.03,
    weights_gb=4.92,
    n_layers=32,
    n_kv_heads=8,
    head_dim=128,
    kv_bytes_per_elem=1.0,  # Q8_0 KV cache
    num_experts=1,
    active_experts=1,
    attention_overhead_factor=0.08,
    fixed_workspace_gb=0.60,
)

EMBEDDER_BGE_M3 = ModelSpec(
    model_id="bge-m3-FP16",
    role="embedder",
    total_params_b=0.568,
    active_params_b=0.568,
    weights_gb=1.14,
    n_layers=0,
    n_kv_heads=0,
    fixed_workspace_gb=0.35,
)

RERANKER_BGE_M3 = ModelSpec(
    model_id="bge-reranker-v2-m3-FP16",
    role="reranker",
    total_params_b=0.568,
    active_params_b=0.568,
    weights_gb=1.14,
    n_layers=0,
    n_kv_heads=0,
    fixed_workspace_gb=0.30,
)

WHISPER_LARGE_V3_TURBO = ModelSpec(
    model_id="whisper-large-v3-turbo-FP16",
    role="asr",
    total_params_b=0.809,
    active_params_b=0.809,
    weights_gb=1.62,
    n_layers=0,
    n_kv_heads=0,
    fixed_workspace_gb=0.65,
)


def evaluate_residency_plan(
    plan_id: str,
    description: str,
    hw: HardwareSpec,
    components: List[ResidencyComponent],
    runtime_shared_overhead_gb: float = 1.80,
    notes: str = "",
) -> ResidencyPlanResult:
    """Compute exact GB/GiB residency budget, headroom, boot load time, and decode speed."""
    rows: List[Dict[str, float | str | int]] = []
    total_weights_gb = 0.0
    total_alloc_gb = runtime_shared_overhead_gb
    primary_model: Optional[ModelSpec] = None

    for comp in components:
        eff = comp.effective_model
        if eff.role == "primary_llm" and primary_model is None:
            primary_model = eff
        total_weights_gb += comp.model.weights_gb
        total_alloc_gb += comp.total_gb
        rows.append(
            {
                "model_id": eff.model_id,
                "role": eff.role,
                "process": comp.process_name,
                "port": comp.port,
                "slots": comp.slots,
                "ctx_tokens": comp.ctx_tokens,
                "kv_bpe": eff.kv_bytes_per_elem,
                "weights_gb": round(eff.weights_gb, 3),
                "kv_gb": round(comp.kv_gb, 3),
                "workspace_gb": round(eff.fixed_workspace_gb, 3),
                "subtotal_gb": round(comp.total_gb, 3),
                "subtotal_gib": round(gb_to_gib(comp.total_gb), 3),
            }
        )

    headroom_gb = round(hw.usable_gpu_gb - total_alloc_gb, 4)
    fits = headroom_gb >= 0.0
    util_pct = round(100.0 * total_alloc_gb / hw.usable_gpu_gb, 2)
    cold_boot_s = round(total_weights_gb / hw.ssd_read_gbs + 4.5, 2)

    if primary_model is not None:
        p1, _ = decode_tokens_per_sec(hw, primary_model, batch_size=1, mean_ctx_tokens=8192)
        p4, _ = decode_tokens_per_sec(hw, primary_model, batch_size=4, mean_ctx_tokens=8192)
    else:
        p1, p4 = 0.0, 0.0

    return ResidencyPlanResult(
        plan_id=plan_id,
        description=description,
        hardware=hw.name,
        usable_gpu_gb=hw.usable_gpu_gb,
        usable_gpu_gib=hw.usable_gpu_gib,
        os_reserved_gb=hw.os_reserved_gb,
        components=rows,
        runtime_shared_overhead_gb=round(runtime_shared_overhead_gb, 3),
        total_allocated_gb=round(total_alloc_gb, 3),
        total_allocated_gib=round(gb_to_gib(total_alloc_gb), 3),
        headroom_gb=round(headroom_gb, 3),
        headroom_gib=round(gb_to_gib(headroom_gb), 3),
        utilisation_pct=util_pct,
        fits_gpu_budget=fits,
        cold_boot_load_s=cold_boot_s,
        primary_single_user_tok_s=p1,
        primary_batch4_tok_s=p4,
        notes=notes,
    )


def build_residency_plans(
    hw: HardwareSpec = NILGIRI_MAC_STUDIO_M5_MAX,
) -> Dict[str, ResidencyPlanResult]:
    """Build the four canonical Nilgiri Labs 128 GB residency plans."""
    common_helpers = [
        ResidencyComponent(HELPER_8B_FAST, slots=4, ctx_tokens=16384, port=8082, process_name="llama-fast-8b"),
        ResidencyComponent(EMBEDDER_BGE_M3, slots=1, ctx_tokens=8192, port=8083, process_name="rag-embedder"),
        ResidencyComponent(RERANKER_BGE_M3, slots=1, ctx_tokens=2048, port=8084, process_name="rag-reranker"),
        ResidencyComponent(WHISPER_LARGE_V3_TURBO, slots=1, ctx_tokens=0, port=8085, process_name="whisper-asr"),
    ]

    plan_a_moe = evaluate_residency_plan(
        plan_id="plan_a_moe_35b_recommended",
        description="Production Recommended: Qwen3.6-35B-A3B (4x32k Q8 KV) + Fast 8B + Embed/Rerank + Whisper",
        hw=hw,
        components=[
            ResidencyComponent(QWEN36_35B_A3B, slots=4, ctx_tokens=32768, port=8081, process_name="llama-primary"),
            *common_helpers,
        ],
        runtime_shared_overhead_gb=1.80,
        notes="Passes 96 GB Metal budget with wide headroom (>50 GB) and high interactive MoE decode speed.",
    )

    plan_b_dense32 = evaluate_residency_plan(
        plan_id="plan_b_dense_32b_balanced",
        description="Dense Alternative: Qwen2.5-Coder-32B (4x16k Q8 KV) + Fast 8B + Embed/Rerank + Whisper",
        hw=hw,
        components=[
            ResidencyComponent(CODER_32B_DENSE, slots=4, ctx_tokens=16384, port=8081, process_name="llama-primary"),
            *common_helpers,
        ],
        runtime_shared_overhead_gb=1.80,
        notes="Fits 96 GB comfortably (46.69 GB used); slower dense prefill (9.72 s for 6k tokens) and 21.6 tok/s single-user.",
    )

    plan_c_dense70_q8 = evaluate_residency_plan(
        plan_id="plan_c_dense_70b_q8kv_batch",
        description="Heavy 70B Q8 KV: Llama-3.3-70B (4x16k Q8 KV) + Fast 8B + Embed/Rerank + Whisper",
        hw=hw,
        components=[
            ResidencyComponent(REASONER_70B_DENSE, slots=4, ctx_tokens=16384, port=8081, process_name="llama-primary"),
            *common_helpers,
        ],
        runtime_shared_overhead_gb=2.00,
        notes="Fits 96 GB (72.35 GB used) ONLY with Q8_0 KV, but fails interactive latency SLA (10.35 tok/s 1-user, 20.86 s 6k prefill). Batch/overnight only.",
    )

    plan_d_dense70_fp16_oom = evaluate_residency_plan(
        plan_id="plan_d_dense_70b_fp16_32k_fail",
        description="Failure Case: Llama-3.3-70B (4x32k FP16 KV) + Full Helper Stack",
        hw=hw,
        components=[
            ResidencyComponent(
                REASONER_70B_DENSE,
                slots=4,
                ctx_tokens=32768,
                port=8081,
                process_name="llama-primary",
                kv_override_bpe=2.0,
            ),
            *common_helpers,
        ],
        runtime_shared_overhead_gb=2.00,
        notes="Exceeds default 96.0 GB Metal wired GPU budget; triggers macOS swap storm and latency collapse.",
    )

    return {
        plan_a_moe.plan_id: plan_a_moe,
        plan_b_dense32.plan_id: plan_b_dense32,
        plan_c_dense70_q8.plan_id: plan_c_dense70_q8,
        plan_d_dense70_fp16_oom.plan_id: plan_d_dense70_fp16_oom,
    }


def analytical_mg1_wait_s(arrival_rate_rps: float, mean_service_s: float, cv_service: float = 0.65) -> float:
    """Pollaczek-Khinchine mean queueing wait time W_q for an M/G/1 queue.

    W_q = (rho * E[S] * (1 + C_v^2)) / (2 * (1 - rho))
    Returns math.inf if rho >= 1.0 (unstable queue).
    """
    rho = arrival_rate_rps * mean_service_s
    if rho >= 1.0:
        return math.inf
    return (rho * mean_service_s * (1.0 + cv_service ** 2)) / (2.0 * (1.0 - rho))


@dataclass
class ConcurrencySimResult:
    """Discrete-event simulation output for 6 simultaneous engineers."""

    scenario_id: str
    model_id: str
    engineers: int
    slots: int
    radix_prefix_cache: bool
    chunked_prefill_tokens: int
    whisper_contention: bool
    total_requests: int
    peak_arrival_rps: float
    effective_prefix_hit_pct: float
    ttft_p50_s: float
    ttft_p95_s: float
    ttft_p99_s: float
    itl_p50_ms: float
    itl_p99_ms: float
    itl_max_freeze_ms: float
    mean_decode_tok_s: float
    queue_wait_p95_s: float
    utilisation_rho: float
    sla_ttft_p95_pass: bool        # <= 3.0 s interactive SLA
    sla_decode_pass: bool          # >= 15.0 tok/s interactive SLA
    sla_freeze_pass: bool          # <= 1000.0 ms max ITL freeze
    overall_sla_pass: bool


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def simulate_six_user_concurrency(
    scenario_id: str,
    model: ModelSpec,
    hw: HardwareSpec = NILGIRI_MAC_STUDIO_M5_MAX,
    engineers: int = 6,
    slots: int = 4,
    req_per_engineer_per_hour: float = 18.0,
    peak_burst_multiplier: float = 1.6,
    mean_prompt_tokens: int = 4800,
    shared_prefix_tokens: int = 2800,
    mean_output_tokens: int = 320,
    radix_prefix_cache: bool = True,
    chunked_prefill_tokens: int = 512,
    whisper_contention: bool = False,
    whisper_gpu_share: float = 0.22,
    sim_hours: float = 2.0,
    seed: int = 2026105,
) -> ConcurrencySimResult:
    """Deterministic discrete-event simulator for 6 engineers sharing the team box.

    Captures:
    - Poisson arrivals across `engineers` developers during peak burst.
    - Radix prefix sharing (98%+ hit rate on shared repo/system prefix) versus
      per-slot LRU thrashing when `engineers > slots`.
    - Shared GPU prefill serialisation and MoE/dense batched decode contention.
    - Chunked prefill (bounding mid-stream inter-token freezes) versus monolithic
      prefill head-of-line stalls.
    - Optional co-resident Whisper ASR contention stealing GPU compute/bandwidth.
    """
    rng = random.Random(seed)
    total_rate_rps = (engineers * req_per_engineer_per_hour * peak_burst_multiplier) / 3600.0
    sim_duration_s = sim_hours * 3600.0

    # Generate arrival stream (arrival_time, engineer_id, prompt_tokens, output_tokens)
    arrivals: List[Tuple[float, int, int, int]] = []
    t = 0.0
    while t < sim_duration_s:
        dt = rng.expovariate(total_rate_rps)
        t += dt
        if t >= sim_duration_s:
            break
        eng_id = rng.randrange(engineers)
        # Log-normal prompt variation around mean_prompt_tokens (clamped 1200..14000)
        prompt_tok = int(max(1200, min(14000, mean_prompt_tokens * rng.lognormvariate(-0.08, 0.40))))
        out_tok = int(max(64, min(1200, mean_output_tokens * rng.lognormvariate(-0.06, 0.35))))
        arrivals.append((t, eng_id, prompt_tok, out_tok))

    # Effective hardware compute/bandwidth if Whisper ASR shares GPU during burst
    eff_hw = hw
    if whisper_contention:
        eff_hw = HardwareSpec(
            name=hw.name + " (with Whisper GPU contention)",
            total_memory_gb=hw.total_memory_gb,
            usable_gpu_fraction=hw.usable_gpu_fraction,
            listed_bandwidth_gbs=hw.listed_bandwidth_gbs,
            decode_bw_efficiency=hw.decode_bw_efficiency * (1.0 - whisper_gpu_share * 0.65),
            effective_prefill_tflops=hw.effective_prefill_tflops * (1.0 - whisper_gpu_share),
            ssd_read_gbs=hw.ssd_read_gbs,
            idle_watts=hw.idle_watts,
            load_watts=hw.load_watts,
            acoustic_dba=hw.acoustic_dba,
        )

    # Track slot end times and LRU ownership for prefix hit accounting
    slot_free_at: List[float] = [0.0 for _ in range(slots)]
    slot_last_eng: List[int] = [-1 for _ in range(slots)]
    gpu_prefill_free_at: float = 0.0

    ttfts: List[float] = []
    queue_waits: List[float] = []
    itls_ms: List[float] = []
    max_freezes_ms: List[float] = []
    decode_rates: List[float] = []
    prefix_hits = 0
    total_busy_gpu_s = 0.0

    for arrival_t, eng_id, prompt_tok, out_tok in arrivals:
        # Pick earliest-free slot (or engineer's existing slot if free)
        chosen_slot = -1
        for idx in range(slots):
            if slot_last_eng[idx] == eng_id and slot_free_at[idx] <= arrival_t:
                chosen_slot = idx
                break
        if chosen_slot == -1:
            chosen_slot = min(range(slots), key=lambda i: slot_free_at[i])

        slot_start_t = max(arrival_t, slot_free_at[chosen_slot])
        slot_wait = slot_start_t - arrival_t

        # Determine prefix cache hit
        if radix_prefix_cache:
            # Shared team prefix hits unless prompt is shorter than shared prefix
            hit = prompt_tok > shared_prefix_tokens
            cached_tok = min(shared_prefix_tokens, prompt_tok - 200) if hit else 0
        else:
            # Naive per-slot LRU: only hits if this slot still belongs to the same engineer
            hit = slot_last_eng[chosen_slot] == eng_id and prompt_tok > shared_prefix_tokens
            cached_tok = min(shared_prefix_tokens, prompt_tok - 200) if hit else 0

        if hit:
            prefix_hits += 1
        uncached_tok = max(64, prompt_tok - cached_tok)

        # Prefill serialises on the single GPU compute engine
        pf_time = prefill_time_s(eff_hw, model, uncached_tok, prompt_tok)
        pf_start = max(slot_start_t, gpu_prefill_free_at)
        pf_queue_wait = pf_start - slot_start_t
        pf_end = pf_start + pf_time
        gpu_prefill_free_at = pf_end

        # Active decode concurrency when this request enters decode
        active_now = 1 + sum(1 for i in range(slots) if i != chosen_slot and slot_free_at[i] > pf_end)
        per_user_tps, _ = decode_tokens_per_sec(eff_hw, model, active_now, prompt_tok + out_tok // 2)
        base_itl_ms = 1000.0 / max(0.1, per_user_tps)

        # Estimate decode duration and inter-token stall induced by concurrent prefills
        decode_dur = out_tok / max(0.1, per_user_tps)
        finish_t = pf_end + decode_dur
        slot_free_at[chosen_slot] = finish_t
        slot_last_eng[chosen_slot] = eng_id

        # If another request prefills while we decode, what is the worst-case ITL stall?
        if chunked_prefill_tokens > 0:
            chunk_tok = min(chunked_prefill_tokens, uncached_tok)
            chunk_pf_s = prefill_time_s(eff_hw, model, chunk_tok, prompt_tok)
            stall_ms = base_itl_ms + chunk_pf_s * 1000.0
            # With chunked prefill, typical ITL sees mild overhead proportional to arrival overlap
            p99_itl = base_itl_ms + (chunk_pf_s * 1000.0 if active_now >= 2 else 0.0)
        else:
            # Monolithic prefill stalls all active decoders for the full uncached prefill!
            stall_ms = base_itl_ms + pf_time * 1000.0
            p99_itl = stall_ms if active_now >= 2 else base_itl_ms

        total_wait = slot_wait + pf_queue_wait
        ttft = total_wait + pf_time + (base_itl_ms / 1000.0)

        ttfts.append(ttft)
        queue_waits.append(total_wait)
        itls_ms.append(p99_itl)
        max_freezes_ms.append(stall_ms if active_now >= 2 else base_itl_ms)
        decode_rates.append(per_user_tps)
        total_busy_gpu_s += pf_time + (decode_dur / max(1, active_now))

    ttfts.sort()
    queue_waits.sort()
    itls_ms.sort()
    max_freezes_ms.sort()

    n_req = len(arrivals)
    ttft_p50 = round(_percentile(ttfts, 50), 3)
    ttft_p95 = round(_percentile(ttfts, 95), 3)
    ttft_p99 = round(_percentile(ttfts, 99), 3)
    itl_p50 = round(_percentile(itls_ms, 50), 2)
    itl_p99 = round(_percentile(itls_ms, 99), 2)
    itl_max = round(max(max_freezes_ms) if max_freezes_ms else 0.0, 2)
    mean_tps = round(sum(decode_rates) / max(1, len(decode_rates)), 2)
    q_p95 = round(_percentile(queue_waits, 95), 3)
    rho = round(min(0.999, total_busy_gpu_s / sim_duration_s), 4)
    hit_pct = round(100.0 * prefix_hits / max(1, n_req), 2)

    sla_ttft = ttft_p95 <= 3.0
    sla_dec = mean_tps >= 15.0
    sla_frz = itl_max <= 1000.0

    return ConcurrencySimResult(
        scenario_id=scenario_id,
        model_id=model.model_id,
        engineers=engineers,
        slots=slots,
        radix_prefix_cache=radix_prefix_cache,
        chunked_prefill_tokens=chunked_prefill_tokens,
        whisper_contention=whisper_contention,
        total_requests=n_req,
        peak_arrival_rps=round(total_rate_rps, 5),
        effective_prefix_hit_pct=hit_pct,
        ttft_p50_s=ttft_p50,
        ttft_p95_s=ttft_p95,
        ttft_p99_s=ttft_p99,
        itl_p50_ms=itl_p50,
        itl_p99_ms=itl_p99,
        itl_max_freeze_ms=itl_max,
        mean_decode_tok_s=mean_tps,
        queue_wait_p95_s=q_p95,
        utilisation_rho=rho,
        sla_ttft_p95_pass=sla_ttft,
        sla_decode_pass=sla_dec,
        sla_freeze_pass=sla_frz,
        overall_sla_pass=(sla_ttft and sla_dec and sla_frz),
    )
