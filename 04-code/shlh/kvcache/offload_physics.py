"""Multi-tier KV-cache offloading physics and break-even solver (Unit 37 / Section 13.4).

Extends Frameworks 4 (KV-cache memory budgeting) and 5 (roofline capacity envelope)
to the four-tier KV-cache storage hierarchy:
  - Tier 1: GPU HBM (local HBM3/HBM3e or NVLink cross-GPU)
  - Tier 2: Pinned host DRAM over PCIe Gen5 x16 / PCIe Gen4 x16 / NVLink-C2C
  - Tier 3: Local NVMe SSD (Gen4 single drive or Gen5 RAID-0 + GPUDirect Storage)
  - Tier 4: Remote distributed KV pool (400G NDR IB, 100G RoCEv2, 10G TCP Ethernet)

Derives exact break-even conditions T_transfer(N) < T_prefill(N) as a function of:
  - Interconnect effective unidirectional bandwidth B_eff (decimal GB/s) and fixed
    setup/dispatch latency alpha_tier (ms).
  - Model arithmetic intensity per KV byte I_kv(N) = FLOPs_per_token(N) / b_kv (FLOP/B),
    combining active-parameter linear projections (2 * P_active * N) and causal attention
    (full + sliding layers), plus the memory-bandwidth weight-read floor at small N.
  - KV-cache precision (BF16 = 2 B/elem, FP8 = 1 B/elem) and hybrid fixed sliding-window
    state (e.g. Gemma 4 31B's 800 MiB fixed sliding window).
  - Multi-GPU tensor parallelism (dedicated per-GPU links vs shared PCIe/NIC).

Unit conventions:
  - Bandwidths in decimal GB/s (10^9 B/s); network links also documented in Gbps (10^9 bit/s).
  - Compute in dense TFLOP/s (10^12 FLOP/s).
  - Capacities in exact bytes with explicit decimal GB (10^9 B) and binary GiB (2^30 B).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from shlh.roofline.model import (
    BINARY_GIB,
    DECIMAL_GB,
    HARDWARE,
    MODELS,
    TERA,
    HardwareSpec,
    ServingModelSpec,
    bytes_to_gb,
    bytes_to_gib,
)


@dataclass(frozen=True)
class OffloadTierSpec:
    """Physical bandwidth, latency, capacity, and cost specification for a KV storage tier."""

    key: str
    tier_level: int                 # 1=HBM, 2=Host DRAM, 3=Local NVMe, 4=Remote Pool
    name: str
    raw_bandwidth_gbs: float        # datasheet unidirectional GB/s (10^9 B/s)
    effective_bandwidth_gbs: float  # sustained DMA/RDMA/NVMe read GB/s
    fixed_latency_ms: float         # DMA/RPC/NVMe setup + metadata lookup floor (ms)
    typical_capacity_gib: float     # typical per-node or pool usable capacity (GiB)
    cost_usd_per_gib_month: float   # illustrative amortised $/GiB-month (planning assumption)
    requires_host_staging: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if self.effective_bandwidth_gbs <= 0 or self.raw_bandwidth_gbs <= 0:
            raise ValueError("Bandwidths must be positive")
        if self.effective_bandwidth_gbs > self.raw_bandwidth_gbs * 1.0001:
            raise ValueError("effective_bandwidth_gbs cannot exceed raw_bandwidth_gbs")
        if self.fixed_latency_ms < 0:
            raise ValueError("fixed_latency_ms must be non-negative")

    @property
    def effective_bandwidth_bps(self) -> float:
        return self.effective_bandwidth_gbs * DECIMAL_GB

    @property
    def raw_bandwidth_gbps(self) -> float:
        """Line rate in decimal Gbps (10^9 bits/s = 8 * GB/s)."""
        return self.raw_bandwidth_gbs * 8.0


OFFLOAD_TIERS: Dict[str, OffloadTierSpec] = {
    "tier1_hbm3": OffloadTierSpec(
        key="tier1_hbm3",
        tier_level=1,
        name="Tier 1 · GPU HBM3 (H100 local)",
        raw_bandwidth_gbs=3350.0,
        effective_bandwidth_gbs=2680.0,     # 80% MBU
        fixed_latency_ms=0.0005,            # 0.5 us pointer indirection
        typical_capacity_gib=40.0,          # usable KV pool after FP8 weights on 80 GB H100
        cost_usd_per_gib_month=42.0,        # illustrative H100 VRAM opportunity cost
        notes="Zero-copy paged block-table hit inside GPU HBM.",
    ),
    "tier2_pcie5_dram": OffloadTierSpec(
        key="tier2_pcie5_dram",
        tier_level=2,
        name="Tier 2 · Pinned Host DRAM (PCIe Gen5 x16)",
        raw_bandwidth_gbs=64.0,             # 63.015 GB/s theoretical payload
        effective_bandwidth_gbs=52.0,       # sustained cudaMemcpyAsync pinned H2D
        fixed_latency_ms=0.025,             # 25 us DMA descriptor + PCIe RTT
        typical_capacity_gib=512.0,
        cost_usd_per_gib_month=0.45,
        notes="Pinned host RAM over dedicated PCIe Gen5 x16 root complex.",
    ),
    "tier2_pcie4_dram": OffloadTierSpec(
        key="tier2_pcie4_dram",
        tier_level=2,
        name="Tier 2 · Pinned Host DRAM (PCIe Gen4 x16)",
        raw_bandwidth_gbs=32.0,
        effective_bandwidth_gbs=25.0,
        fixed_latency_ms=0.030,
        typical_capacity_gib=512.0,
        cost_usd_per_gib_month=0.40,
        notes="Previous-generation server host DRAM over PCIe Gen4 x16.",
    ),
    "tier2_nvlink_c2c": OffloadTierSpec(
        key="tier2_nvlink_c2c",
        tier_level=2,
        name="Tier 2 · Coherent Host LPDDR5X (NVLink-C2C)",
        raw_bandwidth_gbs=450.0,            # 900 GB/s bidir = 450 GB/s unidir
        effective_bandwidth_gbs=360.0,
        fixed_latency_ms=0.005,
        typical_capacity_gib=480.0,
        cost_usd_per_gib_month=1.20,
        notes="Grace Hopper / Grace Blackwell coherent CPU-GPU link.",
    ),
    "tier3_nvme_gen4": OffloadTierSpec(
        key="tier3_nvme_gen4",
        tier_level=3,
        name="Tier 3 · Local NVMe Gen4 SSD (single drive)",
        raw_bandwidth_gbs=7.0,
        effective_bandwidth_gbs=5.5,
        fixed_latency_ms=0.18,              # NVMe queue + host staging hop
        typical_capacity_gib=3500.0,
        cost_usd_per_gib_month=0.04,
        requires_host_staging=True,
        notes="Single enterprise NVMe Gen4 drive; reads stage via pinned host DRAM.",
    ),
    "tier3_nvme_gen5_raid4": OffloadTierSpec(
        key="tier3_nvme_gen5_raid4",
        tier_level=3,
        name="Tier 3 · Local 4x NVMe Gen5 RAID-0 (GDS)",
        raw_bandwidth_gbs=48.0,
        effective_bandwidth_gbs=36.0,
        fixed_latency_ms=0.14,
        typical_capacity_gib=14000.0,
        cost_usd_per_gib_month=0.06,
        requires_host_staging=False,
        notes="Striped Gen5 NVMe array with GPUDirect Storage direct DMA to HBM.",
    ),
    "tier4_rdma_400g_ib": OffloadTierSpec(
        key="tier4_rdma_400g_ib",
        tier_level=4,
        name="Tier 4 · Remote KV Pool (400G NDR InfiniBand RDMA)",
        raw_bandwidth_gbs=50.0,             # 400 Gbps = 50.0 GB/s decimal
        effective_bandwidth_gbs=42.0,       # GPUDirect RDMA sustained payload
        fixed_latency_ms=0.060,             # 60 us lookup + RDMA READ RTT
        typical_capacity_gib=65536.0,       # 64 TiB cluster DRAM/NVMe pool
        cost_usd_per_gib_month=0.18,
        notes="LMCache / Mooncake / NIXL remote KV pool over 400 Gbps NDR IB.",
    ),
    "tier4_rdma_100g_roce": OffloadTierSpec(
        key="tier4_rdma_100g_roce",
        tier_level=4,
        name="Tier 4 · Remote KV Pool (100G RoCEv2 RDMA)",
        raw_bandwidth_gbs=12.5,             # 100 Gbps = 12.5 GB/s decimal
        effective_bandwidth_gbs=10.5,
        fixed_latency_ms=0.090,
        typical_capacity_gib=32768.0,
        cost_usd_per_gib_month=0.15,
        notes="Cluster KV pool over 100 Gbps RoCEv2 Ethernet RDMA.",
    ),
    "tier4_eth_10g_tcp": OffloadTierSpec(
        key="tier4_eth_10g_tcp",
        tier_level=4,
        name="Tier 4 · Remote KV Pool (10G TCP Ethernet)",
        raw_bandwidth_gbs=1.25,             # 10 Gbps = 1.25 GB/s decimal
        effective_bandwidth_gbs=1.0,
        fixed_latency_ms=0.450,
        typical_capacity_gib=32768.0,
        cost_usd_per_gib_month=0.10,
        requires_host_staging=True,
        notes="Commodity 10 GbE TCP: illustrates interconnect starvation vs recompute.",
    ),
}


def kv_bytes_for_prefix(
    model: ServingModelSpec,
    prefix_tokens: int,
    kv_precision: str = "bf16",
    include_fixed_sliding: bool = True,
) -> Tuple[int, float]:
    """Return (total_kv_bytes, marginal_bytes_per_token) for a prefix of `prefix_tokens`.

    For hybrid sliding+global models (e.g. Gemma 4 31B, gpt-oss-120b), the global layers
    grow linearly with `prefix_tokens`, while the sliding-window layers store at most
    `min(prefix_tokens, sliding_window)` tokens (capped at `kv_fixed_bytes_bf16`).
    """
    if prefix_tokens <= 0:
        raise ValueError("prefix_tokens must be positive")
    prec = kv_precision.lower()
    if prec in ("bf16", "fp16"):
        scale = 1.0
    elif prec in ("fp8", "int8"):
        scale = 0.5
    elif prec in ("int4", "fp4"):
        scale = 0.25
    else:
        raise ValueError(f"Unsupported kv_precision {kv_precision!r}")

    marginal_bpt = model.kv_bytes_per_token_bf16 * scale
    linear_bytes = int(round(prefix_tokens * marginal_bpt))

    fixed_bytes = 0
    if include_fixed_sliding and model.kv_fixed_bytes_bf16 > 0 and model.sliding_window > 0:
        frac = min(1.0, prefix_tokens / float(model.sliding_window))
        fixed_bytes = int(round(model.kv_fixed_bytes_bf16 * frac * scale))

    return linear_bytes + fixed_bytes, marginal_bpt


def prefill_flops_for_prefix(
    model: ServingModelSpec,
    prefix_tokens: int,
    prior_tokens: int = 0,
) -> Tuple[float, float, float]:
    """Exact prefill FLOPs for computing `prefix_tokens` following `prior_tokens` cached tokens.

    Returns (total_flops, linear_flops, attention_flops):
      - Linear projections (QKV, O, MLP): 2 * P_active * N FLOPs.
      - Causal attention over full layers: 4 * L_full * H_q * d_h * causal_pairs(N, prior).
      - Causal attention over sliding layers: each token attends to at most `sliding_window` keys.
    """
    if prefix_tokens <= 0 or prior_tokens < 0:
        raise ValueError("prefix_tokens must be positive and prior_tokens non-negative")
    n = prefix_tokens
    linear = 2.0 * model.active_params * n

    # Exact pairs: token at absolute position t in [prior+1 .. prior+n] attends to t keys
    full_pairs = n * prior_tokens + (n * (n + 1)) // 2
    attn_full = 4.0 * model.num_full_attn_layers * model.num_query_heads * model.head_dim * full_pairs

    attn_sliding = 0.0
    if model.num_sliding_layers > 0 and model.sliding_window > 0:
        w = model.sliding_window
        # Sum_{t=prior+1}^{prior+n} min(t, w)
        start = prior_tokens + 1
        end = prior_tokens + n
        if start >= w:
            sliding_pairs = n * w
        elif end <= w:
            sliding_pairs = n * prior_tokens + (n * (n + 1)) // 2
        else:
            ramp_count = w - prior_tokens
            ramp_sum = ramp_count * prior_tokens + (ramp_count * (ramp_count + 1)) // 2
            flat_count = end - w
            sliding_pairs = ramp_sum + flat_count * w
        attn_sliding = (
            4.0 * model.num_sliding_layers * model.num_query_heads * model.head_dim * sliding_pairs
        )

    attn = attn_full + attn_sliding
    return linear + attn, linear, attn


def prefill_recompute_time_ms(
    model: ServingModelSpec,
    hw: HardwareSpec,
    prefix_tokens: int,
    tp: int = 1,
    prior_tokens: int = 0,
    compute_precision: Optional[str] = None,
    weight_precision: Optional[str] = None,
    mfu: Optional[float] = None,
    mbu: Optional[float] = None,
) -> Dict[str, float]:
    """Compute realistic lower-bound time (ms) to recompute `prefix_tokens` on `tp` GPUs.

    Accounts for BOTH:
      1. Compute-bound prefill time: total_flops / (tp * eta_c * F_peak)
      2. Memory-bandwidth weight-read floor (dominates for very short prefixes below ridge point):
         active_weight_bytes / (tp * eta_b * HBM_BW)
      3. TP all-reduce synchronisation overhead (when tp > 1): 2 * L * (alpha + payload / nvlink)
      4. Kernel dispatch floor.
    """
    if tp < 1:
        raise ValueError("tp must be >= 1")
    c_prec = (compute_precision or model.default_compute_precision).upper()
    w_prec = (weight_precision or model.default_weight_precision).lower()
    if c_prec not in hw.peak_tflops:
        c_prec = "BF16"

    eta_c = hw.default_mfu if mfu is None else mfu
    eta_b = hw.default_mbu if mbu is None else mbu

    total_flops, linear_flops, attn_flops = prefill_flops_for_prefix(
        model, prefix_tokens, prior_tokens=prior_tokens
    )
    eff_flops_per_s = tp * eta_c * hw.peak_flops(c_prec)
    compute_ms = (total_flops / eff_flops_per_s) * 1000.0

    # Weight read floor (especially visible for small N or sparse MoE)
    total_w_bytes = model.weight_bytes.get(w_prec, model.weight_bytes["fp8"])
    if model.is_moe and model.num_experts > 0:
        # Expected fraction of experts touched by `prefix_tokens`: 1 - (1 - k/E)^N
        p_miss = (1.0 - (model.active_experts / model.num_experts)) ** prefix_tokens
        expert_occ = 1.0 - p_miss
        shared_frac = min(1.0, model.shared_non_expert_params / model.total_params)
        read_w_bytes = total_w_bytes * (shared_frac + (1.0 - shared_frac) * expert_occ)
    else:
        read_w_bytes = float(total_w_bytes)
    weight_floor_ms = (read_w_bytes / (tp * eta_b * hw.hbm_bandwidth_bps)) * 1000.0

    # TP all-reduce overhead (2 all-reduces per layer: attention O-proj + MLP down-proj)
    tp_comm_ms = 0.0
    if tp > 1:
        bytes_per_ar = prefix_tokens * model.hidden_size * 2  # BF16 activations
        ring_factor = 2.0 * (tp - 1) / tp
        ar_s = (hw.allreduce_alpha_us * 1e-6) + (
            ring_factor * bytes_per_ar / (hw.interconnect_unidir_gbs * DECIMAL_GB)
        )
        tp_comm_ms = 2.0 * model.num_layers * ar_s * 1000.0

    total_ms = max(compute_ms, weight_floor_ms) + tp_comm_ms + hw.kernel_overhead_ms
    return {
        "total_ms": total_ms,
        "compute_ms": compute_ms,
        "weight_floor_ms": weight_floor_ms,
        "tp_comm_ms": tp_comm_ms,
        "total_flops": total_flops,
        "linear_flops": linear_flops,
        "attn_flops": attn_flops,
        "attn_share_pct": (attn_flops / total_flops) * 100.0,
        "effective_tflops": eff_flops_per_s / TERA,
    }


@dataclass(frozen=True)
class OffloadComparison:
    """Exact break-even comparison between offloading from `tier` and recomputing prefill."""

    model_key: str
    hardware_key: str
    tier_key: str
    tp: int
    prefix_tokens: int
    kv_precision: str
    kv_bytes: int
    kv_gib: float
    kv_gb: float
    kv_arithmetic_intensity_flop_per_byte: float
    prefill_recompute_ms: float
    transfer_ms: float
    pipelined_transfer_ms: float
    critical_bandwidth_gbs: float
    tier_effective_bandwidth_gbs: float
    speedup_vs_recompute: float
    pipelined_speedup: float
    offload_wins: bool
    verdict: str


def compare_offload_vs_recompute(
    model_key: str,
    hardware_key: str,
    tier_key: str,
    prefix_tokens: int,
    tp: int = 1,
    kv_precision: str = "bf16",
    compute_precision: Optional[str] = None,
    dedicated_link_per_gpu: bool = True,
    layer_pipelining: bool = True,
    prior_tokens: int = 0,
) -> OffloadComparison:
    """Compare fetching `prefix_tokens` of KV cache from `tier_key` against recomputing prefill.

    Parameters
    ----------
    dedicated_link_per_gpu:
        If True (e.g. DGX H100 where each GPU has its own PCIe Gen5 x16 root / 400G NIC),
        aggregate transfer bandwidth scales linearly with `tp`. If False (shared host PCIe
        switch or single node NIC), all `tp` GPUs contend for `tier.effective_bandwidth_gbs`.
    layer_pipelining:
        Models layer-wise asynchronous prefetching (fetching layer l+1 KV while layer l
        runs or while the first decode/tail prefill step overlaps), saving up to ~15%
        wall-clock overlap overhead on multi-layer transfers without exceeding link BW.
    """
    model = MODELS[model_key]
    hw = HARDWARE[hardware_key]
    tier = OFFLOAD_TIERS[tier_key]

    kv_bytes, _ = kv_bytes_for_prefix(model, prefix_tokens, kv_precision=kv_precision)
    recomp = prefill_recompute_time_ms(
        model,
        hw,
        prefix_tokens=prefix_tokens,
        tp=tp,
        prior_tokens=prior_tokens,
        compute_precision=compute_precision,
    )
    prefill_ms = recomp["total_ms"]
    total_flops = recomp["total_flops"]

    # Effective aggregate link bandwidth
    agg_bw_gbs = tier.effective_bandwidth_gbs * (tp if dedicated_link_per_gpu else 1)
    agg_bw_bps = agg_bw_gbs * DECIMAL_GB

    if tier.tier_level == 1:
        # Already resident in HBM: zero external copy, just pointer table lookup
        transfer_ms = tier.fixed_latency_ms
        pipelined_ms = transfer_ms
    else:
        payload_ms = (kv_bytes / agg_bw_bps) * 1000.0
        # If tier requires host-DRAM staging (e.g. non-GDS NVMe), add PCIe Gen5 H2D hop
        # which pipelines with NVMe read: effective rate is min(tier_bw, pcie5_bw) + staging latency
        staging_extra_ms = 0.05 if tier.requires_host_staging else 0.0
        transfer_ms = tier.fixed_latency_ms + staging_extra_ms + payload_ms
        # Layer-wise async overlap hides fixed setup latency for layers 1..L-1 and up to 10%
        # of final-layer transfer behind tail-token prefill; strictly bounded below by payload_ms * 0.90
        if layer_pipelining and model.num_layers > 1:
            pipelined_ms = tier.fixed_latency_ms + payload_ms * 0.92
        else:
            pipelined_ms = transfer_ms

    # Critical bandwidth B_crit (decimal GB/s) such that T_transfer == T_prefill
    net_budget_s = max(1e-6, (prefill_ms - tier.fixed_latency_ms) / 1000.0)
    b_crit_gbs = (kv_bytes / net_budget_s) / DECIMAL_GB

    i_kv = total_flops / max(1, kv_bytes)
    speedup = prefill_ms / max(1e-6, transfer_ms)
    pipe_speedup = prefill_ms / max(1e-6, pipelined_ms)
    wins = transfer_ms < prefill_ms

    if tier.tier_level == 1:
        verdict = "HBM_HIT (zero-copy local page table)"
    elif speedup >= 2.0:
        verdict = f"STRONG_WIN ({speedup:.2f}x faster than recompute)"
    elif wins:
        verdict = f"MARGINAL_WIN ({speedup:.2f}x faster; sensitive to link contention)"
    else:
        verdict = f"RECOMPUTE_FASTER (offload is {1.0 / speedup:.2f}x slower than recompute)"

    return OffloadComparison(
        model_key=model_key,
        hardware_key=hardware_key,
        tier_key=tier_key,
        tp=tp,
        prefix_tokens=prefix_tokens,
        kv_precision=kv_precision,
        kv_bytes=kv_bytes,
        kv_gib=round(bytes_to_gib(kv_bytes), 6),
        kv_gb=round(bytes_to_gb(kv_bytes), 6),
        kv_arithmetic_intensity_flop_per_byte=round(i_kv, 2),
        prefill_recompute_ms=round(prefill_ms, 3),
        transfer_ms=round(transfer_ms, 3),
        pipelined_transfer_ms=round(pipelined_ms, 3),
        critical_bandwidth_gbs=round(b_crit_gbs, 3),
        tier_effective_bandwidth_gbs=round(agg_bw_gbs, 3),
        speedup_vs_recompute=round(speedup, 3),
        pipelined_speedup=round(pipe_speedup, 3),
        offload_wins=wins,
        verdict=verdict,
    )


def sweep_breakeven_lengths(
    model_key: str,
    hardware_key: str,
    tier_keys: Sequence[str],
    prefix_lengths: Sequence[int],
    tp: int = 1,
    kv_precision: str = "bf16",
    compute_precision: Optional[str] = None,
    dedicated_link_per_gpu: bool = True,
) -> Dict[str, List[OffloadComparison]]:
    """Sweep prefix lengths across multiple storage tiers to generate break-even curves."""
    results: Dict[str, List[OffloadComparison]] = {}
    for tk in tier_keys:
        rows: List[OffloadComparison] = []
        for n in prefix_lengths:
            rows.append(
                compare_offload_vs_recompute(
                    model_key=model_key,
                    hardware_key=hardware_key,
                    tier_key=tk,
                    prefix_tokens=n,
                    tp=tp,
                    kv_precision=kv_precision,
                    compute_precision=compute_precision,
                    dedicated_link_per_gpu=dedicated_link_per_gpu,
                )
            )
        results[tk] = rows
    return results


def find_breakeven_prefix_length(
    model_key: str,
    hardware_key: str,
    tier_key: str,
    tp: int = 1,
    kv_precision: str = "bf16",
    compute_precision: Optional[str] = None,
    min_tokens: int = 512,
    max_tokens: int = 131_072,
) -> Optional[int]:
    """Find the minimum compute-regime prefix length N in [min_tokens, max_tokens] where
    offloading beats recomputing (T_transfer < T_prefill), or None if offload never wins.

    Default `min_tokens=512` starts above the small-N HBM weight-read floor so the solver
    reports the true compute-vs-interconnect break-even crossover N*.
    """
    # Coarse geometric scan followed by exact binary search on the crossing interval.
    probe = min_tokens
    first_win: Optional[int] = None
    prev_loss = min_tokens
    while probe <= max_tokens:
        res = compare_offload_vs_recompute(
            model_key=model_key,
            hardware_key=hardware_key,
            tier_key=tier_key,
            prefix_tokens=probe,
            tp=tp,
            kv_precision=kv_precision,
            compute_precision=compute_precision,
        )
        if res.offload_wins:
            first_win = probe
            break
        prev_loss = probe
        next_probe = int(probe * 1.25) + 1
        if probe == max_tokens:
            break
        probe = min(max_tokens, next_probe)

    if first_win is None:
        return None
    if first_win == min_tokens:
        return min_tokens

    lo, hi = prev_loss, first_win
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        res = compare_offload_vs_recompute(
            model_key=model_key,
            hardware_key=hardware_key,
            tier_key=tier_key,
            prefix_tokens=mid,
            tp=tp,
            kv_precision=kv_precision,
            compute_precision=compute_precision,
        )
        if res.offload_wins:
            hi = mid
        else:
            lo = mid
    return hi
