"""Desk-side and edge hardware catalogue, roofline model, and memory fit calculator (Chapter 20).

Extends Frameworks 2, 4, and 5 (Chapters 3, 8, and 9) to shared desk-side machines:
- Apple Silicon Mac Studio (M5 Max 128 GB, M5 Ultra 256/512 GB) and 2x M5 Ultra TB5/RDMA MLX clusters
- NVIDIA DGX Spark-class GB10 unified-memory desk-side boxes (128 GB LPDDR5X)
- AMD Strix Halo (Ryzen AI Max+ 395) mini-PCs (128 GB unified LPDDR5X)
- Multi-GPU Linux workstations (2x RTX 5090 32 GB GDDR7 over PCIe 5.0, 4x RTX 4090 24 GB GDDR6X over PCIe 4.0)
- Reference single data-centre H100 SXM 80 GB HBM3 GPU for boundary comparison

Conventions:
- Decimal gigabytes (1 GB = 10^9 B) match hardware specification sheets and Chapters 8-9;
  binary gibibytes (1 GiB = 2^30 B = 1,073,741,824 B) are exposed explicitly wherever OS or
  checkpoint tools report GiB.
- Planning prices and achieved compute/efficiency figures are explicitly dated synthetic or
  illustrative planning assumptions (November 2026) and must be replaced by Tier T1/T2
  measurements on target hardware before capital commitment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from shlh.mac.capacity import MAC_FORMATS, MacModel
from shlh.synth import mac_data as MD

GB = 1e9
GIB = float(2**30)

# Additional quantisation formats relevant to CUDA/ROCm/GGUF desk-side workstations
DESKSIDE_FORMATS: Dict[str, float] = {
    **MAC_FORMATS,
    "FP8": 8.0,
    "GGUF Q4_K_M": 4.85,
    "AWQ INT4 (g128)": 4.25,
}

# Model metadata needed for attention FLOPs and tensor-parallel all-reduce sizing
MODEL_META: Dict[str, Dict[str, int]] = {
    "8B-class dense": {"q_heads": 32, "layers": 32, "hidden_dim": 4096},
    "gpt-oss-20b": {"q_heads": 64, "layers": 24, "hidden_dim": 2880},
    "Gemma 4 26B-A4B": {"q_heads": 16, "layers": 30, "hidden_dim": 3584},
    "Gemma 4 31B": {"q_heads": 32, "layers": 60, "hidden_dim": 5376},
    "Qwen3.6-35B-A3B": {"q_heads": 16, "layers": 40, "hidden_dim": 2048},
    "70B-class dense": {"q_heads": 64, "layers": 80, "hidden_dim": 8192},
    "gpt-oss-120b": {"q_heads": 64, "layers": 36, "hidden_dim": 2880},
    "Qwen3.5-397B-A17B": {"q_heads": 32, "layers": 60, "hidden_dim": 4096},
}

MODELS_BY_NAME: Dict[str, MacModel] = {m.name: m for m in MD.MODELS}


@dataclass(frozen=True)
class HardwareProfile:
    """Engineering specification and planning model for a desk-side or reference GPU machine."""

    key: str
    name: str
    tier: str
    memory_architecture: str
    total_memory_gb: float
    usable_fraction: float
    bandwidth_gbs: float
    achieved_prefill_tflops: float
    decode_bw_efficiency: float
    num_devices: int
    interconnect_gbs: float
    interconnect_latency_us: float
    idle_power_w: float
    load_power_w: float
    noise_dba_load: float
    capex_usd: float
    notes: str = ""

    @property
    def total_memory_gib(self) -> float:
        return self.total_memory_gb * GB / GIB

    @property
    def usable_memory_gb(self) -> float:
        return self.total_memory_gb * self.usable_fraction

    @property
    def usable_memory_gib(self) -> float:
        return self.usable_memory_gb * GB / GIB

    @property
    def effective_decode_bandwidth_gbs(self) -> float:
        return self.bandwidth_gbs * self.decode_bw_efficiency

    @property
    def bandwidth_per_gb(self) -> float:
        return self.bandwidth_gbs / self.total_memory_gb


# Planning catalogue (synthetic/illustrative November 2026 planning figures; Apple bandwidths match ch09)
DESKSIDE_CATALOGUE: Dict[str, HardwareProfile] = {
    "mac_studio_m5_max_128": HardwareProfile(
        key="mac_studio_m5_max_128",
        name="Mac Studio M5 Max (128 GB)",
        tier="unified_apple",
        memory_architecture="unified_lpddr5x",
        total_memory_gb=128.0,
        usable_fraction=0.75,
        bandwidth_gbs=614.0,
        achieved_prefill_tflops=43.0,
        decode_bw_efficiency=0.75,
        num_devices=1,
        interconnect_gbs=0.0,
        interconnect_latency_us=0.0,
        idle_power_w=12.0,
        load_power_w=145.0,
        noise_dba_load=26.0,
        capex_usd=4200.0,
        notes="Nilgiri Labs desk-side candidate; 96 GB default macOS GPU working-set limit (0.75 x 128 GB).",
    ),
    "mac_studio_m5_ultra_256": HardwareProfile(
        key="mac_studio_m5_ultra_256",
        name="Mac Studio M5 Ultra (256 GB)",
        tier="unified_apple",
        memory_architecture="unified_lpddr5x",
        total_memory_gb=256.0,
        usable_fraction=0.75,
        bandwidth_gbs=1200.0,
        achieved_prefill_tflops=70.0,
        decode_bw_efficiency=0.62,
        num_devices=1,
        interconnect_gbs=0.0,
        interconnect_latency_us=0.0,
        idle_power_w=20.0,
        load_power_w=270.0,
        noise_dba_load=30.0,
        capex_usd=6800.0,
        notes="Two-die M5 Ultra; 192 GB default GPU limit; lower Q4 efficiency across die interconnect.",
    ),
    "mac_studio_m5_ultra_512": HardwareProfile(
        key="mac_studio_m5_ultra_512",
        name="Mac Studio M5 Ultra (512 GB)",
        tier="unified_apple",
        memory_architecture="unified_lpddr5x",
        total_memory_gb=512.0,
        usable_fraction=0.75,
        bandwidth_gbs=1200.0,
        achieved_prefill_tflops=70.0,
        decode_bw_efficiency=0.62,
        num_devices=1,
        interconnect_gbs=0.0,
        interconnect_latency_us=0.0,
        idle_power_w=24.0,
        load_power_w=285.0,
        noise_dba_load=31.0,
        capex_usd=10800.0,
        notes="Aldermoor single-analyst evaluation workstation candidate; 384 GB GPU limit fits 397B MoE.",
    ),
    "mac_studio_2x_m5_ultra_tb5": HardwareProfile(
        key="mac_studio_2x_m5_ultra_tb5",
        name="2x Mac Studio M5 Ultra (1,024 GB, TB5/RDMA MLX)",
        tier="thunderbolt_cluster",
        memory_architecture="unified_lpddr5x_tb5",
        total_memory_gb=1024.0,
        usable_fraction=0.75,
        bandwidth_gbs=2400.0,
        achieved_prefill_tflops=126.0,
        decode_bw_efficiency=0.58,
        num_devices=2,
        interconnect_gbs=10.0,
        interconnect_latency_us=18.0,
        idle_power_w=48.0,
        load_power_w=570.0,
        noise_dba_load=35.0,
        capex_usd=21800.0,
        notes="Two M5 Ultra hosts linked by 80 Gb/s (10 GB/s) Thunderbolt 5 RDMA running MLX distributed TP=2.",
    ),
    "dgx_spark_gb10_128": HardwareProfile(
        key="dgx_spark_gb10_128",
        name="DGX Spark-class GB10 (128 GB)",
        tier="unified_nvidia",
        memory_architecture="unified_lpddr5x",
        total_memory_gb=128.0,
        usable_fraction=0.85,
        bandwidth_gbs=273.0,
        achieved_prefill_tflops=110.0,
        decode_bw_efficiency=0.76,
        num_devices=1,
        interconnect_gbs=0.0,
        interconnect_latency_us=0.0,
        idle_power_w=25.0,
        load_power_w=170.0,
        noise_dba_load=34.0,
        capex_usd=3999.0,
        notes="CUDA unified LPDDR5X desk-side appliance; strong Tensor Core prefill, 273 GB/s decode ceiling.",
    ),
    "strix_halo_128": HardwareProfile(
        key="strix_halo_128",
        name="AMD Strix Halo Mini-PC (128 GB)",
        tier="unified_amd",
        memory_architecture="unified_lpddr5x",
        total_memory_gb=128.0,
        usable_fraction=0.85,
        bandwidth_gbs=256.0,
        achieved_prefill_tflops=32.0,
        decode_bw_efficiency=0.72,
        num_devices=1,
        interconnect_gbs=0.0,
        interconnect_latency_us=0.0,
        idle_power_w=18.0,
        load_power_w=135.0,
        noise_dba_load=36.0,
        capex_usd=2400.0,
        notes="Ryzen AI Max+ 395 unified LPDDR5X-8000 (256-bit); lowest CapEx per GB, modest prefill compute.",
    ),
    "workstation_2x_rtx5090_64": HardwareProfile(
        key="workstation_2x_rtx5090_64",
        name="Linux Workstation 2x RTX 5090 (64 GB GDDR7)",
        tier="multi_gpu_workstation",
        memory_architecture="discrete_gddr7_pcie",
        total_memory_gb=64.0,
        usable_fraction=0.92,
        bandwidth_gbs=3584.0,
        achieved_prefill_tflops=310.0,
        decode_bw_efficiency=0.78,
        num_devices=2,
        interconnect_gbs=64.0,
        interconnect_latency_us=4.5,
        idle_power_w=110.0,
        load_power_w=1280.0,
        noise_dba_load=52.0,
        capex_usd=7800.0,
        notes="Discrete GDDR7 over PCIe 5.0 x16; very high bandwidth and prefill compute, 58.9 GB usable VRAM, high heat/noise.",
    ),
    "workstation_4x_rtx4090_96": HardwareProfile(
        key="workstation_4x_rtx4090_96",
        name="Linux Workstation 4x RTX 4090 (96 GB GDDR6X)",
        tier="multi_gpu_workstation",
        memory_architecture="discrete_gddr6x_pcie",
        total_memory_gb=96.0,
        usable_fraction=0.92,
        bandwidth_gbs=4032.0,
        achieved_prefill_tflops=290.0,
        decode_bw_efficiency=0.72,
        num_devices=4,
        interconnect_gbs=32.0,
        interconnect_latency_us=5.5,
        idle_power_w=160.0,
        load_power_w=1850.0,
        noise_dba_load=58.0,
        capex_usd=11200.0,
        notes="Blower-cooled 4-GPU PCIe 4.0 tower; needs dedicated 20A/16A circuit and closet acoustics.",
    ),
    "ref_h100_sxm_80": HardwareProfile(
        key="ref_h100_sxm_80",
        name="Reference 1x H100 SXM (80 GB HBM3, Data Centre)",
        tier="datacentre_gpu",
        memory_architecture="discrete_hbm3",
        total_memory_gb=80.0,
        usable_fraction=0.90,
        bandwidth_gbs=3350.0,
        achieved_prefill_tflops=494.5,
        decode_bw_efficiency=0.80,
        num_devices=1,
        interconnect_gbs=450.0,
        interconnect_latency_us=1.5,
        idle_power_w=100.0,
        load_power_w=700.0,
        noise_dba_load=72.0,
        capex_usd=0.0,
        notes="Reference rented data-centre GPU (50% of 989 TFLOP/s BF16 dense, matching Chapter 8; USD 4,008/mo dedicated in Chapter 2).",
    ),
}


def weight_bytes(model: MacModel, fmt: str) -> float:
    """Total weight footprint in bytes for `model` in quantisation format `fmt`."""
    if fmt not in DESKSIDE_FORMATS:
        raise ValueError(f"Unknown format: {fmt}")
    bits = DESKSIDE_FORMATS[fmt]
    quantised_b = model.total_b - model.bf16_b
    if quantised_b < 0:
        raise ValueError("bf16_b exceeds total_b")
    return quantised_b * 1e9 * bits / 8.0 + model.bf16_b * 1e9 * 2.0


def active_read_bytes(model: MacModel, fmt: str, batch_size: int = 1) -> float:
    """Weight bytes read per decode step at concurrency `batch_size`.

    For dense models, every weight is read once regardless of batch size.
    For MoE models with E experts and top-k routing, under uniform routing the expected fraction
    of routed experts activated across a batch of B tokens is 1 - (1 - k/E)^B (Chapter 5/9).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if fmt not in DESKSIDE_FORMATS:
        raise ValueError(f"Unknown format: {fmt}")
    bits = DESKSIDE_FORMATS[fmt]
    if model.total_b == model.active_b or not model.experts:
        return weight_bytes(model, fmt)
    frac_single = model.routed_per_token / model.experts
    routed_b = (model.total_b - model.active_b) / (1.0 - frac_single)
    shared_b = model.total_b - routed_b
    activated_b = shared_b + routed_b * (1.0 - (1.0 - frac_single) ** batch_size)
    quantised_active_b = max(0.0, activated_b - model.bf16_b)
    return quantised_active_b * 1e9 * bits / 8.0 + model.bf16_b * 1e9 * 2.0


def attention_prefill_flops(
    model: MacModel,
    prompt_tokens: int,
    cached_prefix_tokens: int = 0,
) -> float:
    """Causal attention FLOPs for `prompt_tokens` new tokens attending over `cached_prefix_tokens` + self.

    Counts 4 * H_q * d_head per attended (query, key) pair. Full layers attend to all prior
    tokens; sliding-window layers attend to at most `window` prior tokens; recurrent state
    layers contribute zero quadratic attention FLOPs.
    """
    if prompt_tokens < 0 or cached_prefix_tokens < 0:
        raise ValueError("prompt_tokens and cached_prefix_tokens must be >= 0")
    if prompt_tokens == 0:
        return 0.0
    meta = MODEL_META.get(model.name, {"q_heads": 32, "layers": 32, "hidden_dim": 4096})
    q_heads = meta["q_heads"]
    total_len = cached_prefix_tokens + prompt_tokens

    def _full_pairs(n: int) -> float:
        return n * (n + 1) / 2.0

    def _sliding_pairs(n: int, w: int) -> float:
        if n <= w:
            return n * (n + 1) / 2.0
        return w * (w + 1) / 2.0 + (n - w) * w

    total = 0.0
    for grp in model.attn.groups:
        if grp.kind == "full":
            pairs = _full_pairs(total_len) - _full_pairs(cached_prefix_tokens)
        elif grp.kind == "sliding":
            pairs = _sliding_pairs(total_len, grp.window) - _sliding_pairs(cached_prefix_tokens, grp.window)
        else:
            continue
        total += grp.layers * 4.0 * q_heads * grp.head_dim * pairs
    return total


def ridge_point_flops_per_byte(hw: HardwareProfile, use_effective_bw: bool = True) -> float:
    """Arithmetic intensity (FLOP/byte) at the roofline knee between bandwidth-bound and compute-bound."""
    bw_gbs = hw.effective_decode_bandwidth_gbs if use_effective_bw else hw.bandwidth_gbs
    if bw_gbs <= 0:
        raise ValueError("bandwidth must be positive")
    # (TFLOP/s * 1e12) / (GB/s * 1e9) = TFLOP/s * 1000 / GB/s
    return (hw.achieved_prefill_tflops * 1e3) / bw_gbs


def roofline_attainable_tflops(
    hw: HardwareProfile,
    intensity_flops_per_byte: float,
    use_effective_bw: bool = True,
) -> float:
    """Attainable compute rate in TFLOP/s at arithmetic intensity I (FLOP/byte)."""
    if intensity_flops_per_byte < 0:
        raise ValueError("intensity must be non-negative")
    bw_gbs = hw.effective_decode_bandwidth_gbs if use_effective_bw else hw.bandwidth_gbs
    mem_bound_tflops = intensity_flops_per_byte * bw_gbs / 1e3
    return min(hw.achieved_prefill_tflops, mem_bound_tflops)


def allreduce_step_overhead_ms(
    hw: HardwareProfile,
    model_name: str,
    tokens_in_step: int,
    bytes_per_elem: int = 2,
) -> float:
    """Tensor-parallel all-reduce overhead per forward pass (ms) for multi-device hosts.

    Each transformer layer performs two all-reduces (post-attention and post-MLP).
    Under a ring collective across N devices, each device sends/receives 2*(N-1)/N * payload bytes.
    """
    if hw.num_devices <= 1:
        return 0.0
    if hw.interconnect_gbs <= 0:
        raise ValueError("multi-device hardware must declare positive interconnect_gbs")
    meta = MODEL_META.get(model_name, {"layers": 32, "hidden_dim": 4096})
    layers = meta["layers"]
    hidden_dim = meta["hidden_dim"]
    n = hw.num_devices
    payload_bytes = tokens_in_step * hidden_dim * bytes_per_elem
    ring_bytes_per_allreduce = 2.0 * (n - 1) / n * payload_bytes
    total_collectives = 2 * layers
    transfer_s = (total_collectives * ring_bytes_per_allreduce) / (hw.interconnect_gbs * GB)
    latency_s = total_collectives * (hw.interconnect_latency_us * 1e-6)
    return (transfer_s + latency_s) * 1e3


def prefill_time_s(
    hw: HardwareProfile,
    model: MacModel,
    prompt_tokens: int,
    fmt: str = "MLX 4-bit (g64)",
    include_attn_flops: bool = True,
    cached_prefix_tokens: int = 0,
) -> float:
    """Lower-bound prompt-processing (prefill) time in seconds for `prompt_tokens` uncached tokens.

    Combines weight-projection FLOPs (2 * active_params * prompt_tokens), optional causal
    attention FLOPs attending over `cached_prefix_tokens` + `prompt_tokens`, weight-load floor
    (cannot be faster than reading weights once), and tensor-parallel all-reduce overhead.
    """
    if prompt_tokens < 0 or cached_prefix_tokens < 0:
        raise ValueError("prompt_tokens and cached_prefix_tokens must be >= 0")
    if prompt_tokens == 0:
        return 0.0
    proj_flops = 2.0 * (model.active_b * 1e9) * prompt_tokens
    attn_f = (
        attention_prefill_flops(model, prompt_tokens, cached_prefix_tokens=cached_prefix_tokens)
        if include_attn_flops
        else 0.0
    )
    compute_s = (proj_flops + attn_f) / (hw.achieved_prefill_tflops * 1e12)
    # Weight-load floor (matters for small chunks where prefill is still bandwidth-bound)
    w_bytes = active_read_bytes(model, fmt, batch_size=min(prompt_tokens, 64))
    bw_floor_s = w_bytes / (hw.effective_decode_bandwidth_gbs * GB)
    comm_s = allreduce_step_overhead_ms(hw, model.name, prompt_tokens) / 1e3
    return max(compute_s, bw_floor_s) + comm_s


def decode_metrics(
    hw: HardwareProfile,
    model: MacModel,
    fmt: str,
    context_tokens: int,
    batch_size: int = 1,
    bpe: int = 2,
    shared_prefix_tokens: int = 0,
) -> Dict[str, float]:
    """Per-step decode latency and throughput ceilings at concurrency `batch_size`.

    If `shared_prefix_tokens > 0` and an engine shares prefix KV pages in memory (paged radix
    cache), the shared prefix is still read per sequence during attention unless specialised
    cascade attention is enabled; here we conservatively read each sequence's full KV slice
    for decode bandwidth while allowing `fit_check` to credit prefix deduplication in capacity.
    """
    if batch_size < 1 or context_tokens < 0:
        raise ValueError("batch_size >= 1 and context_tokens >= 0 required")
    w_bytes = active_read_bytes(model, fmt, batch_size=batch_size)
    kv_per_seq = model.attn.bytes_per_sequence(context_tokens, bpe)
    kv_total_bytes = batch_size * kv_per_seq
    total_bytes = w_bytes + kv_total_bytes

    bw_step_s = total_bytes / (hw.effective_decode_bandwidth_gbs * GB)
    # Compute floor for decode (2 * active_params * batch_size FLOPs)
    compute_step_s = (2.0 * model.active_b * 1e9 * batch_size) / (hw.achieved_prefill_tflops * 1e12)
    comm_ms = allreduce_step_overhead_ms(hw, model.name, batch_size)
    step_s = max(bw_step_s, compute_step_s) + comm_ms / 1e3

    per_user_tok_s = 1.0 / step_s
    aggregate_tok_s = batch_size / step_s
    intensity = (2.0 * model.active_b * 1e9 * batch_size) / total_bytes
    return {
        "step_ms": step_s * 1e3,
        "comm_ms": comm_ms,
        "per_user_tok_s": per_user_tok_s,
        "aggregate_tok_s": aggregate_tok_s,
        "weight_read_gb": w_bytes / GB,
        "kv_read_gb": kv_total_bytes / GB,
        "intensity_flops_per_byte": intensity,
        "regime": "compute_bound" if compute_step_s > bw_step_s else "bandwidth_bound",
    }


def fit_check(
    hw: HardwareProfile,
    model: MacModel,
    fmt: str,
    context_tokens: int,
    slots: int = 1,
    *,
    bpe: int = 2,
    overhead_gb: float = 1.5,
    shared_prefix_tokens: int = 0,
) -> Dict[str, object]:
    """Memory capacity and slot-count verification for a desk-side machine.

    When `shared_prefix_tokens > 0`, prefix KV pages are stored once and shared across slots;
    each slot stores only the incremental KV state beyond `shared_prefix_tokens`.
    """
    if slots < 1 or context_tokens < 0:
        raise ValueError("slots >= 1 and context_tokens >= 0 required")
    if shared_prefix_tokens > context_tokens:
        raise ValueError("shared_prefix_tokens cannot exceed context_tokens")

    w_gb = weight_bytes(model, fmt) / GB
    full_kv_gb = model.attn.bytes_per_sequence(context_tokens, bpe) / GB
    prefix_kv_gb = model.attn.bytes_per_sequence(shared_prefix_tokens, bpe) / GB if shared_prefix_tokens > 0 else 0.0
    unique_kv_gb = max(0.0, full_kv_gb - prefix_kv_gb)
    total_kv_gb = prefix_kv_gb + slots * unique_kv_gb

    # Multi-device tensor parallelism adds small per-device NCCL/Metal communication buffers
    tp_overhead_gb = overhead_gb * (1.0 + 0.35 * (hw.num_devices - 1))
    need_gb = w_gb + total_kv_gb + tp_overhead_gb
    usable_gb = hw.usable_memory_gb
    headroom_gb = usable_gb - need_gb

    # Maximum slots that fit in usable memory
    kv_budget_gb = usable_gb - w_gb - tp_overhead_gb - prefix_kv_gb
    if kv_budget_gb < 0:
        max_slots_val = 0
    elif unique_kv_gb <= 0:
        max_slots_val = 999
    else:
        max_slots_val = int(kv_budget_gb // unique_kv_gb)

    return {
        "hardware": hw.key,
        "model": model.name,
        "format": fmt,
        "context_tokens": context_tokens,
        "slots": slots,
        "weights_gb": round(w_gb, 3),
        "weights_gib": round(w_gb * GB / GIB, 3),
        "kv_per_slot_unique_gb": round(unique_kv_gb, 4),
        "kv_shared_prefix_gb": round(prefix_kv_gb, 4),
        "kv_total_gb": round(total_kv_gb, 3),
        "overhead_gb": round(tp_overhead_gb, 3),
        "need_gb": round(need_gb, 3),
        "usable_gb": round(usable_gb, 3),
        "usable_gib": round(hw.usable_memory_gib, 3),
        "headroom_gb": round(headroom_gb, 3),
        "fits": need_gb <= usable_gb,
        "max_slots": max_slots_val,
    }


def max_params_billion(usable_memory_gb: float, bits_per_weight: float) -> float:
    """Absolute upper bound on model parameters (billions) fitting `usable_memory_gb` with zero KV cache."""
    if usable_memory_gb <= 0 or bits_per_weight <= 0:
        raise ValueError("usable_memory_gb and bits_per_weight must be positive")
    return usable_memory_gb / (bits_per_weight / 8.0)
