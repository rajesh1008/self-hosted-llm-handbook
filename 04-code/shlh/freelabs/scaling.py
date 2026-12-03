"""Small-model proxy scaling-validity checker, KV-cache headroom, and GPU roofline model.

Unit 27 (Cheap and free laboratories) — Self-Hosted LLM Handbook.
Determines which serving mechanics faithfully transfer from a 1.5B-8B proxy model on a
cheap/free GPU (T4, L4, L40S) to a larger production model (31B-120B on H100 / 8x H100),
and explicitly flags phenomena that DO NOT scale down.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


GIB_BYTES = 1024**3  # 1,073,741,824 bytes (binary GiB)
GB_BYTES = 1000**3   # 1,000,000,000 bytes (decimal GB)


class TransferStatus(str, Enum):
    """Validity classification for transferring a proxy-model finding to production."""

    VALID_DIRECT = "VALID_DIRECT"
    VALID_WITH_SCALING_LAW = "VALID_WITH_SCALING_LAW"
    PARTIAL_CAVEAT = "PARTIAL_CAVEAT"
    INVALID_DOES_NOT_SCALE = "INVALID_DOES_NOT_SCALE"


@dataclass(frozen=True)
class GPUProfile:
    """Hardware specifications for free, spot, and production datacentre GPUs."""

    key: str
    name: str
    arch: str
    sm_version: str
    vram_gib: float
    usable_vram_gib: float
    hbm_or_gddr_bw_gbs: float  # decimal GB/s from vendor datasheet
    fp16_tflops: float
    fp8_tflops: float | None
    supports_bf16: bool
    supports_fp8: bool
    supports_flash_attn_2: bool
    interconnect: str


GPU_PROFILES: dict[str, GPUProfile] = {
    "t4_16g": GPUProfile(
        key="t4_16g",
        name="NVIDIA Tesla T4",
        arch="Turing",
        sm_version="7.5",
        vram_gib=16.0,
        usable_vram_gib=15.0,
        hbm_or_gddr_bw_gbs=320.0,
        fp16_tflops=65.0,
        fp8_tflops=None,
        supports_bf16=False,
        supports_fp8=False,
        supports_flash_attn_2=False,
        interconnect="PCIe Gen3 x16",
    ),
    "l4_24g": GPUProfile(
        key="l4_24g",
        name="NVIDIA L4",
        arch="Ada Lovelace",
        sm_version="8.9",
        vram_gib=24.0,
        usable_vram_gib=22.5,
        hbm_or_gddr_bw_gbs=300.0,
        fp16_tflops=121.0,
        fp8_tflops=242.0,
        supports_bf16=True,
        supports_fp8=True,
        supports_flash_attn_2=True,
        interconnect="PCIe Gen4 x16",
    ),
    "l40s_48g": GPUProfile(
        key="l40s_48g",
        name="NVIDIA L40S",
        arch="Ada Lovelace",
        sm_version="8.9",
        vram_gib=48.0,
        usable_vram_gib=45.0,
        hbm_or_gddr_bw_gbs=864.0,
        fp16_tflops=362.0,
        fp8_tflops=733.0,
        supports_bf16=True,
        supports_fp8=True,
        supports_flash_attn_2=True,
        interconnect="PCIe Gen4 x16",
    ),
    "h100_sxm_80g": GPUProfile(
        key="h100_sxm_80g",
        name="NVIDIA H100 SXM",
        arch="Hopper",
        sm_version="9.0",
        vram_gib=80.0,
        usable_vram_gib=74.5,  # ~80 decimal GB = 74.5058 GiB
        hbm_or_gddr_bw_gbs=3350.0,
        fp16_tflops=989.0,
        fp8_tflops=1979.0,
        supports_bf16=True,
        supports_fp8=True,
        supports_flash_attn_2=True,
        interconnect="NVLink 4.0 (900 GB/s)",
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """Architectural parameters for a proxy or production model."""

    name: str
    params_billions: float
    is_moe: bool
    num_layers: int
    num_kv_heads: int
    head_dim: int
    weights_dtype_bytes: float  # e.g., 2.0 for FP16/BF16, 1.0 for FP8, 0.55 for 4-bit
    kv_dtype_bytes: float = 2.0


@dataclass(frozen=True)
class KVMemoryResult:
    """Exact KV-cache memory footprint in bytes, binary GiB, decimal GB, and vLLM blocks."""

    bytes_per_token: int
    total_bytes: int
    total_gib: float
    total_gb: float
    vllm_blocks_needed: int


@dataclass(frozen=True)
class HeadroomResult:
    """VRAM headroom analysis for fitting a proxy model on a target GPU."""

    fits: bool
    gpu_name: str
    effective_vram_budget_gib: float
    weights_gib: float
    activation_overhead_gib: float
    available_kv_gib: float
    kv_bytes_per_token: int
    max_kv_tokens_resident: int
    max_concurrent_seqs_at_ctx: int
    vllm_blocks_available: int


@dataclass(frozen=True)
class PhenomenonVerdict:
    """Transferability judgement for one experimental phenomenon."""

    phenomenon: str
    status: TransferStatus
    reason: str
    mitigation: str


@dataclass(frozen=True)
class ProxyAssessmentReport:
    """Complete scaling-validity audit for a proposed small-model proxy experiment."""

    proxy_gpu: str
    target_gpu: str
    proxy_model: str
    target_model: str
    proxy_ridge_point_flop_per_byte: float
    target_ridge_point_flop_per_byte: float
    hardware_warnings: tuple[str, ...]
    verdicts: tuple[PhenomenonVerdict, ...]
    all_claims_transferable: bool


_PHENOMENON_REGISTRY: dict[str, tuple[TransferStatus, str, str]] = {
    "paged_attention_block_allocation": (
        TransferStatus.VALID_DIRECT,
        "Block-table allocation, fragmentation, and preemption/recompute policy are "
        "governed by vLLM's scheduler state machine and scale directly with block count.",
        "Tune --gpu-memory-utilization and verify zero unexpected swapping under synthetic bursts.",
    ),
    "continuous_batching_scheduler": (
        TransferStatus.VALID_DIRECT,
        "Iteration-level batching, --enable-chunked-prefill, and --max-num-batched-tokens "
        "mechanics operate identically on a 3B-8B proxy and a 31B-120B production model.",
        "Replay realistic prompt-length distributions (e.g., log-normal) to verify queue fairness.",
    ),
    "guided_json_decoding": (
        TransferStatus.VALID_DIRECT,
        "Constrained finite-state-machine / CFG grammar compilation, schema rejection bugs, "
        "and zero-syntax-error enforcement depend on the tokenizer and grammar engine, not parameter scale.",
        "Pin the exact target tokenizer family when testing regex/schema edge cases.",
    ),
    "lora_adapter_hot_loading": (
        TransferStatus.VALID_DIRECT,
        "Multi-LoRA adapter routing, LRU eviction, and rank-mismatch validation depend on "
        "the serving router and adapter loader rather than base-model depth.",
        "Keep adapter rank and target module names identical to production.",
    ),
    "prefix_caching_eviction": (
        TransferStatus.VALID_DIRECT,
        "Automatic Prefix Caching (APC) block-hash computation, hit-rate accounting, and "
        "prompt-layout invalidation bugs transfer 1:1 across model sizes.",
        "Verify cache hit rate >= 0.90 on multi-turn synthetic dialogues before promoting flags.",
    ),
    "openai_api_wire_contract": (
        TransferStatus.VALID_DIRECT,
        "SSE framing, usage-chunk emission, stop-token enforcement, auth middleware, and "
        "graceful SIGTERM draining are pure serving-layer contracts.",
        "Run the incremental SSE parser and split-read tests against the live proxy container.",
    ),
    "kv_cache_capacity_concurrency": (
        TransferStatus.VALID_WITH_SCALING_LAW,
        "Maximum concurrent sequences scale analytically via b_kv = 2 * L * n_kv * d_head * s_dtype "
        "divided into available VRAM headroom, accounting for sliding-window vs global layers.",
        "Compute exact target-model KV bytes per token from config.json rather than extrapolating proxy slot counts.",
    ),
    "arithmetic_intensity_roofline": (
        TransferStatus.VALID_WITH_SCALING_LAW,
        "Prefill vs decode saturation shifts with GPU ridge point I* = FLOPs_peak / BW_HBM "
        "and model weight-to-KV ratio; T4/L4 absolute tokens/sec cannot be linearly scaled to H100.",
        "Use proxy runs for relative flag A/B ratios; measure absolute throughput on target hardware.",
    ),
    "tensor_parallel_allreduce": (
        TransferStatus.INVALID_DOES_NOT_SCALE,
        "A single-GPU proxy (TP=1) has zero NCCL AllReduce collective traffic or NVLink/PCIe "
        "synchronisation latency (2*(P-1)/P * payload / BW + alpha per layer, twice per block).",
        "Validate TP >= 2 scaling, NVLink topology, and custom all-reduce kernels on a short multi-GPU spot run.",
    ),
    "moe_expert_routing_imbalance": (
        TransferStatus.INVALID_DOES_NOT_SCALE,
        "A dense 3B-8B proxy cannot reproduce sparse MoE router skew, hot-expert stragglers, "
        "or expert-parallel all-to-all dispatch latency.",
        "Test routing skew with an actual MoE architecture (e.g., Gemma 4 26B-A4B or Qwen3-MoE) on target precision.",
    ),
    "emergent_reasoning_and_accuracy": (
        TransferStatus.INVALID_DOES_NOT_SCALE,
        "Domain accuracy, legal clause recall, tax-notice triage quality, and long-context "
        "multi-step reasoning do not extrapolate from a 1.5B-8B proxy to a 31B-120B model.",
        "Run the full golden set (e.g., Saffron's 2,000 notices or 300 EU contracts) on the exact target weights.",
    ),
    "fp8_kernel_numerical_fidelity": (
        TransferStatus.INVALID_DOES_NOT_SCALE,
        "Turing (T4, SM 7.5) lacks native FP8 and BF16 Tensor Cores; software-dequantised "
        "emulation does not validate Ada/Hopper FP8 GEMM kernels or quantisation drift.",
        "Use an Ada (L4/L40S, SM 8.9) or short Hopper (H100, SM 9.0) spot run to validate FP8 kernels.",
    ),
}


def list_scaling_phenomena() -> tuple[str, ...]:
    """Return all registered experimental phenomenon keys in sorted order."""
    return tuple(sorted(_PHENOMENON_REGISTRY.keys()))


def compute_ridge_point(gpu: GPUProfile, use_fp8: bool = False) -> float:
    """Compute GPU roofline ridge point I* in FLOPs per byte (decimal TB/s vs TFLOPS)."""
    tflops = gpu.fp8_tflops if (use_fp8 and gpu.fp8_tflops is not None) else gpu.fp16_tflops
    # TFLOPS = 1e12 FLOP/s; GB/s = 1e9 B/s -> (tflops * 1e12) / (bw * 1e9) = (tflops * 1000) / bw
    return round((tflops * 1000.0) / gpu.hbm_or_gddr_bw_gbs, 2)


def compute_kv_memory(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    kv_dtype_bytes: float = 2.0,
    block_size: int = 16,
) -> KVMemoryResult:
    """Compute exact KV-cache memory in bytes, binary GiB, decimal GB, and vLLM blocks."""
    for name, val in (
        ("num_layers", num_layers),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
        ("seq_len", seq_len),
        ("batch_size", batch_size),
        ("block_size", block_size),
    ):
        if val <= 0:
            raise ValueError(f"{name} must be positive.")
    if kv_dtype_bytes <= 0:
        raise ValueError("kv_dtype_bytes must be positive.")

    # 2 tensors (K and V) per layer
    bytes_per_token = int(round(2 * num_layers * num_kv_heads * head_dim * kv_dtype_bytes))
    total_bytes = bytes_per_token * seq_len * batch_size
    blocks_per_seq = (seq_len + block_size - 1) // block_size
    total_blocks = blocks_per_seq * batch_size

    return KVMemoryResult(
        bytes_per_token=bytes_per_token,
        total_bytes=total_bytes,
        total_gib=round(total_bytes / GIB_BYTES, 6),
        total_gb=round(total_bytes / GB_BYTES, 6),
        vllm_blocks_needed=total_blocks,
    )


def compute_gpu_headroom(
    *,
    gpu: GPUProfile,
    model: ModelSpec,
    context_length: int,
    gpu_memory_utilization: float = 0.90,
    activation_overhead_gib: float = 1.2,
    block_size: int = 16,
) -> HeadroomResult:
    """Compute whether a model fits on a GPU and how many concurrent sequences its KV cache holds."""
    if not (0.1 <= gpu_memory_utilization <= 0.98):
        raise ValueError("gpu_memory_utilization must lie in [0.10, 0.98].")
    if context_length <= 0 or activation_overhead_gib < 0:
        raise ValueError("Invalid context_length or activation_overhead_gib.")

    effective_budget_gib = gpu.usable_vram_gib * gpu_memory_utilization
    weights_bytes = model.params_billions * 1e9 * model.weights_dtype_bytes
    weights_gib = weights_bytes / GIB_BYTES
    available_kv_gib = effective_budget_gib - weights_gib - activation_overhead_gib

    kv_one_tok = compute_kv_memory(
        num_layers=model.num_layers,
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        seq_len=1,
        batch_size=1,
        kv_dtype_bytes=model.kv_dtype_bytes,
        block_size=block_size,
    )
    bytes_per_token = kv_one_tok.bytes_per_token

    if available_kv_gib <= 0:
        return HeadroomResult(
            fits=False,
            gpu_name=gpu.name,
            effective_vram_budget_gib=round(effective_budget_gib, 4),
            weights_gib=round(weights_gib, 4),
            activation_overhead_gib=round(activation_overhead_gib, 4),
            available_kv_gib=round(available_kv_gib, 4),
            kv_bytes_per_token=bytes_per_token,
            max_kv_tokens_resident=0,
            max_concurrent_seqs_at_ctx=0,
            vllm_blocks_available=0,
        )

    avail_bytes = int(available_kv_gib * GIB_BYTES)
    max_tokens = avail_bytes // bytes_per_token
    blocks_avail = max_tokens // block_size
    blocks_per_seq = (context_length + block_size - 1) // block_size
    max_seqs = blocks_avail // blocks_per_seq

    return HeadroomResult(
        fits=(max_seqs >= 1),
        gpu_name=gpu.name,
        effective_vram_budget_gib=round(effective_budget_gib, 4),
        weights_gib=round(weights_gib, 4),
        activation_overhead_gib=round(activation_overhead_gib, 4),
        available_kv_gib=round(available_kv_gib, 4),
        kv_bytes_per_token=bytes_per_token,
        max_kv_tokens_resident=max_tokens,
        max_concurrent_seqs_at_ctx=max_seqs,
        vllm_blocks_available=blocks_avail,
    )


def assess_proxy_experiment(
    *,
    proxy_gpu_key: str,
    target_gpu_key: str,
    proxy_model: ModelSpec,
    target_model: ModelSpec,
    target_tp: int,
    claims: list[str] | tuple[str, ...],
) -> ProxyAssessmentReport:
    """Audit whether each claimed experimental finding transfers from proxy to target."""
    if proxy_gpu_key not in GPU_PROFILES:
        raise KeyError(f"Unknown proxy_gpu_key: '{proxy_gpu_key}'.")
    if target_gpu_key not in GPU_PROFILES:
        raise KeyError(f"Unknown target_gpu_key: '{target_gpu_key}'.")
    if target_tp <= 0:
        raise ValueError("target_tp must be positive.")
    if not claims:
        raise ValueError("At least one claim must be provided.")

    proxy_gpu = GPU_PROFILES[proxy_gpu_key]
    target_gpu = GPU_PROFILES[target_gpu_key]
    hw_warnings: list[str] = []

    if not proxy_gpu.supports_bf16 and target_gpu.supports_bf16:
        hw_warnings.append(
            f"BF16_UNSUPPORTED_ON_PROXY: {proxy_gpu.name} (SM {proxy_gpu.sm_version}) lacks "
            "native BF16; pass '--dtype half' in vLLM or startup will fail."
        )
    if not proxy_gpu.supports_fp8 and target_gpu.supports_fp8:
        hw_warnings.append(
            f"FP8_UNSUPPORTED_ON_PROXY: {proxy_gpu.name} (SM {proxy_gpu.sm_version}) lacks "
            f"native FP8 Tensor Cores compared to {target_gpu.name} (SM {target_gpu.sm_version})."
        )
    if not proxy_gpu.supports_flash_attn_2 and target_gpu.supports_flash_attn_2:
        hw_warnings.append(
            f"FLASH_ATTN_2_UNSUPPORTED_ON_PROXY: {proxy_gpu.name} (SM {proxy_gpu.sm_version}) "
            "requires Ampere (SM 8.0+) for FlashAttention-2; vLLM will fall back to XFormers/SDPA."
        )
    if target_model.is_moe and not proxy_model.is_moe:
        hw_warnings.append(
            f"DENSE_PROXY_FOR_MOE_TARGET: dense proxy '{proxy_model.name}' cannot exercise "
            f"sparse expert routing in '{target_model.name}'."
        )
    if target_tp > 1:
        hw_warnings.append(
            f"SINGLE_GPU_PROXY_FOR_TP{target_tp}: TP=1 proxy omits NCCL AllReduce overhead "
            f"required by TP={target_tp} on {target_gpu.interconnect}."
        )

    verdicts: list[PhenomenonVerdict] = []
    for claim in claims:
        if claim not in _PHENOMENON_REGISTRY:
            raise KeyError(f"Unknown phenomenon claim: '{claim}'.")
        status, reason, mitigation = _PHENOMENON_REGISTRY[claim]
        # Contextual override: FP8 fidelity is valid if proxy GPU actually supports native FP8 (SM >= 8.9)
        if claim == "fp8_kernel_numerical_fidelity" and proxy_gpu.supports_fp8:
            status = TransferStatus.PARTIAL_CAVEAT
            reason = (
                f"{proxy_gpu.name} (SM {proxy_gpu.sm_version}) supports native FP8 GEMM, "
                f"enabling FP8 quantisation sanity checks, though Hopper SM 9.0 WGMMA "
                "kernels on H100 still require a short target smoke run."
            )
        verdicts.append(
            PhenomenonVerdict(
                phenomenon=claim,
                status=status,
                reason=reason,
                mitigation=mitigation,
            )
        )

    all_ok = all(
        v.status in {TransferStatus.VALID_DIRECT, TransferStatus.VALID_WITH_SCALING_LAW}
        for v in verdicts
    )

    return ProxyAssessmentReport(
        proxy_gpu=proxy_gpu.name,
        target_gpu=target_gpu.name,
        proxy_model=proxy_model.name,
        target_model=target_model.name,
        proxy_ridge_point_flop_per_byte=compute_ridge_point(proxy_gpu),
        target_ridge_point_flop_per_byte=compute_ridge_point(target_gpu),
        hardware_warnings=tuple(hw_warnings),
        verdicts=tuple(verdicts),
        all_claims_transferable=all_ok,
    )
