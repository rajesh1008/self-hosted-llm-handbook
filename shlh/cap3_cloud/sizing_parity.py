"""Frameworks 4-6: Workload profiling, GPU sizing (L40S/A100/H100/H200) & quantisation parity.

All case numbers and hardware pricing assumptions are synthetic/dated planning inputs
(November-December 2026) for Tier T0 deterministic CPU verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

BYTES_PER_GB = 1_000_000_000          # Decimal gigabyte (10^9 B)
BYTES_PER_GIB = 1_073_741_824         # Binary gibibyte (2^30 B)
SECONDS_PER_MONTH = 30.0 * 24.0 * 3600.0  # 2,592,000 s (30-day planning month)
HOURS_PER_MONTH = 730.0               # Standard cloud billing month (8,760 / 12)


@dataclass(frozen=True)
class GPUSpec:
    """Data-centre GPU specification with explicit decimal GB and binary GiB memory."""

    sku: str
    vram_gb: float                    # Vendor datasheet decimal GB (or marketed capacity)
    vram_gib: float                   # Binary GiB usable VRAM ceiling
    hbm_bw_gb_s: float                # Sustained memory bandwidth in decimal GB/s
    bf16_tflops: float                # Dense BF16 Tensor Core TFLOPS (no sparsity)
    fp8_tflops: float                 # Native FP8 Tensor Core TFLOPS (0 if no native FP8)
    native_fp8: bool                  # True on Ada/Hopper (L40S/H100/H200); False on Ampere (A100)
    tdp_watts: int
    ondemand_usd_hr: float            # Synthetic planning assumption (Nov/Dec 2026 band)
    reserved_1yr_usd_hr: float        # Synthetic 1-yr committed planning assumption


GPU_CATALOGUE: dict[str, GPUSpec] = {
    "L40S-48GB": GPUSpec(
        sku="L40S-48GB",
        vram_gb=48.0,
        vram_gib=44.70,
        hbm_bw_gb_s=864.0,
        bf16_tflops=362.0,
        fp8_tflops=733.0,
        native_fp8=True,
        tdp_watts=350,
        ondemand_usd_hr=1.65,
        reserved_1yr_usd_hr=1.14,
    ),
    "A100-80GB-SXM": GPUSpec(
        sku="A100-80GB-SXM",
        vram_gb=80.0,
        vram_gib=74.51,
        hbm_bw_gb_s=2039.0,
        bf16_tflops=312.0,
        fp8_tflops=0.0,               # Ampere lacks native FP8 Tensor Cores (W8A16 dequant only)
        native_fp8=False,
        tdp_watts=400,
        ondemand_usd_hr=2.40,
        reserved_1yr_usd_hr=1.68,
    ),
    "H100-80GB-SXM": GPUSpec(
        sku="H100-80GB-SXM",
        vram_gb=80.0,
        vram_gib=74.51,
        hbm_bw_gb_s=3350.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        native_fp8=True,
        tdp_watts=700,
        ondemand_usd_hr=3.85,
        reserved_1yr_usd_hr=2.49,
    ),
    "H200-141GB-SXM": GPUSpec(
        sku="H200-141GB-SXM",
        vram_gb=141.0,
        vram_gib=131.32,
        hbm_bw_gb_s=4800.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        native_fp8=True,
        tdp_watts=700,
        ondemand_usd_hr=4.95,
        reserved_1yr_usd_hr=3.25,
    ),
}


@dataclass(frozen=True)
class ModelArchitectureSpec:
    """Transformer architecture parameters for exact weight, KV-cache and roofline sizing."""

    model_id: str
    total_params_b: float             # Total parameters in billions (10^9)
    active_params_b: float            # Active parameters per token (equals total for dense)
    num_layers: int
    global_attn_layers: int           # Layers with full-context KV cache
    sliding_window_layers: int        # Layers bounded by sliding_window_tokens
    sliding_window_tokens: int        # 0 if purely global attention
    num_kv_heads: int
    head_dim: int
    supports_vision: bool
    vision_encoder_gb_bf16: float     # Extra fixed vision tower weights in decimal GB
    licence: str
    is_osi: bool
    max_context: int


MODEL_CATALOGUE: dict[str, ModelArchitectureSpec] = {
    "gemma4-26b-a4b-vision": ModelArchitectureSpec(
        model_id="gemma4-26b-a4b-vision",
        total_params_b=26.0,
        active_params_b=4.0,          # MoE active parameters per token
        num_layers=42,
        global_attn_layers=7,
        sliding_window_layers=35,
        sliding_window_tokens=1024,
        num_kv_heads=8,
        head_dim=256,
        supports_vision=True,
        vision_encoder_gb_bf16=0.84,
        licence="Gemma-Terms-2026",
        is_osi=False,
        max_context=131_072,
    ),
    "gemma4-31b-vision": ModelArchitectureSpec(
        model_id="gemma4-31b-vision",
        total_params_b=30.7,
        active_params_b=30.7,
        num_layers=60,
        global_attn_layers=10,
        sliding_window_layers=50,
        sliding_window_tokens=1024,
        num_kv_heads=8,
        head_dim=256,
        supports_vision=True,
        vision_encoder_gb_bf16=0.90,
        licence="Apache-2.0",
        is_osi=True,
        max_context=131_072,
    ),
    "qwen3-32b-rag": ModelArchitectureSpec(
        model_id="qwen3-32b-rag",
        total_params_b=32.5,
        active_params_b=32.5,
        num_layers=64,
        global_attn_layers=64,
        sliding_window_layers=0,
        sliding_window_tokens=0,
        num_kv_heads=8,
        head_dim=128,
        supports_vision=False,
        vision_encoder_gb_bf16=0.0,
        licence="Apache-2.0",
        is_osi=True,
        max_context=131_072,
    ),
    "llama3.3-70b-rag": ModelArchitectureSpec(
        model_id="llama3.3-70b-rag",
        total_params_b=70.6,
        active_params_b=70.6,
        num_layers=80,
        global_attn_layers=80,
        sliding_window_layers=0,
        sliding_window_tokens=0,
        num_kv_heads=8,
        head_dim=128,
        supports_vision=False,
        vision_encoder_gb_bf16=0.0,
        licence="Llama-3.3-Community",
        is_osi=False,
        max_context=131_072,
    ),
}


@dataclass(frozen=True)
class QuantisationFormat:
    """Numeric precision format for weights and activations."""

    name: str                         # "BF16", "FP8", "AWQ-INT4"
    weight_bits: float                # Nominal bits per weight parameter
    group_size: int                   # 0 for per-tensor/channel; 128 for AWQ-INT4
    scale_bits_per_group: int         # Scale + zero-point metadata bits per group
    requires_native_fp8_for_compute: bool
    kv_bytes_per_elem: float          # KV cache element width (2.0 for BF16, 1.0 for FP8)

    @property
    def effective_bits_per_param(self) -> float:
        if self.group_size <= 0:
            return self.weight_bits
        return self.weight_bits + (self.scale_bits_per_group / self.group_size)

    @property
    def effective_bytes_per_param(self) -> float:
        return self.effective_bits_per_param / 8.0


QUANT_FORMATS: dict[str, QuantisationFormat] = {
    "BF16": QuantisationFormat(
        name="BF16",
        weight_bits=16.0,
        group_size=0,
        scale_bits_per_group=0,
        requires_native_fp8_for_compute=False,
        kv_bytes_per_elem=2.0,
    ),
    "FP8": QuantisationFormat(
        name="FP8",
        weight_bits=8.0,
        group_size=0,
        scale_bits_per_group=0,
        requires_native_fp8_for_compute=True,
        kv_bytes_per_elem=1.0,
    ),
    "AWQ-INT4": QuantisationFormat(
        name="AWQ-INT4",
        weight_bits=4.0,
        group_size=128,
        scale_bits_per_group=20,      # 16-bit FP16 scale + 4-bit zero-point per 128 weights
        requires_native_fp8_for_compute=False,
        kv_bytes_per_elem=2.0,
    ),
}


@dataclass(frozen=True)
class WorkloadProfile:
    """Enterprise workload specification for Reference Architectures 7-8 and contrasts."""

    workload_id: str
    ref_arch: str                     # "RefArch-7", "RefArch-8", "Contrast-LowUtil", etc.
    organisation: str
    api_tier: str                     # "mid", "frontier", "small"
    monthly_primary_calls: int
    mean_input_tokens: int
    cached_prefix_tokens: int
    prefix_cache_hit_rate: float      # Fraction 0..1
    mean_output_tokens: int
    mean_reasoning_tokens: int
    schema_retry_rate: float          # Retries due to JSON schema failure on API
    eval_replay_fraction: float       # Extra staging eval traffic fraction
    guardrail_calls_per_req: int      # Small-tier guardrail calls per request
    requires_vision: bool
    requires_guided_json: bool
    requires_citation_rag: bool
    diurnal_pmr: float                # Peak-to-mean ratio during daily business peak
    month_end_burst: float            # Surge multiplier during billing/tax close
    ttft_slo_ms: float
    tpot_slo_ms: float
    error_cost_usd: float             # Financial cost per misread field / wrong answer
    max_judgeable_golden_set: int     # Organisational labelling budget
    strict_osi_only: bool = False
    air_gapped_mandate: bool = False
    engineering_headcount: int = 45
    oncall_rota_size: int = 4


def default_workloads() -> dict[str, WorkloadProfile]:
    """Return canonical Saffron Ledger, Nilgiri Labs, and Aldermoor workload profiles."""
    return {
        "invoice_extraction": WorkloadProfile(
            workload_id="invoice_extraction",
            ref_arch="RefArch-7",
            organisation="Saffron Ledger Services",
            api_tier="mid",
            monthly_primary_calls=1_200_000,
            mean_input_tokens=1_800,          # Includes ~1,024 vision-patch tokens per page
            cached_prefix_tokens=600,
            prefix_cache_hit_rate=0.70,
            mean_output_tokens=220,
            mean_reasoning_tokens=0,
            schema_retry_rate=0.06,           # 6% schema retries eliminated by guided JSON
            eval_replay_fraction=0.0,
            guardrail_calls_per_req=0,
            requires_vision=True,
            requires_guided_json=True,
            requires_citation_rag=False,
            diurnal_pmr=2.10,
            month_end_burst=1.45,
            ttft_slo_ms=750.0,
            tpot_slo_ms=45.0,
            error_cost_usd=0.37,
            max_judgeable_golden_set=2_000,
            strict_osi_only=False,
            air_gapped_mandate=False,
            engineering_headcount=45,
        ),
        "knowledge_assistant": WorkloadProfile(
            workload_id="knowledge_assistant",
            ref_arch="RefArch-8",
            organisation="Saffron Ledger Services",
            api_tier="frontier",
            monthly_primary_calls=180_000,
            mean_input_tokens=9_000,          # System prompt + policy pack + retrieved RAG chunks
            cached_prefix_tokens=3_500,
            prefix_cache_hit_rate=0.50,
            mean_output_tokens=450,
            mean_reasoning_tokens=800,        # Reasoning tokens billed as output on API
            schema_retry_rate=0.0,
            eval_replay_fraction=0.12,        # 12% staging eval replay from case ledger
            guardrail_calls_per_req=1,        # Small-tier guardrail call per request
            requires_vision=False,
            requires_guided_json=False,
            requires_citation_rag=True,
            diurnal_pmr=2.60,
            month_end_burst=1.35,
            ttft_slo_ms=1_500.0,
            tpot_slo_ms=55.0,
            error_cost_usd=4.50,              # Planning assumption: rework cost for uncited error
            max_judgeable_golden_set=600,
            strict_osi_only=False,
            air_gapped_mandate=False,
            engineering_headcount=45,
        ),
        "email_drafting": WorkloadProfile(
            workload_id="email_drafting",
            ref_arch="Contrast-LowUtil-NO-GO",
            organisation="Saffron Ledger Services",
            api_tier="mid",
            monthly_primary_calls=90_000,
            mean_input_tokens=2_500,
            cached_prefix_tokens=800,
            prefix_cache_hit_rate=0.50,
            mean_output_tokens=350,
            mean_reasoning_tokens=0,
            schema_retry_rate=0.15,           # 15% regenerations from case ledger
            eval_replay_fraction=0.0,
            guardrail_calls_per_req=1,
            requires_vision=False,
            requires_guided_json=False,
            requires_citation_rag=False,
            diurnal_pmr=2.40,
            month_end_burst=1.20,
            ttft_slo_ms=1_000.0,
            tpot_slo_ms=50.0,
            error_cost_usd=1.20,
            max_judgeable_golden_set=500,
            strict_osi_only=False,
            air_gapped_mandate=False,
            engineering_headcount=45,
        ),
        "contract_review": WorkloadProfile(
            workload_id="contract_review",
            ref_arch="Contrast-HighRisk-NO-GO",
            organisation="Saffron Ledger Services",
            api_tier="frontier",
            monthly_primary_calls=6_000,
            mean_input_tokens=38_000,
            cached_prefix_tokens=2_000,
            prefix_cache_hit_rate=0.30,
            mean_output_tokens=2_500,
            mean_reasoning_tokens=4_000,
            schema_retry_rate=0.04,
            eval_replay_fraction=0.0,
            guardrail_calls_per_req=0,
            requires_vision=False,
            requires_guided_json=False,
            requires_citation_rag=True,
            diurnal_pmr=2.20,
            month_end_burst=1.50,
            ttft_slo_ms=4_000.0,
            tpot_slo_ms=75.0,
            error_cost_usd=400.0,             # Chapter 3 case ledger: missed clause USD 400
            max_judgeable_golden_set=300,     # Chapter 3 case ledger: 300 contracts max
            strict_osi_only=False,
            air_gapped_mandate=False,
            engineering_headcount=45,
        ),
        "nilgiri_dev_tools": WorkloadProfile(
            workload_id="nilgiri_dev_tools",
            ref_arch="Contrast-Startup-NO-GO",
            organisation="Nilgiri Labs",
            api_tier="mid",
            monthly_primary_calls=140_000,
            mean_input_tokens=3_200,
            cached_prefix_tokens=1_200,
            prefix_cache_hit_rate=0.55,
            mean_output_tokens=280,
            mean_reasoning_tokens=200,
            schema_retry_rate=0.02,
            eval_replay_fraction=0.0,
            guardrail_calls_per_req=0,
            requires_vision=False,
            requires_guided_json=False,
            requires_citation_rag=False,
            diurnal_pmr=3.10,
            month_end_burst=1.10,
            ttft_slo_ms=900.0,
            tpot_slo_ms=45.0,
            error_cost_usd=0.50,
            max_judgeable_golden_set=400,
            strict_osi_only=False,
            air_gapped_mandate=False,
            engineering_headcount=6,          # Fails 4-person on-call capacity gate (>25% staff)
            oncall_rota_size=4,
        ),
        "aldermoor_clinical_rag": WorkloadProfile(
            workload_id="aldermoor_clinical_rag",
            ref_arch="RefArch-8-AirGap",
            organisation="Aldermoor Health Data GmbH",
            api_tier="frontier",
            monthly_primary_calls=95_000,
            mean_input_tokens=12_000,
            cached_prefix_tokens=4_000,
            prefix_cache_hit_rate=0.60,
            mean_output_tokens=500,
            mean_reasoning_tokens=400,
            schema_retry_rate=0.0,
            eval_replay_fraction=0.05,
            guardrail_calls_per_req=0,
            requires_vision=False,
            requires_guided_json=False,
            requires_citation_rag=True,
            diurnal_pmr=2.50,
            month_end_burst=1.20,
            ttft_slo_ms=2_000.0,
            tpot_slo_ms=60.0,
            error_cost_usd=35.0,
            max_judgeable_golden_set=800,
            strict_osi_only=True,             # Aldermoor strict OSI-only rule in air gap
            air_gapped_mandate=True,
            engineering_headcount=24,
        ),
    }


def required_golden_set_size(
    monthly_savings_usd: float,
    monthly_calls: int,
    error_cost_usd: float,
    discordant_rate: float = 0.04,
    alpha: float = 0.05,
    power: float = 0.80,
    min_delta_cap: float = 0.015,
) -> dict[str, Any]:
    """Compute economic quality-degradation ceiling g* and paired non-inferiority sample size.

    The maximum tolerable increase in error rate before quality losses wipe out cost savings is:
        g* = (monthly_savings_usd / monthly_calls) / error_cost_usd
    We cap the operational non-inferiority margin at min(g*, min_delta_cap) so even huge
    cost savings never authorise sloppy quality regressions.
    For a paired binary non-inferiority test (McNemar normal approximation) with discordant
    pair probability p_d = P(baseline!=candidate), one-sided alpha and target power:
        n = ceil( ((z_{1-alpha} + z_{power})^2 * p_d) / delta^2 )
    """
    if monthly_calls <= 0 or error_cost_usd <= 0:
        raise ValueError("monthly_calls and error_cost_usd must be positive")
    if not (0.0 < discordant_rate <= 1.0):
        raise ValueError("discordant_rate must lie in (0, 1]")

    z_alpha = 1.6448536 if math.isclose(alpha, 0.05, rel_tol=1e-2) else 1.9599640
    z_power = 0.8416212 if math.isclose(power, 0.80, rel_tol=1e-2) else 1.2815516

    saving_per_call = max(monthly_savings_usd, 0.0) / monthly_calls
    g_star = saving_per_call / error_cost_usd
    effective_margin = min(g_star, min_delta_cap) if g_star > 0 else 0.0

    if effective_margin <= 1e-9:
        required_n = 10**9
    else:
        required_n = math.ceil(((z_alpha + z_power) ** 2 * discordant_rate) / (effective_margin**2))

    return {
        "saving_per_call_usd": round(saving_per_call, 6),
        "g_star_pct_pts": round(g_star * 100.0, 4),
        "effective_margin_pct_pts": round(effective_margin * 100.0, 4),
        "discordant_rate": discordant_rate,
        "required_paired_samples": required_n,
    }


def model_weight_bytes(model: ModelArchitectureSpec, quant: QuantisationFormat) -> dict[str, float]:
    """Exact model weight memory in raw bytes, decimal GB, and binary GiB."""
    backbone_bytes = model.total_params_b * 1e9 * quant.effective_bytes_per_param
    # Vision encoder is kept in BF16/FP16 to preserve OCR/table-cell fidelity
    vision_bytes = model.vision_encoder_gb_bf16 * BYTES_PER_GB if model.supports_vision else 0.0
    total_bytes = backbone_bytes + vision_bytes
    return {
        "total_bytes": total_bytes,
        "decimal_gb": total_bytes / BYTES_PER_GB,
        "binary_gib": total_bytes / BYTES_PER_GIB,
    }


def kv_cache_bytes_per_sequence(
    model: ModelArchitectureSpec,
    context_tokens: int,
    kv_bytes_per_elem: float,
) -> dict[str, float]:
    """Compute exact KV cache footprint for one sequence of length context_tokens.

    Formula:
        KV_global  = 2 * L_global  * n_kv * d_head * context_tokens * b_kv
        KV_sliding = 2 * L_sliding * n_kv * d_head * min(context_tokens, W) * b_kv
    Factor 2 accounts for both K and V tensors.
    """
    if context_tokens <= 0:
        raise ValueError("context_tokens must be positive")
    per_layer_per_token = 2.0 * model.num_kv_heads * model.head_dim * kv_bytes_per_elem
    global_bytes = model.global_attn_layers * per_layer_per_token * context_tokens
    eff_sliding_tokens = min(context_tokens, model.sliding_window_tokens) if model.sliding_window_tokens > 0 else 0
    sliding_bytes = model.sliding_window_layers * per_layer_per_token * eff_sliding_tokens
    total_bytes = global_bytes + sliding_bytes
    return {
        "total_bytes": total_bytes,
        "decimal_gb": total_bytes / BYTES_PER_GB,
        "binary_gib": total_bytes / BYTES_PER_GIB,
        "global_bytes_per_token": model.global_attn_layers * per_layer_per_token,
    }


@dataclass(frozen=True)
class SizingResult:
    """Complete hardware sizing output for one (workload, model, quant, GPU, TP) tuple."""

    workload_id: str
    model_id: str
    quant_name: str
    gpu_sku: str
    tp_size: int
    fits: bool
    fit_reason: str
    weights_gb: float
    weights_gib: float
    weights_per_gpu_gib: float
    usable_vram_per_gpu_gib: float
    kv_pool_total_gib: float
    kv_per_seq_gib: float
    max_concurrent_seqs: int
    prefill_tok_s_per_replica: float
    decode_tok_s_per_replica_at_batch16: float
    mean_rps: float
    peak_diurnal_rps: float
    month_end_peak_rps: float
    replica_capacity_rps: float
    min_active_replicas_peak: int
    ha_replicas: int                  # N+1 high availability replica count
    total_gpus_ha: int
    avg_utilisation_pct: float
    peak_utilisation_pct: float
    monthly_gpu_reserved_usd: float
    monthly_gpu_ondemand_usd: float


def size_gpu_deployment(
    workload: WorkloadProfile,
    model: ModelArchitectureSpec,
    quant: QuantisationFormat,
    gpu: GPUSpec,
    tp_size: int = 1,
    gpu_memory_utilization: float = 0.90,
    activation_overhead_gib: float = 3.2,
    mfu_prefill: float = 0.48,
    mbu_decode: float = 0.62,
    design_context_tokens: int | None = None,
    enable_prefix_caching: bool = True,
    guided_json_eliminates_retries: bool = True,
    ha_extra_replicas: int = 1,
) -> SizingResult:
    """Size VRAM, KV pool, roofline prefill/decode rates, replica count, and HA GPU cost."""
    if tp_size < 1:
        raise ValueError("tp_size must be >= 1")
    if not (0.50 <= gpu_memory_utilization <= 0.96):
        raise ValueError("gpu_memory_utilization must lie in [0.50, 0.96]")

    # Modality and licence feasibility checks
    if workload.requires_vision and not model.supports_vision:
        return SizingResult(
            workload_id=workload.workload_id, model_id=model.model_id,
            quant_name=quant.name, gpu_sku=gpu.sku, tp_size=tp_size,
            fits=False, fit_reason="MODEL_LACKS_VISION_MODALITY",
            weights_gb=0.0, weights_gib=0.0, weights_per_gpu_gib=0.0,
            usable_vram_per_gpu_gib=0.0, kv_pool_total_gib=0.0, kv_per_seq_gib=0.0,
            max_concurrent_seqs=0, prefill_tok_s_per_replica=0.0,
            decode_tok_s_per_replica_at_batch16=0.0, mean_rps=0.0,
            peak_diurnal_rps=0.0, month_end_peak_rps=0.0, replica_capacity_rps=0.0,
            min_active_replicas_peak=0, ha_replicas=0, total_gpus_ha=0,
            avg_utilisation_pct=0.0, peak_utilisation_pct=0.0,
            monthly_gpu_reserved_usd=0.0, monthly_gpu_ondemand_usd=0.0,
        )

    w_mem = model_weight_bytes(model, quant)
    weights_per_gpu_gib = w_mem["binary_gib"] / tp_size
    usable_vram_per_gpu_gib = gpu.vram_gib * gpu_memory_utilization
    kv_pool_per_gpu_gib = usable_vram_per_gpu_gib - weights_per_gpu_gib - activation_overhead_gib
    kv_pool_total_gib = max(0.0, kv_pool_per_gpu_gib * tp_size)

    # Effective context per sequence (input + output + reasoning)
    ctx = design_context_tokens or (
        workload.mean_input_tokens + workload.mean_output_tokens + workload.mean_reasoning_tokens
    )
    # KV cache uses FP8 only when GPU supports native FP8 and quant is FP8
    kv_elem_bytes = quant.kv_bytes_per_elem if (quant.name == "FP8" and gpu.native_fp8) else 2.0
    kv_seq = kv_cache_bytes_per_sequence(model, ctx, kv_elem_bytes)
    kv_per_seq_gib = kv_seq["binary_gib"]
    max_seqs = int(kv_pool_total_gib // kv_per_seq_gib) if (kv_pool_total_gib > 0 and kv_per_seq_gib > 0) else 0

    if kv_pool_per_gpu_gib <= 0.5 or max_seqs < 4:
        return SizingResult(
            workload_id=workload.workload_id, model_id=model.model_id,
            quant_name=quant.name, gpu_sku=gpu.sku, tp_size=tp_size,
            fits=False,
            fit_reason=f"INSUFFICIENT_KV_HEADROOM (kv_pool={kv_pool_total_gib:.2f} GiB, max_seqs={max_seqs})",
            weights_gb=round(w_mem["decimal_gb"], 3),
            weights_gib=round(w_mem["binary_gib"], 3),
            weights_per_gpu_gib=round(weights_per_gpu_gib, 3),
            usable_vram_per_gpu_gib=round(usable_vram_per_gpu_gib, 3),
            kv_pool_total_gib=round(kv_pool_total_gib, 3),
            kv_per_seq_gib=round(kv_per_seq_gib, 4),
            max_concurrent_seqs=max_seqs,
            prefill_tok_s_per_replica=0.0,
            decode_tok_s_per_replica_at_batch16=0.0,
            mean_rps=0.0, peak_diurnal_rps=0.0, month_end_peak_rps=0.0,
            replica_capacity_rps=0.0, min_active_replicas_peak=0, ha_replicas=0,
            total_gpus_ha=0, avg_utilisation_pct=0.0, peak_utilisation_pct=0.0,
            monthly_gpu_reserved_usd=0.0, monthly_gpu_ondemand_usd=0.0,
        )

    # Roofline prefill throughput (compute-bound): 2 * P_active FLOPs per token
    # TP communication efficiency factor: 1.0 for TP=1, 0.90 for TP=2, 0.84 for TP=4
    tp_eff = 1.0 if tp_size == 1 else (0.90 if tp_size == 2 else 0.84)
    if quant.name == "FP8" and gpu.native_fp8:
        peak_tflops = gpu.fp8_tflops
    elif quant.name == "AWQ-INT4":
        # W4A16 Marlin dequantisation executes GEMM in BF16 with ~0.88 compute efficiency
        peak_tflops = gpu.bf16_tflops * 0.88
    else:
        peak_tflops = gpu.bf16_tflops

    flops_per_token = 2.0 * model.active_params_b * 1e9
    prefill_tok_s = (peak_tflops * 1e12 * tp_size * tp_eff * mfu_prefill) / flops_per_token

    # Roofline decode throughput (memory-bandwidth bound) at reference batch B=16
    # Active weight bytes read once per step for all B sequences + B * KV_seq bytes
    ref_batch = min(16, max_seqs)
    active_weight_bytes = model.active_params_b * 1e9 * quant.effective_bytes_per_param
    kv_read_bytes = ref_batch * kv_seq["total_bytes"]
    effective_bw_bytes_s = gpu.hbm_bw_gb_s * 1e9 * tp_size * tp_eff * mbu_decode
    step_time_s = (active_weight_bytes + kv_read_bytes) / effective_bw_bytes_s
    # Compute floor for decode step (matters at large batches or small MoE active params)
    compute_step_s = (ref_batch * flops_per_token) / (peak_tflops * 1e12 * tp_size * tp_eff * mfu_prefill)
    step_time_s = max(step_time_s, compute_step_s)
    decode_tok_s_total = ref_batch / step_time_s

    # Traffic arithmetic (monthly calls -> RPS)
    retry_factor = 1.0 if (workload.requires_guided_json and guided_json_eliminates_retries) else (1.0 + workload.schema_retry_rate)
    total_monthly_reqs = workload.monthly_primary_calls * retry_factor * (1.0 + workload.eval_replay_fraction)
    mean_rps = total_monthly_reqs / SECONDS_PER_MONTH
    peak_diurnal_rps = mean_rps * workload.diurnal_pmr
    month_end_peak_rps = peak_diurnal_rps * workload.month_end_burst

    # Effective uncached prefill tokens per request
    cached_tokens = (
        workload.cached_prefix_tokens * workload.prefix_cache_hit_rate
        if enable_prefix_caching
        else 0.0
    )
    uncached_prefill_tokens = max(64.0, workload.mean_input_tokens - cached_tokens)
    total_output_tokens = float(workload.mean_output_tokens + workload.mean_reasoning_tokens)

    # Replica sustainable request rate (RPS) combining prefill + decode GPU-seconds per request
    gpu_s_prefill_per_req = uncached_prefill_tokens / prefill_tok_s
    gpu_s_decode_per_req = total_output_tokens / decode_tok_s_total
    # Leave 18% headroom for queueing stability (rho <= 0.82 avoids M/G/1 tail explosion)
    replica_capacity_rps = 0.82 / (gpu_s_prefill_per_req + gpu_s_decode_per_req)

    # Concurrency bound check: Little's Law L = lambda * W_req <= max_seqs
    # Approximate request residence time at design batch ~ prefill + output/(decode_per_seq)
    decode_per_seq_tok_s = decode_tok_s_total / ref_batch
    est_residence_s = (uncached_prefill_tokens / prefill_tok_s) + (total_output_tokens / decode_per_seq_tok_s)
    kv_cap_rps = (0.85 * max_seqs) / max(est_residence_s, 0.05)
    replica_capacity_rps = min(replica_capacity_rps, kv_cap_rps)

    min_active_peak = max(1, math.ceil(peak_diurnal_rps / replica_capacity_rps))
    ha_replicas = min_active_peak + ha_extra_replicas
    total_gpus_ha = ha_replicas * tp_size

    avg_util_pct = (mean_rps / (ha_replicas * replica_capacity_rps)) * 100.0
    peak_util_pct = (peak_diurnal_rps / (ha_replicas * replica_capacity_rps)) * 100.0

    monthly_reserved = total_gpus_ha * gpu.reserved_1yr_usd_hr * HOURS_PER_MONTH
    monthly_ondemand = total_gpus_ha * gpu.ondemand_usd_hr * HOURS_PER_MONTH

    fit_note = "OK_NATIVE_FP8" if (quant.name == "FP8" and gpu.native_fp8) else (
        "OK_W8A16_FALLBACK_NO_NATIVE_FP8" if (quant.name == "FP8" and not gpu.native_fp8) else "OK"
    )

    return SizingResult(
        workload_id=workload.workload_id,
        model_id=model.model_id,
        quant_name=quant.name,
        gpu_sku=gpu.sku,
        tp_size=tp_size,
        fits=True,
        fit_reason=fit_note,
        weights_gb=round(w_mem["decimal_gb"], 3),
        weights_gib=round(w_mem["binary_gib"], 3),
        weights_per_gpu_gib=round(weights_per_gpu_gib, 3),
        usable_vram_per_gpu_gib=round(usable_vram_per_gpu_gib, 3),
        kv_pool_total_gib=round(kv_pool_total_gib, 3),
        kv_per_seq_gib=round(kv_per_seq_gib, 4),
        max_concurrent_seqs=max_seqs,
        prefill_tok_s_per_replica=round(prefill_tok_s, 1),
        decode_tok_s_per_replica_at_batch16=round(decode_tok_s_total, 1),
        mean_rps=round(mean_rps, 4),
        peak_diurnal_rps=round(peak_diurnal_rps, 4),
        month_end_peak_rps=round(month_end_peak_rps, 4),
        replica_capacity_rps=round(replica_capacity_rps, 4),
        min_active_replicas_peak=min_active_peak,
        ha_replicas=ha_replicas,
        total_gpus_ha=total_gpus_ha,
        avg_utilisation_pct=round(avg_util_pct, 2),
        peak_utilisation_pct=round(peak_util_pct, 2),
        monthly_gpu_reserved_usd=round(monthly_reserved, 2),
        monthly_gpu_ondemand_usd=round(monthly_ondemand, 2),
    )


@dataclass(frozen=True)
class QuantisationParityInput:
    """Paired golden-set evaluation counts comparing candidate quantisation vs baseline."""

    workload_id: str
    model_id: str
    quant_name: str
    n_samples: int
    both_pass: int                    # n11: baseline pass, candidate pass
    baseline_only_pass: int           # n10: baseline pass, candidate fail (regressions)
    candidate_only_pass: int          # n01: baseline fail, candidate pass (improvements)
    both_fail: int                    # n00: both fail
    mean_kld: float                   # Mean next-token KL divergence vs BF16 reference
    json_schema_valid_rate: float     # Structured output validity (Ref Arch 7)
    citation_precision: float         # Grounded citation precision (Ref Arch 8; 1.0 if N/A)
    non_inferiority_margin: float     # Maximum acceptable accuracy drop (e.g. 0.010 = 1.0 pp)
    max_kld_threshold: float = 0.030
    min_schema_valid_rate: float = 0.995
    min_citation_precision: float = 0.950


def evaluate_quantisation_parity(inp: QuantisationParityInput) -> dict[str, Any]:
    """Perform paired non-inferiority test (McNemar / Wald paired CI) + KLD & domain gates."""
    total = inp.both_pass + inp.baseline_only_pass + inp.candidate_only_pass + inp.both_fail
    if total != inp.n_samples or inp.n_samples <= 0:
        raise ValueError(f"Contingency table sum {total} != n_samples {inp.n_samples}")

    p_base = (inp.both_pass + inp.baseline_only_pass) / inp.n_samples
    p_cand = (inp.both_pass + inp.candidate_only_pass) / inp.n_samples
    delta = p_cand - p_base           # Negative means candidate is worse than baseline

    # Paired variance of (p_cand - p_base) = (p10 + p01 - (p01 - p10)^2) / n
    p10 = inp.baseline_only_pass / inp.n_samples
    p01 = inp.candidate_only_pass / inp.n_samples
    var_delta = max(0.0, (p10 + p01 - (p01 - p10) ** 2) / inp.n_samples)
    se_delta = math.sqrt(var_delta)

    # One-sided 95% lower confidence bound (z = 1.6448536) for non-inferiority
    z_95 = 1.6448536
    lower_bound_95 = delta - z_95 * se_delta
    upper_bound_95 = delta + z_95 * se_delta

    # Continuity-corrected McNemar chi-square statistic
    b_plus_c = inp.baseline_only_pass + inp.candidate_only_pass
    if b_plus_c > 0:
        mcnemar_chi2 = (max(0.0, abs(inp.baseline_only_pass - inp.candidate_only_pass) - 1.0) ** 2) / b_plus_c
    else:
        mcnemar_chi2 = 0.0

    non_inferior = lower_bound_95 >= -inp.non_inferiority_margin
    kld_pass = inp.mean_kld <= inp.max_kld_threshold
    schema_pass = inp.json_schema_valid_rate >= inp.min_schema_valid_rate
    citation_pass = inp.citation_precision >= inp.min_citation_precision
    overall_pass = non_inferior and kld_pass and schema_pass and citation_pass

    reasons: list[str] = []
    if not non_inferior:
        reasons.append(
            f"NON_INFERIORITY_FAIL (95% LCB {lower_bound_95 * 100:.2f} pp < -{inp.non_inferiority_margin * 100:.2f} pp)"
        )
    if not kld_pass:
        reasons.append(f"KLD_EXCEEDS_LIMIT ({inp.mean_kld:.4f} > {inp.max_kld_threshold:.4f})")
    if not schema_pass:
        reasons.append(f"SCHEMA_VALIDITY_BELOW_GATE ({inp.json_schema_valid_rate:.4f} < {inp.min_schema_valid_rate:.4f})")
    if not citation_pass:
        reasons.append(f"CITATION_PRECISION_BELOW_GATE ({inp.citation_precision:.4f} < {inp.min_citation_precision:.4f})")

    return {
        "workload_id": inp.workload_id,
        "model_id": inp.model_id,
        "quant_name": inp.quant_name,
        "n_samples": inp.n_samples,
        "baseline_accuracy_pct": round(p_base * 100.0, 3),
        "candidate_accuracy_pct": round(p_cand * 100.0, 3),
        "delta_pct_pts": round(delta * 100.0, 3),
        "se_pct_pts": round(se_delta * 100.0, 3),
        "ci95_lower_pct_pts": round(lower_bound_95 * 100.0, 3),
        "ci95_upper_pct_pts": round(upper_bound_95 * 100.0, 3),
        "non_inferiority_margin_pct_pts": round(inp.non_inferiority_margin * 100.0, 3),
        "mcnemar_chi2": round(mcnemar_chi2, 3),
        "mean_kld": inp.mean_kld,
        "json_schema_valid_rate": inp.json_schema_valid_rate,
        "citation_precision": inp.citation_precision,
        "passed": overall_pass,
        "failure_reasons": reasons,
    }
