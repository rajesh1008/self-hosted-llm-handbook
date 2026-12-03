"""Candidate catalog, hardware targets and workload specs for Unit 31.

All fictional case entities (Saffron Ledger Services, Nilgiri Labs, Aldermoor
Health Data GmbH), golden-set observations and planning assumptions are
synthetic teaching fixtures aligned with ``00-plan/case-ledger.md`` and
``04-code/runs/ch05/tracker.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class HardwareTarget:
    """Physical accelerator or unified-memory deployment target.

    Decimal GB (10^9 B) and binary GiB (2^30 B) are kept explicit so memory
    arithmetic never conflates vendor datasheet units with OS/CUDA allocations.
    """

    target_id: str
    label: str
    num_devices: int
    memory_per_device_gb: float  # Decimal GB (10^9 bytes)
    usable_memory_fraction: float  # Fraction left after OS/CUDA/runtime reserve
    peak_fp8_tflops_per_device: float
    hbm_bandwidth_gb_s_per_device: float
    hourly_cost_usd_total: float  # Dedicated node/host hourly rate (amortised)
    effective_compute_efficiency: float = 0.50  # Sustained vs datasheet peak
    effective_bw_efficiency: float = 0.65  # Sustained decode HBM bandwidth fraction
    is_unified_memory: bool = False
    is_air_gapped: bool = False
    serverless_input_usd_per_mtok: Optional[float] = None
    serverless_output_usd_per_mtok: Optional[float] = None

    @property
    def total_memory_gb(self) -> float:
        return self.num_devices * self.memory_per_device_gb

    @property
    def total_memory_gib(self) -> float:
        return (self.total_memory_gb * 1e9) / (1024**3)

    @property
    def usable_memory_gb(self) -> float:
        return self.total_memory_gb * self.usable_memory_fraction

    @property
    def usable_memory_gib(self) -> float:
        return (self.usable_memory_gb * 1e9) / (1024**3)


@dataclass(frozen=True)
class CandidateModel:
    """An open-weight candidate model evaluated by the 5-stage funnel."""

    model_id: str
    family: str
    publisher: str
    origin_country: str  # ISO-3166 alpha-2: US, CN, FR, IN, CA
    licence_name: str
    is_osi: bool
    allows_commercial: bool
    allows_external_api: bool  # ERP API / client-facing MaaS without extra review
    requires_counsel_review: bool
    has_revenue_or_mau_cap: bool
    airgap_license_mirrored: bool  # Aldermoor Ch6 manifest requirement
    has_16bit_weights_available: bool  # Needed for in-gap quantisation (Ch12/13)
    arch: str  # "dense", "moe", "hybrid-moe"
    total_params_b: float
    active_params_b: float
    max_context: int
    modalities: Tuple[str, ...]  # e.g. ("text", "image")
    supports_structured_json: bool
    supports_tool_calling: bool
    supported_engines: Tuple[str, ...]  # e.g. ("vllm", "sglang", "llamacpp", "mlx")
    kv_bytes_per_token_bf16: int  # Exact KV cache bytes/tok at BF16 (GQA/MLA)
    sliding_window_fixed_gb: float = 0.0  # Fixed SWA cache component if hybrid
    preferred_quant: str = "fp8"  # "bf16", "fp8", "mxfp4", "q4_k_m"
    fertility_ratio_en_in: float = 1.0  # k vs baseline incumbent tokenizer
    release_date: str = "2026-09-01"
    # Operational readiness metadata (Stage 5)
    weights_sha256_pinned: bool = True
    tokenizer_pinned: bool = True
    profile_lint_passed: bool = True
    standby_exit_days: int = 4
    shadow_divergence_pct: float = 1.2


@dataclass(frozen=True)
class GoldenEvalObservation:
    """Synthetic Tier T0 golden-set evaluation result for (workload, model)."""

    model_id: str
    workload_id: str
    golden_n: int
    pass_count: int
    severe_failure_count: int
    mean_reasoning_tokens: int
    retry_rate: float
    measured_fertility_k: float
    shadow_verified: bool = True


@dataclass(frozen=True)
class WorkloadSpec:
    """Complete selection contract integrating Frameworks 2, 3, 4, 5, 6, 7 & 11."""

    workload_id: str
    organisation: str
    title: str
    hardware: HardwareTarget
    # Stage 1: Licence, origin & sovereignty
    require_osi_only: bool
    require_commercial: bool
    require_external_api_rights: bool
    allow_counsel_reviewed_custom: bool
    disallowed_origins: Tuple[str, ...]
    require_airgap_license_mirror: bool
    require_16bit_source_weights: bool
    # Stage 2: Technical capability & engine
    required_modalities: Tuple[str, ...]
    min_context_tokens: int
    require_structured_json: bool
    require_tool_calling: bool
    required_engines: Tuple[str, ...]  # Candidate must support at least one
    # Stage 3: Memory & latency envelope
    typical_prompt_tokens: int
    cached_prefix_tokens: int
    cache_hit_rate: float
    typical_output_tokens: int
    typical_reasoning_tokens: int
    target_concurrency: int
    max_ttft_ms: float
    max_p95_e2e_ms: float
    latency_knee_rho: float  # rho_max (0.78 interactive, 0.88 batch)
    # Stage 4: Quality, severe-failure veto & economics
    monthly_primary_calls: int
    golden_n: int
    min_quality_rate: float  # Hard point-estimate floor
    min_wilson_lower_bound: float  # Hard 95% Wilson CI lower bound
    max_severe_failure_rate: float  # Non-compensatory veto threshold
    error_cost_usd: float  # Downstream remediation cost per wrong answer
    target_gpu_utilisation: float  # Operating utilisation u for dedicated cost
    baseline_api_cost_per_call_usd: float
    baseline_api_quality: float
    # Optional / defaulted overrides
    kv_precision_bytes: float = 2.0  # 2.0 for BF16 KV, 1.0 for FP8 KV
    quant_override: Optional[str] = None  # Force e.g. "mxfp4" on box/airgap
    use_serverless_pricing: bool = False
    # Stage 5: Operational readiness
    max_exit_days: int = 30
    max_shadow_divergence_pct: float = 3.0
    shortlist_size: int = 3
    evals: Dict[str, GoldenEvalObservation] = field(default_factory=dict)


def get_hardware_targets() -> Dict[str, HardwareTarget]:
    """Return canonical hardware profiles matching Chapters 5, 8, 9 and 28."""
    return {
        "saffron_h100_1x": HardwareTarget(
            target_id="saffron_h100_1x",
            label="Saffron 1x H100 80 GB SXM (dedicated)",
            num_devices=1,
            memory_per_device_gb=80.0,
            usable_memory_fraction=0.90,  # 72.0 GB usable after CUDA/runtime
            peak_fp8_tflops_per_device=1979.0,
            hbm_bandwidth_gb_s_per_device=3350.0,
            hourly_cost_usd_total=2.85,
            effective_compute_efficiency=0.45,
            effective_bw_efficiency=0.62,
            is_unified_memory=False,
            is_air_gapped=False,
            serverless_input_usd_per_mtok=0.15,
            serverless_output_usd_per_mtok=0.60,
        ),
        "saffron_h100_2x": HardwareTarget(
            target_id="saffron_h100_2x",
            label="Saffron 2x H100 80 GB SXM (TP=2)",
            num_devices=2,
            memory_per_device_gb=80.0,
            usable_memory_fraction=0.88,  # 140.8 GB usable across 2 GPUs
            peak_fp8_tflops_per_device=1979.0,
            hbm_bandwidth_gb_s_per_device=3350.0,
            hourly_cost_usd_total=5.70,
            effective_compute_efficiency=0.42,
            effective_bw_efficiency=0.58,
            is_unified_memory=False,
            is_air_gapped=False,
            serverless_input_usd_per_mtok=0.15,
            serverless_output_usd_per_mtok=0.60,
        ),
        "nilgiri_box_128gb": HardwareTarget(
            target_id="nilgiri_box_128gb",
            label="Nilgiri Desk-Side 128 GB Unified Memory Box",
            num_devices=1,
            memory_per_device_gb=128.0,
            usable_memory_fraction=0.75,  # 96.0 GB usable (Ch5 case ledger)
            peak_fp8_tflops_per_device=160.0,
            hbm_bandwidth_gb_s_per_device=546.0,
            hourly_cost_usd_total=0.28,  # Amortised 36-mo capex + power
            effective_compute_efficiency=0.48,
            effective_bw_efficiency=0.72,
            is_unified_memory=True,
            is_air_gapped=False,
        ),
        "aldermoor_h100_8x": HardwareTarget(
            target_id="aldermoor_h100_8x",
            label="Aldermoor Air-Gapped 8x H100 80 GB Node",
            num_devices=8,
            memory_per_device_gb=80.0,
            usable_memory_fraction=0.90,  # 576.0 GB usable across node
            peak_fp8_tflops_per_device=1979.0,
            hbm_bandwidth_gb_s_per_device=3350.0,
            hourly_cost_usd_total=24.00,  # Air-gapped amortised node + ops
            effective_compute_efficiency=0.44,
            effective_bw_efficiency=0.60,
            is_unified_memory=False,
            is_air_gapped=True,
        ),
    }


def build_candidate_catalog() -> List[CandidateModel]:
    """Build the 32-model open-weight candidate pool across all major families.

    Includes all 14 models from the Ch5 tracker snapshot (updated with Ch6
    licence-refresh statuses) plus 18 broader open-weight candidates covering
    Llama, Qwen, DeepSeek, Mistral, Gemma, Phi, gpt-oss, Granite and Command.
    """
    return [
        # --- Core 14 from Ch5 tracker / Ch6 licence refresh ---
        CandidateModel(
            model_id="gpt-oss-120b",
            family="gpt-oss",
            publisher="OpenAI",
            origin_country="US",
            licence_name="Apache-2.0 + usage policy",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=117.0,
            active_params_b=5.1,
            max_context=131_072,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "ollama"),
            kv_bytes_per_token_bf16=36_864,
            preferred_quant="mxfp4",
            fertility_ratio_en_in=1.00,
            release_date="2025-08-05",
            standby_exit_days=4,
            shadow_divergence_pct=1.1,
        ),
        CandidateModel(
            model_id="gpt-oss-20b",
            family="gpt-oss",
            publisher="OpenAI",
            origin_country="US",
            licence_name="Apache-2.0 + usage policy",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=21.0,
            active_params_b=3.6,
            max_context=131_072,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=24_576,
            preferred_quant="mxfp4",
            fertility_ratio_en_in=1.00,
            release_date="2025-08-05",
            standby_exit_days=4,
            shadow_divergence_pct=1.4,
        ),
        CandidateModel(
            model_id="gemma-4-31b",
            family="gemma",
            publisher="Google",
            origin_country="US",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=30.7,
            active_params_b=30.7,
            max_context=262_144,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=40_960,
            sliding_window_fixed_gb=0.839,
            preferred_quant="fp8",
            fertility_ratio_en_in=0.96,
            release_date="2026-09-17",
            standby_exit_days=4,
            shadow_divergence_pct=0.9,
        ),
        CandidateModel(
            model_id="gemma-4-26b-a4b",
            family="gemma",
            publisher="Google",
            origin_country="US",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=25.2,
            active_params_b=3.8,
            max_context=262_144,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=16_384,  # 5:1 hybrid local-SWA / global layers
            sliding_window_fixed_gb=0.640,
            preferred_quant="fp8",
            fertility_ratio_en_in=0.96,
            release_date="2026-09-17",
            standby_exit_days=4,
            shadow_divergence_pct=1.3,
        ),
        CandidateModel(
            model_id="gemma-4-e4b",
            family="gemma",
            publisher="Google",
            origin_country="US",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=8.0,
            active_params_b=4.5,
            max_context=131_072,
            modalities=("text", "image", "audio"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=20_480,
            preferred_quant="fp8",
            fertility_ratio_en_in=0.96,
            release_date="2026-09-17",
            standby_exit_days=4,
            shadow_divergence_pct=2.2,
        ),
        CandidateModel(
            model_id="qwen3.5-397b-a17b",
            family="qwen",
            publisher="Alibaba (Qwen)",
            origin_country="CN",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,  # Pending mirror in Ch6 case ledger
            has_16bit_weights_available=True,
            arch="hybrid-moe",
            total_params_b=397.0,
            active_params_b=17.0,
            max_context=262_144,
            modalities=("text", "image", "video"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang"),
            kv_bytes_per_token_bf16=65_536,
            preferred_quant="mxfp4",
            fertility_ratio_en_in=1.18,
            release_date="2026-02-17",
            standby_exit_days=8,
            shadow_divergence_pct=1.0,
        ),
        CandidateModel(
            model_id="qwen3.6-35b-a3b",
            family="qwen",
            publisher="Alibaba (Qwen)",
            origin_country="CN",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,  # Pending mirror in Ch6 case ledger
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=35.0,
            active_params_b=3.0,
            max_context=262_144,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=32_768,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.16,
            release_date="2026-04-10",
            standby_exit_days=4,
            shadow_divergence_pct=1.2,
        ),
        CandidateModel(
            model_id="qwen3.8-27b",
            family="qwen",
            publisher="Alibaba (Qwen)",
            origin_country="CN",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,  # Pending mirror in Ch6 case ledger
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=27.0,
            active_params_b=27.0,
            max_context=131_072,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx"),
            kv_bytes_per_token_bf16=49_152,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.15,
            release_date="2026-08-14",
            standby_exit_days=4,
            shadow_divergence_pct=1.1,
        ),
        CandidateModel(
            model_id="deepseek-v4-pro",
            family="deepseek",
            publisher="DeepSeek",
            origin_country="CN",
            licence_name="MIT",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=1600.0,
            active_params_b=49.0,
            max_context=1_048_576,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang"),
            kv_bytes_per_token_bf16=28_672,  # MLA compressed KV
            preferred_quant="mxfp4",
            fertility_ratio_en_in=1.22,
            release_date="2026-04-24",
            standby_exit_days=14,
            shadow_divergence_pct=0.8,
        ),
        CandidateModel(
            model_id="deepseek-v4-flash",
            family="deepseek",
            publisher="DeepSeek",
            origin_country="CN",
            licence_name="MIT",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,  # Pending mirror in Ch6 case ledger
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=284.0,
            active_params_b=13.0,
            max_context=1_048_576,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang"),
            kv_bytes_per_token_bf16=24_576,  # MLA compressed KV
            preferred_quant="mxfp4",
            fertility_ratio_en_in=1.20,
            release_date="2026-04-24",
            standby_exit_days=6,
            shadow_divergence_pct=1.1,
        ),
        CandidateModel(
            model_id="kimi-k3",
            family="kimi",
            publisher="Moonshot AI",
            origin_country="CN",
            licence_name="Kimi K3 License (custom)",
            is_osi=False,
            allows_commercial=True,
            allows_external_api=False,  # Blocks ERP API & Nilgiri MaaS
            requires_counsel_review=True,
            has_revenue_or_mau_cap=True,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=2800.0,
            active_params_b=104.0,
            max_context=1_048_576,
            modalities=("text", "image", "video"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang"),
            kv_bytes_per_token_bf16=32_768,
            preferred_quant="mxfp4",
            fertility_ratio_en_in=1.25,
            release_date="2026-09-11",
            standby_exit_days=14,
            shadow_divergence_pct=1.0,
        ),
        CandidateModel(
            model_id="mistral-large-4",
            family="mistral",
            publisher="Mistral AI",
            origin_country="FR",
            licence_name="Mistral Ecosystem Open-Weight (modified MIT)",
            is_osi=False,
            allows_commercial=True,
            allows_external_api=False,  # Blocks ERP API (Ch6)
            requires_counsel_review=True,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=944.0,  # ~531 GB at MXFP4 => ~44.8 GB headroom on 8xH100
            active_params_b=42.0,
            max_context=262_144,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang"),
            kv_bytes_per_token_bf16=65_536,
            preferred_quant="mxfp4",
            fertility_ratio_en_in=1.08,
            release_date="2026-11-05",
            standby_exit_days=7,
            shadow_divergence_pct=1.0,
        ),
        CandidateModel(
            model_id="nemotron-3-super",
            family="nemotron",
            publisher="NVIDIA",
            origin_country="US",
            licence_name="NVIDIA Open Model License (custom)",
            is_osi=False,
            allows_commercial=True,
            allows_external_api=False,  # Counsel review required (Ch6)
            requires_counsel_review=True,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="hybrid-moe",
            total_params_b=120.0,
            active_params_b=12.0,
            max_context=131_072,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang"),
            kv_bytes_per_token_bf16=40_960,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.04,
            release_date="2026-06-01",
            standby_exit_days=5,
            shadow_divergence_pct=1.2,
        ),
        CandidateModel(
            model_id="sarvam-105b",
            family="sarvam",
            publisher="Sarvam AI",
            origin_country="IN",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,  # Pending mirror in Ch6 case ledger
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=105.0,
            active_params_b=10.3,
            max_context=160_000,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang"),
            kv_bytes_per_token_bf16=40_960,
            preferred_quant="mxfp4",
            fertility_ratio_en_in=0.82,  # Indic-optimised tokenizer!
            release_date="2026-11-22",
            standby_exit_days=5,
            shadow_divergence_pct=1.4,
        ),
        # --- 18 Additional open-weight candidates (32 total) ---
        CandidateModel(
            model_id="llama-4-scout-109b-a17b",
            family="llama",
            publisher="Meta",
            origin_country="US",
            licence_name="Llama 4 Community License",
            is_osi=False,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=True,
            has_revenue_or_mau_cap=True,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=109.0,
            active_params_b=17.0,
            max_context=524_288,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp"),
            kv_bytes_per_token_bf16=49_152,
            preferred_quant="mxfp4",
            fertility_ratio_en_in=1.06,
            release_date="2025-04-05",
            standby_exit_days=5,
            shadow_divergence_pct=1.5,
        ),
        CandidateModel(
            model_id="llama-4-maverick-400b-a17b",
            family="llama",
            publisher="Meta",
            origin_country="US",
            licence_name="Llama 4 Community License",
            is_osi=False,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=True,
            has_revenue_or_mau_cap=True,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="moe",
            total_params_b=400.0,
            active_params_b=17.0,
            max_context=524_288,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang"),
            kv_bytes_per_token_bf16=65_536,
            preferred_quant="mxfp4",
            fertility_ratio_en_in=1.06,
            release_date="2025-04-05",
            standby_exit_days=9,
            shadow_divergence_pct=1.2,
        ),
        CandidateModel(
            model_id="llama-3.3-70b-instruct",
            family="llama",
            publisher="Meta",
            origin_country="US",
            licence_name="Llama 3.3 Community License",
            is_osi=False,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=True,
            has_revenue_or_mau_cap=True,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=70.6,
            active_params_b=70.6,
            max_context=131_072,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=163_840,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.09,
            release_date="2024-12-06",
            standby_exit_days=4,
            shadow_divergence_pct=1.1,
        ),
        CandidateModel(
            model_id="llama-3.2-11b-vision",
            family="llama",
            publisher="Meta",
            origin_country="US",
            licence_name="Llama 3.2 Community License",
            is_osi=False,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=True,
            has_revenue_or_mau_cap=True,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=10.7,
            active_params_b=10.7,
            max_context=131_072,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=False,
            supported_engines=("vllm", "llamacpp", "ollama"),
            kv_bytes_per_token_bf16=65_536,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.11,
            release_date="2024-09-25",
            standby_exit_days=4,
            shadow_divergence_pct=2.4,
        ),
        CandidateModel(
            model_id="qwen3.5-vl-32b",
            family="qwen",
            publisher="Alibaba (Qwen)",
            origin_country="CN",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=32.8,
            active_params_b=32.8,
            max_context=131_072,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx"),
            kv_bytes_per_token_bf16=65_536,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.14,
            release_date="2026-03-20",
            standby_exit_days=4,
            shadow_divergence_pct=1.1,
        ),
        CandidateModel(
            model_id="qwen3.5-vl-72b",
            family="qwen",
            publisher="Alibaba (Qwen)",
            origin_country="CN",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=72.7,
            active_params_b=72.7,
            max_context=131_072,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang"),
            kv_bytes_per_token_bf16=131_072,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.14,
            release_date="2026-03-20",
            standby_exit_days=6,
            shadow_divergence_pct=0.9,
        ),
        CandidateModel(
            model_id="qwen3.5-vl-7b",
            family="qwen",
            publisher="Alibaba (Qwen)",
            origin_country="CN",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=7.6,
            active_params_b=7.6,
            max_context=131_072,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=28_672,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.14,
            release_date="2026-03-20",
            standby_exit_days=3,
            shadow_divergence_pct=2.5,
        ),
        CandidateModel(
            model_id="qwen3-32b-instruct",
            family="qwen",
            publisher="Alibaba (Qwen)",
            origin_country="CN",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=32.8,
            active_params_b=32.8,
            max_context=131_072,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=65_536,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.16,
            release_date="2025-04-29",
            standby_exit_days=4,
            shadow_divergence_pct=1.0,
        ),
        CandidateModel(
            model_id="qwen3-14b-instruct",
            family="qwen",
            publisher="Alibaba (Qwen)",
            origin_country="CN",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=14.8,
            active_params_b=14.8,
            max_context=131_072,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=40_960,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.16,
            release_date="2025-04-29",
            standby_exit_days=3,
            shadow_divergence_pct=1.3,
        ),
        CandidateModel(
            model_id="deepseek-r1-distill-qwen-32b",
            family="deepseek",
            publisher="DeepSeek",
            origin_country="CN",
            licence_name="MIT",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=32.8,
            active_params_b=32.8,
            max_context=131_072,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=False,  # Fails tool-calling gate on assistant!
            supported_engines=("vllm", "sglang", "llamacpp", "mlx"),
            kv_bytes_per_token_bf16=65_536,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.19,
            release_date="2025-01-20",
            standby_exit_days=4,
            shadow_divergence_pct=1.6,
        ),
        CandidateModel(
            model_id="mistral-small-3.2-24b",
            family="mistral",
            publisher="Mistral AI",
            origin_country="FR",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=24.0,
            active_params_b=24.0,
            max_context=131_072,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "sglang", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=49_152,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.09,
            release_date="2025-06-20",
            standby_exit_days=4,
            shadow_divergence_pct=1.2,
        ),
        CandidateModel(
            model_id="pixtral-large-124b",
            family="mistral",
            publisher="Mistral AI",
            origin_country="FR",
            licence_name="Mistral Research License (MRL)",
            is_osi=False,
            allows_commercial=False,  # Non-commercial research licence!
            allows_external_api=False,
            requires_counsel_review=True,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=124.0,
            active_params_b=124.0,
            max_context=131_072,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm",),
            kv_bytes_per_token_bf16=180_224,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.09,
            release_date="2024-11-18",
            standby_exit_days=6,
            shadow_divergence_pct=1.1,
        ),
        CandidateModel(
            model_id="devstral-small-24b",
            family="mistral",
            publisher="Mistral AI",
            origin_country="FR",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=24.0,
            active_params_b=24.0,
            max_context=131_072,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=49_152,
            preferred_quant="q4_k_m",
            fertility_ratio_en_in=1.07,
            release_date="2025-05-21",
            standby_exit_days=4,
            shadow_divergence_pct=1.1,
        ),
        CandidateModel(
            model_id="gemma-3-27b-it",
            family="gemma",
            publisher="Google",
            origin_country="US",
            licence_name="Gemma Terms of Use (custom)",
            is_osi=False,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=True,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=27.4,
            active_params_b=27.4,
            max_context=131_072,
            modalities=("text", "image"),
            supports_structured_json=True,
            supports_tool_calling=False,
            supported_engines=("vllm", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=49_152,
            sliding_window_fixed_gb=0.650,
            preferred_quant="fp8",
            fertility_ratio_en_in=0.97,
            release_date="2025-03-12",
            standby_exit_days=4,
            shadow_divergence_pct=1.4,
        ),
        CandidateModel(
            model_id="phi-4-14b",
            family="phi",
            publisher="Microsoft",
            origin_country="US",
            licence_name="MIT",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=14.7,
            active_params_b=14.7,
            max_context=16_384,  # Too short for 32k+ workloads!
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=False,
            supported_engines=("vllm", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=40_960,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.12,
            release_date="2024-12-12",
            standby_exit_days=3,
            shadow_divergence_pct=1.5,
        ),
        CandidateModel(
            model_id="phi-4-multimodal-5.6b",
            family="phi",
            publisher="Microsoft",
            origin_country="US",
            licence_name="MIT",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=5.6,
            active_params_b=5.6,
            max_context=131_072,
            modalities=("text", "image", "audio"),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "llamacpp", "ollama"),
            kv_bytes_per_token_bf16=16_384,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.12,
            release_date="2025-02-26",
            standby_exit_days=3,
            shadow_divergence_pct=2.8,
        ),
        CandidateModel(
            model_id="granite-3.3-8b-instruct",
            family="granite",
            publisher="IBM",
            origin_country="US",
            licence_name="Apache-2.0",
            is_osi=True,
            allows_commercial=True,
            allows_external_api=True,
            requires_counsel_review=False,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=True,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=8.2,
            active_params_b=8.2,
            max_context=131_072,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm", "llamacpp", "mlx", "ollama"),
            kv_bytes_per_token_bf16=24_576,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.08,
            release_date="2025-04-16",
            standby_exit_days=3,
            shadow_divergence_pct=1.0,
        ),
        CandidateModel(
            model_id="command-a-111b",
            family="command",
            publisher="Cohere",
            origin_country="CA",
            licence_name="CC-BY-NC-4.0",
            is_osi=False,
            allows_commercial=False,  # Non-commercial!
            allows_external_api=False,
            requires_counsel_review=True,
            has_revenue_or_mau_cap=False,
            airgap_license_mirrored=False,
            has_16bit_weights_available=True,
            arch="dense",
            total_params_b=111.0,
            active_params_b=111.0,
            max_context=262_144,
            modalities=("text",),
            supports_structured_json=True,
            supports_tool_calling=True,
            supported_engines=("vllm",),
            kv_bytes_per_token_bf16=163_840,
            preferred_quant="fp8",
            fertility_ratio_en_in=1.05,
            release_date="2025-03-13",
            standby_exit_days=7,
            shadow_divergence_pct=1.1,
        ),
    ]


def build_saffron_invoice_workload() -> WorkloadSpec:
    """Saffron Ledger invoice_extraction workload (Ch1/Ch3/Ch5/Ch6 case ledger).

    1.2M primary invoices/month, 6% schema retries, vision+JSON required,
    USD 0.37 error cost per wrong invoice field, 2,000-invoice golden set.
    Saffron's Ch6 ERP extraction API rule requires OSI-clean or external-API-
    cleared models so the same promoted family serves internal + ERP API.
    """
    hw = get_hardware_targets()["saffron_h100_1x"]
    evals = {
        "gemma-4-31b": GoldenEvalObservation(
            model_id="gemma-4-31b",
            workload_id="invoice_extraction",
            golden_n=2000,
            pass_count=1964,  # 98.20%
            severe_failure_count=4,  # 0.20% <= 0.50% veto
            mean_reasoning_tokens=0,
            retry_rate=0.025,
            measured_fertility_k=0.96,
            shadow_verified=True,
        ),
        "gemma-4-26b-a4b": GoldenEvalObservation(
            model_id="gemma-4-26b-a4b",
            workload_id="invoice_extraction",
            golden_n=2000,
            pass_count=1942,  # 97.10%
            severe_failure_count=7,  # 0.35% <= 0.50% veto
            mean_reasoning_tokens=0,
            retry_rate=0.038,
            measured_fertility_k=0.96,
            shadow_verified=True,
        ),
        "qwen3.5-vl-32b": GoldenEvalObservation(
            model_id="qwen3.5-vl-32b",
            workload_id="invoice_extraction",
            golden_n=2000,
            pass_count=1954,  # 97.70%
            severe_failure_count=6,  # 0.30% <= 0.50% veto
            mean_reasoning_tokens=0,
            retry_rate=0.032,
            measured_fertility_k=1.14,
            shadow_verified=True,
        ),
        "mistral-small-3.2-24b": GoldenEvalObservation(
            model_id="mistral-small-3.2-24b",
            workload_id="invoice_extraction",
            golden_n=2000,
            pass_count=1918,  # 95.90% — dominated by gemma-4-26b-a4b!
            severe_failure_count=9,  # 0.45% <= 0.50%
            mean_reasoning_tokens=0,
            retry_rate=0.048,
            measured_fertility_k=1.09,
            shadow_verified=True,
        ),
        "gemma-4-e4b": GoldenEvalObservation(
            model_id="gemma-4-e4b",
            workload_id="invoice_extraction",
            golden_n=2000,
            pass_count=1848,  # 92.40% — fails quality floor & severe veto
            severe_failure_count=19,  # 0.95% > 0.50% veto!
            mean_reasoning_tokens=0,
            retry_rate=0.082,
            measured_fertility_k=0.96,
            shadow_verified=False,
        ),
        "qwen3.5-vl-7b": GoldenEvalObservation(
            model_id="qwen3.5-vl-7b",
            workload_id="invoice_extraction",
            golden_n=2000,
            pass_count=1872,  # 93.60% — fails severe veto
            severe_failure_count=16,  # 0.80% > 0.50% veto!
            mean_reasoning_tokens=0,
            retry_rate=0.074,
            measured_fertility_k=1.14,
            shadow_verified=False,
        ),
        "phi-4-multimodal-5.6b": GoldenEvalObservation(
            model_id="phi-4-multimodal-5.6b",
            workload_id="invoice_extraction",
            golden_n=2000,
            pass_count=1794,  # 89.70% — fails quality floor & severe veto
            severe_failure_count=28,  # 1.40% > 0.50% veto!
            mean_reasoning_tokens=0,
            retry_rate=0.110,
            measured_fertility_k=1.12,
            shadow_verified=False,
        ),
    }
    return WorkloadSpec(
        workload_id="invoice_extraction",
        organisation="Saffron Ledger Services",
        title="Saffron Ledger — Multi-Page Invoice Extraction (Internal + ERP API)",
        hardware=hw,
        require_osi_only=True,  # Ch6: ERP extraction API built on OSI models
        require_commercial=True,
        require_external_api_rights=True,
        allow_counsel_reviewed_custom=False,
        disallowed_origins=(),  # Ch5: Leena Kapoor recorded no origin rule
        require_airgap_license_mirror=False,
        require_16bit_source_weights=False,
        required_modalities=("text", "image"),
        min_context_tokens=16_384,
        require_structured_json=True,
        require_tool_calling=False,
        required_engines=("vllm", "sglang"),
        typical_prompt_tokens=1_800,
        cached_prefix_tokens=600,
        cache_hit_rate=0.70,
        typical_output_tokens=220,
        typical_reasoning_tokens=0,
        target_concurrency=24,
        max_ttft_ms=650.0,
        max_p95_e2e_ms=7_500.0,
        latency_knee_rho=0.78,
        kv_precision_bytes=2.0,
        monthly_primary_calls=1_200_000,
        golden_n=2_000,
        min_quality_rate=0.950,
        min_wilson_lower_bound=0.940,
        max_severe_failure_rate=0.005,  # <= 0.50% fabricated tax/amount veto
        error_cost_usd=0.37,  # Case ledger Ch3 exact figure
        target_gpu_utilisation=0.55,
        baseline_api_cost_per_call_usd=0.005302,  # Mid tier w/ 6% retries
        baseline_api_quality=0.979,
        use_serverless_pricing=False,
        max_exit_days=30,
        max_shadow_divergence_pct=2.5,
        shortlist_size=3,
        evals=evals,
    )


def build_saffron_knowledge_workload() -> WorkloadSpec:
    """Saffron Ledger knowledge_assistant + Saffron Ask portal workload.

    180k primary calls/month, 9,000-token RAG prompt (3,500 cached at 50%),
    450 visible + 800 reasoning tokens, English/Hindi/Marathi queries,
    tool calling + JSON citations required, 2x H100 80 GB TP=2 pool.
    """
    hw = get_hardware_targets()["saffron_h100_2x"]
    evals = {
        "gpt-oss-120b": GoldenEvalObservation(
            model_id="gpt-oss-120b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=946,  # 94.60%
            severe_failure_count=4,  # 0.40% <= 0.60%
            mean_reasoning_tokens=800,  # Matches Ch1 case-ledger mean reasoning
            retry_rate=0.020,
            measured_fertility_k=1.00,
            shadow_verified=True,
        ),
        "sarvam-105b": GoldenEvalObservation(
            model_id="sarvam-105b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=945,  # 94.50% — strong Indic fertility k=0.82!
            severe_failure_count=4,  # 0.40% <= 0.60%
            mean_reasoning_tokens=640,
            retry_rate=0.022,
            measured_fertility_k=0.82,
            shadow_verified=True,
        ),
        "gemma-4-31b": GoldenEvalObservation(
            model_id="gemma-4-31b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=928,  # 92.80%
            severe_failure_count=5,  # 0.50%
            mean_reasoning_tokens=560,
            retry_rate=0.028,
            measured_fertility_k=0.96,
            shadow_verified=True,
        ),
        "qwen3.6-35b-a3b": GoldenEvalObservation(
            model_id="qwen3.6-35b-a3b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=922,  # 92.20% — fast MoE, low compute cost
            severe_failure_count=5,  # 0.50%
            mean_reasoning_tokens=680,
            retry_rate=0.031,
            measured_fertility_k=1.16,
            shadow_verified=True,
        ),
        "qwen3.8-27b": GoldenEvalObservation(
            model_id="qwen3.8-27b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=918,  # 91.80% — dominated by gemma-4-31b & qwen3.6-35b-a3b
            severe_failure_count=6,  # 0.60%
            mean_reasoning_tokens=620,
            retry_rate=0.035,
            measured_fertility_k=1.15,
            shadow_verified=True,
        ),
        "qwen3-32b-instruct": GoldenEvalObservation(
            model_id="qwen3-32b-instruct",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=914,  # 91.40% — dominated
            severe_failure_count=6,  # 0.60%
            mean_reasoning_tokens=690,
            retry_rate=0.036,
            measured_fertility_k=1.16,
            shadow_verified=True,
        ),
        "gemma-4-26b-a4b": GoldenEvalObservation(
            model_id="gemma-4-26b-a4b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=908,  # 90.80% — fast MoE
            severe_failure_count=6,  # 0.60%
            mean_reasoning_tokens=540,
            retry_rate=0.040,
            measured_fertility_k=0.96,
            shadow_verified=True,
        ),
        "gpt-oss-20b": GoldenEvalObservation(
            model_id="gpt-oss-20b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=892,  # 89.20% — below 90.0% floor
            severe_failure_count=9,  # 0.90% > 0.60% veto
            mean_reasoning_tokens=510,
            retry_rate=0.052,
            measured_fertility_k=1.00,
            shadow_verified=False,
        ),
        "qwen3.5-vl-32b": GoldenEvalObservation(
            model_id="qwen3.5-vl-32b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=910,  # 91.00% — dominated on text RAG
            severe_failure_count=6,
            mean_reasoning_tokens=610,
            retry_rate=0.038,
            measured_fertility_k=1.14,
            shadow_verified=True,
        ),
        "mistral-small-3.2-24b": GoldenEvalObservation(
            model_id="mistral-small-3.2-24b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=904,
            severe_failure_count=6,
            mean_reasoning_tokens=480,
            retry_rate=0.041,
            measured_fertility_k=1.09,
            shadow_verified=True,
        ),
        "devstral-small-24b": GoldenEvalObservation(
            model_id="devstral-small-24b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=884,  # Coding specialist, weak on tax/policy RAG
            severe_failure_count=11,
            mean_reasoning_tokens=450,
            retry_rate=0.055,
            measured_fertility_k=1.07,
            shadow_verified=False,
        ),
        "qwen3-14b-instruct": GoldenEvalObservation(
            model_id="qwen3-14b-instruct",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=876,
            severe_failure_count=12,
            mean_reasoning_tokens=520,
            retry_rate=0.062,
            measured_fertility_k=1.16,
            shadow_verified=False,
        ),
        "gemma-4-e4b": GoldenEvalObservation(
            model_id="gemma-4-e4b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=830,
            severe_failure_count=19,
            mean_reasoning_tokens=420,
            retry_rate=0.095,
            measured_fertility_k=0.96,
            shadow_verified=False,
        ),
        "qwen3.5-vl-7b": GoldenEvalObservation(
            model_id="qwen3.5-vl-7b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=818,
            severe_failure_count=22,
            mean_reasoning_tokens=410,
            retry_rate=0.105,
            measured_fertility_k=1.14,
            shadow_verified=False,
        ),
        "phi-4-multimodal-5.6b": GoldenEvalObservation(
            model_id="phi-4-multimodal-5.6b",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=795,
            severe_failure_count=27,
            mean_reasoning_tokens=380,
            retry_rate=0.120,
            measured_fertility_k=1.12,
            shadow_verified=False,
        ),
        "granite-3.3-8b-instruct": GoldenEvalObservation(
            model_id="granite-3.3-8b-instruct",
            workload_id="knowledge_assistant",
            golden_n=1000,
            pass_count=842,
            severe_failure_count=16,
            mean_reasoning_tokens=390,
            retry_rate=0.088,
            measured_fertility_k=1.08,
            shadow_verified=False,
        ),
    }
    return WorkloadSpec(
        workload_id="knowledge_assistant",
        organisation="Saffron Ledger Services",
        title="Saffron Ledger — Knowledge Assistant & Saffron Ask Portal",
        hardware=hw,
        require_osi_only=True,  # Ch6: Saffron Ask client portal requires OSI
        require_commercial=True,
        require_external_api_rights=True,
        allow_counsel_reviewed_custom=False,
        disallowed_origins=(),
        require_airgap_license_mirror=False,
        require_16bit_source_weights=False,
        required_modalities=("text",),
        min_context_tokens=32_768,
        require_structured_json=True,
        require_tool_calling=True,
        required_engines=("vllm", "sglang"),
        typical_prompt_tokens=9_000,
        cached_prefix_tokens=3_500,
        cache_hit_rate=0.50,
        typical_output_tokens=450,
        typical_reasoning_tokens=800,
        target_concurrency=16,
        max_ttft_ms=1_200.0,
        max_p95_e2e_ms=24_000.0,
        latency_knee_rho=0.78,
        kv_precision_bytes=2.0,
        monthly_primary_calls=180_000,
        golden_n=1_000,
        min_quality_rate=0.900,
        min_wilson_lower_bound=0.880,
        max_severe_failure_rate=0.006,  # <= 0.60% hallucinated tax ruling veto
        error_cost_usd=1.80,  # Synthetic: ~5.5 min associate verification rework
        target_gpu_utilisation=0.45,
        baseline_api_cost_per_call_usd=0.13675,  # Frontier tier primary call
        baseline_api_quality=0.952,
        use_serverless_pricing=False,
        max_exit_days=30,
        max_shadow_divergence_pct=2.5,
        shortlist_size=3,
        evals=evals,
    )


def build_nilgiri_deskside_workload() -> WorkloadSpec:
    """Nilgiri Labs desk-side 128 GB unified-memory box coding/agent funnel.

    Case ledger Ch5 & Ch6: 96 GB usable (75% of 128 GB => <= ~170-181B MXFP4),
    so Qwen3.5-397B (211+ GB) does NOT fit; OSI/MaaS-clean licences only so
    the team's hosted agent API clears without counsel delay.
    """
    hw = get_hardware_targets()["nilgiri_box_128gb"]
    evals = {
        "gpt-oss-120b": GoldenEvalObservation(
            model_id="gpt-oss-120b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=470,  # 94.0% — fits at 65.8 GB MXFP4 on 96 GB usable box!
            severe_failure_count=2,  # 0.4%
            mean_reasoning_tokens=340,
            retry_rate=0.025,
            measured_fertility_k=1.00,
            shadow_verified=True,
        ),
        "qwen3.6-35b-a3b": GoldenEvalObservation(
            model_id="qwen3.6-35b-a3b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=466,  # 93.2%
            severe_failure_count=2,  # 0.4%
            mean_reasoning_tokens=320,
            retry_rate=0.030,
            measured_fertility_k=1.02,
            shadow_verified=True,
        ),
        "devstral-small-24b": GoldenEvalObservation(
            model_id="devstral-small-24b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=460,  # 92.0%
            severe_failure_count=2,  # 0.4%
            mean_reasoning_tokens=220,
            retry_rate=0.032,
            measured_fertility_k=1.00,
            shadow_verified=True,
        ),
        "gemma-4-26b-a4b": GoldenEvalObservation(
            model_id="gemma-4-26b-a4b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=448,  # 89.6%
            severe_failure_count=3,  # 0.6%
            mean_reasoning_tokens=260,
            retry_rate=0.040,
            measured_fertility_k=0.98,
            shadow_verified=True,
        ),
        "gpt-oss-20b": GoldenEvalObservation(
            model_id="gpt-oss-20b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=445,  # 89.0%
            severe_failure_count=3,  # 0.6%
            mean_reasoning_tokens=280,
            retry_rate=0.042,
            measured_fertility_k=1.00,
            shadow_verified=True,
        ),
        "gemma-4-31b": GoldenEvalObservation(
            model_id="gemma-4-31b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=461,  # 92.2% — slower dense decode vs MoE
            severe_failure_count=2,  # 0.4%
            mean_reasoning_tokens=240,
            retry_rate=0.030,
            measured_fertility_k=0.98,
            shadow_verified=True,
        ),
        "qwen3.8-27b": GoldenEvalObservation(
            model_id="qwen3.8-27b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=456,  # 91.2%
            severe_failure_count=3,
            mean_reasoning_tokens=280,
            retry_rate=0.036,
            measured_fertility_k=1.02,
            shadow_verified=True,
        ),
        "qwen3-32b-instruct": GoldenEvalObservation(
            model_id="qwen3-32b-instruct",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=452,
            severe_failure_count=3,
            mean_reasoning_tokens=290,
            retry_rate=0.038,
            measured_fertility_k=1.02,
            shadow_verified=True,
        ),
        "mistral-small-3.2-24b": GoldenEvalObservation(
            model_id="mistral-small-3.2-24b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=442,
            severe_failure_count=4,
            mean_reasoning_tokens=220,
            retry_rate=0.045,
            measured_fertility_k=1.01,
            shadow_verified=True,
        ),
        "qwen3.5-vl-32b": GoldenEvalObservation(
            model_id="qwen3.5-vl-32b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=440,
            severe_failure_count=4,
            mean_reasoning_tokens=250,
            retry_rate=0.048,
            measured_fertility_k=1.02,
            shadow_verified=True,
        ),
        "qwen3-14b-instruct": GoldenEvalObservation(
            model_id="qwen3-14b-instruct",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=431,  # 86.2% — below 88% floor
            severe_failure_count=6,  # 1.2% > 1.0% veto
            mean_reasoning_tokens=240,
            retry_rate=0.060,
            measured_fertility_k=1.02,
            shadow_verified=False,
        ),
        "gemma-4-e4b": GoldenEvalObservation(
            model_id="gemma-4-e4b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=402,
            severe_failure_count=9,
            mean_reasoning_tokens=200,
            retry_rate=0.085,
            measured_fertility_k=0.98,
            shadow_verified=False,
        ),
        "qwen3.5-vl-7b": GoldenEvalObservation(
            model_id="qwen3.5-vl-7b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=396,
            severe_failure_count=10,
            mean_reasoning_tokens=200,
            retry_rate=0.090,
            measured_fertility_k=1.02,
            shadow_verified=False,
        ),
        "phi-4-multimodal-5.6b": GoldenEvalObservation(
            model_id="phi-4-multimodal-5.6b",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=380,
            severe_failure_count=13,
            mean_reasoning_tokens=180,
            retry_rate=0.110,
            measured_fertility_k=1.03,
            shadow_verified=False,
        ),
        "granite-3.3-8b-instruct": GoldenEvalObservation(
            model_id="granite-3.3-8b-instruct",
            workload_id="nilgiri_deskside_coding",
            golden_n=500,
            pass_count=412,
            severe_failure_count=7,
            mean_reasoning_tokens=190,
            retry_rate=0.075,
            measured_fertility_k=1.02,
            shadow_verified=False,
        ),
    }
    return WorkloadSpec(
        workload_id="nilgiri_deskside_coding",
        organisation="Nilgiri Labs",
        title="Nilgiri Labs — Desk-Side 128 GB Box Coding & Agent Subtasks",
        hardware=hw,
        require_osi_only=True,  # Ch6: clear hosted agent API with no open item
        require_commercial=True,
        require_external_api_rights=True,
        allow_counsel_reviewed_custom=False,
        disallowed_origins=(),
        require_airgap_license_mirror=False,
        require_16bit_source_weights=False,
        required_modalities=("text",),
        min_context_tokens=32_768,
        require_structured_json=True,
        require_tool_calling=True,
        required_engines=("llamacpp", "mlx", "ollama"),
        typical_prompt_tokens=6_000,
        cached_prefix_tokens=3_200,
        cache_hit_rate=0.65,
        typical_output_tokens=280,
        typical_reasoning_tokens=280,
        target_concurrency=4,
        max_ttft_ms=9_500.0,
        max_p95_e2e_ms=32_000.0,
        latency_knee_rho=0.80,
        kv_precision_bytes=2.0,
        quant_override="mxfp4",
        monthly_primary_calls=45_000,
        golden_n=500,
        min_quality_rate=0.880,
        min_wilson_lower_bound=0.848,
        max_severe_failure_rate=0.010,
        error_cost_usd=1.20,  # Developer rework time on broken diff/commit
        target_gpu_utilisation=0.35,
        baseline_api_cost_per_call_usd=0.042,  # Matches ~$1,900/mo spend
        baseline_api_quality=0.935,
        use_serverless_pricing=False,
        max_exit_days=30,
        max_shadow_divergence_pct=3.0,
        shortlist_size=3,
        evals=evals,
    )


def build_aldermoor_airgap_workload() -> WorkloadSpec:
    """Aldermoor Health Data GmbH air-gapped 8x H100 records summarisation.

    Case ledger Ch5, Ch6, Ch8, Ch12:
    - Strict OSI-only rule inside the air-gapped segment (Mistral Large 4 fails).
    - LICENSE file must be mirrored with weights and hashed in manifest (five
      unmirrored Qwen/Sarvam/DeepSeek V4 models stay pending/blocked).
    - 16-bit source weights required for in-gap quantisation.
    - 32,768-token clinical records, >= 64 concurrent slots across the node.
    """
    hw = get_hardware_targets()["aldermoor_h100_8x"]
    evals = {
        "gpt-oss-120b": GoldenEvalObservation(
            model_id="gpt-oss-120b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=772,  # 96.50%
            severe_failure_count=2,  # 0.25% <= 0.40% clinical veto
            mean_reasoning_tokens=360,
            retry_rate=0.015,
            measured_fertility_k=1.00,
            shadow_verified=True,
        ),
        "gemma-4-31b": GoldenEvalObservation(
            model_id="gemma-4-31b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=764,  # 95.50%
            severe_failure_count=2,  # 0.25%
            mean_reasoning_tokens=300,
            retry_rate=0.018,
            measured_fertility_k=0.98,
            shadow_verified=True,
        ),
        "qwen3-32b-instruct": GoldenEvalObservation(
            model_id="qwen3-32b-instruct",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=754,  # 94.25%
            severe_failure_count=3,  # 0.375%
            mean_reasoning_tokens=340,
            retry_rate=0.022,
            measured_fertility_k=1.05,
            shadow_verified=True,
        ),
        "deepseek-r1-distill-qwen-32b": GoldenEvalObservation(
            model_id="deepseek-r1-distill-qwen-32b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=756,  # 94.50% — strong reasoning, higher token latency
            severe_failure_count=3,  # 0.375%
            mean_reasoning_tokens=820,
            retry_rate=0.025,
            measured_fertility_k=1.08,
            shadow_verified=True,
        ),
        "mistral-small-3.2-24b": GoldenEvalObservation(
            model_id="mistral-small-3.2-24b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=748,  # 93.50%
            severe_failure_count=3,  # 0.375%
            mean_reasoning_tokens=240,
            retry_rate=0.025,
            measured_fertility_k=1.01,
            shadow_verified=True,
        ),
        "gemma-4-26b-a4b": GoldenEvalObservation(
            model_id="gemma-4-26b-a4b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=746,  # 93.25%
            severe_failure_count=3,  # 0.375%
            mean_reasoning_tokens=290,
            retry_rate=0.026,
            measured_fertility_k=0.98,
            shadow_verified=True,
        ),
        "gpt-oss-20b": GoldenEvalObservation(
            model_id="gpt-oss-20b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=736,  # 92.00%
            severe_failure_count=5,  # 0.625% > 0.40% clinical veto!
            mean_reasoning_tokens=310,
            retry_rate=0.032,
            measured_fertility_k=1.00,
            shadow_verified=False,
        ),
        "qwen3.5-vl-32b": GoldenEvalObservation(
            model_id="qwen3.5-vl-32b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=742,
            severe_failure_count=4,  # 0.50% > 0.40% clinical veto
            mean_reasoning_tokens=310,
            retry_rate=0.028,
            measured_fertility_k=1.05,
            shadow_verified=False,
        ),
        "devstral-small-24b": GoldenEvalObservation(
            model_id="devstral-small-24b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=712,
            severe_failure_count=6,
            mean_reasoning_tokens=220,
            retry_rate=0.045,
            measured_fertility_k=1.01,
            shadow_verified=False,
        ),
        "qwen3-14b-instruct": GoldenEvalObservation(
            model_id="qwen3-14b-instruct",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=718,
            severe_failure_count=6,
            mean_reasoning_tokens=260,
            retry_rate=0.042,
            measured_fertility_k=1.05,
            shadow_verified=False,
        ),
        "gemma-4-e4b": GoldenEvalObservation(
            model_id="gemma-4-e4b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=684,
            severe_failure_count=11,
            mean_reasoning_tokens=200,
            retry_rate=0.068,
            measured_fertility_k=0.98,
            shadow_verified=False,
        ),
        "qwen3.5-vl-7b": GoldenEvalObservation(
            model_id="qwen3.5-vl-7b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=672,
            severe_failure_count=12,
            mean_reasoning_tokens=190,
            retry_rate=0.075,
            measured_fertility_k=1.05,
            shadow_verified=False,
        ),
        "phi-4-multimodal-5.6b": GoldenEvalObservation(
            model_id="phi-4-multimodal-5.6b",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=650,
            severe_failure_count=16,
            mean_reasoning_tokens=180,
            retry_rate=0.092,
            measured_fertility_k=1.04,
            shadow_verified=False,
        ),
        "granite-3.3-8b-instruct": GoldenEvalObservation(
            model_id="granite-3.3-8b-instruct",
            workload_id="aldermoor_airgap_records",
            golden_n=800,
            pass_count=704,
            severe_failure_count=7,
            mean_reasoning_tokens=200,
            retry_rate=0.052,
            measured_fertility_k=1.02,
            shadow_verified=False,
        ),
    }
    return WorkloadSpec(
        workload_id="aldermoor_airgap_records",
        organisation="Aldermoor Health Data GmbH",
        title="Aldermoor Health — Air-Gapped 8x H100 Clinical Records Summarisation",
        hardware=hw,
        require_osi_only=True,  # Strict OSI-only rule in air gap (Ch5)
        require_commercial=True,
        require_external_api_rights=False,
        allow_counsel_reviewed_custom=False,
        disallowed_origins=(),
        require_airgap_license_mirror=True,  # Ch6: LICENSE mirrored in manifest
        require_16bit_source_weights=True,  # Ch12/13: in-gap quantisation only
        required_modalities=("text",),
        min_context_tokens=32_768,
        require_structured_json=True,
        require_tool_calling=False,
        required_engines=("vllm",),  # Batch-invariant nightly replay (Ch14)
        typical_prompt_tokens=28_000,
        cached_prefix_tokens=2_000,
        cache_hit_rate=0.80,
        typical_output_tokens=600,
        typical_reasoning_tokens=350,
        target_concurrency=64,  # Ch8/Ch9: node serves >= 64 concurrent records
        max_ttft_ms=1_500.0,
        max_p95_e2e_ms=18_000.0,
        latency_knee_rho=0.82,
        kv_precision_bytes=2.0,
        quant_override="mxfp4",
        monthly_primary_calls=120_000,
        golden_n=800,
        min_quality_rate=0.930,
        min_wilson_lower_bound=0.910,
        max_severe_failure_rate=0.004,  # <= 0.40% clinical omission/hallucination
        error_cost_usd=28.00,  # Clinical coding & physician re-audit cost
        target_gpu_utilisation=0.60,
        baseline_api_cost_per_call_usd=0.0,  # Cloud API prohibited in air gap
        baseline_api_quality=0.0,
        use_serverless_pricing=False,
        max_exit_days=60,
        max_shadow_divergence_pct=2.0,
        shortlist_size=3,
        evals=evals,
    )
