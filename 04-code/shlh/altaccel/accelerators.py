"""Cross-vendor accelerator catalog, single-card-fit calculator, roofline & TCO simulator.

Units convention (enforced throughout):
  - Memory capacities: binary GiB (1 GiB = 2**30 = 1,073,741,824 bytes). Note that
    HBM vendors market stacks using "GB" for binary GiB (e.g. H100 80 GiB, MI300X 192 GiB).
  - Memory & interconnect bandwidths: decimal GB/s (1 GB/s = 10**9 bytes/s).
  - Compute throughputs: dense (non-sparse) peak TFLOP/s (10**12 FLOP/s).
  - Pricing: synthetic planning hourly rates in USD per accelerator-hour (clearly
    marked as illustrative planning bands, never live vendor price quotes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

GIB = 1024**3
MIB = 1024**2
GB_DEC = 10**9
TB_DEC = 10**12


@dataclass(frozen=True)
class AcceleratorProfile:
    """Published architectural parameters and synthetic planning rates for an accelerator."""

    key: str
    vendor: str
    name: str
    family: str  # "nvidia_gpu" | "amd_gpu" | "google_tpu" | "cloud_asic" | "sram_asic" | "apple_silicon"
    architecture: str
    memory_gib: float
    memory_type: str
    bandwidth_gbs: float
    dense_tflops_bf16: float
    dense_tflops_fp8: Optional[float]
    dense_tflops_fp4: Optional[float]
    fp8_dialect: str  # "E4M3FN" | "E4M3FNUZ" | "NONE" | "OCP_MX"
    execution_width: str  # e.g. "32-thread warp", "64-thread wavefront", "256x256 systolic MXU"
    interconnect_type: str
    interconnect_bidir_gbs: float
    tdp_watts: int
    usable_memory_fraction: float  # Default fraction usable after runtime/driver/OS reserve
    runtime_overhead_gib: float  # Fixed runtime/CUDA/ROCm/XLA context overhead per device
    typical_bw_efficiency: float  # Sustained decode HBM/SRAM bandwidth fraction (0-1)
    typical_compute_efficiency: float  # Sustained prefill dense MFU fraction (0-1)
    planning_usd_per_hr: float  # Synthetic planning rate (USD / accelerator-hour)
    max_scaleup_domain: int  # Max chips in high-speed scale-up domain
    xla_static_compilation: bool = False
    notes: str = ""

    @property
    def memory_decimal_gb(self) -> float:
        return self.memory_gib * GIB / GB_DEC

    @property
    def ridge_point_bf16(self) -> float:
        """FLOPs per byte required to become compute-bound at BF16."""
        return (self.dense_tflops_bf16 * 1e12) / (self.bandwidth_gbs * GB_DEC)

    @property
    def ridge_point_fp8(self) -> Optional[float]:
        """FLOPs per byte required to become compute-bound at FP8."""
        if self.dense_tflops_fp8 is None:
            return None
        return (self.dense_tflops_fp8 * 1e12) / (self.bandwidth_gbs * GB_DEC)

    def peak_tflops(self, precision: str) -> float:
        p = precision.upper()
        if p in ("BF16", "FP16"):
            return self.dense_tflops_bf16
        if p in ("FP8", "FP8_E4M3FN", "FP8_E4M3FNUZ", "INT8"):
            if self.dense_tflops_fp8 is not None:
                return self.dense_tflops_fp8
            # Fallback to BF16 Tensor/Matrix compute if weights are dequantised on the fly
            return self.dense_tflops_bf16
        if p in ("FP4", "MXFP4", "NVFP4", "INT4", "W4A16"):
            if p in ("FP4", "MXFP4", "NVFP4") and self.dense_tflops_fp4 is not None:
                return self.dense_tflops_fp4
            return self.dense_tflops_bf16
        raise ValueError(f"Unsupported precision: {precision}")


@dataclass(frozen=True)
class ModelSpec:
    """Transformer model geometry used for memory-fit and roofline calculations."""

    key: str
    name: str
    total_params_b: float
    active_params_b: float  # Equals total_params_b for dense models; smaller for MoE
    n_layers: int
    n_kv_heads: int
    head_dim: int
    hidden_dim: int
    global_attn_layers: Optional[int] = None  # For hybrid sliding-window models (e.g. Gemma 4)
    sliding_window_tokens: Optional[int] = None
    unquantised_fraction: float = 0.03  # Embeddings, lm_head, norms held in BF16
    notes: str = ""


PRECISION_EFFECTIVE_BITS: Dict[str, float] = {
    "BF16": 16.0,
    "FP16": 16.0,
    "FP8": 8.25,  # 8-bit payload + FP32 block-128 scale (32/128 = 0.25 bit)
    "FP8_E4M3FN": 8.25,
    "FP8_E4M3FNUZ": 8.25,
    "INT8": 8.125,
    "W4A16": 4.15625,  # g=128 with FP16 scale + 4-bit zero point
    "MXFP4": 4.25,  # g=32 with E8M0 8-bit scale
    "NVFP4": 4.50,  # g=16 with FP8 E4M3 scale
}

KV_BYTES_PER_ELEMENT: Dict[str, float] = {
    "BF16": 2.0,
    "FP16": 2.0,
    "FP8": 1.0,
    "INT8": 1.0,
}


ACCELERATORS: Dict[str, AcceleratorProfile] = {
    "h100_sxm_80g": AcceleratorProfile(
        key="h100_sxm_80g",
        vendor="NVIDIA",
        name="NVIDIA H100 SXM5 80 GB",
        family="nvidia_gpu",
        architecture="Hopper (SM 9.0, 132 SMs)",
        memory_gib=80.0,
        memory_type="HBM3",
        bandwidth_gbs=3350.0,
        dense_tflops_bf16=989.4,
        dense_tflops_fp8=1978.9,
        dense_tflops_fp4=None,
        fp8_dialect="E4M3FN",
        execution_width="32-thread warp",
        interconnect_type="NVLink 4.0",
        interconnect_bidir_gbs=900.0,
        tdp_watts=700,
        usable_memory_fraction=0.92,
        runtime_overhead_gib=2.5,
        typical_bw_efficiency=0.76,
        typical_compute_efficiency=0.52,
        planning_usd_per_hr=2.85,
        max_scaleup_domain=8,
        notes="Reference Hopper baseline; OCP E4M3FN FP8; mature vLLM/SGLang/TensorRT-LLM ecosystem.",
    ),
    "h200_sxm_141g": AcceleratorProfile(
        key="h200_sxm_141g",
        vendor="NVIDIA",
        name="NVIDIA H200 SXM 141 GB",
        family="nvidia_gpu",
        architecture="Hopper (SM 9.0, 132 SMs)",
        memory_gib=141.0,
        memory_type="HBM3e",
        bandwidth_gbs=4800.0,
        dense_tflops_bf16=989.4,
        dense_tflops_fp8=1978.9,
        dense_tflops_fp4=None,
        fp8_dialect="E4M3FN",
        execution_width="32-thread warp",
        interconnect_type="NVLink 4.0",
        interconnect_bidir_gbs=900.0,
        tdp_watts=700,
        usable_memory_fraction=0.92,
        runtime_overhead_gib=2.5,
        typical_bw_efficiency=0.76,
        typical_compute_efficiency=0.52,
        planning_usd_per_hr=3.65,
        max_scaleup_domain=8,
        notes="Identical Hopper compute die with 141 GiB HBM3e; fits 70B FP8 on 1 card with strong KV headroom.",
    ),
    "b200_sxm_192g": AcceleratorProfile(
        key="b200_sxm_192g",
        vendor="NVIDIA",
        name="NVIDIA B200 SXM 192 GB",
        family="nvidia_gpu",
        architecture="Blackwell (SM 10.0, 148 SMs)",
        memory_gib=192.0,
        memory_type="HBM3e",
        bandwidth_gbs=8000.0,
        dense_tflops_bf16=2250.0,
        dense_tflops_fp8=4500.0,
        dense_tflops_fp4=9000.0,
        fp8_dialect="E4M3FN",
        execution_width="32-thread warp",
        interconnect_type="NVLink 5.0",
        interconnect_bidir_gbs=1800.0,
        tdp_watts=1000,
        usable_memory_fraction=0.92,
        runtime_overhead_gib=3.0,
        typical_bw_efficiency=0.74,
        typical_compute_efficiency=0.50,
        planning_usd_per_hr=5.50,
        max_scaleup_domain=72,
        notes="Blackwell dual-die GPU with native NVFP4/MXFP4 Tensor Cores and 192 GiB HBM3e.",
    ),
    "mi300x_192g": AcceleratorProfile(
        key="mi300x_192g",
        vendor="AMD",
        name="AMD Instinct MI300X 192 GB",
        family="amd_gpu",
        architecture="CDNA 3 (8 XCDs, 304 CUs)",
        memory_gib=192.0,
        memory_type="HBM3",
        bandwidth_gbs=5300.0,
        dense_tflops_bf16=1307.4,
        dense_tflops_fp8=2614.9,
        dense_tflops_fp4=None,
        fp8_dialect="E4M3FNUZ",
        execution_width="64-thread wavefront",
        interconnect_type="Infinity Fabric (7 links)",
        interconnect_bidir_gbs=896.0,
        tdp_watts=750,
        usable_memory_fraction=0.91,
        runtime_overhead_gib=3.5,
        typical_bw_efficiency=0.68,
        typical_compute_efficiency=0.44,
        planning_usd_per_hr=2.25,
        max_scaleup_domain=8,
        notes="192 GiB HBM3 fits 70B FP8 + deep KV cache on 1 card; uses CDNA3 E4M3FNUZ FP8 dialect (max 240, bias 8).",
    ),
    "mi325x_256g": AcceleratorProfile(
        key="mi325x_256g",
        vendor="AMD",
        name="AMD Instinct MI325X 256 GB",
        family="amd_gpu",
        architecture="CDNA 3 (8 XCDs, 304 CUs)",
        memory_gib=256.0,
        memory_type="HBM3e",
        bandwidth_gbs=6000.0,
        dense_tflops_bf16=1307.4,
        dense_tflops_fp8=2614.9,
        dense_tflops_fp4=None,
        fp8_dialect="E4M3FNUZ",
        execution_width="64-thread wavefront",
        interconnect_type="Infinity Fabric (7 links)",
        interconnect_bidir_gbs=896.0,
        tdp_watts=1000,
        usable_memory_fraction=0.91,
        runtime_overhead_gib=3.5,
        typical_bw_efficiency=0.68,
        typical_compute_efficiency=0.44,
        planning_usd_per_hr=2.95,
        max_scaleup_domain=8,
        notes="256 GiB HBM3e fits 70B BF16 on 1 card or 405B FP8 on 2 cards; retains CDNA3 E4M3FNUZ FP8.",
    ),
    "mi350x_288g": AcceleratorProfile(
        key="mi350x_288g",
        vendor="AMD",
        name="AMD Instinct MI350X 288 GB",
        family="amd_gpu",
        architecture="CDNA 4 (256 CUs)",
        memory_gib=288.0,
        memory_type="HBM3e",
        bandwidth_gbs=8000.0,
        dense_tflops_bf16=2300.0,
        dense_tflops_fp8=4600.0,
        dense_tflops_fp4=9200.0,
        fp8_dialect="E4M3FN",
        execution_width="64-thread wavefront",
        interconnect_type="Infinity Fabric Gen 4",
        interconnect_bidir_gbs=1075.0,
        tdp_watts=1000,
        usable_memory_fraction=0.91,
        runtime_overhead_gib=3.5,
        typical_bw_efficiency=0.70,
        typical_compute_efficiency=0.46,
        planning_usd_per_hr=4.20,
        max_scaleup_domain=8,
        notes="CDNA 4 aligns with OCP E4M3FN FP8 and adds native MXFP4/MXFP6 Matrix Cores with 288 GiB HBM3e.",
    ),
    "tpu_v5e_16g": AcceleratorProfile(
        key="tpu_v5e_16g",
        vendor="Google",
        name="Google Cloud TPU v5e (1 chip)",
        family="google_tpu",
        architecture="v5e (4x 128x128 MXU, 1 TensorCore)",
        memory_gib=16.0,
        memory_type="HBM2e",
        bandwidth_gbs=819.0,
        dense_tflops_bf16=197.0,
        dense_tflops_fp8=393.0,  # INT8 native path; no native FP8
        dense_tflops_fp4=None,
        fp8_dialect="NONE",
        execution_width="128x128 systolic MXU",
        interconnect_type="2D Torus ICI",
        interconnect_bidir_gbs=400.0,
        tdp_watts=200,
        usable_memory_fraction=0.88,
        runtime_overhead_gib=1.2,
        typical_bw_efficiency=0.78,
        typical_compute_efficiency=0.55,
        planning_usd_per_hr=1.20,
        max_scaleup_domain=256,
        xla_static_compilation=True,
        notes="Inference-optimised cost-per-dollar chip; 16 GiB HBM forces TP across ICI for >=14B models.",
    ),
    "tpu_v5p_95g": AcceleratorProfile(
        key="tpu_v5p_95g",
        vendor="Google",
        name="Google Cloud TPU v5p (1 chip)",
        family="google_tpu",
        architecture="v5p (8x 128x128 MXU, 2 TensorCores)",
        memory_gib=95.0,
        memory_type="HBM2e",
        bandwidth_gbs=2765.0,
        dense_tflops_bf16=459.0,
        dense_tflops_fp8=918.0,  # INT8 native path
        dense_tflops_fp4=None,
        fp8_dialect="NONE",
        execution_width="128x128 systolic MXU",
        interconnect_type="3D Torus ICI",
        interconnect_bidir_gbs=600.0,
        tdp_watts=450,
        usable_memory_fraction=0.88,
        runtime_overhead_gib=2.0,
        typical_bw_efficiency=0.78,
        typical_compute_efficiency=0.56,
        planning_usd_per_hr=4.20,
        max_scaleup_domain=8960,
        xla_static_compilation=True,
        notes="Training/large-pod chip with 3D torus ICI and 95 GiB HBM2e.",
    ),
    "tpu_v6e_32g": AcceleratorProfile(
        key="tpu_v6e_32g",
        vendor="Google",
        name="Google Cloud TPU v6e Trillium (1 chip)",
        family="google_tpu",
        architecture="Trillium v6e (2x 256x256 MXU)",
        memory_gib=32.0,
        memory_type="HBM2e",
        bandwidth_gbs=1640.0,
        dense_tflops_bf16=918.0,
        dense_tflops_fp8=1836.0,  # INT8/FP8 native 2x BF16 path
        dense_tflops_fp4=None,
        fp8_dialect="E4M3FN",
        execution_width="256x256 systolic MXU",
        interconnect_type="2D Torus ICI",
        interconnect_bidir_gbs=800.0,
        tdp_watts=350,
        usable_memory_fraction=0.88,
        runtime_overhead_gib=1.5,
        typical_bw_efficiency=0.78,
        typical_compute_efficiency=0.56,
        planning_usd_per_hr=2.70,
        max_scaleup_domain=256,
        xla_static_compilation=True,
        notes="4.7x v5e peak compute and 2x HBM capacity/bandwidth; 256x256 MXU demands large batch/padding alignment.",
    ),
    "trainium2_96g": AcceleratorProfile(
        key="trainium2_96g",
        vendor="AWS",
        name="AWS Trainium2 (1 chip)",
        family="cloud_asic",
        architecture="NeuronCore-v3 (2x systolic TensorEngines)",
        memory_gib=96.0,
        memory_type="HBM3",
        bandwidth_gbs=2900.0,
        dense_tflops_bf16=650.0,
        dense_tflops_fp8=1300.0,
        dense_tflops_fp4=None,
        fp8_dialect="E4M3FN",
        execution_width="128x128 Neuron systolic engine",
        interconnect_type="NeuronLink v3",
        interconnect_bidir_gbs=1000.0,
        tdp_watts=550,
        usable_memory_fraction=0.88,
        runtime_overhead_gib=2.5,
        typical_bw_efficiency=0.70,
        typical_compute_efficiency=0.45,
        planning_usd_per_hr=2.15,
        max_scaleup_domain=64,
        xla_static_compilation=True,
        notes="AWS-exclusive Neuron SDK (NKI/XLA static graphs); strong HBM3 capacity per dollar inside AWS.",
    ),
    "gaudi3_128g": AcceleratorProfile(
        key="gaudi3_128g",
        vendor="Intel",
        name="Intel Gaudi 3 128 GB",
        family="cloud_asic",
        architecture="8 MME + 64 TPC (dual-chiplet)",
        memory_gib=128.0,
        memory_type="HBM2e",
        bandwidth_gbs=3700.0,
        dense_tflops_bf16=1835.0,
        dense_tflops_fp8=1835.0,
        dense_tflops_fp4=None,
        fp8_dialect="E4M3FN",
        execution_width="Matrix Multiplication Engines + VLIW SIMD TPCs",
        interconnect_type="24x 200 GbE RoCEv2",
        interconnect_bidir_gbs=600.0,
        tdp_watts=900,
        usable_memory_fraction=0.89,
        runtime_overhead_gib=3.0,
        typical_bw_efficiency=0.66,
        typical_compute_efficiency=0.42,
        planning_usd_per_hr=1.95,
        max_scaleup_domain=8,
        xla_static_compilation=True,
        notes="Integrated Ethernet RoCEv2 scale-out; narrower PyTorch/vLLM ecosystem and uncertain roadmap continuity.",
    ),
    "sram_asic_230m": AcceleratorProfile(
        key="sram_asic_230m",
        vendor="SRAM-ASIC (Groq-class)",
        name="Deterministic SRAM LPU-class (1 chip)",
        family="sram_asic",
        architecture="Compiler-scheduled VLIW SRAM array",
        memory_gib=230.0 / 1024.0,  # 230 MiB on-chip SRAM
        memory_type="On-chip SRAM",
        bandwidth_gbs=80000.0,  # 80 TB/s on-chip SRAM bandwidth
        dense_tflops_bf16=188.0,
        dense_tflops_fp8=750.0,
        dense_tflops_fp4=None,
        fp8_dialect="E4M3FN",
        execution_width="320x320 deterministic vector/matrix lane",
        interconnect_type="Deterministic C2C fabric",
        interconnect_bidir_gbs=640.0,
        tdp_watts=285,
        usable_memory_fraction=0.78,
        runtime_overhead_gib=0.02,
        typical_bw_efficiency=0.82,
        typical_compute_efficiency=0.62,
        planning_usd_per_hr=0.35,
        max_scaleup_domain=576,
        xla_static_compilation=True,
        notes="Ultra-low ITL via 80 TB/s SRAM, but 230 MiB/chip requires ~450-576 chips for 70B FP8 + KV.",
    ),
    "apple_m5_ultra_512g": AcceleratorProfile(
        key="apple_m5_ultra_512g",
        vendor="Apple",
        name="Apple Silicon M5 Ultra 512 GB (planning)",
        family="apple_silicon",
        architecture="Unified-memory SoC (Metal / MLX)",
        memory_gib=512.0,
        memory_type="Unified LPDDR5X/6",
        bandwidth_gbs=1228.0,  # 2x M5 Max planning bandwidth
        dense_tflops_bf16=130.0,
        dense_tflops_fp8=None,
        dense_tflops_fp4=None,
        fp8_dialect="NONE",
        execution_width="32-thread SIMD-group (Metal)",
        interconnect_type="Thunderbolt 5 (120 Gbps = 15 GB/s)",
        interconnect_bidir_gbs=30.0,
        tdp_watts=250,
        usable_memory_fraction=0.75,  # Default macOS GPU wired-memory cap
        runtime_overhead_gib=12.0,  # OS + workstation reserve
        typical_bw_efficiency=0.76,
        typical_compute_efficiency=0.45,
        planning_usd_per_hr=0.48,  # Synthetic 36-month amortised desk-side TCO
        max_scaleup_domain=1,
        notes="Huge unified memory for low-concurrency workstations/dev; low prefill FLOPs disqualify high-batch serving.",
    ),
}


MODELS: Dict[str, ModelSpec] = {
    "gemma4_31b": ModelSpec(
        key="gemma4_31b",
        name="Gemma 4 31B (hybrid SWA)",
        total_params_b=30.7,
        active_params_b=30.7,
        n_layers=60,
        n_kv_heads=8,
        head_dim=256,
        hidden_dim=5376,
        global_attn_layers=10,
        sliding_window_tokens=4096,
        unquantised_fraction=0.035,
        notes="Matches Saffron Ledger Ch5/Ch8/Ch46 invoice & EU fallback candidate.",
    ),
    "llama_70b": ModelSpec(
        key="llama_70b",
        name="Llama-3.3 70B Dense (GQA)",
        total_params_b=70.6,
        active_params_b=70.6,
        n_layers=80,
        n_kv_heads=8,
        head_dim=128,
        hidden_dim=8192,
        unquantised_fraction=0.03,
        notes="Canonical 70B benchmark: fails TP=1 on 80 GiB H100 in FP8, fits TP=1 on 192 GiB MI300X / 141 GiB H200.",
    ),
    "gpt_oss_120b": ModelSpec(
        key="gpt_oss_120b",
        name="gpt-oss-120B (MoE)",
        total_params_b=120.0,
        active_params_b=14.0,
        n_layers=36,
        n_kv_heads=8,
        head_dim=128,
        hidden_dim=5120,
        unquantised_fraction=0.025,
        notes="Matches Ch5/Ch8 triage & Aldermoor records-summarisation candidate.",
    ),
    "qwen_405b": ModelSpec(
        key="qwen_405b",
        name="Frontier 405B Dense (GQA)",
        total_params_b=405.0,
        active_params_b=405.0,
        n_layers=126,
        n_kv_heads=8,
        head_dim=128,
        hidden_dim=16384,
        unquantised_fraction=0.02,
        notes="Multi-card frontier workload: 8x H100 vs 4x MI300X vs 2x MI325X in FP8.",
    ),
}


def model_weight_bytes(model: ModelSpec, weight_precision: str) -> float:
    """Compute exact model weight footprint in bytes including scale metadata and unquantised layers."""
    p_key = weight_precision.upper()
    if p_key not in PRECISION_EFFECTIVE_BITS:
        raise ValueError(f"Unknown weight precision: {weight_precision}")
    b_eff = PRECISION_EFFECTIVE_BITS[p_key]
    total_params = model.total_params_b * 1e9
    f_nq = model.unquantised_fraction if b_eff < 16.0 else 0.0
    quant_bytes = total_params * (1.0 - f_nq) * (b_eff / 8.0)
    unquant_bytes = total_params * f_nq * 2.0  # BF16
    return quant_bytes + unquant_bytes


def active_weight_bytes(model: ModelSpec, weight_precision: str) -> float:
    """Compute active weight bytes read per forward token (equals total for dense, smaller for MoE)."""
    total_b = model_weight_bytes(model, weight_precision)
    if model.total_params_b <= 0:
        raise ValueError("total_params_b must be positive")
    return total_b * (model.active_params_b / model.total_params_b)


def compute_kv_bytes_per_token(
    model: ModelSpec,
    kv_precision: str = "BF16",
    seq_len: int = 8192,
) -> float:
    """Compute effective KV cache bytes per token for a single sequence of length `seq_len`.

    For hybrid sliding-window models (e.g. Gemma 4 31B), sliding layers cap at
    `min(seq_len, sliding_window_tokens)` while global layers scale linearly with `seq_len`.
    Returns average bytes per token across `seq_len`.
    """
    kv_key = kv_precision.upper()
    if kv_key not in KV_BYTES_PER_ELEMENT:
        raise ValueError(f"Unknown KV precision: {kv_precision}")
    elem_bytes = KV_BYTES_PER_ELEMENT[kv_key]
    per_layer_per_tok = 2.0 * model.n_kv_heads * model.head_dim * elem_bytes

    if model.global_attn_layers is not None and model.sliding_window_tokens is not None:
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        sliding_layers = model.n_layers - model.global_attn_layers
        total_kv = (
            model.global_attn_layers * seq_len
            + sliding_layers * min(seq_len, model.sliding_window_tokens)
        ) * per_layer_per_tok
        return total_kv / seq_len

    return model.n_layers * per_layer_per_tok


@dataclass(frozen=True)
class FitAnalysis:
    """Result of fitting a model + KV cache onto one or more accelerators."""

    accelerator_key: str
    model_key: str
    weight_precision: str
    kv_precision: str
    seq_len: int
    target_concurrency: int
    weight_gib: float
    kv_per_seq_gib: float
    total_kv_gib: float
    usable_gib_per_chip: float
    min_chips: int
    fits_single_chip: bool
    kv_headroom_gib_at_min_chips: float
    max_concurrency_at_min_chips: int


def _next_valid_tp(raw_chips: int, accel: AcceleratorProfile) -> int:
    """Return the minimum practical chip count (powers of 2 for GPUs/TPUs, exact multiple for SRAM ASICs)."""
    if raw_chips <= 1:
        return 1
    if accel.family == "sram_asic":
        # SRAM ASICs shard across racks in 8-chip or 1-chip increments
        return int(math.ceil(raw_chips / 8.0) * 8)
    # GPUs, TPUs, Trainium, Gaudi use power-of-two tensor parallelism
    tp = 1
    while tp < raw_chips:
        tp *= 2
    return tp


def single_card_fit(
    accel: AcceleratorProfile,
    model: ModelSpec,
    weight_precision: str = "FP8",
    kv_precision: str = "BF16",
    seq_len: int = 8192,
    target_concurrency: int = 32,
    activation_buffer_gib: float = 2.0,
) -> FitAnalysis:
    """Determine minimum chip count (TP degree), single-card feasibility, and KV headroom."""
    if seq_len <= 0 or target_concurrency <= 0:
        raise ValueError("seq_len and target_concurrency must be positive")

    w_gib = model_weight_bytes(model, weight_precision) / GIB
    kv_per_tok = compute_kv_bytes_per_token(model, kv_precision, seq_len)
    kv_per_seq_gib = (kv_per_tok * seq_len) / GIB
    total_kv_gib = kv_per_seq_gib * target_concurrency

    usable_per_chip = accel.memory_gib * accel.usable_memory_fraction - accel.runtime_overhead_gib
    if usable_per_chip <= 0:
        raise ValueError(f"Non-positive usable memory for {accel.key}")

    # Activation buffer scales weakly per chip; for tiny SRAM chips use proportional reserve
    act_per_chip = min(activation_buffer_gib, usable_per_chip * 0.10)
    net_per_chip = usable_per_chip - act_per_chip
    total_required_gib = w_gib + total_kv_gib
    raw_chips = max(1, math.ceil(total_required_gib / net_per_chip))
    min_chips = _next_valid_tp(raw_chips, accel)

    total_net_gib = min_chips * net_per_chip
    kv_headroom_gib = max(0.0, total_net_gib - w_gib)
    max_conc = int(math.floor(kv_headroom_gib / kv_per_seq_gib)) if kv_per_seq_gib > 0 else 0

    return FitAnalysis(
        accelerator_key=accel.key,
        model_key=model.key,
        weight_precision=weight_precision.upper(),
        kv_precision=kv_precision.upper(),
        seq_len=seq_len,
        target_concurrency=target_concurrency,
        weight_gib=round(w_gib, 3),
        kv_per_seq_gib=round(kv_per_seq_gib, 4),
        total_kv_gib=round(total_kv_gib, 3),
        usable_gib_per_chip=round(usable_per_chip, 3),
        min_chips=min_chips,
        fits_single_chip=(min_chips == 1),
        kv_headroom_gib_at_min_chips=round(kv_headroom_gib, 3),
        max_concurrency_at_min_chips=max_conc,
    )


def all_reduce_latency_ms(
    tp_degree: int,
    hidden_dim: int,
    batch_tokens: int,
    n_layers: int,
    dtype_bytes: int = 2,
    interconnect_bidir_gbs: float = 900.0,
    link_latency_us: float = 3.0,
    collective_efficiency: float = 0.72,
) -> float:
    """Analytical Ring/Tree All-Reduce time in ms for one transformer forward step (2 all-reduces/layer).

    Ring all-reduce transfers 2 * (P - 1) / P * M bytes per rank over unidirectional link bandwidth
    (half of bidirectional bandwidth) plus fixed synchronisation latency per collective.
    """
    if tp_degree <= 1:
        return 0.0
    if interconnect_bidir_gbs <= 0 or collective_efficiency <= 0:
        raise ValueError("Interconnect bandwidth and efficiency must be positive")

    uni_bw_bytes_per_s = (interconnect_bidir_gbs / 2.0) * GB_DEC * collective_efficiency
    msg_bytes = batch_tokens * hidden_dim * dtype_bytes
    ring_factor = 2.0 * (tp_degree - 1) / tp_degree
    n_collectives = 2 * n_layers  # One after attention output proj, one after MLP down proj

    bw_time_s = (ring_factor * msg_bytes) / uni_bw_bytes_per_s
    # Tree/ring startup latency scales gently with log2(tp)
    lat_time_s = (link_latency_us * 1e-6) * (1.0 + 0.35 * math.log2(tp_degree))
    return n_collectives * (bw_time_s + lat_time_s) * 1000.0


@dataclass(frozen=True)
class XLABucketAnalysis:
    """Padding waste and compilation budget for static-shape XLA/Neuron compilers."""

    buckets: Tuple[int, ...]
    mean_actual_len: float
    mean_padded_len: float
    padding_waste_fraction: float
    effective_compute_multiplier: float
    bucket_count: int
    estimated_cold_compile_s: float


def xla_bucket_waste(
    sequence_lengths: Sequence[int],
    buckets: Sequence[int] = (128, 512, 1024, 2048, 4096, 8192, 16384),
    compile_s_per_bucket: float = 18.0,
) -> XLABucketAnalysis:
    """Compute average padding waste when mapping variable-length requests to static XLA shape buckets."""
    if not sequence_lengths:
        raise ValueError("sequence_lengths must be non-empty")
    sorted_buckets = tuple(sorted(set(buckets)))
    if not sorted_buckets or sorted_buckets[0] <= 0:
        raise ValueError("buckets must contain positive integers")

    total_actual = 0.0
    total_padded = 0.0
    max_b = sorted_buckets[-1]
    for length in sequence_lengths:
        if length <= 0:
            raise ValueError("All sequence lengths must be positive")
        padded = max_b
        for b in sorted_buckets:
            if b >= length:
                padded = b
                break
        total_actual += length
        total_padded += padded

    n = len(sequence_lengths)
    mean_actual = total_actual / n
    mean_padded = total_padded / n
    waste_frac = (total_padded - total_actual) / total_padded if total_padded > 0 else 0.0
    multiplier = total_padded / total_actual

    return XLABucketAnalysis(
        buckets=sorted_buckets,
        mean_actual_len=round(mean_actual, 2),
        mean_padded_len=round(mean_padded, 2),
        padding_waste_fraction=round(waste_frac, 4),
        effective_compute_multiplier=round(multiplier, 4),
        bucket_count=len(sorted_buckets),
        estimated_cold_compile_s=round(len(sorted_buckets) * compile_s_per_bucket, 1),
    )


@dataclass(frozen=True)
class ServingSimulation:
    """Analytical roofline + TCO simulation for a (accelerator, model, workload) operating point."""

    accelerator_key: str
    accelerator_name: str
    vendor: str
    model_key: str
    weight_precision: str
    kv_precision: str
    tp_degree: int
    batch_size: int
    prompt_len: int
    decode_len: int
    fits_single_chip: bool
    max_concurrency: int
    ttft_ms: float
    itl_ms: float
    all_reduce_itl_ms: float
    all_reduce_share: float
    agg_decode_tok_s: float
    per_user_tok_s: float
    hourly_cluster_usd: float
    usd_per_1m_output_tokens: float
    watts_per_1k_tok_s: float
    decode_regime: str  # "memory_bound" | "compute_bound"
    notes: str


def simulate_serving_point(
    accel: AcceleratorProfile,
    model: ModelSpec,
    weight_precision: str = "FP8",
    kv_precision: str = "BF16",
    batch_size: int = 16,
    prompt_len: int = 2048,
    decode_len: int = 512,
    tp_override: Optional[int] = None,
    xla_padding_overhead: float = 0.0,
) -> ServingSimulation:
    """Analytical Tier T0 serving simulation combining fit, roofline, all-reduce, and TCO.

    All outputs are explicitly analytical/simulated bounds (`SIMULATED (Tier T0)`), not
    fabricated live hardware measurements.
    """
    if batch_size <= 0 or prompt_len <= 0 or decode_len <= 0:
        raise ValueError("batch_size, prompt_len, and decode_len must be positive")

    total_seq = prompt_len + decode_len
    fit = single_card_fit(
        accel=accel,
        model=model,
        weight_precision=weight_precision,
        kv_precision=kv_precision,
        seq_len=total_seq,
        target_concurrency=batch_size,
    )
    tp = tp_override if tp_override is not None else fit.min_chips
    if tp < fit.min_chips:
        raise ValueError(
            f"tp_override={tp} cannot fit {model.key} ({weight_precision}) at batch={batch_size}, seq={total_seq}; min_chips={fit.min_chips}"
        )

    # Effective per-chip FLOPs & bandwidth
    peak_tflops_chip = accel.peak_tflops(weight_precision)
    eff_flops_cluster = tp * peak_tflops_chip * 1e12 * accel.typical_compute_efficiency
    eff_bw_cluster = tp * accel.bandwidth_gbs * GB_DEC * accel.typical_bw_efficiency

    # XLA static-shape padding penalty if applicable
    pad_mult = 1.0 + (xla_padding_overhead if accel.xla_static_compilation else 0.0)

    # --- Prefill (TTFT for one incoming prompt at concurrency=1 or microbatch) ---
    # 2 * active_params FLOPs per token + attention FLOPs (4 * n_layers * hidden * seq^2 / 2)
    active_params = model.active_params_b * 1e9
    prefill_tokens = prompt_len * pad_mult
    prefill_gemm_flops = 2.0 * active_params * prefill_tokens
    prefill_attn_flops = 2.0 * model.n_layers * model.hidden_dim * (prefill_tokens**2)
    prefill_compute_s = (prefill_gemm_flops + prefill_attn_flops) / eff_flops_cluster

    w_active_bytes = active_weight_bytes(model, weight_precision)
    prefill_mem_s = w_active_bytes / eff_bw_cluster
    prefill_ar_ms = all_reduce_latency_ms(
        tp_degree=tp,
        hidden_dim=model.hidden_dim,
        batch_tokens=int(round(prefill_tokens)),
        n_layers=model.n_layers,
        dtype_bytes=2,
        interconnect_bidir_gbs=accel.interconnect_bidir_gbs,
    )
    ttft_ms = max(prefill_compute_s, prefill_mem_s) * 1000.0 + prefill_ar_ms

    # --- Decode (steady-state step at midpoint context = prompt_len + decode_len/2) ---
    mid_ctx = int(round((prompt_len + decode_len * 0.5) * pad_mult))
    kv_per_tok_bytes = compute_kv_bytes_per_token(model, kv_precision, mid_ctx)
    kv_read_bytes = batch_size * mid_ctx * kv_per_tok_bytes
    decode_bytes = w_active_bytes + kv_read_bytes
    decode_mem_s = decode_bytes / eff_bw_cluster

    decode_gemm_flops = 2.0 * active_params * batch_size
    decode_attn_flops = 4.0 * model.n_layers * model.hidden_dim * batch_size * mid_ctx
    decode_compute_s = (decode_gemm_flops + decode_attn_flops) / eff_flops_cluster

    decode_regime = "compute_bound" if decode_compute_s > decode_mem_s else "memory_bound"

    decode_ar_ms = all_reduce_latency_ms(
        tp_degree=tp,
        hidden_dim=model.hidden_dim,
        batch_tokens=batch_size,
        n_layers=model.n_layers,
        dtype_bytes=2,
        interconnect_bidir_gbs=accel.interconnect_bidir_gbs,
    )

    # Small kernel launch & scheduler floor per step (higher on multi-chip/non-CUDA stacks)
    launch_floor_ms = 0.8 if accel.family == "nvidia_gpu" else (
        1.1 if accel.family == "amd_gpu" else (
            0.25 if accel.family == "sram_asic" else 1.2
        )
    )
    itl_ms = max(decode_mem_s, decode_compute_s) * 1000.0 + decode_ar_ms + launch_floor_ms
    ar_share = decode_ar_ms / itl_ms if itl_ms > 0 else 0.0

    per_user_tok_s = 1000.0 / itl_ms
    agg_decode_tok_s = batch_size * per_user_tok_s

    hourly_cluster_usd = tp * accel.planning_usd_per_hr
    tokens_per_hour = agg_decode_tok_s * 3600.0
    usd_per_1m_out = (hourly_cluster_usd / tokens_per_hour) * 1e6 if tokens_per_hour > 0 else float("inf")

    total_watts = tp * accel.tdp_watts
    watts_per_1k_tok_s = (total_watts / agg_decode_tok_s) * 1000.0 if agg_decode_tok_s > 0 else float("inf")

    return ServingSimulation(
        accelerator_key=accel.key,
        accelerator_name=accel.name,
        vendor=accel.vendor,
        model_key=model.key,
        weight_precision=weight_precision.upper(),
        kv_precision=kv_precision.upper(),
        tp_degree=tp,
        batch_size=batch_size,
        prompt_len=prompt_len,
        decode_len=decode_len,
        fits_single_chip=(tp == 1),
        max_concurrency=fit.max_concurrency_at_min_chips if tp == fit.min_chips else int(
            math.floor((tp * (fit.usable_gib_per_chip - min(2.0, fit.usable_gib_per_chip * 0.10)) - fit.weight_gib) / fit.kv_per_seq_gib)
        ),
        ttft_ms=round(ttft_ms, 2),
        itl_ms=round(itl_ms, 2),
        all_reduce_itl_ms=round(decode_ar_ms, 2),
        all_reduce_share=round(ar_share, 4),
        agg_decode_tok_s=round(agg_decode_tok_s, 1),
        per_user_tok_s=round(per_user_tok_s, 2),
        hourly_cluster_usd=round(hourly_cluster_usd, 2),
        usd_per_1m_output_tokens=round(usd_per_1m_out, 4),
        watts_per_1k_tok_s=round(watts_per_1k_tok_s, 1),
        decode_regime=decode_regime,
        notes=accel.notes,
    )


def compare_accelerators_for_model(
    model_key: str,
    accelerator_keys: Iterable[str],
    weight_precision: str = "FP8",
    kv_precision: str = "BF16",
    batch_size: int = 16,
    prompt_len: int = 2048,
    decode_len: int = 512,
    xla_padding_overhead: float = 0.18,
) -> List[ServingSimulation]:
    """Compare multiple accelerators on identical model/workload settings, sorted by USD/1M output tokens."""
    if model_key not in MODELS:
        raise KeyError(f"Unknown model key: {model_key}")
    model = MODELS[model_key]
    results: List[ServingSimulation] = []
    for k in accelerator_keys:
        if k not in ACCELERATORS:
            raise KeyError(f"Unknown accelerator key: {k}")
        accel = ACCELERATORS[k]
        # Respect native precision constraints (e.g., TPU v5e / Apple Silicon running W4A16 or BF16 if requested)
        eff_prec = weight_precision
        if accel.family == "apple_silicon" and weight_precision.upper() == "FP8":
            eff_prec = "W4A16"
        results.append(
            simulate_serving_point(
                accel=accel,
                model=model,
                weight_precision=eff_prec,
                kv_precision=kv_precision,
                batch_size=batch_size,
                prompt_len=prompt_len,
                decode_len=decode_len,
                xla_padding_overhead=xla_padding_overhead,
            )
        )
    results.sort(key=lambda r: r.usd_per_1m_output_tokens)
    return results
