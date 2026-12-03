"""Roofline, precision, GEMM arithmetic-intensity, and interconnect modelling (Chapter 21).

All memory capacities distinguish binary GiB (2**30 bytes, which GPU vendors market
as "GB" on HBM stacks such as 80 GiB on H100) from decimal GB (10**9 bytes, which
all vendors use for memory bandwidth in GB/s and interconnect bandwidth in GB/s).
All Tensor Core figures are dense (non-sparse) peak TFLOP/s unless explicitly stated.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Tuple

GIB = 1024 ** 3
GB_DEC = 10 ** 9
TB_DEC = 10 ** 12


@dataclass(frozen=True)
class PrecisionSpec:
    """Numeric format specification for LLM weights and activations."""
    name: str
    effective_bits: float
    exponent_bits: int
    mantissa_bits: int
    scale_overhead_bits: float = 0.0
    notes: str = ""

    @property
    def bytes_per_element(self) -> float:
        return self.effective_bits / 8.0


PRECISIONS: Dict[str, PrecisionSpec] = {
    "FP32": PrecisionSpec("FP32", 32.0, 8, 23, 0.0, "IEEE 754 single precision; master accumulators"),
    "TF32": PrecisionSpec("TF32", 32.0, 8, 10, 0.0, "19-bit Tensor Core format stored in 32-bit FP32 containers"),
    "FP16": PrecisionSpec("FP16", 16.0, 5, 10, 0.0, "IEEE 754 half precision; narrow dynamic range"),
    "BF16": PrecisionSpec("BF16", 16.0, 8, 7, 0.0, "Brain float 16; FP32 exponent range with 7 mantissa bits"),
    "FP8_E4M3": PrecisionSpec("FP8_E4M3", 8.0, 4, 3, 0.0, "Forward weights/activations; max normal 448"),
    "FP8_E5M2": PrecisionSpec("FP8_E5M2", 8.0, 5, 2, 0.0, "Wider dynamic range (max 57,344); gradients / outlier channels"),
    "INT8": PrecisionSpec("INT8", 8.0, 0, 7, 0.0, "Signed 8-bit integer; requires per-channel/per-token scales"),
    "NVFP4": PrecisionSpec("NVFP4", 4.5, 2, 1, 0.5, "Blackwell E2M1 FP4 with one FP8 E4M3 scale per 16 values (+0.5 bit/elem)"),
    "MXFP4": PrecisionSpec("MXFP4", 4.25, 2, 1, 0.25, "OCP Microscaling E2M1 FP4 with one E8M0 scale per 32 values (+0.25 bit/elem)"),
    "FP4_RAW": PrecisionSpec("FP4_RAW", 4.0, 2, 1, 0.0, "Raw 4-bit payload ignoring block-scale overhead (asymptotic lower bound)"),
}


@dataclass(frozen=True)
class AcceleratorSpec:
    """Published or roadmap hardware specification for an inference accelerator."""
    key: str
    vendor: str
    name: str
    architecture: str
    status: str  # "production" | "roadmap_planning" | "unified_memory_planning"
    sm_or_cu_count: int
    warp_size: int
    memory_gib: float                 # binary GiB (e.g. 80 GiB H100 HBM3)
    hbm_type: str
    bandwidth_gbs: float              # decimal GB/s (10**9 B/s)
    l2_cache_mib: float
    shared_mem_per_sm_kib: float      # SRAM / LDS per SM or CU in KiB
    regs_per_sm_32bit: int            # 32-bit registers per SM/CU
    max_warps_per_sm: int
    max_blocks_per_sm: int
    interconnect_type: str
    interconnect_bidir_gbs: float     # decimal GB/s bidirectional per device
    tdp_watts: int
    # Dense (non-sparse) peak TFLOP/s (or TOPS for INT8) keyed by precision family
    dense_tflops: Dict[str, float]
    notes: str = ""

    @property
    def memory_decimal_gb(self) -> float:
        return self.memory_gib * GIB / GB_DEC

    @property
    def bandwidth_tibs(self) -> float:
        return self.bandwidth_gbs * GB_DEC / (1024 ** 4)

    def peak_tflops(self, precision: str) -> float:
        family = _precision_family(precision)
        if family not in self.dense_tflops:
            raise ValueError(
                f"{self.name} does not advertise native Tensor/Matrix Core throughput for {precision} (family={family})"
            )
        return self.dense_tflops[family]


def _precision_family(precision: str) -> str:
    p = precision.upper()
    if p in ("FP8", "FP8_E4M3", "FP8_E5M2"):
        return "FP8"
    if p in ("FP4", "NVFP4", "MXFP4", "FP4_RAW"):
        return "FP4"
    if p in ("FP16", "BF16"):
        return "BF16"
    return p


ACCELERATORS: Dict[str, AcceleratorSpec] = {
    "a100_sxm4_80g": AcceleratorSpec(
        key="a100_sxm4_80g",
        vendor="NVIDIA",
        name="NVIDIA A100 SXM4 80 GB",
        architecture="Ampere (SM 8.0)",
        status="production",
        sm_or_cu_count=108,
        warp_size=32,
        memory_gib=80.0,
        hbm_type="HBM2e",
        bandwidth_gbs=2039.0,
        l2_cache_mib=40.0,
        shared_mem_per_sm_kib=164.0,
        regs_per_sm_32bit=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        interconnect_type="NVLink 3.0",
        interconnect_bidir_gbs=600.0,
        tdp_watts=400,
        dense_tflops={"FP32": 19.5, "TF32": 156.0, "BF16": 312.0, "INT8": 624.0},
        notes="No native FP8/FP4 Tensor Cores; 2:4 sparsity doubles dense Tensor Core peaks.",
    ),
    "h100_sxm5_80g": AcceleratorSpec(
        key="h100_sxm5_80g",
        vendor="NVIDIA",
        name="NVIDIA H100 SXM5 80 GB",
        architecture="Hopper (SM 9.0)",
        status="production",
        sm_or_cu_count=132,
        warp_size=32,
        memory_gib=80.0,
        hbm_type="HBM3",
        bandwidth_gbs=3350.0,
        l2_cache_mib=50.0,
        shared_mem_per_sm_kib=228.0,
        regs_per_sm_32bit=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        interconnect_type="NVLink 4.0",
        interconnect_bidir_gbs=900.0,
        tdp_watts=700,
        dense_tflops={"FP32": 67.0, "TF32": 494.7, "BF16": 989.4, "FP8": 1978.9, "INT8": 1978.9},
        notes="Transformer Engine FP8, TMA async copy, Thread Block Clusters; dense peaks = half of 2:4 sparse datasheet headline.",
    ),
    "h200_sxm_141g": AcceleratorSpec(
        key="h200_sxm_141g",
        vendor="NVIDIA",
        name="NVIDIA H200 SXM 141 GB",
        architecture="Hopper (SM 9.0)",
        status="production",
        sm_or_cu_count=132,
        warp_size=32,
        memory_gib=141.0,
        hbm_type="HBM3e",
        bandwidth_gbs=4800.0,
        l2_cache_mib=50.0,
        shared_mem_per_sm_kib=228.0,
        regs_per_sm_32bit=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        interconnect_type="NVLink 4.0",
        interconnect_bidir_gbs=900.0,
        tdp_watts=700,
        dense_tflops={"FP32": 67.0, "TF32": 494.7, "BF16": 989.4, "FP8": 1978.9, "INT8": 1978.9},
        notes="Identical Hopper compute die to H100 SXM5 paired with 141 GiB HBM3e (+76.25% capacity, +43.28% bandwidth).",
    ),
    "b200_sxm_192g": AcceleratorSpec(
        key="b200_sxm_192g",
        vendor="NVIDIA",
        name="NVIDIA B200 SXM 192 GB",
        architecture="Blackwell (SM 10.0)",
        status="production",
        sm_or_cu_count=148,
        warp_size=32,
        memory_gib=192.0,
        hbm_type="HBM3e",
        bandwidth_gbs=8000.0,
        l2_cache_mib=96.0,
        shared_mem_per_sm_kib=228.0,
        regs_per_sm_32bit=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        interconnect_type="NVLink 5.0",
        interconnect_bidir_gbs=1800.0,
        tdp_watts=1000,
        dense_tflops={"FP32": 80.0, "TF32": 1125.0, "BF16": 2250.0, "FP8": 4500.0, "INT8": 4500.0, "FP4": 9000.0},
        notes="Dual-reticle coherent package (10 TB/s NV-HBI), 2nd-gen Transformer Engine with native NVFP4/MXFP4 Tensor Cores.",
    ),
    "gb200_nvl72_slice": AcceleratorSpec(
        key="gb200_nvl72_slice",
        vendor="NVIDIA",
        name="NVIDIA GB200 NVL72 (per-GPU slice)",
        architecture="Blackwell (SM 10.0)",
        status="production",
        sm_or_cu_count=148,
        warp_size=32,
        memory_gib=192.0,
        hbm_type="HBM3e",
        bandwidth_gbs=8000.0,
        l2_cache_mib=96.0,
        shared_mem_per_sm_kib=228.0,
        regs_per_sm_32bit=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        interconnect_type="NVLink 5.0 (72-GPU NVSwitch) + 900 GB/s NVLink-C2C",
        interconnect_bidir_gbs=1800.0,
        tdp_watts=1200,
        dense_tflops={"FP32": 80.0, "TF32": 1125.0, "BF16": 2250.0, "FP8": 4500.0, "INT8": 4500.0, "FP4": 9000.0},
        notes="Rack-scale 72-GPU coherent NVLink domain for large MoE expert parallelism and disaggregated serving.",
    ),
    "rubin_r100_planning": AcceleratorSpec(
        key="rubin_r100_planning",
        vendor="NVIDIA",
        name="NVIDIA Rubin (R100 roadmap planning)",
        architecture="Vera Rubin (roadmap)",
        status="roadmap_planning",
        sm_or_cu_count=176,
        warp_size=32,
        memory_gib=288.0,
        hbm_type="HBM4",
        bandwidth_gbs=13000.0,
        l2_cache_mib=128.0,
        shared_mem_per_sm_kib=256.0,
        regs_per_sm_32bit=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        interconnect_type="NVLink 6.0 (roadmap)",
        interconnect_bidir_gbs=3600.0,
        tdp_watts=1400,
        dense_tflops={"BF16": 5000.0, "FP8": 10000.0, "FP4": 20000.0},
        notes="Roadmap planning trajectory only (HBM4 2048-bit interface, NVLink 6); not shipped production telemetry.",
    ),
    "mi300x_192g": AcceleratorSpec(
        key="mi300x_192g",
        vendor="AMD",
        name="AMD Instinct MI300X 192 GB",
        architecture="CDNA 3",
        status="production",
        sm_or_cu_count=304,
        warp_size=64,
        memory_gib=192.0,
        hbm_type="HBM3",
        bandwidth_gbs=5300.0,
        l2_cache_mib=256.0,
        shared_mem_per_sm_kib=64.0,
        regs_per_sm_32bit=131072,
        max_warps_per_sm=32,
        max_blocks_per_sm=32,
        interconnect_type="Infinity Fabric (8x links)",
        interconnect_bidir_gbs=896.0,
        tdp_watts=750,
        dense_tflops={"FP32": 163.4, "BF16": 1307.4, "FP8": 2614.9, "INT8": 2614.9},
        notes="8 XCD chiplet design; 64-lane wavefronts; 256 MiB Infinity Cache; ROCm/HIP software stack.",
    ),
    "mi325x_256g": AcceleratorSpec(
        key="mi325x_256g",
        vendor="AMD",
        name="AMD Instinct MI325X 256 GB",
        architecture="CDNA 3",
        status="production",
        sm_or_cu_count=304,
        warp_size=64,
        memory_gib=256.0,
        hbm_type="HBM3e",
        bandwidth_gbs=6000.0,
        l2_cache_mib=256.0,
        shared_mem_per_sm_kib=64.0,
        regs_per_sm_32bit=131072,
        max_warps_per_sm=32,
        max_blocks_per_sm=32,
        interconnect_type="Infinity Fabric",
        interconnect_bidir_gbs=896.0,
        tdp_watts=1000,
        dense_tflops={"FP32": 163.4, "BF16": 1307.4, "FP8": 2614.9, "INT8": 2614.9},
        notes="CDNA 3 compute chiplets paired with 256 GiB HBM3e (+33.3% capacity over MI300X).",
    ),
    "mi350x_288g": AcceleratorSpec(
        key="mi350x_288g",
        vendor="AMD",
        name="AMD Instinct MI350X 288 GB",
        architecture="CDNA 4",
        status="production",
        sm_or_cu_count=256,
        warp_size=64,
        memory_gib=288.0,
        hbm_type="HBM3e",
        bandwidth_gbs=8000.0,
        l2_cache_mib=256.0,
        shared_mem_per_sm_kib=128.0,
        regs_per_sm_32bit=131072,
        max_warps_per_sm=32,
        max_blocks_per_sm=32,
        interconnect_type="Infinity Fabric",
        interconnect_bidir_gbs=1075.0,
        tdp_watts=1000,
        dense_tflops={"BF16": 2300.0, "FP8": 4600.0, "FP4": 9200.0},
        notes="CDNA 4 architecture adding native FP4 and FP6 matrix instructions with 288 GiB HBM3e.",
    ),
    "tpu_v5p": AcceleratorSpec(
        key="tpu_v5p",
        vendor="Google",
        name="Google Cloud TPU v5p",
        architecture="TPU v5p (4x 128x128 MXU)",
        status="production",
        sm_or_cu_count=4,
        warp_size=128,
        memory_gib=95.0,
        hbm_type="HBM2e",
        bandwidth_gbs=2765.0,
        l2_cache_mib=128.0,
        shared_mem_per_sm_kib=32768.0,
        regs_per_sm_32bit=0,
        max_warps_per_sm=1,
        max_blocks_per_sm=1,
        interconnect_type="3D Torus ICI (4,800 Gbps)",
        interconnect_bidir_gbs=600.0,
        tdp_watts=450,
        dense_tflops={"BF16": 459.0, "INT8": 918.0},
        notes="Systolic-array MXU architecture programmed via XLA/Pallas rather than SIMT threads; 3D torus ICI.",
    ),
    "tpu_v6e_trillium": AcceleratorSpec(
        key="tpu_v6e_trillium",
        vendor="Google",
        name="Google Cloud TPU v6e (Trillium)",
        architecture="TPU v6e (256x256 MXU)",
        status="production",
        sm_or_cu_count=2,
        warp_size=256,
        memory_gib=32.0,
        hbm_type="HBM3",
        bandwidth_gbs=1640.0,
        l2_cache_mib=128.0,
        shared_mem_per_sm_kib=32768.0,
        regs_per_sm_32bit=0,
        max_warps_per_sm=1,
        max_blocks_per_sm=1,
        interconnect_type="2D Torus ICI (3,200 Gbps)",
        interconnect_bidir_gbs=400.0,
        tdp_watts=250,
        dense_tflops={"BF16": 918.0, "INT8": 1836.0},
        notes="Inference-optimised systolic MXU (256x256); high compute-to-bandwidth ridge point.",
    ),
    "m5_pro_48g": AcceleratorSpec(
        key="m5_pro_48g",
        vendor="Apple",
        name="Apple M5 Pro 48 GB (Unified Memory)",
        architecture="Apple Silicon (Part II planning)",
        status="unified_memory_planning",
        sm_or_cu_count=20,
        warp_size=32,
        memory_gib=44.70,  # 48 decimal GB = 44.70 GiB
        hbm_type="LPDDR5X Unified",
        bandwidth_gbs=307.0,
        l2_cache_mib=16.0,
        shared_mem_per_sm_kib=32.0,
        regs_per_sm_32bit=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        interconnect_type="Unified SoC Fabric (zero PCIe copy)",
        interconnect_bidir_gbs=307.0,
        tdp_watts=65,
        dense_tflops={"BF16": 21.8},
        notes="Chapter 9 achieved prompt compute (21.8 TFLOP/s) and 307 GB/s unified memory bandwidth.",
    ),
    "m5_max_128g": AcceleratorSpec(
        key="m5_max_128g",
        vendor="Apple",
        name="Apple M5 Max 128 GB (Unified Memory)",
        architecture="Apple Silicon (Part II planning)",
        status="unified_memory_planning",
        sm_or_cu_count=40,
        warp_size=32,
        memory_gib=119.21,  # 128 decimal GB = 119.21 GiB
        hbm_type="LPDDR5X Unified",
        bandwidth_gbs=614.0,
        l2_cache_mib=32.0,
        shared_mem_per_sm_kib=32.0,
        regs_per_sm_32bit=65536,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        interconnect_type="Unified SoC Fabric (zero PCIe copy)",
        interconnect_bidir_gbs=614.0,
        tdp_watts=120,
        dense_tflops={"BF16": 43.41},
        notes="Chapter 9 achieved prompt compute (43.41 TFLOP/s) and 614 GB/s unified memory bandwidth.",
    ),
}


@dataclass(frozen=True)
class GemmRooflineResult:
    """Analytical roofline assessment for a single GEMM C[M, N] = A[M, K] @ B[K, N]."""
    accelerator: str
    precision: str
    m: int
    n: int
    k: int
    flops: float
    bytes_transferred: float
    arithmetic_intensity: float     # FLOP / byte
    ridge_point: float              # FLOP / byte (effective)
    regime: str                     # "memory_bound" | "compute_bound" | "ridge"
    compute_time_us: float
    memory_time_us: float
    roofline_time_us: float
    achieved_tflops: float
    achieved_bandwidth_gbs: float
    compute_utilisation_pct: float
    bandwidth_utilisation_pct: float
    critical_m: Optional[float]


def ridge_point_flops_per_byte(
    spec: AcceleratorSpec,
    precision: str,
    compute_eff: float = 1.0,
    bw_eff: float = 1.0,
) -> float:
    """Return the hardware roofline ridge point I_ridge in FLOP/byte.

    I_ridge = (Peak_FLOP/s * compute_eff) / (Peak_Bytes/s * bw_eff)
            = (Peak_TFLOP/s * 1e12 * compute_eff) / (Peak_GB/s * 1e9 * bw_eff)
            = (Peak_TFLOP/s * 1000 * compute_eff) / (Peak_GB/s * bw_eff).
    """
    if compute_eff <= 0 or bw_eff <= 0:
        raise ValueError("compute_eff and bw_eff must be strictly positive")
    peak_flops = spec.peak_tflops(precision) * 1e12 * compute_eff
    peak_bps = spec.bandwidth_gbs * 1e9 * bw_eff
    return peak_flops / peak_bps


def critical_batch_size(
    n: int,
    k: int,
    spec: AcceleratorSpec,
    precision: str,
    act_bytes: Optional[float] = None,
    weight_bytes: Optional[float] = None,
    out_bytes: Optional[float] = None,
    compute_eff: float = 1.0,
    bw_eff: float = 1.0,
) -> Optional[float]:
    """Exact token/batch count M* where GEMM(M, N, K) reaches the roofline ridge point.

    Setting I(M) = 2 M N K / (M K b_a + K N b_w + M N b_o) = I_ridge yields:
        M * (2 N K - I_ridge * (K b_a + N b_o)) = I_ridge * K N b_w
        M* = (I_ridge * b_w) / (2 - I_ridge * (b_a / N + b_o / K)).

    Returns None if the denominator is <= 0 (meaning the matrix dimensions N, K are
    too small for this GEMM to ever become compute-bound regardless of M).
    """
    if n <= 0 or k <= 0:
        raise ValueError("Matrix dimensions N and K must be positive integers")
    default_b = PRECISIONS[precision.upper()].bytes_per_element if precision.upper() in PRECISIONS else _default_bytes(precision)
    b_a = default_b if act_bytes is None else act_bytes
    b_w = default_b if weight_bytes is None else weight_bytes
    b_o = default_b if out_bytes is None else out_bytes
    i_ridge = ridge_point_flops_per_byte(spec, precision, compute_eff=compute_eff, bw_eff=bw_eff)
    denom = 2.0 - i_ridge * (b_a / n + b_o / k)
    if denom <= 0.0:
        return None
    return (i_ridge * b_w) / denom


def _default_bytes(precision: str) -> float:
    p = precision.upper()
    mapping = {"FP32": 4.0, "TF32": 4.0, "FP16": 2.0, "BF16": 2.0, "FP8": 1.0, "INT8": 1.0, "FP4": 0.5}
    if p in PRECISIONS:
        return PRECISIONS[p].bytes_per_element
    if p in mapping:
        return mapping[p]
    raise ValueError(f"Unknown precision: {precision}")


def gemm_analysis(
    m: int,
    n: int,
    k: int,
    spec: AcceleratorSpec,
    precision: str,
    act_bytes: Optional[float] = None,
    weight_bytes: Optional[float] = None,
    out_bytes: Optional[float] = None,
    compute_eff: float = 1.0,
    bw_eff: float = 1.0,
) -> GemmRooflineResult:
    """Compute exact roofline metrics for GEMM C[M, N] = A[M, K] @ B[K, N].

    Assumes ideal on-chip tiling (each operand read/written once to HBM) to produce
    a strict hardware lower bound on execution time.
    """
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError("M, N, K must all be strictly positive integers")
    default_b = _default_bytes(precision)
    b_a = default_b if act_bytes is None else act_bytes
    b_w = default_b if weight_bytes is None else weight_bytes
    b_o = default_b if out_bytes is None else out_bytes
    if b_a <= 0 or b_w <= 0 or b_o <= 0:
        raise ValueError("Operand byte widths must be positive")

    flops = 2.0 * m * n * k
    total_bytes = m * k * b_a + k * n * b_w + m * n * b_o
    ai = flops / total_bytes
    i_ridge = ridge_point_flops_per_byte(spec, precision, compute_eff=compute_eff, bw_eff=bw_eff)

    eff_flops_s = spec.peak_tflops(precision) * 1e12 * compute_eff
    eff_bytes_s = spec.bandwidth_gbs * 1e9 * bw_eff

    t_compute_s = flops / eff_flops_s
    t_mem_s = total_bytes / eff_bytes_s
    t_roof_s = max(t_compute_s, t_mem_s)

    if math.isclose(ai, i_ridge, rel_tol=1e-3):
        regime = "ridge"
    elif ai < i_ridge:
        regime = "memory_bound"
    else:
        regime = "compute_bound"

    achieved_tflops = (flops / t_roof_s) / 1e12
    achieved_bw_gbs = (total_bytes / t_roof_s) / 1e9
    compute_util = 100.0 * (achieved_tflops / (spec.peak_tflops(precision) * compute_eff))
    bw_util = 100.0 * (achieved_bw_gbs / (spec.bandwidth_gbs * bw_eff))
    m_star = critical_batch_size(
        n, k, spec, precision, act_bytes=b_a, weight_bytes=b_w, out_bytes=b_o,
        compute_eff=compute_eff, bw_eff=bw_eff,
    )

    return GemmRooflineResult(
        accelerator=spec.key,
        precision=precision,
        m=m,
        n=n,
        k=k,
        flops=flops,
        bytes_transferred=total_bytes,
        arithmetic_intensity=ai,
        ridge_point=i_ridge,
        regime=regime,
        compute_time_us=t_compute_s * 1e6,
        memory_time_us=t_mem_s * 1e6,
        roofline_time_us=t_roof_s * 1e6,
        achieved_tflops=achieved_tflops,
        achieved_bandwidth_gbs=achieved_bw_gbs,
        compute_utilisation_pct=compute_util,
        bandwidth_utilisation_pct=bw_util,
        critical_m=m_star,
    )


def roofline_curve(
    spec: AcceleratorSpec,
    precision: str,
    intensities: Iterable[float],
    compute_eff: float = 1.0,
    bw_eff: float = 1.0,
) -> List[Tuple[float, float]]:
    """Return list of (arithmetic_intensity, achievable_tflops) points on the roofline."""
    peak_tflops = spec.peak_tflops(precision) * compute_eff
    bw_tbs = (spec.bandwidth_gbs / 1000.0) * bw_eff  # TB/s = TFLOP/s per (FLOP/byte)
    out: List[Tuple[float, float]] = []
    for intensity in intensities:
        if intensity <= 0:
            raise ValueError("Arithmetic intensities must be positive")
        out.append((float(intensity), min(peak_tflops, bw_tbs * intensity)))
    return out


@dataclass(frozen=True)
class CollectiveTransferResult:
    """Analytical model for host-device PCIe transfers or ring all-reduce collectives."""
    label: str
    payload_bytes: float
    effective_bw_gbs: float
    transfer_time_us: float
    algorithmic_volume_bytes: float


def pcie_transfer_time_us(
    payload_bytes: float,
    gen: int = 5,
    lanes: int = 16,
    pinned: bool = True,
    fixed_latency_us: float = 5.0,
) -> CollectiveTransferResult:
    """Model PCIe host-to-device transfer time (pinned DMA vs pageable staging).

    PCIe Gen4 x16 unidirectional raw payload bandwidth ≈ 31.51 GB/s (~26 GB/s achievable pinned).
    PCIe Gen5 x16 unidirectional raw payload bandwidth ≈ 63.01 GB/s (~52 GB/s achievable pinned).
    Pageable host memory incurs an extra CPU memcpy into a pinned staging buffer (~45-55% of pinned).
    """
    if payload_bytes < 0:
        raise ValueError("payload_bytes must be non-negative")
    if gen not in (4, 5):
        raise ValueError("Only PCIe Gen4 and Gen5 are modelled")
    if lanes not in (8, 16):
        raise ValueError("Only x8 and x16 lane widths are modelled")
    base_unidir = {4: 31.51, 5: 63.01}[gen] * (lanes / 16.0)
    eff = 0.83 if pinned else 0.42
    eff_bw = base_unidir * eff
    t_us = fixed_latency_us + (payload_bytes / (eff_bw * 1e9)) * 1e6
    label = f"PCIe Gen{gen} x{lanes} ({'pinned' if pinned else 'pageable'})"
    return CollectiveTransferResult(
        label=label,
        payload_bytes=payload_bytes,
        effective_bw_gbs=eff_bw,
        transfer_time_us=t_us,
        algorithmic_volume_bytes=payload_bytes,
    )


def ring_allreduce_time_us(
    payload_bytes: float,
    num_gpus: int,
    unidir_link_bw_gbs: float,
    efficiency: float = 0.80,
    fixed_latency_us: float = 12.0,
) -> CollectiveTransferResult:
    """Analytical ring all-reduce time for tensor-parallel activation synchronisation.

    Each rank sends 2 * (P - 1) / P * M bytes over its unidirectional egress link:
        t = t_lat + (2 * (P - 1) / P) * payload_bytes / (unidir_link_bw * eff).
    For NVLink 4.0 (900 GB/s bidir = 450 GB/s unidir) on 8x H100 SXM5 with NVSwitch,
    bus bandwidth approaches 360-400 GB/s on large payloads; small decode payloads are
    latency-dominated.
    """
    if num_gpus < 1:
        raise ValueError("num_gpus must be >= 1")
    if payload_bytes < 0 or unidir_link_bw_gbs <= 0 or efficiency <= 0:
        raise ValueError("payload_bytes must be >= 0 and bandwidth/efficiency > 0")
    if num_gpus == 1:
        return CollectiveTransferResult(
            label="single_gpu_noop",
            payload_bytes=payload_bytes,
            effective_bw_gbs=unidir_link_bw_gbs * efficiency,
            transfer_time_us=0.0,
            algorithmic_volume_bytes=0.0,
        )
    factor = 2.0 * (num_gpus - 1) / num_gpus
    alg_bytes = factor * payload_bytes
    eff_bw = unidir_link_bw_gbs * efficiency
    t_us = fixed_latency_us + (alg_bytes / (eff_bw * 1e9)) * 1e6
    return CollectiveTransferResult(
        label=f"ring_allreduce_tp{num_gpus}",
        payload_bytes=payload_bytes,
        effective_bw_gbs=eff_bw,
        transfer_time_us=t_us,
        algorithmic_volume_bytes=alg_bytes,
    )
