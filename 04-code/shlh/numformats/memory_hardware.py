"""Effective bit-width calculator, memory footprint auditor, and hardware Tensor Core matrix.

Distinguishes strictly between:
  - bits vs bytes (1 byte = 8 bits)
  - decimal gigabytes (1 GB = 10^9 bytes) vs binary gibibytes (1 GiB = 2^30 = 1,073,741,824 bytes)
  - nominal element bit-width (e.g. "4-bit") vs effective bits per parameter including
    per-group scales, zero-points, super-block metadata, and unquantised model layers
    (token embeddings, lm_head, RMSNorm, MoE router gates).
"""

from __future__ import annotations

from dataclasses import dataclass

DECIMAL_GB = 1_000_000_000.0
BINARY_GIB = float(1 << 30)  # 1,073,741,824 bytes


@dataclass(frozen=True)
class EffectiveBitSpec:
    """Exact storage accounting for a weight format."""

    name: str
    element_bits: float
    group_size: int | None
    scale_bits_per_group: float
    zero_point_bits_per_group: float
    super_block_size: int | None = None
    super_block_overhead_bits: float = 0.0
    notes: str = ""

    @property
    def metadata_bits_per_param(self) -> float:
        meta = 0.0
        if self.group_size is not None and self.group_size > 0:
            meta += (self.scale_bits_per_group + self.zero_point_bits_per_group) / float(
                self.group_size
            )
        if self.super_block_size is not None and self.super_block_size > 0:
            meta += self.super_block_overhead_bits / float(self.super_block_size)
        return meta

    @property
    def effective_bits_per_param(self) -> float:
        return self.element_bits + self.metadata_bits_per_param

    @property
    def effective_bytes_per_param(self) -> float:
        return self.effective_bits_per_param / 8.0

    @property
    def metadata_overhead_pct(self) -> float:
        if self.element_bits <= 0.0:
            return 0.0
        return 100.0 * self.metadata_bits_per_param / self.element_bits


def standard_effective_bit_specs() -> dict[str, EffectiveBitSpec]:
    """Return exact storage specs for every major LLM weight format."""
    specs = [
        EffectiveBitSpec(
            name="FP32",
            element_bits=32.0,
            group_size=None,
            scale_bits_per_group=0.0,
            zero_point_bits_per_group=0.0,
            notes="Unscaled IEEE 754 binary32.",
        ),
        EffectiveBitSpec(
            name="BF16",
            element_bits=16.0,
            group_size=None,
            scale_bits_per_group=0.0,
            zero_point_bits_per_group=0.0,
            notes="Unscaled Brain Floating Point 16.",
        ),
        EffectiveBitSpec(
            name="FP16",
            element_bits=16.0,
            group_size=None,
            scale_bits_per_group=0.0,
            zero_point_bits_per_group=0.0,
            notes="Unscaled IEEE 754 binary16.",
        ),
        EffectiveBitSpec(
            name="FP8_E4M3_per_tensor",
            element_bits=8.0,
            group_size=None,
            scale_bits_per_group=0.0,
            zero_point_bits_per_group=0.0,
            notes="FP8 E4M3 with one FP32 scale per tensor (asymptotically 8.000 bits/param).",
        ),
        EffectiveBitSpec(
            name="FP8_E4M3_block128x128",
            element_bits=8.0,
            group_size=16384,
            scale_bits_per_group=32.0,
            zero_point_bits_per_group=0.0,
            notes="DeepSeek-V3 style 128x128 FP8 weight tiles with one FP32 scale per 16,384 weights.",
        ),
        EffectiveBitSpec(
            name="INT8_per_channel_4096",
            element_bits=8.0,
            group_size=4096,
            scale_bits_per_group=16.0,
            zero_point_bits_per_group=0.0,
            notes="Symmetric INT8 with one FP16 scale per 4,096-element output row.",
        ),
        EffectiveBitSpec(
            name="INT4_sym_g128",
            element_bits=4.0,
            group_size=128,
            scale_bits_per_group=16.0,
            zero_point_bits_per_group=0.0,
            notes="Symmetric INT4 with FP16 scale per 128 elements (4.125 bits/param).",
        ),
        EffectiveBitSpec(
            name="INT4_asym_g128_packed_zp",
            element_bits=4.0,
            group_size=128,
            scale_bits_per_group=16.0,
            zero_point_bits_per_group=4.0,
            notes="AWQ/GPTQ style UINT4 with FP16 scale + packed 4-bit zero-point per 128 elements (4.15625 b/p).",
        ),
        EffectiveBitSpec(
            name="INT4_asym_g64_mlx",
            element_bits=4.0,
            group_size=64,
            scale_bits_per_group=16.0,
            zero_point_bits_per_group=16.0,
            notes="MLX 4-bit g64 affine: FP16 scale + FP16 bias per 64 elements (4.500 bits/param).",
        ),
        EffectiveBitSpec(
            name="INT4_asym_g32_mlx",
            element_bits=4.0,
            group_size=32,
            scale_bits_per_group=16.0,
            zero_point_bits_per_group=16.0,
            notes="MLX 4-bit g32 affine: FP16 scale + FP16 bias per 32 elements (5.000 bits/param).",
        ),
        EffectiveBitSpec(
            name="GGUF_Q4_0",
            element_bits=4.0,
            group_size=32,
            scale_bits_per_group=16.0,
            zero_point_bits_per_group=0.0,
            notes="GGUF legacy Q4_0: 32 x 4-bit weights + one FP16 delta per block = 18 bytes/32 (4.500 b/p).",
        ),
        EffectiveBitSpec(
            name="GGUF_Q4_K",
            element_bits=4.0,
            group_size=32,
            scale_bits_per_group=6.0,
            zero_point_bits_per_group=6.0,
            super_block_size=256,
            super_block_overhead_bits=32.0,
            notes="GGUF Q4_K super-block (256 weights = 144 bytes): 128B weights + 12B packed 6-bit scales/mins + 4B FP16 d/dmin (4.500 b/p).",
        ),
        EffectiveBitSpec(
            name="OCP_MXFP4",
            element_bits=4.0,
            group_size=32,
            scale_bits_per_group=8.0,
            zero_point_bits_per_group=0.0,
            notes="OCP MXFP4: 32 x E2M1 weights + one 8-bit E8M0 scale = 17 bytes/32 (4.250 bits/param).",
        ),
        EffectiveBitSpec(
            name="NVIDIA_NVFP4",
            element_bits=4.0,
            group_size=16,
            scale_bits_per_group=8.0,
            zero_point_bits_per_group=0.0,
            notes="NVIDIA NVFP4: 16 x E2M1 weights + one 8-bit FP8 E4M3 scale = 9 bytes/16 (4.500 bits/param, + negligible per-tensor FP32 scale).",
        ),
    ]
    return {s.name: s for s in specs}


@dataclass(frozen=True)
class ModelFootprintAudit:
    """Exact weight-memory footprint accounting for a full LLM checkpoint."""

    model_name: str
    total_params: int
    unquantised_params: int
    quantised_params: int
    unquantised_bits: float
    format_name: str
    quant_effective_bits: float
    blended_bits_per_param: float
    naive_nominal_bytes: float
    actual_bytes: float
    actual_gb_decimal: float
    actual_gib_binary: float
    excess_over_naive_gb: float
    excess_over_naive_pct: float
    fits_single_h100_80gb: bool
    h100_headroom_gb: float
    fits_single_b200_180gb: bool
    b200_headroom_gb: float


def audit_model_footprint(
    model_name: str,
    total_params: int,
    unquantised_params: int,
    quant_spec: EffectiveBitSpec,
    unquantised_bits: float = 16.0,
    nominal_bits: float | None = None,
) -> ModelFootprintAudit:
    """Audit actual weight storage vs naive 'N * nominal_bits / 8' claims.

    Unquantised parameters represent embedding tables, lm_head, norms, and MoE routers
    retained in BF16/FP16 (or FP32) to preserve output logit fidelity.
    """
    if total_params <= 0:
        raise ValueError("total_params must be positive")
    if unquantised_params < 0 or unquantised_params > total_params:
        raise ValueError("unquantised_params must lie in [0, total_params]")

    q_params = total_params - unquantised_params
    nom_b = quant_spec.element_bits if nominal_bits is None else nominal_bits

    naive_bytes = total_params * (nom_b / 8.0)
    actual_bytes = (
        q_params * quant_spec.effective_bytes_per_param
        + unquantised_params * (unquantised_bits / 8.0)
    )
    blended_bits = (actual_bytes * 8.0) / float(total_params)

    actual_gb = actual_bytes / DECIMAL_GB
    actual_gib = actual_bytes / BINARY_GIB
    naive_gb = naive_bytes / DECIMAL_GB
    excess_gb = actual_gb - naive_gb
    excess_pct = 100.0 * (actual_bytes - naive_bytes) / naive_bytes if naive_bytes > 0 else 0.0

    # Usable HBM after ~2 GB CUDA context / driver / workspace reserve (planning bound)
    h100_usable_gb = 78.0
    b200_usable_gb = 176.0

    return ModelFootprintAudit(
        model_name=model_name,
        total_params=total_params,
        unquantised_params=unquantised_params,
        quantised_params=q_params,
        unquantised_bits=unquantised_bits,
        format_name=quant_spec.name,
        quant_effective_bits=quant_spec.effective_bits_per_param,
        blended_bits_per_param=blended_bits,
        naive_nominal_bytes=naive_bytes,
        actual_bytes=actual_bytes,
        actual_gb_decimal=actual_gb,
        actual_gib_binary=actual_gib,
        excess_over_naive_gb=excess_gb,
        excess_over_naive_pct=excess_pct,
        fits_single_h100_80gb=actual_gb <= h100_usable_gb,
        h100_headroom_gb=h100_usable_gb - actual_gb,
        fits_single_b200_180gb=actual_gb <= b200_usable_gb,
        b200_headroom_gb=b200_usable_gb - actual_gb,
    )


@dataclass(frozen=True)
class HardwareFormatSupport:
    """Native matrix-engine format support for an accelerator generation."""

    architecture: str
    representative_sku: str
    fp32_tf32: str
    bf16_fp16: str
    fp8_e4m3_e5m2: str
    int8: str
    int4: str
    mxfp4_nvfp4: str
    fp4_execution_mode: str
    fp8_quirks_and_notes: str


def hardware_format_matrix() -> list[HardwareFormatSupport]:
    """Return the exact native Tensor Core / Matrix Engine format matrix across silicon families."""
    return [
        HardwareFormatSupport(
            architecture="NVIDIA Ampere (SM80)",
            representative_sku="A100 80 GB SXM",
            fp32_tf32="Native (TF32 MMA)",
            bf16_fp16="Native",
            fp8_e4m3_e5m2="Software dequant only",
            int8="Native",
            int4="Native (legacy INT4 MMA)",
            mxfp4_nvfp4="Software dequant only",
            fp4_execution_mode="W4A16 software dequant in registers (Marlin/CUTLASS)",
            fp8_quirks_and_notes="No FP8 Tensor Cores; FP8 weights must be upcast to FP16/BF16 before MMA.",
        ),
        HardwareFormatSupport(
            architecture="NVIDIA Hopper (SM90)",
            representative_sku="H100 80 GB / H200 141 GB",
            fp32_tf32="Native (TF32 WGMMA)",
            bf16_fp16="Native",
            fp8_e4m3_e5m2="Native OCP (E4M3FN & E5M2)",
            int8="Native",
            int4="Software dequant only",
            mxfp4_nvfp4="Software dequant only",
            fp4_execution_mode="W4A16 or W4A8 weight-only dequant to BF16/FP8 (saves bandwidth, not FLOPs)",
            fp8_quirks_and_notes="WGMMA FP8 uses 14-bit FP22-like internal accumulation before periodic FP32 promotion (DeepSeek-V3 finding).",
        ),
        HardwareFormatSupport(
            architecture="NVIDIA Blackwell (SM100 / SM120)",
            representative_sku="B200 180 GB / GB200 / RTX 5090",
            fp32_tf32="Native (TF32 tcgen05)",
            bf16_fp16="Native",
            fp8_e4m3_e5m2="Native OCP (incl. MXFP8)",
            int8="Native",
            int4="Legacy / superseded by FP4",
            mxfp4_nvfp4="Native hardware MMA (MXFP4 & NVFP4 + FP6)",
            fp4_execution_mode="W4A4 native microscaled Tensor Cores (2x FP8 dense TFLOPs)",
            fp8_quirks_and_notes="Hardware block-scale multiply fused in Tensor Core pipeline for E8M0 (MXFP4/MXFP8) and E4M3 (NVFP4).",
        ),
        HardwareFormatSupport(
            architecture="NVIDIA Rubin (R100 / VR200, announced 2026)",
            representative_sku="Vera Rubin NVL72 (vendor-announced spec)",
            fp32_tf32="Native",
            bf16_fp16="Native",
            fp8_e4m3_e5m2="Native OCP",
            int8="Native",
            int4="Superseded by NVFP4",
            mxfp4_nvfp4="Native NVFP4 / MXFP4 primary compute path",
            fp4_execution_mode="W4A4 native NVFP4 Tensor Cores (announced architecture; not locally measured)",
            fp8_quirks_and_notes="Designed around NVFP4 for both inference and low-precision training; specs quoted from vendor architecture disclosures.",
        ),
        HardwareFormatSupport(
            architecture="AMD CDNA3",
            representative_sku="Instinct MI300X 192 GB / MI325X 256 GB",
            fp32_tf32="Native FP32 (no TF32)",
            bf16_fp16="Native",
            fp8_e4m3_e5m2="Native FNUZ (E4M3FNUZ bias 8, max 240; E5M2FNUZ)",
            int8="Native",
            int4="Software dequant only",
            mxfp4_nvfp4="Software dequant only",
            fp4_execution_mode="W4A16 software dequant in shader cores",
            fp8_quirks_and_notes="CRITICAL: E4M3FNUZ is NOT bit-compatible with OCP E4M3FN (bias 8 vs 7, max 240 vs 448, 0x80 is NaN).",
        ),
        HardwareFormatSupport(
            architecture="AMD CDNA4",
            representative_sku="Instinct MI350X / MI355X 288 GB",
            fp32_tf32="Native FP32",
            bf16_fp16="Native",
            fp8_e4m3_e5m2="Native OCP (E4M3FN & E5M2)",
            int8="Native",
            int4="Software dequant / MXFP4 preferred",
            mxfp4_nvfp4="Native OCP MXFP4 & MXFP6 (not NVFP4)",
            fp4_execution_mode="W4A4 native OCP MXFP4 matrix instructions",
            fp8_quirks_and_notes="Converged from FNUZ to OCP FP8 and adopted OCP MXFP4/MXFP6 open standard.",
        ),
        HardwareFormatSupport(
            architecture="Apple Silicon (M4 / M5 family)",
            representative_sku="M5 Pro 48 GB / M5 Max 128 GB / M5 Ultra 512 GB",
            fp32_tf32="Native FP32",
            bf16_fp16="Native FP16 & BF16 (Metal 3.1+ / M5 Neural Accelerators)",
            fp8_e4m3_e5m2="Software / Metal shader conversion",
            int8="Native SIMD / Neural Accelerator paths",
            int4="Fused weight-only affine dequant (MLX / Metal)",
            mxfp4_nvfp4="Software / fused Metal dequant (no native FP4 MMA)",
            fp4_execution_mode="W4A16 fused group-quantised Metal kernels (g32/g64/g128)",
            fp8_quirks_and_notes="Decode is unified-memory bandwidth-bound; group size directly shifts effective bytes/param (g32 = 5.0 b/p vs g64 = 4.5 b/p).",
        ),
    ]
