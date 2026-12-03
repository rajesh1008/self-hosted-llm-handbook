"""Model architectures, quantisation profiles, and hardware topologies for MoE serving.

All benchmark-derived and case-study parameters are synthetic or derived from
published architectural specifications for deterministic Tier T0 CPU modelling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

GB_DECIMAL = 1_000_000_000
GIB_BINARY = 1_073_741_824


@dataclass(frozen=True)
class QuantProfile:
    """Weight and activation precision specification."""

    name: str
    weight_bits: float
    scale_bits: float
    zero_bits: float
    group_size: int
    activation_bytes_dispatch: float
    activation_bytes_combine: float
    non_quantised_bits: float = 16.0

    @property
    def effective_bits_per_param(self) -> float:
        if self.group_size <= 0:
            return self.weight_bits
        return self.weight_bits + (self.scale_bits + self.zero_bits) / self.group_size

    @property
    def effective_bytes_per_param(self) -> float:
        return self.effective_bits_per_param / 8.0


QUANT_PROFILES: Dict[str, QuantProfile] = {
    "bf16": QuantProfile(
        name="BF16",
        weight_bits=16.0,
        scale_bits=0.0,
        zero_bits=0.0,
        group_size=0,
        activation_bytes_dispatch=2.0,
        activation_bytes_combine=2.0,
    ),
    "fp8": QuantProfile(
        name="FP8 (E4M3, g=128)",
        weight_bits=8.0,
        scale_bits=32.0,
        zero_bits=0.0,
        group_size=128,
        activation_bytes_dispatch=1.0,
        activation_bytes_combine=2.0,
    ),
    "fp8_sym": QuantProfile(
        name="FP8 Symmetric Dispatch/Combine",
        weight_bits=8.0,
        scale_bits=32.0,
        zero_bits=0.0,
        group_size=128,
        activation_bytes_dispatch=1.0,
        activation_bytes_combine=1.0,
    ),
    "mxfp4": QuantProfile(
        name="MXFP4 (E2M1, g=32, E8M0)",
        weight_bits=4.0,
        scale_bits=8.0,
        zero_bits=0.0,
        group_size=32,
        activation_bytes_dispatch=1.0,
        activation_bytes_combine=2.0,
    ),
    "int4_awq_g128": QuantProfile(
        name="W4A16 AWQ (g=128)",
        weight_bits=4.0,
        scale_bits=16.0,
        zero_bits=4.0,
        group_size=128,
        activation_bytes_dispatch=2.0,
        activation_bytes_combine=2.0,
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """Architectural specification for a sparse MoE or dense Transformer model."""

    key: str
    name: str
    is_moe: bool
    total_params_b: float
    active_params_b: float
    num_routed_experts: int
    top_k: int
    num_shared_experts: int
    num_layers: int
    num_moe_layers: int
    d_model: int
    d_ff_expert: int
    kv_bytes_per_token_bf16: int
    non_quantised_fraction: float
    osi_licensed: bool
    licence: str
    # Optional calibrated weight override (GB decimal) at a named precision
    # to maintain exact continuity with handbook case-ledger snapshots.
    calibrated_weight_gb: Dict[str, float] | None = None

    @property
    def dense_and_shared_params_b(self) -> float:
        """Parameters executed on every token regardless of routing (embeddings,
        attention, norms, routers, dense FFN layers, and shared experts)."""
        if not self.is_moe or self.num_routed_experts <= 0:
            return self.total_params_b
        # Solve: active = dense_shared + top_k * p_exp
        #        total  = dense_shared + E * p_exp
        # => p_exp = (total - active) / (E - top_k)
        p_exp = self.per_expert_params_b
        return max(0.0, self.active_params_b - self.top_k * p_exp)

    @property
    def per_expert_params_b(self) -> float:
        """Total parameters belonging to one logical routed expert summed across all MoE layers (billions)."""
        if not self.is_moe or self.num_routed_experts <= self.top_k:
            return 0.0
        return (self.total_params_b - self.active_params_b) / (
            self.num_routed_experts - self.top_k
        )

    @property
    def routed_expert_pool_params_b(self) -> float:
        """Total parameters across all E routed experts (billions)."""
        return self.per_expert_params_b * self.num_routed_experts

    @property
    def sparsity_ratio(self) -> float:
        """Ratio of total parameters to active parameters per token."""
        return self.total_params_b / self.active_params_b

    def per_expert_bytes(self, quant: QuantProfile) -> float:
        """Byte footprint of one logical routed expert summed across all MoE layers."""
        if not self.is_moe or self.num_routed_experts <= 0:
            return 0.0
        # Routed experts are linear FFN weights and are fully quantised.
        if self.calibrated_weight_gb:
            for k, val in self.calibrated_weight_gb.items():
                if k == quant.name or k.lower() in quant.name.lower():
                    # Scale routed pool proportionally to calibrated total
                    routed_frac = self.routed_expert_pool_params_b / self.total_params_b
                    return (val * GB_DECIMAL * routed_frac) / self.num_routed_experts
        return self.per_expert_params_b * 1e9 * quant.effective_bytes_per_param

    def dense_and_shared_bytes(self, quant: QuantProfile) -> float:
        """Byte footprint of all non-routed parameters (replicated under pure EP).

        Only embeddings, lm_head, norms, and gating routers (capped at dense_and_shared_params_b)
        remain at non_quantised_bits; remaining dense/attention/shared-expert linear layers
        use quant.effective_bytes_per_param.
        """
        if self.calibrated_weight_gb:
            for k, val in self.calibrated_weight_gb.items():
                if k == quant.name or k.lower() in quant.name.lower():
                    routed_b = self.per_expert_bytes(quant) * self.num_routed_experts
                    return max(0.0, val * GB_DECIMAL - routed_b)
        dense_params = self.dense_and_shared_params_b * 1e9
        # Non-quantised embeddings/heads/norms live inside dense_and_shared; cap at 30% of dense_params
        nq_params = min(
            dense_params * 0.30,
            self.total_params_b * 1e9 * self.non_quantised_fraction,
        )
        q_dense_params = max(0.0, dense_params - nq_params)
        return (
            q_dense_params * quant.effective_bytes_per_param
            + nq_params * (quant.non_quantised_bits / 8.0)
        )

    def weight_bytes(self, quant: QuantProfile) -> float:
        """Total checkpoint weight footprint in raw bytes."""
        if self.calibrated_weight_gb:
            for k, val in self.calibrated_weight_gb.items():
                if k == quant.name or k.lower() in quant.name.lower():
                    return val * GB_DECIMAL
        if self.is_moe and self.num_routed_experts > 0:
            return (
                self.dense_and_shared_bytes(quant)
                + self.per_expert_bytes(quant) * self.num_routed_experts
            )
        total_params = self.total_params_b * 1e9
        nq = self.non_quantised_fraction
        q_bytes = total_params * (1.0 - nq) * quant.effective_bytes_per_param
        nq_bytes = total_params * nq * (quant.non_quantised_bits / 8.0)
        return q_bytes + nq_bytes


MODELS: Dict[str, ModelSpec] = {
    "deepseek_v3": ModelSpec(
        key="deepseek_v3",
        name="DeepSeek-V3 / R1 (671B-A37B)",
        is_moe=True,
        total_params_b=671.0,
        active_params_b=37.0,
        num_routed_experts=256,
        top_k=8,
        num_shared_experts=1,
        num_layers=61,
        num_moe_layers=58,
        d_model=7168,
        d_ff_expert=2048,
        kv_bytes_per_token_bf16=70_272,  # MLA compressed latent cache (576 * 61 * 2 B)
        non_quantised_fraction=0.03,
        osi_licensed=True,
        licence="MIT",
    ),
    "qwen3_235b_a22b": ModelSpec(
        key="qwen3_235b_a22b",
        name="Qwen3-235B-A22B",
        is_moe=True,
        total_params_b=235.0,
        active_params_b=22.0,
        num_routed_experts=128,
        top_k=8,
        num_shared_experts=0,
        num_layers=94,
        num_moe_layers=94,
        d_model=4096,
        d_ff_expert=1536,
        kv_bytes_per_token_bf16=192_512,  # 94 layers * 2 * 4 kv_heads * 128 * 2 B
        non_quantised_fraction=0.03,
        osi_licensed=True,
        licence="Apache-2.0",
    ),
    "gpt_oss_120b": ModelSpec(
        key="gpt_oss_120b",
        name="gpt-oss-120b (117B-A5.1B)",
        is_moe=True,
        total_params_b=117.0,
        active_params_b=5.1,
        num_routed_experts=128,
        top_k=4,
        num_shared_experts=0,
        num_layers=36,
        num_moe_layers=36,
        d_model=2880,
        d_ff_expert=2880,
        kv_bytes_per_token_bf16=37_018,  # Matches Ch8 case ledger: 32,768 tokens = 1.213 GB
        non_quantised_fraction=0.04,
        osi_licensed=True,
        licence="Apache-2.0",
        calibrated_weight_gb={"mxfp4": 69.6},  # Matches Ch8 Aldermoor upper bound
    ),
    "gemma4_26b_a4b": ModelSpec(
        key="gemma4_26b_a4b",
        name="Gemma 4 26B-A4B",
        is_moe=True,
        total_params_b=26.0,
        active_params_b=4.0,
        num_routed_experts=128,
        top_k=8,
        num_shared_experts=1,
        num_layers=30,
        num_moe_layers=30,
        d_model=2560,
        d_ff_expert=768,
        kv_bytes_per_token_bf16=61_440,  # Hybrid sliding+global effective planning rate
        non_quantised_fraction=0.04,
        osi_licensed=True,
        licence="Apache-2.0",
    ),
    "mixtral_8x7b": ModelSpec(
        key="mixtral_8x7b",
        name="Mixtral 8x7B (46.7B-A12.9B)",
        is_moe=True,
        total_params_b=46.7,
        active_params_b=12.9,
        num_routed_experts=8,
        top_k=2,
        num_shared_experts=0,
        num_layers=32,
        num_moe_layers=32,
        d_model=4096,
        d_ff_expert=14336,
        kv_bytes_per_token_bf16=131_072,  # 32 * 2 * 8 * 128 * 2 B
        non_quantised_fraction=0.03,
        osi_licensed=True,
        licence="Apache-2.0",
    ),
    "qwen35_397b": ModelSpec(
        key="qwen35_397b",
        name="Qwen3.5-397B-A17B",
        is_moe=True,
        total_params_b=397.0,
        active_params_b=17.0,
        num_routed_experts=256,
        top_k=8,
        num_shared_experts=1,
        num_layers=60,
        num_moe_layers=60,
        d_model=5120,
        d_ff_expert=1536,
        kv_bytes_per_token_bf16=122_880,
        non_quantised_fraction=0.03,
        osi_licensed=True,
        licence="Apache-2.0",
        calibrated_weight_gb={"mxfp4": 211.0},  # Matches Ch5 Nilgiri Labs case ledger
    ),
    "gemma4_31b_dense": ModelSpec(
        key="gemma4_31b_dense",
        name="Gemma 4 31B Dense",
        is_moe=False,
        total_params_b=31.0,
        active_params_b=31.0,
        num_routed_experts=0,
        top_k=0,
        num_shared_experts=0,
        num_layers=60,
        num_moe_layers=0,
        d_model=5376,
        d_ff_expert=0,
        kv_bytes_per_token_bf16=59_820,  # Matches Ch8: 44,500 tok contract = 2.662 GB
        non_quantised_fraction=0.03,
        osi_licensed=True,
        licence="Apache-2.0",
        calibrated_weight_gb={"fp8": 30.7},  # Matches Ch5/Ch8 Saffron ADR-0002
    ),
    "llama33_70b_dense": ModelSpec(
        key="llama33_70b_dense",
        name="Llama-3.3 70B Dense",
        is_moe=False,
        total_params_b=70.6,
        active_params_b=70.6,
        num_routed_experts=0,
        top_k=0,
        num_shared_experts=0,
        num_layers=80,
        num_moe_layers=0,
        d_model=8192,
        d_ff_expert=0,
        kv_bytes_per_token_bf16=327_680,  # 80 * 2 * 8 * 128 * 2 B
        non_quantised_fraction=0.03,
        osi_licensed=False,
        licence="Llama-3.3-Community",
    ),
}


@dataclass(frozen=True)
class HardwareSpec:
    """Accelerator or unified-memory node specification for roofline and fabric modelling."""

    key: str
    name: str
    hbm_capacity_gb: float  # Decimal GB (10^9 B)
    usable_memory_gb: float  # After OS/CUDA runtime reserve (decimal GB)
    hbm_bandwidth_gb_s: float  # Effective sustainable memory bandwidth (GB/s)
    compute_tflops_bf16: float  # Peak dense tensor core TFLOPS (BF16)
    compute_tflops_fp8: float  # Peak dense tensor core TFLOPS (FP8)
    mfu_prefill: float  # Sustained compute utilisation during prefill
    mfu_decode: float  # Sustained compute utilisation during compute-bound decode
    bw_efficiency: float  # Fraction of peak HBM bandwidth achieved
    nvlink_domain_gpus: int  # Max GPUs in single NVLink domain
    nvlink_unidir_gb_s: float  # Per-GPU unidirectional NVLink bandwidth (GB/s)
    ib_unidir_gb_s: float  # Per-GPU unidirectional inter-node IB/RoCE bandwidth (GB/s)
    a2a_latency_intra_us: float  # Fixed collective launch + sync latency inside NVLink (µs)
    a2a_latency_inter_us: float  # Fixed collective launch + sync latency across IB (µs)
    monthly_cost_usd_per_gpu: float  # Planning monthly dedicated cost per GPU (USD)

    @property
    def hbm_capacity_gib(self) -> float:
        return (self.hbm_capacity_gb * GB_DECIMAL) / GIB_BINARY

    @property
    def usable_memory_gib(self) -> float:
        return (self.usable_memory_gb * GB_DECIMAL) / GIB_BINARY

    @property
    def effective_hbm_bw_gb_s(self) -> float:
        return self.hbm_bandwidth_gb_s * self.bw_efficiency

    def effective_tflops(self, quant: QuantProfile, is_prefill: bool) -> float:
        peak = (
            self.compute_tflops_fp8
            if quant.weight_bits <= 8.0 and quant.activation_bytes_dispatch <= 1.0
            else self.compute_tflops_bf16
        )
        return peak * (self.mfu_prefill if is_prefill else self.mfu_decode)


HARDWARE: Dict[str, HardwareSpec] = {
    "h100_sxm": HardwareSpec(
        key="h100_sxm",
        name="NVIDIA H100 SXM 80 GB",
        hbm_capacity_gb=80.0,
        usable_memory_gb=72.0,  # Matches Ch5/Ch8: 80 GB - 8 GB CUDA/runtime reserve
        hbm_bandwidth_gb_s=3350.0,
        compute_tflops_bf16=989.0,
        compute_tflops_fp8=1979.0,
        mfu_prefill=0.50,
        mfu_decode=0.40,
        bw_efficiency=0.75,
        nvlink_domain_gpus=8,
        nvlink_unidir_gb_s=450.0,  # 900 GB/s bidir -> 450 GB/s unidir per GPU
        ib_unidir_gb_s=50.0,  # 400 Gb/s NDR InfiniBand per GPU = 50 GB/s unidir
        a2a_latency_intra_us=22.0,
        a2a_latency_inter_us=65.0,
        monthly_cost_usd_per_gpu=4008.0,  # Matches Ch2 case ledger
    ),
    "b200_nvl72": HardwareSpec(
        key="b200_nvl72",
        name="NVIDIA GB200 NVL72 (per B200 GPU)",
        hbm_capacity_gb=192.0,
        usable_memory_gb=180.0,
        hbm_bandwidth_gb_s=8000.0,
        compute_tflops_bf16=2250.0,
        compute_tflops_fp8=4500.0,
        mfu_prefill=0.52,
        mfu_decode=0.42,
        bw_efficiency=0.78,
        nvlink_domain_gpus=72,
        nvlink_unidir_gb_s=900.0,  # 1800 GB/s bidir NVLink 5
        ib_unidir_gb_s=50.0,
        a2a_latency_intra_us=18.0,
        a2a_latency_inter_us=55.0,
        monthly_cost_usd_per_gpu=7200.0,  # Planning estimate
    ),
    "deskside_128gb": HardwareSpec(
        key="deskside_128gb",
        name="Desk-side 128 GB Unified Memory Box",
        hbm_capacity_gb=128.0,
        usable_memory_gb=96.0,  # Matches Ch5 Nilgiri Labs: 75% of 128 GB
        hbm_bandwidth_gb_s=546.0,
        compute_tflops_bf16=38.0,
        compute_tflops_fp8=38.0,
        mfu_prefill=0.55,
        mfu_decode=0.45,
        bw_efficiency=0.80,
        nvlink_domain_gpus=1,
        nvlink_unidir_gb_s=0.0,
        ib_unidir_gb_s=0.0,
        a2a_latency_intra_us=0.0,
        a2a_latency_inter_us=0.0,
        monthly_cost_usd_per_gpu=180.0,  # Amortised 36-mo + power estimate
    ),
}
