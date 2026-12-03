"""First-principles LLM inference energy, power, PUE and WUE physics engine.

All hardware and model profiles in this module are synthetic planning baselines
grounded in published datasheet envelopes and earlier handbook chapters
(Chapters 8, 9, 15 and 99). Every energy figure is explicitly decomposed across:
  1. Prefill compute vs memory-bandwidth roofline,
  2. Memory-bandwidth-bound decode with batch-size power scaling,
  3. Full-server host overhead (CPUs, DRAM, NICs, fans, switches) & PSU efficiency,
  4. Idle power amortisation under realistic cluster utilisation u in (0, 1],
  5. Facility Power Usage Effectiveness (PUE) and Water Usage Effectiveness (WUE).

Units convention:
  - Power: Watts (W = J/s) and kilowatts (kW)
  - Energy: Joules (J), Watt-hours (Wh = 3,600 J), kilowatt-hours (kWh = 3.6e6 J)
  - Memory bandwidth: decimal GB/s (10^9 bytes/s)
  - Memory capacity: binary GiB (2^30 bytes) and decimal GB (10^9 bytes) distinguished
  - Water: litres per kWh (L/kWh) and millilitres per 1,000 tokens (mL/1k tok)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

Precision = Literal["bf16", "fp8", "int4"]

PRECISION_WEIGHT_BITS: Dict[Precision, float] = {
    "bf16": 16.0,
    "fp8": 8.25,     # 8-bit weights + block scaling metadata (~0.25 bit/param)
    "int4": 4.50,    # 4-bit group-size-64 quantisation + FP16 scale/zero overhead
}

PRECISION_KV_FACTOR: Dict[Precision, float] = {
    "bf16": 1.0,
    "fp8": 0.5,
    "int4": 0.5,     # KV cache held at FP8 when weights are INT4 in production
}

JOULES_PER_WH: float = 3_600.0
JOULES_PER_KWH: float = 3_600_000.0
BYTES_PER_GB_DEC: float = 1_000_000_000.0
BYTES_PER_GIB_BIN: float = float(1024 ** 3)


@dataclass(frozen=True)
class HardwareProfile:
    """First-principles power, memory, compute and facility envelope for T1-T5 hardware."""

    id: str
    name: str
    tier: str                           # T1, T2, T3, T4, T5
    num_accelerators: int
    memory_gib: float                   # Binary GiB usable accelerator/unified RAM
    mem_bandwidth_gbs: float            # Decimal GB/s aggregate
    peak_tflops_bf16: float             # Dense BF16/FP16 TFLOP/s (10^12 FLOP/s)
    peak_tflops_fp8: float              # FP8 TFLOP/s (native or emulated)
    peak_tflops_int4: float             # INT4/FP4 effective compute TFLOP/s
    tdp_accel_w: float                  # Aggregate accelerator TDP (W)
    active_prefill_accel_w: float       # Sustained compute-bound prefill power (W)
    active_decode_b1_accel_w: float     # Memory-bound B=1 decode power (W)
    idle_accel_w: float                 # Resident-weights idle power (W)
    host_active_w: float                # Host CPU, DRAM, NIC, fan, switch share (W)
    host_idle_w: float                  # Idle host power share (W)
    psu_efficiency: float               # AC-DC conversion efficiency (0 < eta <= 1)
    default_pue: float                  # Facility Power Usage Effectiveness (>= 1.0)
    default_wue_site_l_per_kwh: float   # Direct cooling water L per IT kWh
    default_wue_source_l_per_kwh: float # Indirect generation water L per facility kWh
    embodied_kg_co2e: float             # Scope 3 cradle-to-gate+EoL kgCO2e
    lifetime_years: float               # Depreciation/useful lifetime in years
    bw_efficiency: float                # Achieved fraction of datasheet bandwidth
    mfu_prefill: float                  # Achieved Model FLOPs Utilisation on prefill
    cooling_type: str                   # ambient_air | air_cooled_dc | direct_to_chip_liquid
    notes: str = ""

    def __post_init__(self) -> None:
        if self.num_accelerators <= 0:
            raise ValueError("num_accelerators must be positive")
        if not (0.0 < self.psu_efficiency <= 1.0):
            raise ValueError("psu_efficiency must be in (0, 1]")
        if self.default_pue < 1.0:
            raise ValueError("default_pue must be >= 1.0")
        if not (0.0 < self.bw_efficiency <= 1.0):
            raise ValueError("bw_efficiency must be in (0, 1]")
        if not (0.0 < self.mfu_prefill <= 1.0):
            raise ValueError("mfu_prefill must be in (0, 1]")
        if self.lifetime_years <= 0.0:
            raise ValueError("lifetime_years must be positive")

    @property
    def memory_gb_decimal(self) -> float:
        """Convert binary GiB to decimal GB (10^9 bytes)."""
        return self.memory_gib * BYTES_PER_GIB_BIN / BYTES_PER_GB_DEC

    @property
    def effective_bandwidth_bytes_per_s(self) -> float:
        return self.mem_bandwidth_gbs * BYTES_PER_GB_DEC * self.bw_efficiency

    def effective_flops_per_s(self, precision: Precision) -> float:
        if precision == "bf16":
            peak = self.peak_tflops_bf16
        elif precision == "fp8":
            peak = self.peak_tflops_fp8
        elif precision == "int4":
            peak = self.peak_tflops_int4
        else:
            raise ValueError(f"Unsupported precision: {precision}")
        return peak * 1e12 * self.mfu_prefill

    def ridge_point_flops_per_byte(self, precision: Precision) -> float:
        """Operational intensity ridge point I* = effective FLOP/s / effective B/s."""
        return self.effective_flops_per_s(precision) / self.effective_bandwidth_bytes_per_s

    def it_power_w(self, accel_w: float, host_w: float) -> float:
        """Wall/PDU IT power including host overhead and PSU conversion loss."""
        return (accel_w + host_w) / self.psu_efficiency

    def facility_power_w(
        self, accel_w: float, host_w: float, pue: Optional[float] = None
    ) -> float:
        eff_pue = self.default_pue if pue is None else pue
        if eff_pue < 1.0:
            raise ValueError("pue must be >= 1.0")
        return self.it_power_w(accel_w, host_w) * eff_pue


@dataclass(frozen=True)
class ModelProfile:
    """Architectural parameters driving compute FLOPs, weight bytes and KV-cache bytes."""

    id: str
    name: str
    total_params_b: float               # Total parameters in billions (10^9)
    active_params_b: float              # Active parameters per token (equals total for dense)
    num_layers: int
    full_attn_layers: int               # Global attention layers (<= num_layers for hybrid)
    hidden_size: int
    kv_bytes_per_token_bf16: float      # Dynamic KV cache bytes per token at BF16
    kv_fixed_bytes_bf16: float = 0.0    # Fixed sliding-window KV bytes at BF16 (e.g., Gemma 4)
    is_moe: bool = False

    def __post_init__(self) -> None:
        if self.total_params_b <= 0 or self.active_params_b <= 0:
            raise ValueError("Parameter counts must be positive")
        if self.active_params_b > self.total_params_b:
            raise ValueError("active_params_b cannot exceed total_params_b")
        if self.full_attn_layers > self.num_layers:
            raise ValueError("full_attn_layers cannot exceed num_layers")

    def total_weight_bytes(self, precision: Precision) -> float:
        bits = PRECISION_WEIGHT_BITS[precision]
        return self.total_params_b * 1e9 * bits / 8.0

    def active_weight_bytes(self, precision: Precision) -> float:
        bits = PRECISION_WEIGHT_BITS[precision]
        return self.active_params_b * 1e9 * bits / 8.0

    def kv_bytes_for_context(
        self, context_tokens: float, kv_precision: Precision = "bf16"
    ) -> float:
        if context_tokens < 0:
            raise ValueError("context_tokens must be >= 0")
        factor = PRECISION_KV_FACTOR[kv_precision]
        return (self.kv_fixed_bytes_bf16 + self.kv_bytes_per_token_bf16 * context_tokens) * factor


@dataclass(frozen=True)
class InferenceEnergyResult:
    """Complete decomposed energy, power, throughput and water breakdown for a serving point."""

    hardware_id: str
    model_id: str
    precision: Precision
    kv_precision: Precision
    batch_size: int
    prompt_tokens: int
    output_tokens: int
    prefix_cache_hit_ratio: float
    utilisation: float
    pue: float
    wue_site_l_per_kwh: float
    wue_source_l_per_kwh: float
    fits_memory: bool
    required_memory_gib: float
    available_memory_gib: float

    # Timing & throughput
    prefill_time_s: float               # Per batch of B requests
    decode_step_time_s: float           # Time per decode step across batch B
    decode_total_time_s: float          # L_o * decode_step_time_s
    decode_tps_system: float            # B / decode_step_time_s
    decode_tps_per_user: float          # 1 / decode_step_time_s
    prefill_tps_system: float           # (B * prompt_tokens) / prefill_time_s
    arithmetic_intensity_decode: float  # FLOP/byte at decode step
    ridge_point: float                  # Hardware FLOP/byte ridge point

    # Power decomposition (Watts)
    accel_prefill_w: float
    accel_decode_w: float
    it_prefill_w: float
    it_decode_w: float
    it_idle_w: float
    facility_prefill_w: float
    facility_decode_w: float
    facility_idle_w: float
    effective_avg_facility_w: float     # Time-weighted active + idle facility power

    # Energy per token (Joules / token)
    j_per_prompt_tok_active: float      # Facility J per prompt token
    j_per_output_tok_active: float      # Facility J per output token
    j_per_total_tok_active: float       # Facility J per total (prompt+output) token
    j_per_total_tok_idle_overhead: float
    j_per_total_tok_all_in: float       # Active + idle facility J/tok
    j_per_output_tok_all_in: float      # All request energy attributed to output tokens

    # Practical units: Wh / 1,000 tokens and Water mL / 1,000 tokens
    wh_per_1k_total_tokens: float
    wh_per_1k_output_tokens: float
    water_site_ml_per_1k_total_tokens: float
    water_total_ml_per_1k_total_tokens: float

    # Component shares of all-in energy (sum to 1.0)
    share_prefill: float
    share_decode: float
    share_idle: float


def build_hardware_catalog() -> Dict[str, HardwareProfile]:
    """Canonical T1-T5 hardware profiles aligned with handbook Chapters 8, 9, 15 and 99."""
    profiles = [
        HardwareProfile(
            id="m5_pro_48g",
            name="Apple MacBook Pro M5 Pro (48 GB)",
            tier="T1",
            num_accelerators=1,
            memory_gib=35.0,            # 48 GB minus 13 GB macOS/apps/overhead reserve (Ch9)
            mem_bandwidth_gbs=307.0,    # Ch8/Ch9 planning baseline
            peak_tflops_bf16=43.6,      # MFU 0.50 -> 21.8 TFLOP/s achieved (matches Ch15)
            peak_tflops_fp8=43.6,       # No separate 2x FP8 path on Apple GPU
            peak_tflops_int4=43.6,      # Dequantised to FP16 in compute units
            tdp_accel_w=45.0,
            active_prefill_accel_w=40.0,
            active_decode_b1_accel_w=26.0,
            idle_accel_w=4.0,
            host_active_w=12.0,
            host_idle_w=4.0,
            psu_efficiency=0.90,
            default_pue=1.00,           # Wall-plug measurement; office HVAC analysed separately
            default_wue_site_l_per_kwh=0.0,
            default_wue_source_l_per_kwh=3.20,
            embodied_kg_co2e=280.0,
            lifetime_years=4.0,
            bw_efficiency=0.78,
            mfu_prefill=0.50,
            cooling_type="ambient_air",
            notes="Saffron Ledger standard engineering laptop (Ch9). 35 GiB usable after OS reserve.",
        ),
        HardwareProfile(
            id="m5_max_128g",
            name="Apple MacBook Pro / Desk-side M5 Max (128 GB)",
            tier="T2",
            num_accelerators=1,
            memory_gib=96.0,            # 75% wired GPU ceiling (matches Ch5/Ch9 Nilgiri box)
            mem_bandwidth_gbs=614.0,
            peak_tflops_bf16=87.2,
            peak_tflops_fp8=87.2,
            peak_tflops_int4=87.2,
            tdp_accel_w=85.0,
            active_prefill_accel_w=78.0,
            active_decode_b1_accel_w=48.0,
            idle_accel_w=6.0,
            host_active_w=16.0,
            host_idle_w=6.0,
            psu_efficiency=0.91,
            default_pue=1.00,
            default_wue_site_l_per_kwh=0.0,
            default_wue_source_l_per_kwh=3.20,
            embodied_kg_co2e=360.0,
            lifetime_years=4.0,
            bw_efficiency=0.78,
            mfu_prefill=0.50,
            cooling_type="ambient_air",
            notes="Saffron M5 Max pilot & Nilgiri Labs desk-side 128 GB box.",
        ),
        HardwareProfile(
            id="m5_ultra_512g",
            name="Apple Mac Studio M5 Ultra (512 GB)",
            tier="T2",
            num_accelerators=1,
            memory_gib=384.0,
            mem_bandwidth_gbs=1_024.0,
            peak_tflops_bf16=170.0,
            peak_tflops_fp8=170.0,
            peak_tflops_int4=170.0,
            tdp_accel_w=170.0,
            active_prefill_accel_w=155.0,
            active_decode_b1_accel_w=95.0,
            idle_accel_w=14.0,
            host_active_w=35.0,
            host_idle_w=12.0,
            psu_efficiency=0.92,
            default_pue=1.15,           # Small office/lab air-conditioning overhead
            default_wue_site_l_per_kwh=0.0,
            default_wue_source_l_per_kwh=1.60,
            embodied_kg_co2e=620.0,
            lifetime_years=4.5,
            bw_efficiency=0.76,
            mfu_prefill=0.48,
            cooling_type="ambient_air",
            notes="Aldermoor single-analyst evaluation workstation (Ch9).",
        ),
        HardwareProfile(
            id="h100_sxm_1x",
            name="1x NVIDIA H100 SXM 80 GB (1/8 HGX Share)",
            tier="T3",
            num_accelerators=1,
            memory_gib=74.5,            # 80 GB decimal HBM3 = 74.5 GiB binary
            mem_bandwidth_gbs=3_350.0,
            peak_tflops_bf16=989.0,
            peak_tflops_fp8=1_979.0,
            peak_tflops_int4=1_979.0,   # Weight-only INT4 dequantised to FP8/BF16 on Hopper
            tdp_accel_w=700.0,
            active_prefill_accel_w=630.0,
            active_decode_b1_accel_w=350.0,
            idle_accel_w=75.0,
            host_active_w=320.0,        # 1/8 of 2,560 W dual-CPU + DRAM + IB NICs + fans
            host_idle_w=180.0,
            psu_efficiency=0.94,
            default_pue=1.42,           # Pune commercial colocation average
            default_wue_site_l_per_kwh=1.40,
            default_wue_source_l_per_kwh=3.20,
            embodied_kg_co2e=1_800.0,   # 1/8 of 14,400 kgCO2e HGX server LCA
            lifetime_years=4.0,
            bw_efficiency=0.76,
            mfu_prefill=0.52,
            cooling_type="air_cooled_dc",
            notes="Single H100 share inside an air-cooled 8x HGX server.",
        ),
        HardwareProfile(
            id="h100_hgx_8x",
            name="8x NVIDIA H100 SXM HGX Node (640 GB)",
            tier="T3",
            num_accelerators=8,
            memory_gib=596.0,           # 640 GB decimal = 596 GiB binary
            mem_bandwidth_gbs=26_800.0,
            peak_tflops_bf16=7_912.0,
            peak_tflops_fp8=15_832.0,
            peak_tflops_int4=15_832.0,
            tdp_accel_w=5_600.0,
            active_prefill_accel_w=5_040.0,
            active_decode_b1_accel_w=2_800.0,
            idle_accel_w=600.0,
            host_active_w=2_560.0,
            host_idle_w=1_440.0,
            psu_efficiency=0.94,
            default_pue=1.38,
            default_wue_site_l_per_kwh=1.20,
            default_wue_source_l_per_kwh=2.40,
            embodied_kg_co2e=14_400.0,
            lifetime_years=4.0,
            bw_efficiency=0.72,         # Includes NVLink TP all-reduce overhead
            mfu_prefill=0.50,
            cooling_type="air_cooled_dc",
            notes="Full 8x H100 HGX node (10.2 kW peak envelope); Aldermoor air-gapped node.",
        ),
        HardwareProfile(
            id="b200_hgx_8x",
            name="8x NVIDIA B200 SXM HGX Node (1,440 GB, Liquid)",
            tier="T4",
            num_accelerators=8,
            memory_gib=1_341.1,         # 1,440 GB decimal HBM3e
            mem_bandwidth_gbs=64_000.0,
            peak_tflops_bf16=18_000.0,
            peak_tflops_fp8=36_000.0,
            peak_tflops_int4=72_000.0,  # Native Blackwell FP4/NVFP4 Tensor Core path
            tdp_accel_w=8_000.0,
            active_prefill_accel_w=7_200.0,
            active_decode_b1_accel_w=3_840.0,
            idle_accel_w=880.0,
            host_active_w=2_800.0,
            host_idle_w=1_520.0,
            psu_efficiency=0.95,
            default_pue=1.18,
            default_wue_site_l_per_kwh=0.30,
            default_wue_source_l_per_kwh=2.40,
            embodied_kg_co2e=18_400.0,
            lifetime_years=4.0,
            bw_efficiency=0.74,
            mfu_prefill=0.50,
            cooling_type="direct_to_chip_liquid",
            notes="Direct-to-chip liquid-cooled Blackwell 8-GPU node (~11.4 kW sustained, 14.3 kW peak).",
        ),
        HardwareProfile(
            id="gb200_nvl72",
            name="NVIDIA GB200 NVL72 Rack (72 Blackwell GPUs, Liquid)",
            tier="T5",
            num_accelerators=72,
            memory_gib=12_874.6,        # 13,824 GB decimal HBM3e
            mem_bandwidth_gbs=576_000.0,
            peak_tflops_bf16=180_000.0,
            peak_tflops_fp8=360_000.0,
            peak_tflops_int4=720_000.0,
            tdp_accel_w=86_400.0,
            active_prefill_accel_w=77_760.0,
            active_decode_b1_accel_w=41_472.0,
            idle_accel_w=10_800.0,
            host_active_w=24_000.0,     # 36 Grace CPUs + NVLink Switch trays + rack fans
            host_idle_w=12_000.0,
            psu_efficiency=0.96,        # Rack-level 48V/50V DC busbar shelf
            default_pue=1.12,
            default_wue_site_l_per_kwh=0.20,
            default_wue_source_l_per_kwh=1.60,
            embodied_kg_co2e=165_000.0,
            lifetime_years=4.0,
            bw_efficiency=0.72,
            mfu_prefill=0.48,
            cooling_type="direct_to_chip_liquid",
            notes="120 kW rack-scale NVLink-domain Blackwell cluster (Tier T5).",
        ),
    ]
    return {p.id: p for p in profiles}


def build_model_catalog() -> Dict[str, ModelProfile]:
    """Canonical open-weight model profiles matching handbook Chapters 5, 8, 9 and 15."""
    models = [
        ModelProfile(
            id="small_8b",
            name="Llama-class 8B Dense",
            total_params_b=8.0,
            active_params_b=8.0,
            num_layers=32,
            full_attn_layers=32,
            hidden_size=4_096,
            kv_bytes_per_token_bf16=131_072.0,    # 32 layers * 8 KV heads * 128 * 2 * 2 B
            kv_fixed_bytes_bf16=0.0,
            is_moe=False,
        ),
        ModelProfile(
            id="gpt_oss_20b",
            name="gpt-oss-20b (MoE, 3.61B active)",
            total_params_b=20.0,
            active_params_b=3.61,                 # Matches Ch9 / Ch15 exact figure
            num_layers=24,
            full_attn_layers=12,
            hidden_size=2_880,
            kv_bytes_per_token_bf16=49_152.0,
            kv_fixed_bytes_bf16=0.0,
            is_moe=True,
        ),
        ModelProfile(
            id="gemma4_26b_a4b",
            name="Gemma 4 26B-A4B (MoE, 4B active)",
            total_params_b=26.0,
            active_params_b=4.0,
            num_layers=42,
            full_attn_layers=7,
            hidden_size=3_584,
            kv_bytes_per_token_bf16=28_672.0,
            kv_fixed_bytes_bf16=335_544_320.0,    # ~0.336 GB sliding-window buffer
            is_moe=True,
        ),
        ModelProfile(
            id="gemma4_31b",
            name="Gemma 4 31B Dense",
            total_params_b=31.0,
            active_params_b=31.0,
            num_layers=60,
            full_attn_layers=10,                  # Matches Ch8 hybrid attention
            hidden_size=5_120,
            kv_bytes_per_token_bf16=40_960.0,     # Exact Ch8 global-layer KV bytes/token
            kv_fixed_bytes_bf16=839_000_000.0,    # Exact Ch8 0.839 GB sliding-window fixed
            is_moe=False,
        ),
        ModelProfile(
            id="llama_70b",
            name="Llama-class 70B Dense",
            total_params_b=70.0,
            active_params_b=70.0,
            num_layers=80,
            full_attn_layers=80,
            hidden_size=8_192,
            kv_bytes_per_token_bf16=327_680.0,    # 80 * 8 KV heads * 128 * 2 * 2 B
            kv_fixed_bytes_bf16=0.0,
            is_moe=False,
        ),
    ]
    return {m.id: m for m in models}


def evaluate_inference_energy(
    hw: HardwareProfile,
    model: ModelProfile,
    precision: Precision = "fp8",
    batch_size: int = 1,
    prompt_tokens: int = 1_000,
    output_tokens: int = 250,
    prefix_cache_hit_ratio: float = 0.0,
    utilisation: float = 1.0,
    pue: Optional[float] = None,
    wue_site_l_per_kwh: Optional[float] = None,
    wue_source_l_per_kwh: Optional[float] = None,
    kv_precision: Optional[Precision] = None,
) -> InferenceEnergyResult:
    """Compute first-principles J/tok, Wh/1k tok, power and water for a serving point.

    Models a batch of ``batch_size`` concurrent requests, each with ``prompt_tokens``
    input tokens (fraction ``prefix_cache_hit_ratio`` reused from KV prefix cache)
    and ``output_tokens`` generated tokens, under average cluster utilisation
    ``utilisation`` in (0, 1].
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if prompt_tokens < 0 or output_tokens <= 0:
        raise ValueError("prompt_tokens must be >= 0 and output_tokens > 0")
    if not (0.0 <= prefix_cache_hit_ratio <= 1.0):
        raise ValueError("prefix_cache_hit_ratio must be in [0, 1]")
    if not (0.0 < utilisation <= 1.0):
        raise ValueError("utilisation must be in (0, 1]")

    eff_pue = hw.default_pue if pue is None else pue
    eff_wue_site = hw.default_wue_site_l_per_kwh if wue_site_l_per_kwh is None else wue_site_l_per_kwh
    eff_wue_source = hw.default_wue_source_l_per_kwh if wue_source_l_per_kwh is None else wue_source_l_per_kwh
    eff_kv_prec: Precision = ("fp8" if precision in ("fp8", "int4") else "bf16") if kv_precision is None else kv_precision

    if eff_pue < 1.0:
        raise ValueError("pue must be >= 1.0")
    if eff_wue_site < 0.0 or eff_wue_source < 0.0:
        raise ValueError("WUE values must be non-negative")

    # 1. Memory fit check (weights + peak KV cache for B concurrent sequences + 10% activation/runtime buffer)
    weight_bytes_total = model.total_weight_bytes(precision)
    weight_bytes_active = model.active_weight_bytes(precision)
    peak_context = prompt_tokens + output_tokens
    kv_bytes_peak_batch = batch_size * model.kv_bytes_for_context(peak_context, eff_kv_prec)
    # Prefix cache shares the cached prefix across requests if hit > 0, conservative upper bound keeps per-slot KV
    required_bytes = (weight_bytes_total + kv_bytes_peak_batch) * 1.08
    required_gib = required_bytes / BYTES_PER_GIB_BIN
    fits_memory = required_gib <= hw.memory_gib

    bw_eff = hw.effective_bandwidth_bytes_per_s
    flops_eff = hw.effective_flops_per_s(precision)
    ridge_point = hw.ridge_point_flops_per_byte(precision)

    # 2. Prefill phase (across batch_size requests)
    uncached_prompt_per_req = prompt_tokens * (1.0 - prefix_cache_hit_ratio)
    cached_prompt_per_req = prompt_tokens * prefix_cache_hit_ratio
    total_uncached_prompt = batch_size * uncached_prompt_per_req

    if total_uncached_prompt > 0.0:
        # Linear GEMM FLOPs: 2 * N_act * L_uncached_total
        prefill_flops_linear = 2.0 * model.active_params_b * 1e9 * total_uncached_prompt
        # Quadratic full-attention FLOPs across global attention layers:
        # 2 * full_attn_layers * d_model * L_uncached * (L_cached + L_uncached / 2) per req (scaled by 2 for QK^T + AV)
        prefill_flops_attn = (
            batch_size
            * 4.0
            * model.full_attn_layers
            * model.hidden_size
            * uncached_prompt_per_req
            * (cached_prompt_per_req + 0.5 * uncached_prompt_per_req)
        )
        prefill_flops_total = prefill_flops_linear + prefill_flops_attn
        # Bytes moved during prefill: weights read once per chunk + KV written for uncached tokens + cached KV read
        kv_write_bytes = batch_size * model.kv_bytes_for_context(uncached_prompt_per_req, eff_kv_prec)
        kv_cached_read_bytes = (
            batch_size * model.kv_bytes_for_context(cached_prompt_per_req, eff_kv_prec)
            if cached_prompt_per_req > 0
            else 0.0
        )
        prefill_bytes = weight_bytes_active + kv_write_bytes + kv_cached_read_bytes
        prefill_time_s = max(prefill_flops_total / flops_eff, prefill_bytes / bw_eff)
        prefill_intensity = prefill_flops_total / prefill_bytes
        prefill_alpha = min(1.0, prefill_intensity / ridge_point) ** 0.65
        accel_prefill_w = hw.active_decode_b1_accel_w + prefill_alpha * (
            hw.active_prefill_accel_w - hw.active_decode_b1_accel_w
        )
    else:
        prefill_time_s = 0.0
        accel_prefill_w = hw.active_decode_b1_accel_w

    # 3. Decode phase (steady-state batch_size concurrent requests, mean context L_p + L_o/2)
    mean_decode_ctx = prompt_tokens + 0.5 * output_tokens
    kv_bytes_step_batch = batch_size * model.kv_bytes_for_context(mean_decode_ctx, eff_kv_prec)
    # In MoE at high batch size, more experts activate per step; model effective weight read smoothly
    if model.is_moe:
        # Expected fraction of unique experts hit across batch B: 1 - (1 - r)^B where r = active/total
        r_active = model.active_params_b / model.total_params_b
        eff_weight_frac = 1.0 - (1.0 - r_active) ** batch_size
        decode_weight_bytes = weight_bytes_total * max(r_active, eff_weight_frac)
    else:
        decode_weight_bytes = weight_bytes_active

    decode_bytes_step = decode_weight_bytes + kv_bytes_step_batch
    decode_flops_linear = 2.0 * model.active_params_b * 1e9 * batch_size
    decode_flops_attn = 4.0 * model.full_attn_layers * model.hidden_size * mean_decode_ctx * batch_size
    decode_flops_step = decode_flops_linear + decode_flops_attn

    decode_intensity = decode_flops_step / decode_bytes_step
    decode_step_time_s = max(decode_bytes_step / bw_eff, decode_flops_step / flops_eff)
    decode_total_time_s = output_tokens * decode_step_time_s

    decode_alpha = min(1.0, decode_intensity / ridge_point) ** 0.65
    accel_decode_w = hw.active_decode_b1_accel_w + decode_alpha * (
        hw.active_prefill_accel_w - hw.active_decode_b1_accel_w
    )

    # 4. Power layers: accelerator -> IT wall/PDU -> facility (PUE)
    it_prefill_w = hw.it_power_w(accel_prefill_w, hw.host_active_w)
    it_decode_w = hw.it_power_w(accel_decode_w, hw.host_active_w)
    it_idle_w = hw.it_power_w(hw.idle_accel_w, hw.host_idle_w)

    fac_prefill_w = it_prefill_w * eff_pue
    fac_decode_w = it_decode_w * eff_pue
    fac_idle_w = it_idle_w * eff_pue

    # 5. Energy integration over the batch of B requests
    e_prefill_j = fac_prefill_w * prefill_time_s
    e_decode_j = fac_decode_w * decode_total_time_s
    active_time_s = prefill_time_s + decode_total_time_s
    idle_time_s = active_time_s * (1.0 - utilisation) / utilisation
    e_idle_j = fac_idle_w * idle_time_s

    total_time_s = active_time_s + idle_time_s
    effective_avg_fac_w = (e_prefill_j + e_decode_j + e_idle_j) / total_time_s

    total_prompt_tokens_batch = batch_size * prompt_tokens
    total_output_tokens_batch = batch_size * output_tokens
    total_tokens_batch = total_prompt_tokens_batch + total_output_tokens_batch

    e_active_j = e_prefill_j + e_decode_j
    e_all_in_j = e_active_j + e_idle_j

    j_per_prompt_active = (e_prefill_j / total_prompt_tokens_batch) if total_prompt_tokens_batch > 0 else 0.0
    j_per_output_active = e_decode_j / total_output_tokens_batch
    j_per_total_active = e_active_j / total_tokens_batch
    j_per_total_idle = e_idle_j / total_tokens_batch
    j_per_total_all_in = e_all_in_j / total_tokens_batch
    j_per_output_all_in = e_all_in_j / total_output_tokens_batch

    wh_per_1k_total = j_per_total_all_in * 1_000.0 / JOULES_PER_WH
    wh_per_1k_output = j_per_output_all_in * 1_000.0 / JOULES_PER_WH

    # Water accounting:
    # Direct on-site cooling water scales with IT energy (facility_energy / PUE).
    # Indirect electricity-generation water scales with total facility electricity.
    it_kwh_per_1k_total = (wh_per_1k_total / 1_000.0) / eff_pue
    fac_kwh_per_1k_total = wh_per_1k_total / 1_000.0
    water_site_ml_1k = it_kwh_per_1k_total * eff_wue_site * 1_000.0
    water_total_ml_1k = water_site_ml_1k + fac_kwh_per_1k_total * eff_wue_source * 1_000.0

    decode_tps_sys = batch_size / decode_step_time_s
    decode_tps_user = 1.0 / decode_step_time_s
    prefill_tps_sys = (total_prompt_tokens_batch / prefill_time_s) if prefill_time_s > 0 else float("inf")

    return InferenceEnergyResult(
        hardware_id=hw.id,
        model_id=model.id,
        precision=precision,
        kv_precision=eff_kv_prec,
        batch_size=batch_size,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prefix_cache_hit_ratio=prefix_cache_hit_ratio,
        utilisation=utilisation,
        pue=eff_pue,
        wue_site_l_per_kwh=eff_wue_site,
        wue_source_l_per_kwh=eff_wue_source,
        fits_memory=fits_memory,
        required_memory_gib=required_gib,
        available_memory_gib=hw.memory_gib,
        prefill_time_s=prefill_time_s,
        decode_step_time_s=decode_step_time_s,
        decode_total_time_s=decode_total_time_s,
        decode_tps_system=decode_tps_sys,
        decode_tps_per_user=decode_tps_user,
        prefill_tps_system=prefill_tps_sys,
        arithmetic_intensity_decode=decode_intensity,
        ridge_point=ridge_point,
        accel_prefill_w=accel_prefill_w,
        accel_decode_w=accel_decode_w,
        it_prefill_w=it_prefill_w,
        it_decode_w=it_decode_w,
        it_idle_w=it_idle_w,
        facility_prefill_w=fac_prefill_w,
        facility_decode_w=fac_decode_w,
        facility_idle_w=fac_idle_w,
        effective_avg_facility_w=effective_avg_fac_w,
        j_per_prompt_tok_active=j_per_prompt_active,
        j_per_output_tok_active=j_per_output_active,
        j_per_total_tok_active=j_per_total_active,
        j_per_total_tok_idle_overhead=j_per_total_idle,
        j_per_total_tok_all_in=j_per_total_all_in,
        j_per_output_tok_all_in=j_per_output_all_in,
        wh_per_1k_total_tokens=wh_per_1k_total,
        wh_per_1k_output_tokens=wh_per_1k_output,
        water_site_ml_per_1k_total_tokens=water_site_ml_1k,
        water_total_ml_per_1k_total_tokens=water_total_ml_1k,
        share_prefill=e_prefill_j / e_all_in_j,
        share_decode=e_decode_j / e_all_in_j,
        share_idle=e_idle_j / e_all_in_j,
    )


def sweep_batch_sizes(
    hw: HardwareProfile,
    model: ModelProfile,
    batch_sizes: List[int],
    precision: Precision = "fp8",
    prompt_tokens: int = 1_000,
    output_tokens: int = 250,
    prefix_cache_hit_ratio: float = 0.0,
    utilisation: float = 1.0,
    pue: Optional[float] = None,
) -> List[InferenceEnergyResult]:
    """Evaluate energy per token across a sequence of concurrency levels."""
    return [
        evaluate_inference_energy(
            hw=hw,
            model=model,
            precision=precision,
            batch_size=b,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            prefix_cache_hit_ratio=prefix_cache_hit_ratio,
            utilisation=utilisation,
            pue=pue,
        )
        for b in batch_sizes
    ]


@dataclass(frozen=True)
class FixedFleetAnnualEnergy:
    """Wall-clock-conserved annual energy for a fixed dedicated fleet powered on H hours/yr.

    Enforces the Fixed-Fleet Idle Floor Law: a dedicated node powered on for
    ``powered_hours_per_year`` cannot consume less energy than its standby idle
    power integrated over every idle hour.
    """

    hardware_id: str
    model_id: str
    unit_count: int
    powered_hours_per_year: float
    annual_tokens: float
    realised_utilisation: float         # active_unit_hours / (unit_count * powered_hours)
    capacity_feasible: bool             # True if realised_utilisation <= 1.0
    active_unit_hours_per_year: float
    idle_unit_hours_per_year: float
    annual_active_kwh: float
    annual_idle_kwh: float
    annual_total_kwh: float
    idle_energy_share_pct: float
    realised_j_per_total_tok: float
    realised_wh_per_1k_total_tok: float
    realised_water_site_l_per_year: float
    realised_water_total_l_per_year: float


def evaluate_fixed_fleet_annual_energy(
    hw: HardwareProfile,
    model: ModelProfile,
    unit_count: int,
    annual_tokens: float,
    precision: Precision = "fp8",
    batch_size: int = 8,
    prompt_tokens: int = 1_000,
    output_tokens: int = 250,
    prefix_cache_hit_ratio: float = 0.0,
    powered_hours_per_year: float = 8_760.0,
    pue: Optional[float] = None,
    wue_site_l_per_kwh: Optional[float] = None,
    wue_source_l_per_kwh: Optional[float] = None,
    idle_power_scale: float = 1.0,
) -> FixedFleetAnnualEnergy:
    """Compute exact wall-clock annual kWh for a dedicated always-on hardware fleet.

    ``idle_power_scale`` (in (0, 1]) models hardware sleep/power-capping during
    off-hours (e.g., 0.65 when unused GPUs enter deep idle / power cap overnight).
    """
    if unit_count <= 0 or annual_tokens <= 0.0 or powered_hours_per_year <= 0.0:
        raise ValueError("unit_count, annual_tokens and powered_hours_per_year must be positive")
    if not (0.0 < idle_power_scale <= 1.0):
        raise ValueError("idle_power_scale must be in (0, 1]")

    active_pt = evaluate_inference_energy(
        hw=hw,
        model=model,
        precision=precision,
        batch_size=batch_size,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prefix_cache_hit_ratio=prefix_cache_hit_ratio,
        utilisation=1.0,
        pue=pue,
        wue_site_l_per_kwh=wue_site_l_per_kwh,
        wue_source_l_per_kwh=wue_source_l_per_kwh,
    )

    tokens_per_batch = batch_size * (prompt_tokens + output_tokens)
    active_time_per_batch_s = active_pt.prefill_time_s + active_pt.decode_total_time_s
    batches_per_year = annual_tokens / tokens_per_batch
    active_unit_seconds = batches_per_year * active_time_per_batch_s
    active_unit_hours = active_unit_seconds / 3_600.0

    total_unit_hours = unit_count * powered_hours_per_year
    realised_u = active_unit_hours / total_unit_hours
    feasible = realised_u <= 1.0
    idle_unit_hours = max(0.0, total_unit_hours - active_unit_hours)

    annual_active_kwh = (active_pt.j_per_total_tok_active * annual_tokens) / JOULES_PER_KWH
    eff_idle_w = active_pt.facility_idle_w * idle_power_scale
    annual_idle_kwh = (eff_idle_w * idle_unit_hours) / 1_000.0
    annual_total_kwh = annual_active_kwh + annual_idle_kwh

    realised_j_tok = (annual_total_kwh * JOULES_PER_KWH) / annual_tokens
    realised_wh_1k = realised_j_tok * 1_000.0 / JOULES_PER_WH
    idle_share_pct = (annual_idle_kwh / annual_total_kwh) * 100.0 if annual_total_kwh > 0 else 0.0

    it_kwh = annual_total_kwh / active_pt.pue
    water_site_l = it_kwh * active_pt.wue_site_l_per_kwh
    water_total_l = water_site_l + annual_total_kwh * active_pt.wue_source_l_per_kwh

    return FixedFleetAnnualEnergy(
        hardware_id=hw.id,
        model_id=model.id,
        unit_count=unit_count,
        powered_hours_per_year=powered_hours_per_year,
        annual_tokens=annual_tokens,
        realised_utilisation=realised_u,
        capacity_feasible=feasible,
        active_unit_hours_per_year=active_unit_hours,
        idle_unit_hours_per_year=idle_unit_hours,
        annual_active_kwh=annual_active_kwh,
        annual_idle_kwh=annual_idle_kwh,
        annual_total_kwh=annual_total_kwh,
        idle_energy_share_pct=idle_share_pct,
        realised_j_per_total_tok=realised_j_tok,
        realised_wh_per_1k_total_tok=realised_wh_1k,
        realised_water_site_l_per_year=water_site_l,
        realised_water_total_l_per_year=water_total_l,
    )

