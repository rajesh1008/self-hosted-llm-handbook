"""FP8 numeric dialect auditing (E4M3FN vs E4M3FNUZ), migration payback, and resilience modelling.

Demonstrates bit-exact differences between OCP FP8 E4M3FN (NVIDIA Hopper/Blackwell, AMD CDNA4)
and AMD CDNA3 E4M3FNUZ (MI300X/MI325X), plus financial payback and supply-chain resilience models
for multi-vendor portability engineering.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Bit-exact FP8 E4M3FN (OCP) vs E4M3FNUZ (AMD CDNA3) codecs
# ---------------------------------------------------------------------------

def decode_e4m3fn(byte_val: int) -> float:
    """Decode a single 8-bit integer (0..255) under OCP FP8 E4M3FN.

    Layout: 1 sign bit, 4 exponent bits (bias = 7), 3 mantissa bits.
    No +/-Inf; 0x7F and 0xFF are NaN; 0x80 is -0.0; max finite normal = 448.0.
    """
    if not (0 <= byte_val <= 255):
        raise ValueError("byte_val must be in 0..255")
    sign = -1.0 if (byte_val & 0x80) else 1.0
    exp = (byte_val >> 3) & 0x0F
    mant = byte_val & 0x07

    if exp == 0x0F and mant == 0x07:
        return float("nan")
    if exp == 0:
        if mant == 0:
            return math.copysign(0.0, sign)
        # Subnormal: (-1)^s * 2^(1 - 7) * (mant / 8)
        return sign * (2.0**-6) * (mant / 8.0)
    return sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)


def decode_e4m3fnuz(byte_val: int) -> float:
    """Decode a single 8-bit integer (0..255) under AMD CDNA3 FP8 E4M3FNUZ.

    Layout: 1 sign bit, 4 exponent bits (bias = 8), 3 mantissa bits.
    No +/-Inf, no -0.0; 0x80 is the sole NaN encoding; max finite normal = 240.0.
    """
    if not (0 <= byte_val <= 255):
        raise ValueError("byte_val must be in 0..255")
    if byte_val == 0x80:
        return float("nan")
    if byte_val == 0x00:
        return 0.0
    sign = -1.0 if (byte_val & 0x80) else 1.0
    exp = (byte_val >> 3) & 0x0F
    mant = byte_val & 0x07
    if exp == 0:
        # Subnormal: (-1)^s * 2^(1 - 8) * (mant / 8)
        return sign * (2.0**-7) * (mant / 8.0)
    return sign * (2.0 ** (exp - 8)) * (1.0 + mant / 8.0)


def _build_lookup_table(decoder) -> Tuple[np.ndarray, np.ndarray]:
    vals = np.array([decoder(i) for i in range(256)], dtype=np.float64)
    finite_mask = np.isfinite(vals)
    finite_codes = np.where(finite_mask)[0]
    finite_vals = vals[finite_mask]
    return finite_codes, finite_vals


_E4M3FN_CODES, _E4M3FN_VALS = _build_lookup_table(decode_e4m3fn)
_E4M3FNUZ_CODES, _E4M3FNUZ_VALS = _build_lookup_table(decode_e4m3fnuz)


def encode_e4m3fn(values: np.ndarray) -> np.ndarray:
    """Quantise float values to nearest finite OCP FP8 E4M3FN byte codes (clamped to +-448.0)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    clipped = np.clip(arr, -448.0, 448.0)
    # Preserve -0.0 encoding (0x80) when input is strictly negative zero
    diffs = np.abs(clipped[:, None] - _E4M3FN_VALS[None, :])
    idx = np.argmin(diffs, axis=1)
    codes = _E4M3FN_CODES[idx].astype(np.uint8)
    neg_zero_mask = (arr == 0.0) & np.signbit(arr)
    codes[neg_zero_mask] = 0x80
    return codes.reshape(np.asarray(values).shape)


def encode_e4m3fnuz(values: np.ndarray) -> np.ndarray:
    """Quantise float values to nearest finite AMD CDNA3 FP8 E4M3FNUZ byte codes (clamped to +-240.0)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    clipped = np.clip(arr, -240.0, 240.0)
    diffs = np.abs(clipped[:, None] - _E4M3FNUZ_VALS[None, :])
    idx = np.argmin(diffs, axis=1)
    codes = _E4M3FNUZ_CODES[idx].astype(np.uint8)
    return codes.reshape(np.asarray(values).shape)


@dataclass(frozen=True)
class FP8DialectAudit:
    """Quantified numerical error comparing raw reinterpretation vs proper rescaling between FP8 dialects."""

    sample_count: int
    e4m3fn_max_normal: float
    e4m3fnuz_max_normal: float
    scale_ratio_fnuz_over_fn: float
    raw_reinterpret_nan_count: int
    raw_reinterpret_mean_ratio: float
    raw_reinterpret_rel_rmse: float
    rescaled_fnuz_rel_rmse: float
    e4m3fn_self_rel_rmse: float
    max_abs_diff_rescaled: float


def analyze_fp8_dialect_divergence(
    seed: int = 20261203,
    sample_count: int = 8192,
    neg_zero_fraction: float = 0.005,
) -> FP8DialectAudit:
    """Deterministic Tier T0 CPU audit of loading an OCP E4M3FN tensor on AMD CDNA3 E4M3FNUZ.

    Compares three paths on a synthetic LLM weight tensor (heavy-tailed Gaussian + outlier channels):
      1. Reference OCP E4M3FN encode -> decode on Hopper/Blackwell.
      2. Buggy raw byte reinterpretation on MI300X (no rescaling, E4M3FN bytes read as E4M3FNUZ):
         produces a systematic 0.5x magnitude halving (bias 7 -> 8) AND converts -0.0 (0x80) to NaN!
      3. Properly rescaled conversion: dequantise with tensor scale `s_fn = max|W| / 448` and
         re-encode into E4M3FNUZ with `s_fnuz = max|W| / 240` (equivalent to multiplying stored
         scale by 448/240 = 1.8667 and requantising values to the 240-max grid).
    """
    rng = np.random.default_rng(seed)
    # Synthetic transformer linear layer weights: Gaussian bulk + 1% outlier channels
    weights = rng.normal(loc=0.0, scale=0.045, size=sample_count)
    n_outliers = max(1, int(sample_count * 0.01))
    weights[:n_outliers] *= 6.5

    # Inject explicit negative zeros (common after ReLU/SiLU or pruned weights in FP16/BF16)
    n_neg_zero = max(1, int(sample_count * neg_zero_fraction))
    weights[-n_neg_zero:] = -0.0

    max_abs = float(np.max(np.abs(weights)))
    scale_fn = max_abs / 448.0
    scale_fnuz = max_abs / 240.0

    # 1. Encode under OCP E4M3FN
    fn_codes = encode_e4m3fn(weights / scale_fn)
    fn_decoded = np.array([decode_e4m3fn(int(c)) for c in fn_codes], dtype=np.float64) * scale_fn

    # 2. Buggy raw reinterpretation on CDNA3 (same byte codes, old scale_fn!)
    raw_fnuz_vals = np.array([decode_e4m3fnuz(int(c)) for c in fn_codes], dtype=np.float64) * scale_fn
    nan_count = int(np.sum(np.isnan(raw_fnuz_vals)))
    valid_mask = (~np.isnan(raw_fnuz_vals)) & (np.abs(fn_decoded) > 1e-12)
    mean_ratio = float(np.mean(raw_fnuz_vals[valid_mask] / fn_decoded[valid_mask]))

    rms_w = float(np.sqrt(np.mean(weights**2)))
    raw_valid_rmse = float(
        np.sqrt(np.mean((raw_fnuz_vals[~np.isnan(raw_fnuz_vals)] - weights[~np.isnan(raw_fnuz_vals)]) ** 2))
    ) / rms_w

    # 3. Proper rescaled E4M3FNUZ conversion
    fnuz_codes = encode_e4m3fnuz(weights / scale_fnuz)
    fnuz_decoded = np.array([decode_e4m3fnuz(int(c)) for c in fnuz_codes], dtype=np.float64) * scale_fnuz

    fn_self_rmse = float(np.sqrt(np.mean((fn_decoded - weights) ** 2))) / rms_w
    rescaled_rmse = float(np.sqrt(np.mean((fnuz_decoded - weights) ** 2))) / rms_w
    max_abs_diff = float(np.max(np.abs(fnuz_decoded - fn_decoded)))

    return FP8DialectAudit(
        sample_count=sample_count,
        e4m3fn_max_normal=448.0,
        e4m3fnuz_max_normal=240.0,
        scale_ratio_fnuz_over_fn=round(240.0 / 448.0, 6),
        raw_reinterpret_nan_count=nan_count,
        raw_reinterpret_mean_ratio=round(mean_ratio, 6),
        raw_reinterpret_rel_rmse=round(raw_valid_rmse, 6),
        rescaled_fnuz_rel_rmse=round(rescaled_rmse, 6),
        e4m3fn_self_rel_rmse=round(fn_self_rmse, 6),
        max_abs_diff_rescaled=round(max_abs_diff, 6),
    )


# ---------------------------------------------------------------------------
# Migration Friction, Payback & Multi-Vendor Negotiation Leverage Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MigrationCostInputs:
    """Inputs for quantifying migration friction from an incumbent accelerator to an alternative."""

    scenario_name: str
    incumbent_cluster_usd_per_hr: float
    target_cluster_usd_per_hr: float
    cluster_replicas: int
    monthly_duty_hours: float  # e.g. 730 for 24x7 production
    engineer_day_usd: float  # Loaded engineering day cost (e.g. Saffron USD 2,829 / 21 = USD 134.71/day, or senior blended)
    kernel_port_eng_days: float
    container_driver_pin_eng_days: float
    golden_set_eval_eng_days: float
    golden_set_compute_and_judge_usd: float
    shadow_dual_run_days: float  # Days paying both incumbent and target in parallel
    ongoing_multi_vendor_ci_usd_per_mo: float  # Monthly CI + standby upkeep


@dataclass(frozen=True)
class MigrationPaybackResult:
    """Financial breakdown of migrating vs using portability as a commercial negotiation lever."""

    scenario_name: str
    incumbent_monthly_usd: float
    target_monthly_usd: float
    gross_monthly_infra_savings_usd: float
    net_monthly_savings_usd: float
    one_time_engineering_usd: float
    shadow_burn_usd: float
    total_migration_cost_usd: float
    payback_months: Optional[float]  # None if net_monthly_savings <= 0
    net_12m_savings_usd: float
    net_24m_savings_usd: float
    breakeven_discount_pct_for_12m: float
    negotiation_leverage_15pct_annual_usd: float


def evaluate_migration_payback(inputs: MigrationCostInputs) -> MigrationPaybackResult:
    """Calculate exact migration friction, payback period, and incumbent negotiation leverage."""
    if inputs.cluster_replicas <= 0 or inputs.monthly_duty_hours <= 0:
        raise ValueError("cluster_replicas and monthly_duty_hours must be positive")
    if inputs.incumbent_cluster_usd_per_hr <= 0 or inputs.target_cluster_usd_per_hr <= 0:
        raise ValueError("Hourly rates must be positive")

    inc_mo = inputs.incumbent_cluster_usd_per_hr * inputs.cluster_replicas * inputs.monthly_duty_hours
    tgt_mo = inputs.target_cluster_usd_per_hr * inputs.cluster_replicas * inputs.monthly_duty_hours
    gross_savings_mo = inc_mo - tgt_mo
    net_savings_mo = gross_savings_mo - inputs.ongoing_multi_vendor_ci_usd_per_mo

    total_eng_days = (
        inputs.kernel_port_eng_days
        + inputs.container_driver_pin_eng_days
        + inputs.golden_set_eval_eng_days
    )
    one_time_eng_usd = total_eng_days * inputs.engineer_day_usd
    shadow_hours = inputs.shadow_dual_run_days * 24.0
    shadow_burn_usd = inputs.target_cluster_usd_per_hr * inputs.cluster_replicas * shadow_hours
    total_mig_cost = one_time_eng_usd + inputs.golden_set_compute_and_judge_usd + shadow_burn_usd

    payback_mo: Optional[float]
    if net_savings_mo > 0:
        payback_mo = round(total_mig_cost / net_savings_mo, 2)
    else:
        payback_mo = None

    net_12m = (net_savings_mo * 12.0) - total_mig_cost
    net_24m = (net_savings_mo * 24.0) - total_mig_cost

    # Required gross infrastructure discount on incumbent to break even within 12 months
    required_gross_mo = (total_mig_cost / 12.0) + inputs.ongoing_multi_vendor_ci_usd_per_mo
    breakeven_disc_pct = (required_gross_mo / inc_mo) * 100.0

    # Value of winning a 15% incumbent renewal discount simply by maintaining a credible portable path
    # (annual discount minus annual CI upkeep and initial qualification cost amortised over 1 year)
    leverage_15pct_annual = (inc_mo * 0.15 * 12.0) - (inputs.ongoing_multi_vendor_ci_usd_per_mo * 12.0) - total_mig_cost

    return MigrationPaybackResult(
        scenario_name=inputs.scenario_name,
        incumbent_monthly_usd=round(inc_mo, 2),
        target_monthly_usd=round(tgt_mo, 2),
        gross_monthly_infra_savings_usd=round(gross_savings_mo, 2),
        net_monthly_savings_usd=round(net_savings_mo, 2),
        one_time_engineering_usd=round(one_time_eng_usd, 2),
        shadow_burn_usd=round(shadow_burn_usd, 2),
        total_migration_cost_usd=round(total_mig_cost, 2),
        payback_months=payback_mo,
        net_12m_savings_usd=round(net_12m, 2),
        net_24m_savings_usd=round(net_24m, 2),
        breakeven_discount_pct_for_12m=round(breakeven_disc_pct, 2),
        negotiation_leverage_15pct_annual_usd=round(leverage_15pct_annual, 2),
    )


# ---------------------------------------------------------------------------
# Export-Control & Multi-Vendor Supply Resilience Model (Aldermoor / Sovereignty)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResilienceInputs:
    """Parameters for modelling single-vendor vs multi-vendor disruption exposure."""

    organisation: str
    contractual_continuity_days: int  # Maximum allowed restoration window (working days)
    daily_fallback_penalty_usd: float  # Cost per working day of manual/degraded fallback
    annual_disruption_prob: float  # Planning probability of vendor outage/export-control/supply freeze
    single_vendor_exit_days: int  # Working days to requalify cold without portability investment
    prequalified_second_vendor_exit_days: int  # Working days with quarterly rehearsed standby
    annual_standby_upkeep_usd: float  # Quarterly rehearsal + CI + wheelhouse/container mirror


@dataclass(frozen=True)
class ResilienceResult:
    """Expected annual disruption cost and continuity compliance verdict."""

    organisation: str
    single_vendor_passes_sla: bool
    multi_vendor_passes_sla: bool
    single_vendor_expected_annual_loss_usd: float
    multi_vendor_expected_annual_loss_usd: float
    expected_annual_risk_reduction_usd: float
    net_annual_expected_benefit_usd: float
    days_saved_on_exit: int


def evaluate_supply_resilience(inputs: ResilienceInputs) -> ResilienceResult:
    """Quantify continuity SLA compliance and expected-value benefit of pre-qualified silicon portability."""
    if not (0.0 <= inputs.annual_disruption_prob <= 1.0):
        raise ValueError("annual_disruption_prob must be in [0, 1]")
    if inputs.contractual_continuity_days <= 0:
        raise ValueError("contractual_continuity_days must be positive")

    sv_loss = inputs.annual_disruption_prob * inputs.single_vendor_exit_days * inputs.daily_fallback_penalty_usd
    mv_loss = inputs.annual_disruption_prob * inputs.prequalified_second_vendor_exit_days * inputs.daily_fallback_penalty_usd
    risk_reduction = sv_loss - mv_loss
    net_benefit = risk_reduction - inputs.annual_standby_upkeep_usd

    return ResilienceResult(
        organisation=inputs.organisation,
        single_vendor_passes_sla=(inputs.single_vendor_exit_days <= inputs.contractual_continuity_days),
        multi_vendor_passes_sla=(inputs.prequalified_second_vendor_exit_days <= inputs.contractual_continuity_days),
        single_vendor_expected_annual_loss_usd=round(sv_loss, 2),
        multi_vendor_expected_annual_loss_usd=round(mv_loss, 2),
        expected_annual_risk_reduction_usd=round(risk_reduction, 2),
        net_annual_expected_benefit_usd=round(net_benefit, 2),
        days_saved_on_exit=inputs.single_vendor_exit_days - inputs.prequalified_second_vendor_exit_days,
    )
