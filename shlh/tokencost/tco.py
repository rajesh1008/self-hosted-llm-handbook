"""Framework 11 core TCO and honest cost-per-million-tokens calculator.

Derives full loaded monthly infrastructure cost and effective cost per million
useful tokens from first principles, explicitly separating:
  1. Accelerator CapEx annuity depreciation (+ spares/warranty) or cloud rental
  2. Power & cooling (IT load x idle/active curve x PUE x electricity tariff)
  3. Colocation / rack, network egress, and storage (decimal GB vs binary GiB noted)
  4. Commercial software & observability licences
  5. Engineering & on-call FTE labour
  6. Fine-tuning, calibration & golden-set refresh amortisation
  7. Utilisation (U) and non-useful token overhead multiplier (Omega)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

HOURS_PER_MONTH: float = 730.0  # 365 * 24 / 12 standard FinOps month
SECONDS_PER_MONTH: float = HOURS_PER_MONTH * 3600.0  # 2,628,000 s/month

AcquisitionMode = Literal[
    "owned_capex",
    "reserved_3yr",
    "reserved_1yr",
    "on_demand",
    "spot",
]


@dataclass(frozen=True)
class CurrencyConfig:
    """Case-ledger exchange rate configuration (default Rs 90/USD, synthetic)."""

    inr_per_usd: float = 90.0

    def __post_init__(self) -> None:
        if self.inr_per_usd <= 0:
            raise ValueError("inr_per_usd must be positive")

    def usd_to_inr(self, usd: float) -> float:
        return usd * self.inr_per_usd

    def usd_to_inr_lakh(self, usd: float) -> float:
        """Convert USD to INR lakh (1 lakh = 100,000 INR)."""
        return (usd * self.inr_per_usd) / 100_000.0


@dataclass(frozen=True)
class ComputeSpec:
    """Accelerator acquisition and sustained SLO-compliant throughput specification."""

    name: str
    mode: AcquisitionMode
    gpu_count: int
    sustained_tok_per_sec_per_gpu: float
    # Owned CapEx fields (used when mode == "owned_capex")
    capex_per_gpu_usd: float = 0.0
    depreciation_months: int = 36
    cost_of_capital_apr: float = 0.10
    residual_value_fraction: float = 0.10
    annual_warranty_fraction: float = 0.06
    # Rental fields (used when mode != "owned_capex")
    hourly_rate_per_gpu_usd: float = 0.0
    spot_interruption_tax: float = 0.0  # fractional extra compute/re-warmup cost
    hours_per_month: float = HOURS_PER_MONTH

    def __post_init__(self) -> None:
        if self.gpu_count <= 0:
            raise ValueError("gpu_count must be positive")
        if self.sustained_tok_per_sec_per_gpu <= 0:
            raise ValueError("sustained_tok_per_sec_per_gpu must be positive")
        if self.hours_per_month <= 0:
            raise ValueError("hours_per_month must be positive")
        if self.mode == "owned_capex":
            if self.capex_per_gpu_usd <= 0:
                raise ValueError("capex_per_gpu_usd must be positive for owned_capex")
            if self.depreciation_months <= 0:
                raise ValueError("depreciation_months must be positive")
            if not (0.0 <= self.residual_value_fraction < 1.0):
                raise ValueError("residual_value_fraction must be in [0, 1)")
            if self.cost_of_capital_apr < 0.0:
                raise ValueError("cost_of_capital_apr must be non-negative")
            if self.annual_warranty_fraction < 0.0:
                raise ValueError("annual_warranty_fraction must be non-negative")
        else:
            if self.hourly_rate_per_gpu_usd <= 0:
                raise ValueError("hourly_rate_per_gpu_usd must be positive for rental modes")
            if self.spot_interruption_tax < 0.0:
                raise ValueError("spot_interruption_tax must be non-negative")


@dataclass(frozen=True)
class FacilitySpec:
    """Power, cooling, colocation, networking, storage, and software licences."""

    it_power_kw_per_gpu: float = 0.0  # 0 for cloud rentals where power is bundled
    idle_power_fraction: float = 0.30  # GPU+host draw at U=0 relative to full load
    pue: float = 1.35
    electricity_usd_per_kwh: float = 0.12  # ~Rs 10.80/kWh industrial colo tariff
    colocation_rack_monthly_usd: float = 0.0
    network_egress_monthly_usd: float = 0.0
    storage_monthly_usd: float = 0.0
    software_licence_monthly_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.it_power_kw_per_gpu < 0:
            raise ValueError("it_power_kw_per_gpu must be non-negative")
        if not (0.0 <= self.idle_power_fraction <= 1.0):
            raise ValueError("idle_power_fraction must be in [0, 1]")
        if self.pue < 1.0:
            raise ValueError("pue must be >= 1.0")
        if self.electricity_usd_per_kwh < 0:
            raise ValueError("electricity_usd_per_kwh must be non-negative")
        for field_name in (
            "colocation_rack_monthly_usd",
            "network_egress_monthly_usd",
            "storage_monthly_usd",
            "software_licence_monthly_usd",
        ):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class LabourAndOpsSpec:
    """Engineering, MLOps, and on-call labour allocated to this deployment."""

    fte_count: float
    fte_monthly_loaded_usd: float = 2829.0  # Saffron case mid-band S-0021 x1.30
    on_call_allowance_monthly_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.fte_count < 0:
            raise ValueError("fte_count must be non-negative")
        if self.fte_monthly_loaded_usd < 0:
            raise ValueError("fte_monthly_loaded_usd must be non-negative")
        if self.on_call_allowance_monthly_usd < 0:
            raise ValueError("on_call_allowance_monthly_usd must be non-negative")

    @property
    def monthly_usd(self) -> float:
        return self.fte_count * self.fte_monthly_loaded_usd + self.on_call_allowance_monthly_usd


@dataclass(frozen=True)
class OverheadSpec:
    """Utilisation, non-useful token waste fractions, and fine-tuning amortisation."""

    utilisation: float
    retry_fraction: float = 0.06
    guardrail_fraction: float = 0.03
    eval_replay_fraction: float = 0.04
    failed_abandoned_fraction: float = 0.02
    finetune_amort_monthly_usd: float = 150.0
    # Optional decomposition of blended throughput into output vs input token weight
    output_token_share: float = 0.15
    decode_to_prefill_cost_ratio: float = 5.0

    def __post_init__(self) -> None:
        if not (0.0 < self.utilisation <= 1.0):
            raise ValueError("utilisation must be in (0, 1]")
        for name in (
            "retry_fraction",
            "guardrail_fraction",
            "eval_replay_fraction",
            "failed_abandoned_fraction",
            "finetune_amort_monthly_usd",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if not (0.0 <= self.output_token_share <= 1.0):
            raise ValueError("output_token_share must be in [0, 1]")
        if self.decode_to_prefill_cost_ratio <= 0.0:
            raise ValueError("decode_to_prefill_cost_ratio must be positive")


@dataclass(frozen=True)
class CostBreakdown:
    """Itemised monthly loaded cost in USD."""

    compute_monthly_usd: float
    power_cooling_fixed_usd: float
    power_cooling_variable_usd: float
    colo_net_storage_usd: float
    software_licence_usd: float
    labour_ops_usd: float
    finetune_amort_usd: float

    @property
    def power_cooling_total_usd(self) -> float:
        return self.power_cooling_fixed_usd + self.power_cooling_variable_usd

    @property
    def fixed_monthly_usd(self) -> float:
        return (
            self.compute_monthly_usd
            + self.power_cooling_fixed_usd
            + self.colo_net_storage_usd
            + self.software_licence_usd
            + self.labour_ops_usd
            + self.finetune_amort_usd
        )

    @property
    def total_monthly_usd(self) -> float:
        return self.fixed_monthly_usd + self.power_cooling_variable_usd


@dataclass(frozen=True)
class TokenCostResult:
    """Complete output of Framework 11 honest cost-per-million-tokens calculation."""

    label: str
    mode: AcquisitionMode
    utilisation: float
    overhead_multiplier: float
    useful_yield: float
    max_capacity_mtok_month: float
    executed_mtok_month: float
    useful_mtok_month: float
    breakdown: CostBreakdown
    total_monthly_usd: float
    total_monthly_inr: float
    total_monthly_inr_lakh: float
    honest_usd_per_mtok: float
    honest_inr_per_mtok: float
    raw_compute_only_usd_per_mtok: float
    hidden_cost_multiplier: float
    equiv_input_usd_per_mtok: float
    equiv_output_usd_per_mtok: float


def capital_recovery_monthly(
    capex_usd: float,
    months: int,
    apr: float = 0.10,
    residual_fraction: float = 0.10,
) -> float:
    """Exact monthly capital recovery charge for depreciating hardware with financing.

    Uses standard corporate finance capital recovery:
      M = (CapEx - PV(Residual)) * CRF(r, N)
    where r = apr / 12, PV(Residual) = (residual_fraction * CapEx) / (1 + r)^N,
    and CRF(r, N) = r (1 + r)^N / ((1 + r)^N - 1).
    When apr == 0, reduces cleanly to straight-line depreciation:
      M = CapEx * (1 - residual_fraction) / N.
    """
    if capex_usd < 0:
        raise ValueError("capex_usd must be non-negative")
    if months <= 0:
        raise ValueError("months must be positive")
    if apr < 0:
        raise ValueError("apr must be non-negative")
    if not (0.0 <= residual_fraction < 1.0):
        raise ValueError("residual_fraction must be in [0, 1)")

    residual_usd = capex_usd * residual_fraction
    if apr == 0.0:
        return (capex_usd - residual_usd) / months

    r = apr / 12.0
    factor = (1.0 + r) ** months
    pv_residual = residual_usd / factor
    crf = (r * factor) / (factor - 1.0)
    return (capex_usd - pv_residual) * crf


def effective_power_kw(
    it_power_kw_per_gpu: float,
    gpu_count: int,
    utilisation: float,
    idle_power_fraction: float = 0.30,
    pue: float = 1.35,
) -> tuple[float, float]:
    """Return (fixed_idle_facility_kw, variable_active_facility_kw) including PUE.

    Total facility power P_fac(U) = N_gpu * P_it * PUE * (f_idle + (1 - f_idle) * U).
    Splitting fixed idle power from active dynamic power makes the exact 1/U
    scaling of fixed costs transparent while keeping power physics honest.
    """
    if not (0.0 <= utilisation <= 1.0):
        raise ValueError("utilisation must be in [0, 1]")
    base_fac_kw = it_power_kw_per_gpu * gpu_count * pue
    fixed_kw = base_fac_kw * idle_power_fraction
    variable_kw = base_fac_kw * (1.0 - idle_power_fraction) * utilisation
    return fixed_kw, variable_kw


def useful_token_yield(overhead: OverheadSpec) -> tuple[float, float]:
    """Return (overhead_multiplier Omega, useful_yield eta = 1 / Omega)."""
    omega = (
        1.0
        + overhead.retry_fraction
        + overhead.guardrail_fraction
        + overhead.eval_replay_fraction
        + overhead.failed_abandoned_fraction
    )
    return omega, 1.0 / omega


def compute_honest_token_cost(
    compute: ComputeSpec,
    facility: FacilitySpec,
    labour: LabourAndOpsSpec,
    overhead: OverheadSpec,
    currency: CurrencyConfig = CurrencyConfig(),
) -> TokenCostResult:
    """Compute Framework 11 full loaded monthly cost and honest cost per million tokens."""
    if compute.mode == "owned_capex":
        total_capex = compute.capex_per_gpu_usd * compute.gpu_count
        cap_rec = capital_recovery_monthly(
            capex_usd=total_capex,
            months=compute.depreciation_months,
            apr=compute.cost_of_capital_apr,
            residual_fraction=compute.residual_value_fraction,
        )
        warranty_monthly = (total_capex * compute.annual_warranty_fraction) / 12.0
        compute_monthly = cap_rec + warranty_monthly
    else:
        base_rental = (
            compute.hourly_rate_per_gpu_usd
            * compute.gpu_count
            * compute.hours_per_month
        )
        compute_monthly = base_rental * (1.0 + compute.spot_interruption_tax)

    fixed_kw, var_kw = effective_power_kw(
        it_power_kw_per_gpu=facility.it_power_kw_per_gpu,
        gpu_count=compute.gpu_count,
        utilisation=overhead.utilisation,
        idle_power_fraction=facility.idle_power_fraction,
        pue=facility.pue,
    )
    power_fixed_usd = fixed_kw * compute.hours_per_month * facility.electricity_usd_per_kwh
    power_var_usd = var_kw * compute.hours_per_month * facility.electricity_usd_per_kwh

    colo_net_storage = (
        facility.colocation_rack_monthly_usd
        + facility.network_egress_monthly_usd
        + facility.storage_monthly_usd
    )

    breakdown = CostBreakdown(
        compute_monthly_usd=compute_monthly,
        power_cooling_fixed_usd=power_fixed_usd,
        power_cooling_variable_usd=power_var_usd,
        colo_net_storage_usd=colo_net_storage,
        software_licence_usd=facility.software_licence_monthly_usd,
        labour_ops_usd=labour.monthly_usd,
        finetune_amort_usd=overhead.finetune_amort_monthly_usd,
    )

    omega, eta = useful_token_yield(overhead)
    seconds_month = compute.hours_per_month * 3600.0
    max_capacity_mtok = (
        compute.gpu_count * compute.sustained_tok_per_sec_per_gpu * seconds_month
    ) / 1_000_000.0
    executed_mtok = max_capacity_mtok * overhead.utilisation
    useful_mtok = executed_mtok * eta

    total_monthly_usd = breakdown.total_monthly_usd
    honest_usd_per_mtok = total_monthly_usd / useful_mtok

    # "Naive sticker" cost: raw GPU compute alone at 100% utilisation with zero overhead
    raw_compute_only = compute_monthly / max_capacity_mtok
    hidden_cost_multiplier = honest_usd_per_mtok / raw_compute_only

    # Decompose blended honest cost into equivalent input and output $/Mtok
    # preserving weighted average: (1 - s_out) * c_in + s_out * (alpha * c_in) = c_honest
    s_out = overhead.output_token_share
    alpha = overhead.decode_to_prefill_cost_ratio
    denom = (1.0 - s_out) + s_out * alpha
    equiv_in = honest_usd_per_mtok / denom
    equiv_out = equiv_in * alpha

    return TokenCostResult(
        label=compute.name,
        mode=compute.mode,
        utilisation=overhead.utilisation,
        overhead_multiplier=omega,
        useful_yield=eta,
        max_capacity_mtok_month=max_capacity_mtok,
        executed_mtok_month=executed_mtok,
        useful_mtok_month=useful_mtok,
        breakdown=breakdown,
        total_monthly_usd=total_monthly_usd,
        total_monthly_inr=currency.usd_to_inr(total_monthly_usd),
        total_monthly_inr_lakh=currency.usd_to_inr_lakh(total_monthly_usd),
        honest_usd_per_mtok=honest_usd_per_mtok,
        honest_inr_per_mtok=currency.usd_to_inr(honest_usd_per_mtok),
        raw_compute_only_usd_per_mtok=raw_compute_only,
        hidden_cost_multiplier=hidden_cost_multiplier,
        equiv_input_usd_per_mtok=equiv_in,
        equiv_output_usd_per_mtok=equiv_out,
    )
