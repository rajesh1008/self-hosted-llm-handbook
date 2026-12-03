"""Infrastructure sourcing options, cost mechanics, and hidden-risk models (Chapter 26).

Encodes the eight real infrastructure sourcing vehicles for LLM inference:
  1. hyperscaler_cloud   -- Hyperscaler cloud GPUs (AWS/GCP/Azure: on-demand, reserved, spot)
  2. gpu_neocloud        -- Specialist GPU neoclouds (bare-metal / K8s / Slurm GPU clusters)
  3. gpu_marketplace     -- Brokered / decentralised GPU marketplaces
  4. serverless_gpu      -- Scale-to-zero serverless GPU container endpoints
  5. managed_token_api   -- Managed open-weight token APIs (per-token billing)
  6. sovereign_programme -- Sovereign / national compute programmes & EU sovereign cloud partitions
  7. colocation_owned    -- Colocation with organisation-owned GPU servers
  8. on_prem_bare_metal  -- On-premises bare-metal servers (including air-gapped estates)

Unit conventions (enforced explicitly throughout):
  - Data volumes for storage/egress pricing use decimal gigabytes (1 GB = 10^9 bytes) unless
    explicitly suffixed `_gib` (1 GiB = 2^30 = 1,073,741,824 bytes).
  - Network bandwidths use decimal gigabits per second (1 Gbps = 10^9 bits/s = 0.125 GB/s).
  - Time uses 730.0 hours/month (8,760 hours/year) and 21.0 working days/month unless stated.
  - Currency is USD; planning FX for Saffron Ledger is INR 90.0 per USD (synthetic case assumption).

All market rates, commitment discounts, and case figures are dated planning assumptions
(November 2026 planning baseline) or synthetic case inputs -- never live vendor quotes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

HOURS_PER_MONTH: float = 730.0
HOURS_PER_YEAR: float = 8760.0
SECONDS_PER_MONTH: float = HOURS_PER_MONTH * 3600.0
WORKING_DAYS_PER_MONTH: float = 21.0
BYTES_PER_GB: float = 1_000_000_000.0
BYTES_PER_GIB: float = float(1024 ** 3)  # 1,073,741,824
BITS_PER_BYTE: float = 8.0
DEFAULT_INR_PER_USD: float = 90.0

OPTION_CATEGORIES: tuple[str, ...] = (
    "hyperscaler_cloud",
    "gpu_neocloud",
    "gpu_marketplace",
    "serverless_gpu",
    "managed_token_api",
    "sovereign_programme",
    "colocation_owned",
    "on_prem_bare_metal",
)

OPTION_LABELS: dict[str, str] = {
    "hyperscaler_cloud": "Hyperscaler cloud GPUs",
    "gpu_neocloud": "Specialist GPU neocloud",
    "gpu_marketplace": "GPU marketplace (brokered)",
    "serverless_gpu": "Serverless GPU endpoints",
    "managed_token_api": "Managed open-weight token API",
    "sovereign_programme": "Sovereign / national compute",
    "colocation_owned": "Colocation (owned servers)",
    "on_prem_bare_metal": "On-premises bare metal",
}


def gib_to_gb(gib: float) -> float:
    """Convert binary gibibytes (GiB, 2^30 B) to decimal gigabytes (GB, 10^9 B)."""
    if gib < 0:
        raise ValueError("gib must be non-negative")
    return gib * (BYTES_PER_GIB / BYTES_PER_GB)


def gb_to_gib(gb: float) -> float:
    """Convert decimal gigabytes (GB, 10^9 B) to binary gibibytes (GiB, 2^30 B)."""
    if gb < 0:
        raise ValueError("gb must be non-negative")
    return gb * (BYTES_PER_GB / BYTES_PER_GIB)


def transfer_hours_for_gb(volume_gb: float, link_gbps: float, efficiency: float = 0.80) -> float:
    """Wall-clock hours to transfer `volume_gb` (decimal GB) over a `link_gbps` link.

    Converts decimal gigabits/s to decimal gigabytes/s via division by 8 bits/byte,
    scaled by TCP/TLS/protocol efficiency (default 0.80).
    """
    if volume_gb < 0:
        raise ValueError("volume_gb must be non-negative")
    if link_gbps <= 0 or not (0 < efficiency <= 1.0):
        raise ValueError("link_gbps must be > 0 and efficiency in (0, 1]")
    effective_gb_per_s = (link_gbps / BITS_PER_BYTE) * efficiency
    return (volume_gb / effective_gb_per_s) / 3600.0


def capital_recovery_factor(annual_wacc: float, months: int) -> float:
    """Monthly Capital Recovery Factor (CRF) for amortising CapEx over `months`.

    Uses monthly compounding rate r_m = (1 + annual_wacc)^(1/12) - 1.
    Returns 1 / months when annual_wacc == 0.
    """
    if months <= 0:
        raise ValueError("months must be > 0")
    if annual_wacc < 0:
        raise ValueError("annual_wacc must be >= 0")
    if annual_wacc == 0.0:
        return 1.0 / months
    r_m = (1.0 + annual_wacc) ** (1.0 / 12.0) - 1.0
    factor = (1.0 + r_m) ** months
    return (r_m * factor) / (factor - 1.0)


def present_value_annuity(monthly_cashflow: float, annual_wacc: float, months: int) -> float:
    """Present value of a constant end-of-month cashflow over `months`."""
    if months <= 0:
        raise ValueError("months must be > 0")
    if annual_wacc < 0:
        raise ValueError("annual_wacc must be >= 0")
    if annual_wacc == 0.0:
        return monthly_cashflow * months
    r_m = (1.0 + annual_wacc) ** (1.0 / 12.0) - 1.0
    return monthly_cashflow * (1.0 - (1.0 + r_m) ** (-months)) / r_m


def discount_factor(annual_wacc: float, month_index: int) -> float:
    """Discount factor 1 / (1 + r_m)^month_index for month_index >= 1."""
    if month_index < 0:
        raise ValueError("month_index must be >= 0")
    if annual_wacc == 0.0:
        return 1.0
    r_m = (1.0 + annual_wacc) ** (1.0 / 12.0) - 1.0
    return (1.0 + r_m) ** (-month_index)


@dataclass(frozen=True)
class WorkloadDemand:
    """Monthly inference demand profile for a workload or workload bundle."""
    name: str
    input_mtok_month: float          # uncached input tokens (millions / month)
    cached_mtok_month: float         # cached prefix input tokens (millions / month)
    output_mtok_month: float         # visible + reasoning output tokens (millions / month)
    avg_gpu_hours_month: float       # average active GPU-hours/month if self-hosted on reference H100-class GPU
    peak_to_avg_ratio: float         # peak demand divided by average demand (>= 1.0)
    sustained_gpus_avg: float        # avg_gpu_hours_month / 730 (continuous equivalent GPUs)
    monthly_egress_gb: float         # outbound traffic in decimal GB / month (prompts, responses, logs, RAG sync)
    inter_region_gb: float = 0.0     # cross-region replication / standby sync in decimal GB / month
    stored_state_gib: float = 200.0  # weights + eval snapshots + audit logs to evacuate on exit (binary GiB)
    monthly_calls: float = 0.0

    def peak_gpus_required(self, target_util: float = 0.70, min_gpus: int = 1) -> int:
        """Provisioned active GPUs required to hold peak load at `target_util`."""
        if not (0 < target_util <= 1.0):
            raise ValueError("target_util must be in (0, 1]")
        if self.avg_gpu_hours_month <= 0:
            return 0
        peak_equiv = (self.avg_gpu_hours_month / HOURS_PER_MONTH) * self.peak_to_avg_ratio
        return max(min_gpus, math.ceil(peak_equiv / target_util))


@dataclass(frozen=True)
class ContractTerms:
    """Contractual structure, pricing, commitment horizon, and hidden-cost parameters."""
    pricing_model: str               # "per_gpu_hour", "per_gpu_second", "per_token", "owned_capex"
    # Rental / serverless GPU pricing (USD per H100-class GPU-hour)
    on_demand_gpu_hr_usd: float = 0.0
    committed_gpu_hr_usd: float = 0.0
    commitment_months: int = 0       # 0 = no lock-in, 12 = 1-yr, 36 = 3-yr take-or-pay
    committed_gpus: int = 0          # number of GPUs locked in take-or-pay
    min_billable_gpus: int = 1       # e.g., 8 for full 8xH100 bare-metal node rental
    burst_gpu_hr_usd: float = 0.0    # rate for overflow GPUs above committed_gpus
    # Serverless GPU-second specifics
    serverless_active_gpu_hr_usd: float = 0.0
    cold_start_overhead_frac: float = 0.0  # extra billed GPU-seconds from warm-keep / cold-start tails
    # Per-token API pricing (USD per million tokens)
    token_in_usd: float = 0.0
    token_cached_usd: float = 0.0
    token_out_usd: float = 0.0
    fixed_api_monthly_usd: float | None = None  # optional exact incumbent baseline at 1x demand
    # Owned hardware CapEx & facility OpEx (per 8-GPU node or per GPU unit)
    capex_per_gpu_usd: float = 0.0
    depreciation_months: int = 36
    salvage_fraction: float = 0.15
    annual_wacc: float = 0.10
    it_power_kw_per_gpu: float = 1.25       # ~10 kW per 8xH100 server including host CPU/NIC/PSU
    pue: float = 1.30                       # Power Usage Effectiveness
    electricity_usd_per_kwh: float = 0.12
    colo_rack_usd_per_gpu_month: float = 0.0
    facility_retrofit_usd_per_gpu: float = 0.0
    # Egress and data-movement fees (USD per decimal GB)
    egress_usd_per_gb: float = 0.0
    inter_region_usd_per_gb: float = 0.0
    # Subsidy / allocation cap (e.g., IndiaAI Mission)
    max_subsidised_gpu_hours_month: float | None = None
    overflow_gpu_hr_usd: float = 0.0


@dataclass(frozen=True)
class OperationalRiskProfile:
    """Reliability, preemption, spares/RMA, staffing, lead-time, and exit parameters."""
    # Reliability & preemption
    annual_gpu_failure_rate: float = 0.0    # annualised RMA rate per GPU (e.g., 0.08 = 8%/yr)
    rma_turnaround_days: float = 0.0        # calendar days for replacement GPU / node
    spare_ratio: float = 0.0                # extra owned/rented spare fraction to absorb RMAs
    spot_preemption_rate_per_hr: float = 0.0  # expected preemptions per GPU-hour (lambda)
    preemption_recovery_minutes: float = 0.0  # reload weights + warmup + lost in-flight batch
    preemption_fallback_rate_usd: float = 0.0  # on-demand fallback GPU-hour rate during recovery
    # Staffing & migration reserve
    ops_fte: float = 0.0                    # ongoing platform/infra FTEs required
    forced_migrations_per_year: float = 0.0
    migration_engineer_days: float = 0.0
    # Procurement & exit mechanics
    procurement_lead_days: float = 0.0      # working days from PO/approval to production ready
    contract_notice_days: float = 0.0       # working days notice / termination period
    reprovision_days: float = 0.0           # working days to stand up destination & requalify golden set
    exit_link_gbps: float = 1.0             # sustained outbound bandwidth for data evacuation
    standby_monthly_usd: float = 0.0        # optional standby upkeep (e.g. ADR-0002 EU fallback)
    # Sovereignty & compliance properties
    processing_jurisdictions: tuple[str, ...] = ("US",)
    compulsion_set: dict[str, str] = field(default_factory=lambda: {"US": "direct"})
    supports_air_gap: bool = False
    requires_programme_eligibility: str | None = None  # e.g., "indiaai_startup"
    evidence_level: str = "contractual"
    # Residual tie-band scores (1 = poor, 5 = excellent)
    latency_predictability: int = 3
    architectural_control: int = 3
    exit_ease: int = 3
    lead_time_agility: int = 3


@dataclass(frozen=True)
class SourcingOption:
    """Complete specification of one infrastructure sourcing option."""
    key: str
    category: str                   # one of OPTION_CATEGORIES
    label: str
    deployment_mode: str            # Chapter 2 mode code ("2", "3", "4", "5a", "5b", "6")
    contract: ContractTerms
    risk: OperationalRiskProfile
    target_util: float = 0.70

    def __post_init__(self) -> None:
        if self.category not in OPTION_CATEGORIES:
            raise ValueError(f"Unknown category: {self.category}")


@dataclass(frozen=True)
class SourcingCostBreakdown:
    """Itemised monthly cost breakdown (USD/month) plus structural metrics."""
    option_key: str
    category: str
    compute_or_token_usd: float
    burst_or_overflow_usd: float
    power_and_colo_usd: float
    spares_and_rma_usd: float
    preemption_overhead_usd: float
    egress_usd: float
    people_usd: float
    vendor_change_reserve_usd: float
    standby_usd: float
    provisioned_gpus: int
    effective_utilisation: float
    effective_usd_per_used_gpu_hr: float
    exit_working_days: float
    exit_switching_cost_usd: float

    @property
    def total_monthly_usd(self) -> float:
        return (
            self.compute_or_token_usd
            + self.burst_or_overflow_usd
            + self.power_and_colo_usd
            + self.spares_and_rma_usd
            + self.preemption_overhead_usd
            + self.egress_usd
            + self.people_usd
            + self.vendor_change_reserve_usd
            + self.standby_usd
        )


def commitment_breakeven_utilisation(committed_rate: float, on_demand_rate: float) -> float:
    """Minimum average utilisation u* at which a take-or-pay rate beats on-demand billing.

    Formula: u* = p_committed / p_on_demand.
    Below u*, paying p_committed for 730 hours costs more than paying p_on_demand only when active.
    """
    if committed_rate < 0 or on_demand_rate <= 0:
        raise ValueError("committed_rate must be >= 0 and on_demand_rate > 0")
    return committed_rate / on_demand_rate


def commitment_price_compression_regret(
    committed_rate: float,
    initial_market_rate: float,
    annual_price_drop: float,
    months: int,
    gpus: int,
    annual_wacc: float = 0.10,
) -> dict[str, float]:
    """Compare NPV of a fixed take-or-pay contract against floating market rates falling at `annual_price_drop`.

    Market rate in month t (1..months): p_mkt(t) = p_0 * (1 - delta)^((t - 1) / 12).
    Positive regret means the commitment locked in higher prices than the falling market.
    """
    if months <= 0 or gpus < 0:
        raise ValueError("months must be > 0 and gpus >= 0")
    if not (0.0 <= annual_price_drop < 1.0):
        raise ValueError("annual_price_drop must be in [0, 1)")

    pv_committed = 0.0
    pv_floating = 0.0
    crossover_month = -1
    for m in range(1, months + 1):
        df = discount_factor(annual_wacc, m)
        mkt_rate = initial_market_rate * ((1.0 - annual_price_drop) ** ((m - 1) / 12.0))
        if crossover_month == -1 and mkt_rate < committed_rate:
            crossover_month = m
        pv_committed += committed_rate * HOURS_PER_MONTH * gpus * df
        pv_floating += mkt_rate * HOURS_PER_MONTH * gpus * df

    regret_usd = pv_committed - pv_floating
    regret_pct = (regret_usd / pv_floating * 100.0) if pv_floating > 0 else 0.0
    return {
        "pv_committed_usd": round(pv_committed, 2),
        "pv_floating_usd": round(pv_floating, 2),
        "regret_usd": round(regret_usd, 2),
        "regret_pct": round(regret_pct, 2),
        "crossover_month": crossover_month,
    }


def spot_effective_hourly_cost(
    spot_rate_usd: float,
    preemption_rate_per_hr: float,
    recovery_minutes: float,
    fallback_rate_usd: float,
    lost_work_minutes: float = 2.0,
) -> dict[str, float]:
    """Effective cost per productive GPU-hour and availability loss under spot preemption.

    Each preemption loses `lost_work_minutes` of in-flight work and requires `recovery_minutes`
    to acquire a replacement node, pull/map weights, and warm KV/CUDA graphs.
    During recovery, traffic spills to `fallback_rate_usd` (on-demand/serverless) to maintain SLA.
    """
    if spot_rate_usd < 0 or preemption_rate_per_hr < 0 or recovery_minutes < 0 or lost_work_minutes < 0:
        raise ValueError("rates and durations must be non-negative")
    disruption_hr_per_hr = preemption_rate_per_hr * ((recovery_minutes + lost_work_minutes) / 60.0)
    if disruption_hr_per_hr >= 0.95:
        raise ValueError("preemption disruption exceeds 95% of wall-clock time; workload unviable on spot")
    goodput_fraction = 1.0 - disruption_hr_per_hr
    recovery_hr_per_hr = preemption_rate_per_hr * (recovery_minutes / 60.0)
    raw_cost_per_wall_hr = spot_rate_usd + recovery_hr_per_hr * fallback_rate_usd
    effective_cost = raw_cost_per_wall_hr / goodput_fraction
    return {
        "goodput_fraction": goodput_fraction,
        "disruption_fraction": disruption_hr_per_hr,
        "effective_hourly_usd": effective_cost,
        "overhead_usd_per_active_hr": effective_cost - spot_rate_usd,
    }


def owned_gpu_monthly_tco(
    contract: ContractTerms,
    active_gpus: int,
    spare_ratio: float,
    annual_failure_rate: float,
    rma_turnaround_days: float,
) -> dict[str, float | int]:
    """Compute monthly CapEx amortisation, power/colocation, and spares/RMA cost for owned servers.

    Provisioned GPUs include a discrete spare pool: N_spares = ceil(active_gpus * spare_ratio).
    CapEx is amortised using the Capital Recovery Factor net of discounted salvage value:
        A_capex = (CapEx_total - Salvage / (1 + r_m)^m) * CRF(wacc, m).
    """
    if active_gpus < 0:
        raise ValueError("active_gpus must be >= 0")
    if active_gpus == 0:
        return {
            "provisioned_gpus": 0,
            "spare_gpus": 0,
            "capex_monthly_usd": 0.0,
            "power_and_colo_usd": 0.0,
            "spares_and_rma_usd": 0.0,
        }

    spare_gpus = math.ceil(active_gpus * spare_ratio) if spare_ratio > 0 else 0
    total_gpus = active_gpus + spare_gpus

    crf = capital_recovery_factor(contract.annual_wacc, contract.depreciation_months)
    df_end = discount_factor(contract.annual_wacc, contract.depreciation_months)

    unit_capex = contract.capex_per_gpu_usd + contract.facility_retrofit_usd_per_gpu
    unit_salvage_pv = (contract.capex_per_gpu_usd * contract.salvage_fraction) * df_end
    monthly_capex_per_gpu = (unit_capex - unit_salvage_pv) * crf

    active_capex_monthly = monthly_capex_per_gpu * active_gpus
    spare_capex_monthly = monthly_capex_per_gpu * spare_gpus

    # Power + cooling (PUE) + rack colocation on active GPUs; warm spares draw 20% idle power + rack
    active_power_usd = (
        active_gpus * contract.it_power_kw_per_gpu * contract.pue
        * HOURS_PER_MONTH * contract.electricity_usd_per_kwh
    )
    spare_power_usd = (
        spare_gpus * contract.it_power_kw_per_gpu * 0.20 * contract.pue
        * HOURS_PER_MONTH * contract.electricity_usd_per_kwh
    )
    colo_usd = total_gpus * contract.colo_rack_usd_per_gpu_month

    # Expected monthly RMA handling & logistics reserve (shipping, smart-hands, burn-in)
    expected_rmas_per_month = (total_gpus * annual_failure_rate) / 12.0
    rma_handling_usd = expected_rmas_per_month * (450.0 + 15.0 * rma_turnaround_days)

    return {
        "provisioned_gpus": total_gpus,
        "spare_gpus": spare_gpus,
        "capex_monthly_usd": active_capex_monthly,
        "power_and_colo_usd": active_power_usd + colo_usd,
        "spares_and_rma_usd": spare_capex_monthly + spare_power_usd + rma_handling_usd,
    }


def compute_exit_metrics(
    demand: WorkloadDemand,
    option: SourcingOption,
    fte_month_usd: float,
    monthly_run_usd: float,
) -> tuple[float, float]:
    """Compute (exit_working_days, exit_switching_cost_usd) for migrating away from `option`.

    Combines contract notice, bulk state transfer time (converting stored_state_gib to decimal GB),
    destination reprovisioning/golden-set requalification, plus switching cost (egress fee +
    engineering days + double-running overlap capped at 1 month).
    """
    state_gb = gib_to_gb(demand.stored_state_gib)
    evac_hours = transfer_hours_for_gb(state_gb, option.risk.exit_link_gbps, efficiency=0.80)
    evac_working_days = evac_hours / 8.0  # controlled operational transfer window (8h/working day)
    # Reprovisioning can overlap with notice, but evacuation & cutover add at least reprovision_days
    exit_days = max(option.risk.contract_notice_days, option.risk.reprovision_days + evac_working_days)

    egress_exit_usd = state_gb * option.contract.egress_usd_per_gb
    eng_day_usd = fte_month_usd / WORKING_DAYS_PER_MONTH
    eng_cost_usd = option.risk.migration_engineer_days * eng_day_usd
    overlap_months = min(1.0, option.risk.reprovision_days / WORKING_DAYS_PER_MONTH)
    double_run_usd = monthly_run_usd * overlap_months
    return exit_days, egress_exit_usd + eng_cost_usd + double_run_usd


def evaluate_option_monthly_cost(
    demand: WorkloadDemand,
    option: SourcingOption,
    fte_month_usd: float,
    demand_multiplier: float = 1.0,
    market_gpu_price_multiplier: float = 1.0,
    power_price_multiplier: float = 1.0,
    preemption_multiplier: float = 1.0,
) -> SourcingCostBreakdown:
    """Compute itemised monthly cost (USD/month) for `option` serving `demand`.

    Multipliers enable deterministic stress-testing and Monte Carlo simulation:
      - `demand_multiplier`: scales tokens, active GPU-hours, and egress proportionally.
      - `market_gpu_price_multiplier`: affects non-committed rental/serverless/token prices;
        take-or-pay committed rates and already-purchased owned CapEx stay fixed!
      - `power_price_multiplier`: scales electricity and colocation power tariffs.
      - `preemption_multiplier`: scales spot/marketplace preemption frequency.
    """
    if demand_multiplier < 0 or market_gpu_price_multiplier < 0:
        raise ValueError("multipliers must be non-negative")

    c = option.contract
    r = option.risk

    scaled_gpu_hrs = demand.avg_gpu_hours_month * demand_multiplier
    scaled_in_mtok = demand.input_mtok_month * demand_multiplier
    scaled_cached_mtok = demand.cached_mtok_month * demand_multiplier
    scaled_out_mtok = demand.output_mtok_month * demand_multiplier
    scaled_egress_gb = demand.monthly_egress_gb * demand_multiplier
    scaled_inter_gb = demand.inter_region_gb * demand_multiplier

    compute_usd = 0.0
    burst_usd = 0.0
    power_colo_usd = 0.0
    spares_rma_usd = 0.0
    preemption_usd = 0.0
    provisioned_gpus = 0
    eff_util = 0.0

    if c.pricing_model == "per_token":
        if c.fixed_api_monthly_usd is not None:
            # Incumbent frontier API prices move less aggressively than raw GPU spot; apply 50% pass-through
            api_price_mult = 1.0 + 0.5 * (market_gpu_price_multiplier - 1.0)
            compute_usd = c.fixed_api_monthly_usd * demand_multiplier * max(0.25, api_price_mult)
        else:
            api_price_mult = 1.0 + 0.65 * (market_gpu_price_multiplier - 1.0)
            compute_usd = (
                scaled_in_mtok * c.token_in_usd
                + scaled_cached_mtok * c.token_cached_usd
                + scaled_out_mtok * c.token_out_usd
            ) * max(0.25, api_price_mult)
        provisioned_gpus = 0
        eff_util = 1.0 if scaled_gpu_hrs > 0 else 0.0

    elif c.pricing_model == "per_gpu_second":
        rate = c.serverless_active_gpu_hr_usd * market_gpu_price_multiplier
        billed_hrs = scaled_gpu_hrs * (1.0 + c.cold_start_overhead_frac)
        compute_usd = billed_hrs * rate
        provisioned_gpus = 0
        eff_util = 1.0 / (1.0 + c.cold_start_overhead_frac) if scaled_gpu_hrs > 0 else 0.0

    elif c.pricing_model == "per_gpu_hour":
        # Determine provisioned capacity & commitment vs on-demand/burst split
        peak_equiv = (scaled_gpu_hrs / HOURS_PER_MONTH) * demand.peak_to_avg_ratio
        peak_needed = max(c.min_billable_gpus, math.ceil(peak_equiv / option.target_util)) if scaled_gpu_hrs > 0 else 0

        if c.max_subsidised_gpu_hours_month is not None:
            # Subsidised sovereign quota (e.g., IndiaAI Mission) billed per active/booked GPU-hour up to cap
            # Floor by min_billable_gpus during active windows (batch/elastic booking)
            sub_hrs = min(scaled_gpu_hrs, c.max_subsidised_gpu_hours_month)
            overflow_hrs = max(0.0, scaled_gpu_hrs - c.max_subsidised_gpu_hours_month)
            compute_usd = sub_hrs * c.on_demand_gpu_hr_usd  # government tariff fixed during programme window
            burst_usd = overflow_hrs * (c.overflow_gpu_hr_usd * market_gpu_price_multiplier)
            provisioned_gpus = max(c.min_billable_gpus, math.ceil(scaled_gpu_hrs / HOURS_PER_MONTH)) if scaled_gpu_hrs > 0 else 0
            eff_util = min(1.0, scaled_gpu_hrs / (provisioned_gpus * HOURS_PER_MONTH)) if provisioned_gpus > 0 else 0.0
        elif c.commitment_months > 0 and c.committed_gpus > 0:
            # Take-or-pay commitment: committed_gpus billed 730 hrs/month at fixed committed_gpu_hr_usd!
            committed_cap_hrs = c.committed_gpus * HOURS_PER_MONTH * option.target_util
            compute_usd = c.committed_gpus * HOURS_PER_MONTH * c.committed_gpu_hr_usd
            # Overflow hours above committed capacity spill to burst_gpu_hr_usd (floating market price)
            overflow_hrs = max(0.0, scaled_gpu_hrs - committed_cap_hrs)
            # Also account for peak hours that exceed committed_gpus even if average fits
            peak_excess_gpus = max(0, peak_needed - c.committed_gpus)
            # Peak fraction of month modelled as 18% of hours when peak_to_avg > 1.2
            peak_burst_hrs = peak_excess_gpus * HOURS_PER_MONTH * (0.18 if demand.peak_to_avg_ratio > 1.15 else 0.0)
            billed_burst_hrs = max(overflow_hrs / option.target_util, peak_burst_hrs)
            burst_rate = (c.burst_gpu_hr_usd or c.on_demand_gpu_hr_usd) * market_gpu_price_multiplier
            burst_usd = billed_burst_hrs * burst_rate
            provisioned_gpus = max(c.committed_gpus, peak_needed)
            eff_util = min(1.0, scaled_gpu_hrs / (c.committed_gpus * HOURS_PER_MONTH + billed_burst_hrs)) if (c.committed_gpus > 0 or billed_burst_hrs > 0) else 0.0
        else:
            # Elastic / on-demand / marketplace rental: provision to cover peak or scale elastically
            # Marketplace/dedicated cloud still carries node-granularity rounding (min_billable_gpus)
            # Assume autoscaling holds average provisioned GPUs at avg_needed + 35% headroom of (peak - avg)
            avg_needed = max(c.min_billable_gpus, math.ceil((scaled_gpu_hrs / HOURS_PER_MONTH) / option.target_util)) if scaled_gpu_hrs > 0 else 0
            billed_gpus_equiv = avg_needed + 0.35 * max(0, peak_needed - avg_needed)
            rate = c.on_demand_gpu_hr_usd * market_gpu_price_multiplier
            compute_usd = billed_gpus_equiv * HOURS_PER_MONTH * rate
            provisioned_gpus = peak_needed
            eff_util = min(1.0, scaled_gpu_hrs / (billed_gpus_equiv * HOURS_PER_MONTH)) if billed_gpus_equiv > 0 else 0.0

        # Preemption overhead (spot / marketplace)
        if r.spot_preemption_rate_per_hr > 0 and scaled_gpu_hrs > 0:
            spot_stats = spot_effective_hourly_cost(
                spot_rate_usd=c.on_demand_gpu_hr_usd * market_gpu_price_multiplier,
                preemption_rate_per_hr=r.spot_preemption_rate_per_hr * preemption_multiplier,
                recovery_minutes=r.preemption_recovery_minutes,
                fallback_rate_usd=r.preemption_fallback_rate_usd * market_gpu_price_multiplier,
            )
            preemption_usd = spot_stats["overhead_usd_per_active_hr"] * scaled_gpu_hrs

        # Provider-side spares/SLA overhead if rental requires customer-managed hot standby node
        if r.spare_ratio > 0 and provisioned_gpus > 0:
            spare_gpus = math.ceil(provisioned_gpus * r.spare_ratio)
            spare_rate = (c.committed_gpu_hr_usd if c.commitment_months > 0 else c.on_demand_gpu_hr_usd * market_gpu_price_multiplier)
            spares_rma_usd = spare_gpus * HOURS_PER_MONTH * spare_rate

    elif c.pricing_model == "owned_capex":
        # Owned capacity is fixed at purchase for baseline 1x peak; if demand_multiplier > 1.0 exceeds
        # owned capacity, overflow must either burst to cloud or trigger emergency expansion.
        base_active_gpus = max(c.min_billable_gpus, demand.peak_gpus_required(option.target_util, c.min_billable_gpus))
        # Round up to node granularity (min_billable_gpus, e.g. 8-GPU node)
        if c.min_billable_gpus > 1:
            base_active_gpus = math.ceil(base_active_gpus / c.min_billable_gpus) * c.min_billable_gpus

        adjusted_contract = ContractTerms(
            **{
                **c.__dict__,
                "electricity_usd_per_kwh": c.electricity_usd_per_kwh * power_price_multiplier,
                "colo_rack_usd_per_gpu_month": c.colo_rack_usd_per_gpu_month * (1.0 + 0.35 * (power_price_multiplier - 1.0)),
            }
        )
        tco = owned_gpu_monthly_tco(
            adjusted_contract,
            active_gpus=base_active_gpus,
            spare_ratio=r.spare_ratio,
            annual_failure_rate=r.annual_gpu_failure_rate,
            rma_turnaround_days=r.rma_turnaround_days,
        )
        compute_usd = float(tco["capex_monthly_usd"])
        power_colo_usd = float(tco["power_and_colo_usd"])
        spares_rma_usd = float(tco["spares_and_rma_usd"])
        provisioned_gpus = int(tco["provisioned_gpus"])

        usable_owned_hrs = base_active_gpus * HOURS_PER_MONTH * option.target_util
        overflow_hrs = max(0.0, scaled_gpu_hrs - usable_owned_hrs)
        if overflow_hrs > 0:
            burst_rate = (c.burst_gpu_hr_usd if c.burst_gpu_hr_usd > 0 else 3.50) * market_gpu_price_multiplier
            burst_usd = (overflow_hrs / option.target_util) * burst_rate
        eff_util = min(1.0, scaled_gpu_hrs / (base_active_gpus * HOURS_PER_MONTH)) if base_active_gpus > 0 else 0.0
    else:
        raise ValueError(f"Unsupported pricing_model: {c.pricing_model}")

    egress_usd = scaled_egress_gb * c.egress_usd_per_gb + scaled_inter_gb * c.inter_region_usd_per_gb
    people_usd = r.ops_fte * fte_month_usd
    eng_day_usd = fte_month_usd / WORKING_DAYS_PER_MONTH
    vendor_reserve_usd = (r.forced_migrations_per_year * r.migration_engineer_days * eng_day_usd) / 12.0
    standby_usd = r.standby_monthly_usd

    direct_run = compute_usd + burst_usd + power_colo_usd + spares_rma_usd + preemption_usd + egress_usd
    exit_days, exit_cost = compute_exit_metrics(demand, option, fte_month_usd, direct_run)

    total_monthly = direct_run + people_usd + vendor_reserve_usd + standby_usd
    eff_usd_per_used_hr = (total_monthly / scaled_gpu_hrs) if scaled_gpu_hrs > 0 else 0.0

    return SourcingCostBreakdown(
        option_key=option.key,
        category=option.category,
        compute_or_token_usd=round(compute_usd, 2),
        burst_or_overflow_usd=round(burst_usd, 2),
        power_and_colo_usd=round(power_colo_usd, 2),
        spares_and_rma_usd=round(spares_rma_usd, 2),
        preemption_overhead_usd=round(preemption_usd, 2),
        egress_usd=round(egress_usd, 2),
        people_usd=round(people_usd, 2),
        vendor_change_reserve_usd=round(vendor_reserve_usd, 2),
        standby_usd=round(standby_usd, 2),
        provisioned_gpus=provisioned_gpus,
        effective_utilisation=round(eff_util, 4),
        effective_usd_per_used_gpu_hr=round(eff_usd_per_used_hr, 4),
        exit_working_days=round(exit_days, 2),
        exit_switching_cost_usd=round(exit_cost, 2),
    )
