"""3-Year Control-Plane TCO, Hardware Lock-In & Exit/Portability Cost Estimator.

Quantifies direct licensing, control-plane host compute, ongoing cognitive-load
operations, Kubernetes minor-upgrade toil, multi-silicon arbitrage opportunity
cost, and five-component exit/migration cost & duration over a 36-month horizon.

All tariffs, engineer rates, and migration workstreams are synthetic planning
figures anchored to the handbook's Case Ledger (INR 90/USD; Saffron USD 2,829
per FTE-month; Aldermoor USD 9,500 per FTE-month EU planning rate).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

from shlh.k8scontrol.matrix import ControlPlaneSpec


WORKING_DAYS_PER_MONTH: float = 21.0
HORIZON_MONTHS: int = 36
K8S_MINOR_UPGRADES_3YR: int = 9  # 3 Kubernetes minor releases/year x 3 years


@dataclass(frozen=True)
class FleetEconomics:
    """Organisational economic parameters for 3-year control-plane TCO."""

    organisation: str
    gpu_count: int
    gpu_monthly_cost_usd: float  # Amortised or reserved cost per GPU-month
    fte_monthly_cost_usd: float  # Loaded engineer cost per FTE-month
    cp_ram_usd_per_gib_month: float = 6.50  # Host RAM + HA overhead per GiB-month
    cp_vcpu_usd_per_core_month: float = 28.00
    dual_run_overlap_gpu_fraction: float = 0.50  # Fraction of GPU fleet duplicated during cutover
    exit_parallelism_engineers: float = 2.0  # Engineers executing migration in parallel
    max_exit_working_days: float = 30.0
    inr_per_usd: float = 90.0

    def engineer_day_usd(self) -> float:
        return self.fte_monthly_cost_usd / WORKING_DAYS_PER_MONTH


@dataclass(frozen=True)
class ExitCostBreakdown:
    """Five-workstream migration / exit cost and calendar duration estimate."""

    control_plane_key: str
    manifest_rewrite_usd: float
    adapter_plumbing_usd: float
    golden_qualification_usd: float
    dual_run_gpu_usd: float
    contract_friction_usd: float
    total_exit_cost_usd: float
    engineering_days_total: float
    exit_duration_working_days: float
    passes_exit_clause: bool


@dataclass(frozen=True)
class ThreeYearCostReport:
    """36-month control-plane TCO and risk-adjusted lock-in sensitivity report."""

    control_plane_key: str
    short_name: str
    gpu_count: int
    ops_fte: float
    licence_3yr_usd: float
    cp_compute_3yr_usd: float
    ops_labour_3yr_usd: float
    k8s_upgrade_3yr_usd: float
    base_cp_tco_3yr_usd: float  # Excluding hardware lock-in and exit
    silicon_arbitrage_penalty_usd: float  # Forfeited savings under silicon_discount
    exit_breakdown: ExitCostBreakdown
    risk_adjusted_3yr_usd: float  # base + silicon_penalty + p_exit * exit_cost
    risk_adjusted_3yr_inr_lakhs: float  # Convenience INR metric (1 lakh = 100,000 INR)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def estimate_exit_cost(
    spec: ControlPlaneSpec, econ: FleetEconomics
) -> ExitCostBreakdown:
    """Estimate the five-component exit cost and working-day duration.

    Calendar exit duration:
        T_exit = (E_manifest + E_adapter) / N_eng + E_qual_serial + T_dual_days + T_notice
    where qualification and cutover shadow burn-in have a serial critical path
    (`0.5 * E_qual` + `5 * dual_run_weeks`) plus any contractual notice period
    (`exit_contract_notice_days`, partially overlapped with engineering prep).
    """
    if econ.exit_parallelism_engineers <= 0:
        raise ValueError("exit_parallelism_engineers must be positive.")

    day_rate = econ.engineer_day_usd()
    manifest_usd = spec.exit_manifest_eng_days * day_rate
    adapter_usd = spec.exit_adapter_eng_days * day_rate
    qual_usd = spec.exit_qualification_eng_days * day_rate

    # Dual-run GPU overlap cost: weeks converted to fraction of 4.333 weeks/month
    overlap_months = spec.exit_dual_run_weeks / 4.3333333333
    dual_run_usd = (
        econ.gpu_count
        * econ.gpu_monthly_cost_usd
        * econ.dual_run_overlap_gpu_fraction
        * overlap_months
    )
    contract_usd = spec.exit_contract_penalty_usd
    total_exit = manifest_usd + adapter_usd + qual_usd + dual_run_usd + contract_usd

    eng_days_total = (
        spec.exit_manifest_eng_days
        + spec.exit_adapter_eng_days
        + spec.exit_qualification_eng_days
    )
    # Engineering build days run with parallelism; qualification has 50% serial gate;
    # dual-run shadow cutover takes 5 working days per week.
    prep_working_days = (
        spec.exit_manifest_eng_days + spec.exit_adapter_eng_days
    ) / econ.exit_parallelism_engineers
    qual_serial_days = 0.5 * spec.exit_qualification_eng_days
    dual_run_days = 5.0 * spec.exit_dual_run_weeks
    technical_days = prep_working_days + qual_serial_days + dual_run_days
    # Contractual notice adds incremental delay beyond technical prep if notice > prep
    notice_overhead = max(0.0, spec.exit_contract_notice_days - prep_working_days)
    exit_duration_days = technical_days + notice_overhead

    return ExitCostBreakdown(
        control_plane_key=spec.key,
        manifest_rewrite_usd=manifest_usd,
        adapter_plumbing_usd=adapter_usd,
        golden_qualification_usd=qual_usd,
        dual_run_gpu_usd=dual_run_usd,
        contract_friction_usd=contract_usd,
        total_exit_cost_usd=total_exit,
        engineering_days_total=eng_days_total,
        exit_duration_working_days=exit_duration_days,
        passes_exit_clause=exit_duration_days <= econ.max_exit_working_days,
    )


def estimate_three_year_tco(
    spec: ControlPlaneSpec,
    econ: FleetEconomics,
    exit_probability: float = 0.35,
    silicon_discount_yr2_3: float = 0.15,
) -> ThreeYearCostReport:
    """Compute 36-month control-plane TCO with lock-in and exit sensitivity.

    Parameters
    ----------
    exit_probability : float
        Probability p_exit in [0, 1] of migrating off the control plane within 3 years.
    silicon_discount_yr2_3 : float
        Hypothetical price-performance advantage gamma in [0, 0.5] of alternative
        accelerators (e.g. AMD ROCm / Intel Gaudi) during Years 2 and 3 (24 months).
    """
    if not (0.0 <= exit_probability <= 1.0):
        raise ValueError("exit_probability must be in [0, 1].")
    if not (0.0 <= silicon_discount_yr2_3 <= 0.50):
        raise ValueError("silicon_discount_yr2_3 must be in [0, 0.50].")

    # 1. Software licences over 3 years
    licence_3yr = spec.licence_usd_per_gpu_year * econ.gpu_count * 3.0

    # 2. Control-plane host compute (HA factor 2x for production control planes,
    #    1x for minimal Raw K8s controller on single node)
    ha_factor = 1.0 if (spec.key == "raw_k8s_lws" and econ.gpu_count <= 8) else 2.0
    cp_monthly = ha_factor * (
        spec.control_plane_ram_gib * econ.cp_ram_usd_per_gib_month
        + spec.control_plane_vcpu * econ.cp_vcpu_usd_per_core_month
    )
    cp_compute_3yr = cp_monthly * HORIZON_MONTHS

    # 3. Ongoing cognitive-load operational labour
    ops_fte = spec.cognitive_load_fte(econ.gpu_count)
    ops_labour_3yr = ops_fte * econ.fte_monthly_cost_usd * HORIZON_MONTHS

    # 4. Kubernetes minor-version upgrade toil (9 upgrades over 36 months)
    # Engineer-days per upgrade scales with CRD count and upgrade skew coupling
    days_per_upgrade = 0.5 + 0.30 * spec.crd_count + 2.50 * spec.upgrade_skew_coupling
    k8s_upgrade_3yr = K8S_MINOR_UPGRADES_3YR * days_per_upgrade * econ.engineer_day_usd()

    base_tco = licence_3yr + cp_compute_3yr + ops_labour_3yr + k8s_upgrade_3yr

    # 5. Hardware lock-in penalty (forfeited Year 2-3 silicon arbitrage)
    yr2_3_gpu_spend = econ.gpu_count * econ.gpu_monthly_cost_usd * 24.0
    max_arbitrage_saving = silicon_discount_yr2_3 * yr2_3_gpu_spend
    silicon_penalty = (1.0 - spec.silicon_arbitrage_capture) * max_arbitrage_saving

    # 6. Exit breakdown & expected risk-adjusted 3-year total
    exit_bd = estimate_exit_cost(spec, econ)
    risk_adjusted = base_tco + silicon_penalty + exit_probability * exit_bd.total_exit_cost_usd
    inr_lakhs = (risk_adjusted * econ.inr_per_usd) / 100_000.0

    return ThreeYearCostReport(
        control_plane_key=spec.key,
        short_name=spec.short_name,
        gpu_count=econ.gpu_count,
        ops_fte=ops_fte,
        licence_3yr_usd=licence_3yr,
        cp_compute_3yr_usd=cp_compute_3yr,
        ops_labour_3yr_usd=ops_labour_3yr,
        k8s_upgrade_3yr_usd=k8s_upgrade_3yr,
        base_cp_tco_3yr_usd=base_tco,
        silicon_arbitrage_penalty_usd=silicon_penalty,
        exit_breakdown=exit_bd,
        risk_adjusted_3yr_usd=risk_adjusted,
        risk_adjusted_3yr_inr_lakhs=inr_lakhs,
    )


def run_portability_sensitivity_grid(
    catalogue: Dict[str, ControlPlaneSpec],
    econ: FleetEconomics,
    exit_probabilities: List[float],
    silicon_discounts: List[float],
) -> List[Dict[str, object]]:
    """Evaluate 3-year risk-adjusted TCO across a grid of (p_exit, silicon_discount)."""
    rows: List[Dict[str, object]] = []
    for p_exit in exit_probabilities:
        for gamma in silicon_discounts:
            costs: Dict[str, float] = {}
            for key, spec in catalogue.items():
                rep = estimate_three_year_tco(
                    spec, econ, exit_probability=p_exit, silicon_discount_yr2_3=gamma
                )
                costs[key] = round(rep.risk_adjusted_3yr_usd, 2)
            cheapest_key = min(costs, key=lambda k: (costs[k], k))
            rows.append(
                {
                    "exit_probability": p_exit,
                    "silicon_discount_yr2_3": gamma,
                    "cheapest_control_plane": cheapest_key,
                    "costs_3yr_usd": costs,
                }
            )
    return rows
