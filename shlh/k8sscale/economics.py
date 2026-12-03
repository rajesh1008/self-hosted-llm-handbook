"""Scale-to-zero cold-start economics and break-even idle-time calculators.

Derives both:
1. Deterministic break-even idle duration t_idle* between keeping a warm replica
   resident versus scaling to zero and paying boot GPU-seconds + cold-start SLA penalty.
2. Stochastic Poisson-arrival off-peak cost model over idle timeout T_timeout,
   computing cold-start probability P_cold = exp(-lambda * T_timeout), expected
   GPU-hours, expected cold starts per day, and optimal timeout search.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List


@dataclass(frozen=True)
class ScaleToZeroParams:
    """Economic and operational parameters for a single GPU replica."""

    name: str
    gpu_hourly_cost_usd: float          # Marginal hourly cost when pod is allocated (USD/hr); 0 for sunk CapEx
    gpu_idle_power_w: float             # Idle GPU power draw (W) when warm (used for CapEx electricity view)
    gpu_active_power_w: float           # Active GPU power draw (W) during boot/load
    electricity_usd_per_kwh: float      # Data-centre electricity price incl. PUE (USD/kWh)
    tau_boot_s: float                   # Cold-start duration from 0 to Ready (seconds)
    cold_start_sla_penalty_usd: float   # Estimated business/SLA penalty per cold-hit request (USD)
    warm_snapshot_usd_per_hr: float = 0.0  # Optional warm storage/PVC/checkpoint cost when scaled to 0

    @property
    def marginal_warm_rate_usd_hr(self) -> float:
        """Total marginal hourly cost of keeping 1 replica warm (cloud lease or electricity)."""
        if self.gpu_hourly_cost_usd > 0.0:
            return self.gpu_hourly_cost_usd
        # For owned/air-gapped sunk CapEx hardware, only marginal electricity is saved
        return (self.gpu_idle_power_w / 1000.0) * self.electricity_usd_per_kwh

    @property
    def boot_compute_cost_usd(self) -> float:
        """Direct compute/energy cost paid during one cold boot of length tau_boot_s."""
        if self.gpu_hourly_cost_usd > 0.0:
            return self.gpu_hourly_cost_usd * (self.tau_boot_s / 3600.0)
        return (self.gpu_active_power_w / 1000.0) * (self.tau_boot_s / 3600.0) * self.electricity_usd_per_kwh


@dataclass(frozen=True)
class BreakEvenResult:
    """Deterministic break-even idle duration and per-cycle cost comparison."""

    scenario_name: str
    marginal_warm_rate_usd_hr: float
    net_hourly_saving_when_zero_usd_hr: float
    boot_compute_cost_usd: float
    total_cold_start_cost_usd: float
    break_even_idle_s: float
    break_even_idle_min: float
    scale_to_zero_viable: bool
    reason: str


def compute_scale_to_zero_breakeven(params: ScaleToZeroParams) -> BreakEvenResult:
    """Compute exact deterministic break-even idle time t_idle*.

    Keeping a replica warm during an idle gap of duration t_idle costs:
        C_warm(t_idle) = c_warm * (t_idle / 3600)
    Scaling to zero for that gap costs:
        C_zero(t_idle) = c_snap * (t_idle / 3600) + c_boot + c_penalty

    Setting C_zero(t_idle*) = C_warm(t_idle*) gives:
        t_idle* = 3600 * (c_boot + c_penalty) / (c_warm - c_snap)
    For cloud pay-per-second GPUs with c_snap = 0 and c_boot = c_warm * tau_boot / 3600:
        t_idle* = tau_boot + 3600 * c_penalty / c_warm
    """
    c_warm = params.marginal_warm_rate_usd_hr
    net_saving_hr = c_warm - params.warm_snapshot_usd_per_hr
    c_boot = params.boot_compute_cost_usd
    c_total_cold = c_boot + params.cold_start_sla_penalty_usd

    if net_saving_hr <= 1e-9:
        return BreakEvenResult(
            scenario_name=params.name,
            marginal_warm_rate_usd_hr=round(c_warm, 4),
            net_hourly_saving_when_zero_usd_hr=round(net_saving_hr, 4),
            boot_compute_cost_usd=round(c_boot, 4),
            total_cold_start_cost_usd=round(c_total_cold, 4),
            break_even_idle_s=float("inf"),
            break_even_idle_min=float("inf"),
            scale_to_zero_viable=False,
            reason="Net hourly saving when scaled to zero is non-positive (snapshot cost >= warm rate).",
        )

    t_star_s = 3600.0 * c_total_cold / net_saving_hr
    t_star_min = t_star_s / 60.0

    # Practically viable if break-even idle gap is under 12 hours (720 min)
    viable = t_star_min <= 720.0
    if params.gpu_hourly_cost_usd == 0.0:
        reason = (
            "Sunk CapEx hardware saves only idle electricity; break-even gap is "
            f"{t_star_min:.1f} min ({t_star_min / 60.0:.2f} hr), making scale-to-zero "
            "unattractive whenever SLA penalty is non-zero."
        )
    elif viable:
        reason = (
            f"Scale-to-zero beats warm standby for idle gaps exceeding {t_star_min:.1f} min "
            f"(boot cost USD {c_boot:.4f} + SLA penalty USD {params.cold_start_sla_penalty_usd:.2f})."
        )
    else:
        reason = (
            f"SLA penalty dominates cloud savings; break-even idle gap ({t_star_min:.1f} min) "
            "exceeds a typical overnight off-peak window."
        )

    return BreakEvenResult(
        scenario_name=params.name,
        marginal_warm_rate_usd_hr=round(c_warm, 4),
        net_hourly_saving_when_zero_usd_hr=round(net_saving_hr, 4),
        boot_compute_cost_usd=round(c_boot, 4),
        total_cold_start_cost_usd=round(c_total_cold, 4),
        break_even_idle_s=round(t_star_s, 1),
        break_even_idle_min=round(t_star_min, 2),
        scale_to_zero_viable=viable,
        reason=reason,
    )


@dataclass(frozen=True)
class PoissonOffPeakAnalysis:
    """Stochastic cost evaluation of an idle-timeout scale-to-zero policy."""

    idle_timeout_s: float
    arrival_rate_per_hr: float
    cold_start_prob: float            # P(inter-arrival > T_timeout) = exp(-lambda * T_timeout)
    expected_cold_starts_per_window: float
    warm_fraction: float              # Fraction of off-peak window spent warm/running
    zero_fraction: float              # Fraction of off-peak window spent scaled to zero
    expected_warm_cost_usd: float
    expected_boot_and_sla_cost_usd: float
    expected_total_cost_usd: float
    always_warm_cost_usd: float
    net_savings_usd: float
    net_savings_pct: float


def evaluate_poisson_scale_to_zero(
    params: ScaleToZeroParams,
    arrival_rate_per_hr: float,
    idle_timeout_s: float,
    offpeak_window_hours: float = 10.0,
) -> PoissonOffPeakAnalysis:
    """Model a renewal-reward process for scale-to-zero under Poisson arrivals.

    For Poisson arrivals with rate lambda (1/s) and idle scale-down timeout T:
    - Inter-arrival time X ~ Exp(lambda), mean E[X] = 1 / lambda.
    - Cold start occurs iff X > T, with probability P_cold = exp(-lambda * T).
    - Expected time spent warm per inter-arrival interval is:
        E[min(X, T)] = (1 - exp(-lambda * T)) / lambda.
    - Expected time spent at zero per inter-arrival interval is:
        E[max(0, X - T)] = exp(-lambda * T) / lambda.
    - Therefore warm fraction = 1 - exp(-lambda * T), zero fraction = exp(-lambda * T),
      and expected cold starts in W hours = (arrival_rate_per_hr * W) * exp(-lambda * T).
    """
    if arrival_rate_per_hr < 0 or idle_timeout_s < 0 or offpeak_window_hours <= 0:
        raise ValueError("Rates, timeout, and window hours must be non-negative (window > 0).")

    c_warm = params.marginal_warm_rate_usd_hr
    always_warm_usd = c_warm * offpeak_window_hours

    if arrival_rate_per_hr == 0.0:
        # Purely idle window: stays warm for min(T, W) then zero for remainder
        warm_hrs = min(idle_timeout_s / 3600.0, offpeak_window_hours)
        zero_hrs = offpeak_window_hours - warm_hrs
        warm_cost = warm_hrs * c_warm + zero_hrs * params.warm_snapshot_usd_per_hr
        return PoissonOffPeakAnalysis(
            idle_timeout_s=idle_timeout_s,
            arrival_rate_per_hr=0.0,
            cold_start_prob=1.0,
            expected_cold_starts_per_window=0.0,
            warm_fraction=round(warm_hrs / offpeak_window_hours, 4),
            zero_fraction=round(zero_hrs / offpeak_window_hours, 4),
            expected_warm_cost_usd=round(warm_cost, 4),
            expected_boot_and_sla_cost_usd=0.0,
            expected_total_cost_usd=round(warm_cost, 4),
            always_warm_cost_usd=round(always_warm_usd, 4),
            net_savings_usd=round(always_warm_usd - warm_cost, 4),
            net_savings_pct=round(100.0 * (always_warm_usd - warm_cost) / max(1e-9, always_warm_usd), 2),
        )

    lam_s = arrival_rate_per_hr / 3600.0
    p_cold = math.exp(-lam_s * idle_timeout_s)
    warm_frac = 1.0 - p_cold
    zero_frac = p_cold

    # Note: each cold start also runs a boot cycle of length tau_boot_s
    expected_arrivals = arrival_rate_per_hr * offpeak_window_hours
    expected_cold_starts = expected_arrivals * p_cold

    warm_cost = (
        warm_frac * offpeak_window_hours * c_warm
        + zero_frac * offpeak_window_hours * params.warm_snapshot_usd_per_hr
    )
    cold_cost = expected_cold_starts * (params.boot_compute_cost_usd + params.cold_start_sla_penalty_usd)
    total_cost = warm_cost + cold_cost
    savings = always_warm_usd - total_cost
    savings_pct = 100.0 * savings / max(1e-9, always_warm_usd)

    return PoissonOffPeakAnalysis(
        idle_timeout_s=idle_timeout_s,
        arrival_rate_per_hr=arrival_rate_per_hr,
        cold_start_prob=round(p_cold, 4),
        expected_cold_starts_per_window=round(expected_cold_starts, 3),
        warm_fraction=round(warm_frac, 4),
        zero_fraction=round(zero_frac, 4),
        expected_warm_cost_usd=round(warm_cost, 4),
        expected_boot_and_sla_cost_usd=round(cold_cost, 4),
        expected_total_cost_usd=round(total_cost, 4),
        always_warm_cost_usd=round(always_warm_usd, 4),
        net_savings_usd=round(savings, 4),
        net_savings_pct=round(savings_pct, 2),
    )


def default_scale_to_zero_scenarios() -> List[ScaleToZeroParams]:
    """Return the four handbook scenarios (Saffron, EU standby, Nilgiri, Aldermoor)."""
    return [
        ScaleToZeroParams(
            name="Saffron overnight interactive (cloud H100, strict SLA)",
            gpu_hourly_cost_usd=3.20,
            gpu_idle_power_w=70.0,
            gpu_active_power_w=450.0,
            electricity_usd_per_kwh=0.14,
            tau_boot_s=150.0,
            cold_start_sla_penalty_usd=1.20,
            warm_snapshot_usd_per_hr=0.05,
        ),
        ScaleToZeroParams(
            name="Saffron overnight batch / async invoices (cloud H100, zero SLA penalty)",
            gpu_hourly_cost_usd=3.20,
            gpu_idle_power_w=70.0,
            gpu_active_power_w=450.0,
            electricity_usd_per_kwh=0.14,
            tau_boot_s=150.0,
            cold_start_sla_penalty_usd=0.00,
            warm_snapshot_usd_per_hr=0.05,
        ),
        ScaleToZeroParams(
            name="Saffron ADR-0002 EU standby endpoint (cloud H100, fast NVMe image)",
            gpu_hourly_cost_usd=3.40,
            gpu_idle_power_w=70.0,
            gpu_active_power_w=450.0,
            electricity_usd_per_kwh=0.18,
            tau_boot_s=95.0,
            cold_start_sla_penalty_usd=0.35,
            warm_snapshot_usd_per_hr=0.08,
        ),
        ScaleToZeroParams(
            name="Aldermoor air-gapped on-prem 8x H100 node (sunk CapEx)",
            gpu_hourly_cost_usd=0.0,
            gpu_idle_power_w=70.0,
            gpu_active_power_w=450.0,
            electricity_usd_per_kwh=0.28,
            tau_boot_s=180.0,
            cold_start_sla_penalty_usd=2.50,
            warm_snapshot_usd_per_hr=0.0,
        ),
    ]
