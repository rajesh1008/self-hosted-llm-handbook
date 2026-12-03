"""Desk-side TCO, cloud/rented-GPU break-even model, and local reverse-proxy hygiene checks (Chapter 20).

All currency inputs default to USD with optional INR conversion (Rs 90/USD case planning rate
from the Saffron Ledger case ledger). Hardware and tariff numbers are explicitly synthetic /
illustrative planning inputs, never live market quotes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List

from shlh.deskside.catalogue import HardwareProfile

HOURS_PER_MONTH = 730.0


@dataclass(frozen=True)
class DesksideTCOConfig:
    """Monthly total-cost-of-ownership assumptions for a shared office desk-side inference box."""

    amortisation_months: int = 36
    residual_fraction: float = 0.0
    ups_capex_usd: float = 550.0          # Online 1.5-2 kVA sine-wave UPS
    network_capex_usd: float = 350.0      # 10 GbE switch port / NIC / Cat6A cabling
    warranty_annual_usd: float = 180.0    # Extended hardware cover / spares reserve
    duty_cycle_load: float = 0.35         # Fraction of month spent near load_power_w
    electricity_usd_per_kwh: float = 0.12 # Illustrative India commercial office tariff (~Rs 10.8/kWh)
    office_cooling_factor: float = 1.25   # Office HVAC overhead for rejecting box heat
    ops_fte_fraction: float = 0.05        # Fractional platform/sysadmin maintenance labour
    fte_monthly_usd: float = 2829.0       # Saffron Chapter 3 mid-band loaded FTE rate


@dataclass(frozen=True)
class DesksideMonthlyTCO:
    """Detailed monthly cost breakdown for one desk-side host."""

    hardware_key: str
    capex_total_usd: float
    hardware_amort_usd: float
    infra_amort_usd: float
    warranty_monthly_usd: float
    avg_power_w: float
    monthly_kwh_with_cooling: float
    electricity_monthly_usd: float
    ops_monthly_usd: float
    total_monthly_usd: float
    total_monthly_inr: float


@dataclass(frozen=True)
class CloudAlternative:
    """Rented GPU or API alternative for break-even comparison."""

    name: str
    kind: str                             # "serverless_api" | "dedicated_gpu" | "scheduled_gpu"
    fixed_monthly_usd: float = 0.0        # Endpoint rental + cloud ops labour
    input_usd_per_mtok: float = 0.0
    cached_input_usd_per_mtok: float = 0.0
    output_usd_per_mtok: float = 0.0


def compute_deskside_monthly_tco(
    hw: HardwareProfile,
    cfg: DesksideTCOConfig = DesksideTCOConfig(),
    inr_per_usd: float = 90.0,
) -> DesksideMonthlyTCO:
    """Calculate full monthly TCO (CapEx amortisation + UPS/network + power/HVAC + ops labour)."""
    if cfg.amortisation_months <= 0:
        raise ValueError("amortisation_months must be > 0")
    if not (0.0 <= cfg.duty_cycle_load <= 1.0):
        raise ValueError("duty_cycle_load must be in [0, 1]")
    if not (0.0 <= cfg.residual_fraction < 1.0):
        raise ValueError("residual_fraction must be in [0, 1)")

    depreciable_hw = hw.capex_usd * (1.0 - cfg.residual_fraction)
    hw_amort = depreciable_hw / cfg.amortisation_months
    infra_capex = cfg.ups_capex_usd + cfg.network_capex_usd
    infra_amort = infra_capex / cfg.amortisation_months
    warranty_mo = cfg.warranty_annual_usd / 12.0

    avg_w = hw.idle_power_w * (1.0 - cfg.duty_cycle_load) + hw.load_power_w * cfg.duty_cycle_load
    monthly_kwh = (avg_w / 1000.0) * HOURS_PER_MONTH * cfg.office_cooling_factor
    elec_mo = monthly_kwh * cfg.electricity_usd_per_kwh
    ops_mo = cfg.ops_fte_fraction * cfg.fte_monthly_usd
    total_mo = hw_amort + infra_amort + warranty_mo + elec_mo + ops_mo

    return DesksideMonthlyTCO(
        hardware_key=hw.key,
        capex_total_usd=round(hw.capex_usd + infra_capex, 2),
        hardware_amort_usd=round(hw_amort, 2),
        infra_amort_usd=round(infra_amort, 2),
        warranty_monthly_usd=round(warranty_mo, 2),
        avg_power_w=round(avg_w, 1),
        monthly_kwh_with_cooling=round(monthly_kwh, 1),
        electricity_monthly_usd=round(elec_mo, 2),
        ops_monthly_usd=round(ops_mo, 2),
        total_monthly_usd=round(total_mo, 2),
        total_monthly_inr=round(total_mo * inr_per_usd, 0),
    )


def monthly_api_spend_usd(
    alt: CloudAlternative,
    monthly_input_mtok: float,
    monthly_cached_mtok: float,
    monthly_output_mtok: float,
) -> float:
    """Total monthly cost for a cloud alternative at a given token volume (millions of tokens)."""
    if min(monthly_input_mtok, monthly_cached_mtok, monthly_output_mtok) < 0:
        raise ValueError("token volumes must be non-negative")
    return (
        alt.fixed_monthly_usd
        + monthly_input_mtok * alt.input_usd_per_mtok
        + monthly_cached_mtok * alt.cached_input_usd_per_mtok
        + monthly_output_mtok * alt.output_usd_per_mtok
    )


def serverless_breakeven_mtok(
    deskside_monthly_usd: float,
    alt: CloudAlternative,
    *,
    input_share: float = 0.45,
    cached_share: float = 0.40,
    output_share: float = 0.15,
) -> float:
    """Monthly total token volume (Mtok) at which serverless API spend equals desk-side monthly TCO.

    Shares must sum to 1.0 (uncached input + cached input + output).
    """
    total_share = input_share + cached_share + output_share
    if not math.isclose(total_share, 1.0, abs_tol=1e-6):
        raise ValueError("token shares must sum to 1.0")
    blended_usd_per_mtok = (
        input_share * alt.input_usd_per_mtok
        + cached_share * alt.cached_input_usd_per_mtok
        + output_share * alt.output_usd_per_mtok
    )
    if blended_usd_per_mtok <= 0:
        raise ValueError("blended_usd_per_mtok must be positive")
    net_fixed = deskside_monthly_usd - alt.fixed_monthly_usd
    if net_fixed <= 0:
        return 0.0
    return net_fixed / blended_usd_per_mtok


def payback_months(
    capex_usd: float,
    monthly_savings_usd: float,
) -> float:
    """Simple cash payback period in months (CapEx / net monthly recurring savings).

    Returns math.inf if monthly_savings_usd <= 0.
    """
    if capex_usd < 0:
        raise ValueError("capex_usd must be non-negative")
    if monthly_savings_usd <= 0:
        return math.inf
    return capex_usd / monthly_savings_usd


def ups_runtime_minutes(
    ups_va: float,
    power_factor: float,
    load_watts: float,
    nominal_full_load_min: float = 5.0,
) -> float:
    """Approximate online UPS battery hold-up time (minutes) at `load_watts`.

    Uses a conservative Peukert-like exponent of 1.15 relative to the UPS rated watt capacity
    (ups_va * power_factor). Returns 0.0 if `load_watts` exceeds rated UPS watts (overload).
    """
    if ups_va <= 0 or not (0.5 <= power_factor <= 1.0) or load_watts <= 0:
        raise ValueError("Invalid UPS sizing inputs")
    rated_w = ups_va * power_factor
    if load_watts > rated_w:
        return 0.0
    ratio = rated_w / load_watts
    return nominal_full_load_min * (ratio**1.15)


def audit_proxy_hygiene(config: Dict[str, object]) -> Dict[str, object]:
    """Verify minimum security and operational hygiene for a shared desk-side reverse proxy.

    Checks seven controls required before exposing a single desk-side inference box to a team LAN:
    1. Engine binds strictly to loopback (`127.0.0.1` or `::1`), never `0.0.0.0`.
    2. Reverse proxy terminates TLS (`tls_enabled=True`).
    3. Authentication enforced (`auth_mode` in {"oidc", "mtls", "per_user_bearer"}).
    4. Per-user concurrency and rate limits configured (`max_concurrent_per_user <= 2` and `rpm_limit > 0`).
    5. Hard output cap enforced (`max_tokens_cap <= 4096` and > 0).
    6. Audit request logging enabled with bounded retention (`audit_log_days` in 1..90).
    7. Egress / cloud-fallback disabled (`egress_blocked=True`).
    """
    findings: List[str] = []

    engine_bind = str(config.get("engine_bind", ""))
    if engine_bind not in {"127.0.0.1", "::1", "localhost"}:
        findings.append(f"engine_bind={engine_bind!r} exposes raw inference engine beyond loopback")

    if not bool(config.get("tls_enabled", False)):
        findings.append("TLS termination is disabled on the shared LAN reverse proxy")

    auth_mode = str(config.get("auth_mode", "none"))
    if auth_mode not in {"oidc", "mtls", "per_user_bearer"}:
        findings.append(f"auth_mode={auth_mode!r} lacks per-user identity attribution")

    max_conc = int(config.get("max_concurrent_per_user", 0))
    rpm = int(config.get("rpm_limit", 0))
    if max_conc < 1 or max_conc > 2 or rpm < 1:
        findings.append(
            f"per-user guardrails weak (max_concurrent_per_user={max_conc}, rpm_limit={rpm})"
        )

    max_tok = int(config.get("max_tokens_cap", 0))
    if max_tok < 1 or max_tok > 4096:
        findings.append(f"max_tokens_cap={max_tok} is missing or unbounded (must be 1..4096)")

    ret_days = int(config.get("audit_log_days", 0))
    if ret_days < 1 or ret_days > 90:
        findings.append(f"audit_log_days={ret_days} outside bounded policy window (1..90 days)")

    if not bool(config.get("egress_blocked", False)):
        findings.append("outbound egress / cloud fallback is not blocked on the inference host")

    return {
        "passed": len(findings) == 0,
        "checks_total": 7,
        "checks_passed": 7 - len(findings),
        "findings": findings,
    }
