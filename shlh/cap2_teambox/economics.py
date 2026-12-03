"""Honest CapEx, power, maintenance, and payback calculator for Nilgiri Labs.

Unites Frameworks 1-5 against Nilgiri Labs' October 2026 baseline commercial
API spend of USD 1,900.00/month. Reconciles Chapter 20's USD 4,900 core server
BOM with the full Capstone 2 turnkey Ref Arch 4-6 BOM (USD 5,300), explicitly
separates workloads that move locally from hard reasoning workloads that MUST
stay on frontier commercial APIs, and computes both cash-flow payback and
fully loaded economic payback (including 0.05 FTE engineer maintenance).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

NILGIRI_BASELINE_API_USD: float = 1900.00
INR_PER_USD: float = 90.0
LOADED_FTE_USD_MONTH: float = 2829.0  # Ch 3 planning rate (mid band S-0021, 1.3x load)


@dataclass(frozen=True)
class BomItem:
    """One capital-expenditure line item in Nilgiri Labs' turnkey team-box BOM."""

    sku_code: str
    category: str       # core_ch20 or cap2_turnkey
    item: str
    qty: int
    unit_usd: float
    amort_months: int = 36

    @property
    def subtotal_usd(self) -> float:
        return round(self.qty * self.unit_usd, 2)

    @property
    def monthly_amort_usd(self) -> float:
        return round(self.subtotal_usd / self.amort_months, 4)


@dataclass(frozen=True)
class WorkloadLine:
    """One Nilgiri Labs AI workload showing baseline spend and honest local offload."""

    workload_id: str
    label: str
    baseline_api_usd_month: float
    local_offload_fraction: float   # 0.0 = stays 100% frontier; 1.0 = 100% local
    local_route: str
    frontier_rationale: str

    @property
    def offloaded_usd_month(self) -> float:
        return round(self.baseline_api_usd_month * self.local_offload_fraction, 2)

    @property
    def retained_frontier_usd_month(self) -> float:
        return round(self.baseline_api_usd_month - self.offloaded_usd_month, 2)


def nilgiri_turnkey_bom() -> List[BomItem]:
    """Exact Bill of Materials reconciling Ch 20 core (USD 4,900) + Cap 2 turnkey (USD 400)."""
    return [
        BomItem("BOM-01", "core_ch20", "Mac Studio M5 Max 128 GB unified memory, 2 TB NVMe SSD", 1, 4200.0),
        BomItem("BOM-02", "core_ch20", "1,500 VA / 1,350 W pure-sine-wave online UPS (USB NUT)", 1, 450.0),
        BomItem("BOM-03", "core_ch20", "8-port managed 2.5/10 GbE VLAN switch + Cat6A patch cables", 1, 250.0),
        BomItem("BOM-04", "cap2_turnkey", "External 2 TB USB4/NVMe SSD for encrypted local snapshots", 1, 180.0),
        BomItem("BOM-05", "cap2_turnkey", "WireGuard/VLAN edge firewall router appliance", 1, 140.0),
        BomItem("BOM-06", "cap2_turnkey", "Inline wattmeter, USB thermal probe, and desk security lock", 1, 80.0),
    ]


def nilgiri_workload_portfolio() -> List[WorkloadLine]:
    """Decompose Nilgiri's USD 1,900/mo Oct 2026 spend across 7 honest workloads."""
    lines = [
        WorkloadLine(
            "commit_pr_summaries",
            "Commit messages, PR diff summaries & release notes",
            baseline_api_usd_month=240.00,
            local_offload_fraction=1.00,
            local_route="local_fast_8b / local_primary_35b_moe",
            frontier_rationale="Fully local; narrow formatting verified by golden diffs.",
        ),
        WorkloadLine(
            "ide_autocomplete_tests",
            "IDE code completion, boilerplate & unit-test generation",
            baseline_api_usd_month=460.00,
            local_offload_fraction=0.95,
            local_route="local_primary_35b_moe",
            frontier_rationale="5% frontier fallback for esoteric framework macros.",
        ),
        WorkloadLine(
            "team_rag_docs",
            "Shared team RAG over docs, ADRs, specs & internal repos",
            baseline_api_usd_month=260.00,
            local_offload_fraction=0.95,
            local_route="local_rag_bge_m3 + local_primary_35b_moe",
            frontier_rationale="95% local with project ACLs; Client-A FinOps is 100% zero-egress.",
        ),
        WorkloadLine(
            "bounded_coding_agent",
            "Bounded bug-fix & refactor coding agent loops (Ref Arch 6)",
            baseline_api_usd_month=360.00,
            local_offload_fraction=0.75,
            local_route="local_primary_35b_moe + sandboxed tools",
            frontier_rationale="25% escalates to frontier API when local agent stalls or exceeds scope.",
        ),
        WorkloadLine(
            "asr_meeting_notes",
            "Standup & customer-call ASR transcription + action items",
            baseline_api_usd_month=110.00,
            local_offload_fraction=1.00,
            local_route="local_whisper_v3_turbo + local_fast_8b",
            frontier_rationale="100% local; zero external audio transmission.",
        ),
        WorkloadLine(
            "complex_arch_debugging",
            "Deep cross-repo architectural design & gnarly concurrency bugs",
            baseline_api_usd_month=290.00,
            local_offload_fraction=0.10,
            local_route="frontier_api (90% retained)",
            frontier_rationale="Stays on frontier reasoning API; 35B MoE misses subtle distributed invariants.",
        ),
        WorkloadLine(
            "security_novel_review",
            "External security threat reviews & novel customer spec synthesis",
            baseline_api_usd_month=180.00,
            local_offload_fraction=0.00,
            local_route="frontier_api (100% retained)",
            frontier_rationale="Stays 100% on frontier API (redacted); high error cost forbids quality trade-off.",
        ),
    ]
    assert abs(sum(x.baseline_api_usd_month for x in lines) - NILGIRI_BASELINE_API_USD) < 1e-6
    return lines


@dataclass
class PaybackResult:
    """Honest monthly TCO, residual frontier bill, and dual payback metrics."""

    core_ch20_capex_usd: float
    turnkey_additions_usd: float
    total_capex_usd: float
    total_capex_inr: float
    baseline_api_usd_month: float
    offloaded_api_usd_month: float
    retained_frontier_usd_month: float
    blended_offload_pct: float
    monthly_capex_amort_usd: float
    monthly_warranty_backup_usd: float
    monthly_power_hvac_usd: float
    monthly_kwh_with_hvac: float
    monthly_ops_labour_usd: float
    ops_fte: float
    full_box_monthly_tco_usd: float
    new_total_ai_spend_loaded_usd: float
    new_total_ai_spend_cash_usd: float
    net_monthly_saving_loaded_usd: float
    net_monthly_saving_cash_usd: float
    payback_months_loaded: float
    payback_months_cash_only: float
    three_year_net_saving_loaded_usd: float
    three_year_net_saving_cash_usd: float


def compute_payback(
    bom: List[BomItem] | None = None,
    workloads: List[WorkloadLine] | None = None,
    *,
    duty_cycle: float = 0.35,
    idle_watts: float = 18.0,      # Box 12 W + switch/router 6 W
    load_watts: float = 155.0,     # Box 145 W + switch/router/NVMe 10 W
    hvac_multiplier: float = 1.25, # Coimbatore office AC cooling overhead
    kwh_usd: float = 0.12,         # Commercial electricity tariff
    annual_warranty_usd: float = 150.0,
    offsite_backup_usd_month: float = 8.0,
    ops_fte: float = 0.05,         # ~2 h/week rotating engineer upkeep
    api_price_multiplier: float = 1.0,
    offload_scale: float = 1.0,
) -> PaybackResult:
    """Calculate honest monthly TCO and payback (both cash-only and FTE-loaded)."""
    bom_list = nilgiri_turnkey_bom() if bom is None else bom
    wl_list = nilgiri_workload_portfolio() if workloads is None else workloads

    core_capex = sum(i.subtotal_usd for i in bom_list if i.category == "core_ch20")
    extra_capex = sum(i.subtotal_usd for i in bom_list if i.category != "core_ch20")
    total_capex = core_capex + extra_capex
    monthly_amort = sum(i.monthly_amort_usd for i in bom_list)

    baseline_api = sum(w.baseline_api_usd_month for w in wl_list) * api_price_multiplier
    offloaded_api = sum(
        w.baseline_api_usd_month * min(1.0, max(0.0, w.local_offload_fraction * offload_scale))
        for w in wl_list
    ) * api_price_multiplier
    retained_frontier = baseline_api - offloaded_api
    blended_offload_pct = round(100.0 * offloaded_api / max(1e-9, baseline_api), 2)

    avg_watts = idle_watts * (1.0 - duty_cycle) + load_watts * duty_cycle
    monthly_kwh = (avg_watts / 1000.0) * 730.0 * hvac_multiplier
    monthly_power_usd = monthly_kwh * kwh_usd
    monthly_warranty_backup = (annual_warranty_usd / 12.0) + offsite_backup_usd_month
    monthly_ops = ops_fte * LOADED_FTE_USD_MONTH

    # Full economic monthly cost of operating the box (amort + warranty/backup + power + ops)
    full_box_tco = monthly_amort + monthly_warranty_backup + monthly_power_usd + monthly_ops

    # Recurring cash outflow of the box (excludes amortisation & salaried opportunity cost)
    cash_recurring_box = monthly_warranty_backup + monthly_power_usd
    loaded_recurring_box = cash_recurring_box + monthly_ops

    # Net monthly savings used to pay back upfront CapEx
    net_cash_saving_for_payback = offloaded_api - cash_recurring_box
    net_loaded_saving_for_payback = offloaded_api - loaded_recurring_box

    payback_cash = total_capex / net_cash_saving_for_payback if net_cash_saving_for_payback > 0 else float("inf")
    payback_loaded = total_capex / net_loaded_saving_for_payback if net_loaded_saving_for_payback > 0 else float("inf")

    # Post-amortisation total monthly AI spend (residual frontier + full box TCO)
    new_total_loaded = retained_frontier + full_box_tco
    new_total_cash = retained_frontier + monthly_amort + cash_recurring_box

    three_yr_loaded = (baseline_api - new_total_loaded) * 36.0
    three_yr_cash = (baseline_api - new_total_cash) * 36.0

    return PaybackResult(
        core_ch20_capex_usd=round(core_capex, 2),
        turnkey_additions_usd=round(extra_capex, 2),
        total_capex_usd=round(total_capex, 2),
        total_capex_inr=round(total_capex * INR_PER_USD, 2),
        baseline_api_usd_month=round(baseline_api, 2),
        offloaded_api_usd_month=round(offloaded_api, 2),
        retained_frontier_usd_month=round(retained_frontier, 2),
        blended_offload_pct=blended_offload_pct,
        monthly_capex_amort_usd=round(monthly_amort, 2),
        monthly_warranty_backup_usd=round(monthly_warranty_backup, 2),
        monthly_power_hvac_usd=round(monthly_power_usd, 2),
        monthly_kwh_with_hvac=round(monthly_kwh, 2),
        monthly_ops_labour_usd=round(monthly_ops, 2),
        ops_fte=ops_fte,
        full_box_monthly_tco_usd=round(full_box_tco, 2),
        new_total_ai_spend_loaded_usd=round(new_total_loaded, 2),
        new_total_ai_spend_cash_usd=round(new_total_cash, 2),
        net_monthly_saving_loaded_usd=round(baseline_api - new_total_loaded, 2),
        net_monthly_saving_cash_usd=round(baseline_api - new_total_cash, 2),
        payback_months_loaded=round(payback_loaded, 2),
        payback_months_cash_only=round(payback_cash, 2),
        three_year_net_saving_loaded_usd=round(three_yr_loaded, 2),
        three_year_net_saving_cash_usd=round(three_yr_cash, 2),
    )


@dataclass(frozen=True)
class SensitivityPoint:
    """One cell of the TCO payback sensitivity stress test."""

    label: str
    offload_pct: float
    ops_fte: float
    api_price_factor: float
    payback_months_loaded: float
    payback_months_cash: float
    three_year_net_saving_loaded_usd: float
    economically_viable: bool


def run_tco_sensitivity() -> List[SensitivityPoint]:
    """Stress-test Nilgiri's payback against API price cuts, lower offload, and higher ops."""
    cases = [
        ("Base case (70.2% offload, 0.05 FTE, 1.0x API)", 1.0, 0.05, 1.0),
        ("Conservative offload (49.1%, 0.05 FTE, 1.0x API)", 0.70, 0.05, 1.0),
        ("Higher ops overhead (70.2% offload, 0.10 FTE)", 1.0, 0.10, 1.0),
        ("Severe ops drag (70.2% offload, 0.15 FTE)", 1.0, 0.15, 1.0),
        ("Frontier API prices drop 30% (0.7x)", 1.0, 0.05, 0.70),
        ("Frontier API prices drop 50% (0.5x)", 1.0, 0.05, 0.50),
        ("Worst case: 50% API drop + 0.10 FTE ops", 1.0, 0.10, 0.50),
    ]
    out: List[SensitivityPoint] = []
    for label, off_scale, fte, price_f in cases:
        res = compute_payback(ops_fte=fte, api_price_multiplier=price_f, offload_scale=off_scale)
        out.append(
            SensitivityPoint(
                label=label,
                offload_pct=res.blended_offload_pct,
                ops_fte=fte,
                api_price_factor=price_f,
                payback_months_loaded=res.payback_months_loaded,
                payback_months_cash=res.payback_months_cash_only,
                three_year_net_saving_loaded_usd=res.three_year_net_saving_loaded_usd,
                economically_viable=(res.payback_months_loaded <= 18.0 and res.three_year_net_saving_loaded_usd > 0.0),
            )
        )
    return out
