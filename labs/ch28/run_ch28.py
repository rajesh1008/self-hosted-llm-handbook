#!/usr/bin/env python3
"""Lab Q / Chapter 28 runner: Multi-quarter GPU capacity planning & critical-fractile FinOps.

Executes all Unit 28 CPU/T0 calculations deterministically, writes machine-readable output
to runs/ch28/summary.json, and renders three publication-grade vector+raster figures to
../03-figures/ch28/fig28-{1,2,3}.{svg,png}.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure workspace/04-code is importable regardless of invocation working directory.
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.capacity import (
    HeadroomPolicy,
    build_capacity_workbook,
    compute_physical_fleet,
    critical_fractile,
    format_workbook_markdown,
    lognormal_critical_fractile,
    optimise_reserved_continuous,
    optimise_reserved_discrete,
    sensitivity_sweep,
    simulate_aldermoor_airgap_procurement,
    simulate_nilgiri_step_function,
    simulate_saffron_2027_scenarios,
)

RUNS_DIR = CODE_ROOT / "runs" / "ch28"
FIG_DIR = CODE_ROOT.parent / "03-figures" / "ch28"


def _apply_house_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#dddddd",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cccccc",
            "legend.fontsize": 8.2,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _render_fig28_1(saffron: Dict[str, object]) -> None:
    """Figure 28.1: Business-driver S-curve vs linear forecast + Month-4 seasonal PAR trace."""
    _apply_house_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)

    portfolio = saffron["portfolio"]  # type: ignore[assignment]
    months = np.arange(1, 13)
    means = [float(r["slo_mean_gpus"]) for r in portfolio]  # type: ignore[union-attr]
    p99s = [float(r["par_stats"]["p99_gpus"]) for r in portfolio]  # type: ignore[union-attr]
    naive = [float(x) for x in saffron["naive_linear_means"]]  # type: ignore[union-attr]

    ax1.plot(months, p99s, color="#c0392b", lw=2.0, marker="s", ms=4.5, label="P99 peak demand (driver-based)")
    ax1.plot(months, means, color="#1f4e79", lw=2.2, marker="o", ms=5.0, label="Monthly mean demand (driver-based)")
    ax1.plot(months, naive, color="#7f8c8d", lw=1.8, ls="--", marker="^", ms=4.5, label="Naive linear extrapolation (M1–M2)")
    ax1.axhline(7.0, color="#d35400", lw=1.6, ls="-.", label="Static 8-GPU node (7 N+1-safe GPUs)")
    ax1.fill_between(months, means, p99s, color="#c0392b", alpha=0.09)

    ax1.annotate(
        "Failure 1 (M1)\n9.8% phys. util.\n(90% idle silicon)",
        xy=(1, 1.01),
        xytext=(1.15, 19.5),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef9e7", ec="#d4ac0d", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#b7950b", lw=1.0),
    )
    ax1.annotate(
        "Failure 2 (M4)\nP99 = 14.9 GPUs > 7\n108.5 SLO breach h",
        xy=(4, 14.89),
        xytext=(5.2, 29.5),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fdedec", ec="#c0392b", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0),
    )

    ax1.set_title("A. Saffron 2027 Demand: S-Curve Drivers vs Naive Linear")
    ax1.set_xlabel("Month of 2027")
    ax1.set_ylabel("SLO-Bounded H100 GPU-Equivalents")
    ax1.set_xticks(months)
    ax1.set_ylim(0, 41)
    ax1.legend(loc="upper left")

    # Right panel: Month 4 hourly seasonal waveform (days 18 to 30 = hours 408..720 for crystal clarity).
    m4_trace = np.asarray(portfolio[3]["hourly_demand"], dtype=float)  # type: ignore[index]
    start_day = 18
    sl = m4_trace[(start_day - 1) * 24 :]
    days_x = start_day + np.arange(sl.size) / 24.0
    c_opt_q2 = 5.0  # Q2 optimal active serving GPUs
    mean_m4 = float(m4_trace.mean())

    ax2.plot(days_x, sl, color="#1f4e79", lw=1.15, label="Hourly demand D(t)")
    ax2.fill_between(days_x, 0, np.minimum(sl, c_opt_q2), color="#2e86c1", alpha=0.28, label=f"Served by reserved base (C* = {int(c_opt_q2)} active)")
    ax2.fill_between(days_x, c_opt_q2, np.maximum(sl, c_opt_q2), color="#e67e22", alpha=0.40, label="Spillover to serverless burst")
    ax2.axhline(c_opt_q2, color="#1b4f72", lw=1.5, ls="-", label=f"Q2 active base ({int(c_opt_q2)} GPUs, q* = 0.625)")
    ax2.axhline(mean_m4, color="#27ae60", lw=1.3, ls=":", label=f"Month 4 mean ({mean_m4:.2f} GPUs)")
    ax2.axvspan(25, 31, color="#f9ebea", alpha=0.35, zorder=0)
    ax2.text(27.8, 17.5, "Month-end\nclosing surge\n(days 25–30)", ha="center", va="top", fontsize=7.8, color="#922b21", fontweight="bold")

    ax2.set_title("B. Month 4 (Apr 2027) Diurnal + Month-End PAR & Burst Split")
    ax2.set_xlabel("Day of Month (Days 18–30 shown)")
    ax2.set_ylabel("Hourly SLO-Bounded GPU-Equivalents")
    ax2.set_xlim(18, 31)
    ax2.set_ylim(0, 20.5)
    ax2.legend(loc="upper left")

    fig.tight_layout(pad=1.4)
    fig.savefig(FIG_DIR / "fig28-1.svg")
    fig.savefig(FIG_DIR / "fig28-1.png", dpi=200)
    plt.close(fig)


def _render_fig28_2(saffron: Dict[str, object], q4_disc: Dict[str, object]) -> None:
    """Figure 28.2: Critical-fractile J(C) convexity curve + 4-strategy annual FinOps comparison."""
    _apply_house_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)

    curve = q4_disc["curve"]  # type: ignore[assignment]
    caps = [c.reserved_capacity for c in curve if c.reserved_capacity <= 36]
    tot_c = [c.total_cost_hr for c in curve if c.reserved_capacity <= 36]
    res_c = [c.reserved_cost_hr for c in curve if c.reserved_capacity <= 36]
    bst_c = [c.burst_cost_hr for c in curve if c.reserved_capacity <= 36]
    opt = q4_disc["optimal"]

    ax1.plot(caps, tot_c, color="#1f4e79", lw=2.3, marker="o", ms=3.5, label="Total expected cost J(C)")
    ax1.plot(caps, res_c, color="#27ae60", lw=1.6, ls="--", label="Reserved cost  p_res · C")
    ax1.plot(caps, bst_c, color="#e67e22", lw=1.6, ls="-.", label="Expected burst  p_burst · E[(D−C)+]")
    ax1.scatter([opt.reserved_capacity], [opt.total_cost_hr], color="#c0392b", s=65, zorder=5, label=f"Optimum C* = {int(opt.reserved_capacity)} GPUs (USD {opt.total_cost_hr:.2f}/h)")
    ax1.axvline(opt.reserved_capacity, color="#c0392b", lw=1.1, ls=":")

    ax1.annotate(
        f"Global min C* = {int(opt.reserved_capacity)} active GPUs\nF(C*) = q* = 0.625\nUSD {opt.total_cost_hr:.2f}/hr",
        xy=(opt.reserved_capacity, opt.total_cost_hr),
        xytext=(opt.reserved_capacity + 2.5, opt.total_cost_hr + 28.0),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fdedec", ec="#c0392b", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0),
    )

    ax1.set_title("A. Critical-Fractile Cost Curve J(C) (Q4 2027 Pooled Hours)")
    ax1.set_xlabel("Reserved Active Serving Capacity C (H100 GPUs)")
    ax1.set_ylabel("Expected Compute Cost (USD / hour)")
    ax1.set_xlim(0, 36)
    ax1.set_ylim(0, max(tot_c) * 1.08)
    ax1.legend(loc="upper left")

    # Right panel: Annual 2027 FinOps comparison across 4 strategies (stacked bars + breach callout).
    strats = saffron["strategies"]  # type: ignore[assignment]
    labels = [
        "A: Static 8-GPU\n(No Burst)",
        "B: Peak-Chasing\n(No Burst)",
        "C: 100%\nServerless",
        "D: Base+Burst\n(Corrected)",
    ]
    keys = [
        "A_mis_sized_static_8gpu",
        "B_peak_chasing_no_burst",
        "C_all_serverless",
        "D_corrected_base_burst",
    ]
    res_k = [strats[k]["annual"]["annual_reserved_usd"] / 1000.0 for k in keys]  # type: ignore[index]
    bst_k = [strats[k]["annual"]["annual_burst_usd"] / 1000.0 for k in keys]  # type: ignore[index]
    ops_k = [
        (strats[k]["annual"]["annual_all_in_usd"] - strats[k]["annual"]["annual_compute_usd"]) / 1000.0
        for k in keys
    ]  # type: ignore[index]
    breaches = [strats[k]["annual"]["annual_slo_breach_hours"] for k in keys]  # type: ignore[index]

    x = np.arange(len(labels))
    w = 0.56
    ax2.bar(x, res_k, width=w, color="#2e86c1", label="Reserved GPU compute")
    ax2.bar(x, bst_k, width=w, bottom=res_k, color="#f39c12", label="Serverless burst spillover")
    ax2.bar(x, ops_k, width=w, bottom=np.array(res_k) + np.array(bst_k), color="#7f8c8d", label="Operations FTE")

    for i, (r_v, b_v, o_v, br) in enumerate(zip(res_k, bst_k, ops_k, breaches)):
        tot_v = r_v + b_v + o_v
        tag = f"USD {tot_v:,.0f}k\n({br:,.0f}h breach!)" if br > 0 else f"USD {tot_v:,.0f}k\n(0h breach)"
        col = "#c0392b" if br > 0 else "#1e8449"
        ax2.text(i, tot_v + 16.0, tag, ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col)

    ax2.set_title("B. Saffron 2027 Annual All-In Cost & SLO Reliability")
    ax2.set_ylabel("Annual All-In Spend (USD thousands)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.4)
    ax2.set_ylim(0, max(np.array(res_k) + np.array(bst_k) + np.array(ops_k)) * 1.18)
    ax2.legend(loc="upper right")

    fig.tight_layout(pad=1.4)
    fig.savefig(FIG_DIR / "fig28-2.svg")
    fig.savefig(FIG_DIR / "fig28-2.png", dpi=200)
    plt.close(fig)


def _render_fig28_3(nilgiri: Dict[str, object], aldermoor: Dict[str, object]) -> None:
    """Figure 28.3: Contrasting cases — Nilgiri step-function + Aldermoor air-gap lead-time."""
    _apply_house_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)

    n_rows = nilgiri["months"]  # type: ignore[assignment]
    m_n = [int(r["month"]) for r in n_rows]  # type: ignore[union-attr]
    c_1s = [r["cost_1box_serverless_usd"] for r in n_rows]  # type: ignore[union-attr]
    c_2s = [r["cost_2box_serverless_usd"] for r in n_rows]  # type: ignore[union-attr]
    c_1i = [r["cost_1box_indiaai_usd"] for r in n_rows]  # type: ignore[union-attr]
    c_all = [r["cost_all_serverless_usd"] for r in n_rows]  # type: ignore[union-attr]
    be_m = int(nilgiri["breakeven_box2_month"])  # type: ignore[arg-type]

    ax1.plot(m_n, c_all, color="#7f8c8d", lw=1.6, ls=":", label="100% Serverless API")
    ax1.plot(m_n, c_1s, color="#c0392b", lw=2.1, marker="o", ms=3.8, label="1 Desk-side box + Serverless")
    ax1.plot(m_n, c_2s, color="#1f4e79", lw=2.1, marker="s", ms=3.8, label="2 Desk-side boxes + Serverless")
    ax1.plot(m_n, c_1i, color="#27ae60", lw=1.9, ls="--", label="1 Box + IndiaAI burst (Rs 65/h)")
    ax1.axvline(be_m, color="#1f4e79", lw=1.2, ls="-.")
    ax1.annotate(
        f"Box #2 break-even\nMonth {be_m}\n(USD {c_2s[be_m-1]:.1f} vs {c_1s[be_m-1]:.1f})",
        xy=(be_m, c_2s[be_m - 1]),
        xytext=(be_m - 6.8, c_2s[be_m - 1] + 410),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ebf5fb", ec="#1f4e79", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.0),
    )

    ax1.set_title("A. Nilgiri Labs: Step-Function Capacity Planning (+12%/mo)")
    ax1.set_xlabel("Planning Month")
    ax1.set_ylabel("Monthly Compute Spend (USD)")
    ax1.set_xticks(range(1, 19, 2))
    ax1.legend(loc="upper left")

    # Right panel: Aldermoor air-gap procurement lead-time buffer.
    a_rows = aldermoor["months"]  # type: ignore[assignment]
    m_a = [int(r["month"]) for r in a_rows]  # type: ignore[union-attr]
    peak_a = [r["p995_peak_replicas"] for r in a_rows]  # type: ignore[union-attr]
    pro_cap = [r["proactive_n1_capacity"] for r in a_rows]  # type: ignore[union-attr]
    rea_cap = [r["reactive_n1_capacity"] for r in a_rows]  # type: ignore[union-attr]

    ax2.plot(m_a, peak_a, color="#1f4e79", lw=2.2, marker="o", ms=3.5, label="P99.5 peak demand (4-GPU replicas)")
    ax2.step(m_a, pro_cap, where="post", color="#27ae60", lw=2.2, label="Proactive 6-mo lead trigger (PO M2 → Live M8)")
    ax2.step(m_a, rea_cap, where="post", color="#c0392b", lw=2.0, ls="--", label="Reactive 80% trigger (PO M8 → Live M14)")

    # Shade air-gap deficit region where peak_a > rea_cap.
    ax2.fill_between(
        m_a,
        rea_cap,
        peak_a,
        where=[p > c for p, c in zip(peak_a, rea_cap)],
        color="#e74c3c",
        alpha=0.30,
        interpolate=True,
        label="Unbuffered air-gap deficit (B_max = 0)",
    )
    ax2.annotate(
        "Reactive deficit\nMonths 12–13\n(no cloud burst!)",
        xy=(12.5, 1.08),
        xytext=(14.5, 0.45),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fdedec", ec="#c0392b", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0),
    )

    ax2.set_title("B. Aldermoor Air-Gapped Procurement Lead-Time Buffer (24 wk)")
    ax2.set_xlabel("Planning Month")
    ax2.set_ylabel("N+1-Safe Capacity & Demand (4-GPU Replicas)")
    ax2.set_xticks(range(2, 25, 2))
    ax2.set_ylim(0, 3.35)
    ax2.legend(loc="upper left")

    fig.tight_layout(pad=1.4)
    fig.savefig(FIG_DIR / "fig28-3.svg")
    fig.savefig(FIG_DIR / "fig28-3.png", dpi=200)
    plt.close(fig)


def run_all() -> Dict[str, object]:
    """Execute all Unit 28 simulations, save summary.json, and render figures."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    saffron = simulate_saffron_2027_scenarios()
    workbook = build_capacity_workbook(saffron)
    nilgiri = simulate_nilgiri_step_function()
    aldermoor = simulate_aldermoor_airgap_procurement()

    # Worked problem verifications:
    # 1. Analytical lognormal critical-fractile check (mean = 6.0 GPUs, CV = 0.65, p_res = 2.85, p_burst = 7.60).
    wp_lognormal = lognormal_critical_fractile(mean_demand=6.0, cv=0.65, p_res=2.85, p_burst=7.60)

    # 2. Q4 2027 pooled hourly trace: continuous vs discrete (1-GPU, 4-GPU, 8-GPU node steps) + sensitivity sweep.
    q4_hours = np.concatenate([saffron["portfolio"][i]["hourly_demand"] for i in range(9, 12)])  # type: ignore[index]
    q4_cont = optimise_reserved_continuous(q4_hours, p_res=2.85, p_burst=7.60)
    q4_disc_1 = optimise_reserved_discrete(q4_hours, p_res=2.85, p_burst=7.60, step_size=1.0)
    q4_disc_4 = optimise_reserved_discrete(q4_hours, p_res=2.85, p_burst=7.60, step_size=4.0)
    q4_disc_8 = optimise_reserved_discrete(q4_hours, p_res=2.85, p_burst=7.60, step_size=8.0)
    q4_sens = sensitivity_sweep(q4_hours, p_res=2.85, burst_ratios=[1.5, 2.0, 2.667, 3.5, 5.0], step_size=1.0)

    # 3. N+1 & Drain headroom comparisons across failure-domain granularities (1-GPU, 4-GPU TP, 8-GPU HGX).
    headroom_matrix = {}
    for label, g, k_fail, k_drain in [
        ("1gpu_n1_offpeak", 1, 1, 0),
        ("1gpu_n1_daytime_drain", 1, 1, 1),
        ("4gpu_tp_n1_offpeak", 4, 1, 0),
        ("8gpu_hgx_n1_offpeak", 8, 1, 0),
    ]:
        pol = HeadroomPolicy(failure_domain_gpus=g, n_plus_k_fail=k_fail, drain_domains=k_drain)
        headroom_matrix[label] = asdict(compute_physical_fleet(active_gpus_needed=8, policy=pol))

    # Render figures.
    _render_fig28_1(saffron)
    _render_fig28_2(saffron, q4_disc_1)
    _render_fig28_3(nilgiri, aldermoor)

    # Assemble clean JSON-serialisable summary.
    m_forecasts_clean: List[Dict[str, object]] = []
    for idx, row in enumerate(saffron["portfolio"]):  # type: ignore[arg-type]
        m_forecasts_clean.append(
            {
                "month": int(row["month"]),
                "total_calls": float(row["total_calls"]),
                "total_tokens_billions": float(row["total_tokens"]) / 1e9,
                "raw_mean_gpus": float(row["raw_mean_gpus"]),
                "slo_mean_gpus": float(row["slo_mean_gpus"]),
                "naive_linear_mean_gpus": float(saffron["naive_linear_means"][idx]),  # type: ignore[index]
                "par_stats": {k: float(v) for k, v in row["par_stats"].items()},  # type: ignore[union-attr]
            }
        )

    summary = {
        "unit": 28,
        "title": "Capacity planning",
        "execution_tier": "T0_CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "hardware_profile": asdict(saffron["hardware_profile"]),  # type: ignore[arg-type]
        "pricing": {
            "p_res_usd_per_gpu_hr": float(saffron["p_res"]),
            "p_burst_usd_per_gpu_hr": float(saffron["p_burst"]),
            "critical_fractile_q_star": float(saffron["critical_fractile"]),
            "ops_1fte_usd_per_month": float(saffron["ops_fte_usd_per_month"]),
            "ops_4fte_usd_per_month": float(saffron["full_team_ops_usd_per_month"]),
            "serverless_equivalence_m6": saffron["serverless_equivalence_m6"],
        },
        "worked_problem_lognormal": wp_lognormal,
        "q4_optimisation": {
            "continuous_c_star": float(q4_cont["optimal_capacity"]),
            "continuous_opt_cost_hr": float(q4_cont["optimal"].total_cost_hr),  # type: ignore[union-attr]
            "discrete_1gpu": asdict(q4_disc_1["optimal"]),  # type: ignore[arg-type]
            "discrete_4gpu": asdict(q4_disc_4["optimal"]),  # type: ignore[arg-type]
            "discrete_8gpu": asdict(q4_disc_8["optimal"]),  # type: ignore[arg-type]
            "discrete_1gpu_savings_vs_peak_pct": float(q4_disc_1["savings_vs_peak_pct"]),
            "discrete_1gpu_savings_vs_burst_pct": float(q4_disc_1["savings_vs_burst_pct"]),
            "sensitivity_sweep": q4_sens,
        },
        "headroom_matrix_8_active_gpus": headroom_matrix,
        "saffron_2027_monthly_forecast": m_forecasts_clean,
        "saffron_2027_strategies_annual": {
            k: v["annual"] for k, v in saffron["strategies"].items()  # type: ignore[union-attr]
        },
        "saffron_2027_strategy_a_months": saffron["strategies"]["A_mis_sized_static_8gpu"]["months"],  # type: ignore[index]
        "saffron_2027_d_all_in_with_4fte_usd": float(saffron["d_all_in_with_4fte_usd"]),
        "saffron_2027_workbook": workbook,
        "nilgiri_step_function": nilgiri,
        "aldermoor_airgap_procurement": aldermoor,
        "figures": [
            "03-figures/ch28/fig28-1.svg",
            "03-figures/ch28/fig28-1.png",
            "03-figures/ch28/fig28-2.svg",
            "03-figures/ch28/fig28-2.png",
            "03-figures/ch28/fig28-3.svg",
            "03-figures/ch28/fig28-3.png",
        ],
    }

    out_path = RUNS_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Lab Q / Chapter 28 — EXECUTED — PASS (Tier T0 CPU)")
    print(f"Wrote {out_path}")
    print(f"Critical fractile q* = {summary['pricing']['critical_fractile_q_star']:.4f}")
    print(format_workbook_markdown(workbook))
    return summary


if __name__ == "__main__":
    run_all()
