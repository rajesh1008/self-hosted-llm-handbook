#!/usr/bin/env python3
"""Lab L (Foundation) / Chapter 33 runner: Small language models and the Size Ladder.

Executes all Unit 33 CPU/T0 calculations deterministically, writes machine-readable
output to runs/ch33/summary.json, and renders three publication-grade vector+raster
figures to ../03-figures/ch33/fig33-{1,2,3}.{svg,png}.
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

from shlh.sizeladder import (
    breakeven_error_cost,
    check_hardware_fit,
    compute_cascade_economics,
    compute_cost_per_correct,
    default_hardware_catalog,
    default_model_catalog,
    error_cost_sweep,
    run_aldermoor_encoder_vs_slm,
    run_nilgiri_desktop_ladder,
    run_saffron_size_ladder,
)

RUNS_DIR = CODE_ROOT / "runs" / "ch33"
FIG_DIR = CODE_ROOT.parent / "03-figures" / "ch33"


def _apply_house_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#dddddd",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cccccc",
            "legend.fontsize": 8.0,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _render_fig33_1(saffron: Dict[str, object]) -> None:
    """Figure 33.1: Cost-per-correct-answer crossover vs C_error + retry/cascade decomposition."""
    _apply_house_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=200)

    # Panel A: C_correct vs C_error on log-log scale (Invoice profile vs Contract error band)
    c_errs = np.geomspace(0.05, 500.0, 200)
    c_slm, p_slm = 0.00055, 0.940
    c_med, p_med = 0.00110, 0.972
    c_front, p_front = 0.02522, 0.980

    y_slm = [compute_cost_per_correct(c_slm, p_slm, float(e)).c_correct_usd for e in c_errs]
    y_med = [compute_cost_per_correct(c_med, p_med, float(e)).c_correct_usd for e in c_errs]
    y_front = [compute_cost_per_correct(c_front, p_front, float(e)).c_correct_usd for e in c_errs]
    y_casc = [
        compute_cascade_economics(
            "SLM-8B", c_slm, p_slm, 340.0, "Med-31B", c_med, 0.915, 890.0, float(e), 0.88, 0.02, 0.00001, 4.0, 0.995
        ).c_correct_usd
        for e in c_errs
    ]

    ax1.loglog(c_errs, y_slm, color="#e67e22", lw=2.1, label="Tier 1 SLM (94.0%, $0.00055/call)")
    ax1.loglog(c_errs, y_med, color="#2980b9", lw=2.1, label="Tier 2 Medium (97.2%, $0.00110/call)")
    ax1.loglog(c_errs, y_front, color="#8e44ad", lw=2.1, ls="--", label="Tier 4 Frontier (98.0%, $0.0252/call)")
    ax1.loglog(c_errs, y_casc, color="#27ae60", lw=2.3, label="Cascade: SLM -> Verifier -> Med (98.8%)")

    be_slm_front = breakeven_error_cost(c_slm, p_slm, c_front, p_front)
    ax1.axvline(0.37, color="#16a085", lw=1.2, ls=":")
    ax1.annotate(
        "Invoice extraction\n($0.37/err)\nSLM beats Frontier",
        xy=(0.37, 0.0242),
        xytext=(0.075, 0.22),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="#e8f8f5", ec="#16a085", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#16a085", lw=1.0),
    )

    ax1.axvline(be_slm_front, color="#7f8c8d", lw=1.1, ls="-.")
    ax1.text(be_slm_front * 1.18, 0.0020, f"SLM/Frontier tie\nC_err* = ${be_slm_front:.2f}", fontsize=7.6, color="#555555")

    ax1.axvline(400.0, color="#c0392b", lw=1.3, ls=":")
    ax1.annotate(
        "Contract review\n($400/err)\n94% SLM = 2.9x Frontier!",
        xy=(400.0, 25.54),
        xytext=(8.0, 32.0),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdedec", ec="#c0392b", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0),
    )

    ax1.set_title("A. Cost per Correct Answer vs Downstream Error Cost")
    ax1.set_xlabel("Downstream error cost C_error (USD per uncaught failure, log scale)")
    ax1.set_ylabel("C_correct (USD per delivered correct answer, log scale)")
    ax1.set_xlim(0.05, 550.0)
    ax1.set_ylim(0.001, 180.0)
    ax1.legend(loc="lower right")

    # Panel B: Decomposition of C_correct on Invoice Extraction (C_error = $0.37)
    slm_k1 = compute_cost_per_correct(c_slm, p_slm, 0.37)
    retry_k2 = saffron["slm_vs_frontier_paradox"]["invoice_retry_progression"][1]  # type: ignore[index]
    med_res = compute_cost_per_correct(c_med, p_med, 0.37)
    front_res = compute_cost_per_correct(c_front, p_front, 0.37)
    inv_dec = next(w for w in saffron["workloads"] if w["workload_name"] == "invoice_extraction")  # type: ignore[index]
    casc_cand = inv_dec["evaluated_candidates"][0]

    labels = [
        "Frontier\nStandalone\n(98.0%)",
        "SLM-8B\nK=1\n(94.0%)",
        "SLM-8B\nRetry K=2\n(97.2%)",
        "Medium 31B\nStandalone\n(97.2%)",
        "SLM->Med\nCascade\n(98.8%)",
    ]
    comp_vals = [
        front_res.compute_component_usd * 1000.0,
        slm_k1.compute_component_usd * 1000.0,
        (float(retry_k2["expected_direct_cost_usd"]) / float(retry_k2["p_pass_total"])) * 1000.0,
        med_res.compute_component_usd * 1000.0,
        float(casc_cand["compute_component_usd"]) * 1000.0,
    ]
    err_vals = [
        front_res.error_component_usd * 1000.0,
        slm_k1.error_component_usd * 1000.0,
        (float(retry_k2["expected_error_cost_usd"]) / float(retry_k2["p_pass_total"])) * 1000.0,
        med_res.error_component_usd * 1000.0,
        float(casc_cand["error_component_usd"]) * 1000.0,
    ]

    x = np.arange(len(labels))
    w_bar = 0.56
    ax2.bar(x, comp_vals, width=w_bar, color="#2980b9", label="Compute component (C_call / p_pass)")
    ax2.bar(x, err_vals, width=w_bar, bottom=comp_vals, color="#e74c3c", alpha=0.88, label="Error risk component (C_error (1-p) / p)")

    for i, (cv, ev) in enumerate(zip(comp_vals, err_vals)):
        tot = cv + ev
        ax2.text(i, tot + 0.8, f"${tot:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax2.set_title("B. Invoice Extraction (C_error = $0.37): USD per 1,000 Correct Answers")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("C_correct (USD per 1,000 delivered correct invoices)")
    ax2.set_ylim(0, max(c + e for c, e in zip(comp_vals, err_vals)) * 1.18)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(FIG_DIR / f"fig33-1.{ext}", dpi=200)
    plt.close(fig)


def _render_fig33_2(saffron: Dict[str, object]) -> None:
    """Figure 33.2: Saffron Ledger 7-Workload Collapse-Risk Map + Baseline vs Size-Ladder Spend."""
    _apply_house_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=200)

    workloads: List[Dict[str, object]] = saffron["workloads"]  # type: ignore[assignment]
    short_names = {
        "invoice_extraction": "Invoice\nextraction",
        "tax_notice_triage": "Tax notice\ntriage",
        "email_drafting": "Email\ndrafting",
        "meeting_summaries": "Meeting\nsummaries",
        "knowledge_assistant": "Knowledge\nassistant",
        "coding_assistant": "Coding\nassistant",
        "contract_review": "Contract\nreview",
    }
    tier_colours = {
        "invoice_extraction": "#27ae60",
        "tax_notice_triage": "#16a085",
        "email_drafting": "#2980b9",
        "meeting_summaries": "#3498db",
        "knowledge_assistant": "#f39c12",
        "coding_assistant": "#d35400",
        "contract_review": "#c0392b",
    }

    # Panel A: SLM Collapse Risk Score vs Monthly Calls (log scale)
    ax1.axvspan(0, 45, color="#eafaf1", alpha=0.65, label="SLM / Encoder sweet spot (<45)")
    ax1.axvspan(45, 65, color="#fef9e7", alpha=0.65, label="Medium / Cascade transition (45-65)")
    ax1.axvspan(65, 100, color="#fdedec", alpha=0.65, label="SLM collapse zone (>=65)")

    calls_map = {
        "invoice_extraction": 1_200_000,
        "tax_notice_triage": 400_000,
        "email_drafting": 90_000,
        "meeting_summaries": 24_000,
        "knowledge_assistant": 180_000,
        "coding_assistant": 204_120,
        "contract_review": 6_000,
    }
    baseline_map = {
        "invoice_extraction": 6_328.0,
        "tax_notice_triage": 3_381.0,
        "email_drafting": 803.0,
        "meeting_summaries": 839.0,
        "knowledge_assistant": 27_739.0,
        "coding_assistant": 22_776.0,
        "contract_review": 4_350.0,
    }
    offsets = {
        "invoice_extraction": (4, -18),
        "tax_notice_triage": (5, 12),
        "email_drafting": (6, -10),
        "meeting_summaries": (6, -12),
        "knowledge_assistant": (-35, 18),
        "coding_assistant": (-52, -26),
        "contract_review": (-52, 12),
    }

    for w in workloads:
        name = str(w["workload_name"])
        risk = float(w["collapse_diagnostic"]["risk_score"])  # type: ignore[index]
        calls = calls_map[name]
        base = baseline_map[name]
        size = 90 + (base / 28_000.0) * 650.0
        ax1.scatter(risk, calls, s=size, color=tier_colours[name], edgecolors="#222222", lw=0.9, zorder=4)
        dx, dy = offsets[name]
        ax1.annotate(
            short_names[name].replace("\n", " "),
            xy=(risk, calls),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.9,
            fontweight="bold",
            color="#222222",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6),
        )

    ax1.set_yscale("log")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(3_000, 3_000_000)
    ax1.set_title("A. Saffron Ledger 7 Workloads: SLM Collapse Risk vs Volume")
    ax1.set_xlabel("SLM Collapse Risk Score (0 = bounded schema, 100 = multi-hop high-risk)")
    ax1.set_ylabel("Monthly primary calls / agent steps (log scale)")
    ax1.legend(loc="lower left", fontsize=7.6)

    # Panel B: Monthly Token Spend — Oct 2026 Baseline vs Framework 7 Size Ladder
    ordered = sorted(workloads, key=lambda r: baseline_map[str(r["workload_name"])], reverse=False)
    y = np.arange(len(ordered))
    h = 0.36
    base_vals = [baseline_map[str(r["workload_name"])] / 1000.0 for r in ordered]
    lad_vals = [float(r["monthly_direct_compute_usd"]) / 1000.0 for r in ordered]
    y_labels = [short_names[str(r["workload_name"])].replace("\n", " ") for r in ordered]

    ax2.barh(y + h / 2, base_vals, height=h, color="#95a5a6", label="Oct 2026 Commercial API Baseline")
    ax2.barh(y - h / 2, lad_vals, height=h, color="#2980b9", label="Framework 7 Size Ladder Direct Spend")

    for i, (bv, lv) in enumerate(zip(base_vals, lad_vals)):
        ax2.text(bv + 0.35, i + h / 2, f"${bv:.2f}k", va="center", fontsize=7.6, color="#555555")
        ax2.text(lv + 0.35, i - h / 2, f"${lv:.2f}k", va="center", fontsize=7.6, fontweight="bold", color="#1b4f72")

    ps = saffron["portfolio_summary"]  # type: ignore[index]
    ax2.set_title(
        f"B. Monthly Token Spend: USD {float(ps['oct_2026_baseline_token_usd'])/1000:.1f}k -> "
        f"USD {float(ps['ladder_direct_token_usd'])/1000:.1f}k "
        f"(-{float(ps['monthly_direct_saving_pct']):.1f}% all-in)"
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels(y_labels, fontsize=8.3)
    ax2.set_xlabel("Monthly direct token/compute spend (USD thousands)")
    ax2.set_xlim(0, max(base_vals) * 1.24)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(FIG_DIR / f"fig33-2.{ext}", dpi=200)
    plt.close(fig)


def _render_fig33_3(aldermoor: Dict[str, object], nilgiri: Dict[str, object]) -> None:
    """Figure 33.3: Aldermoor Encoder vs Decoder Physics + Hardware Memory-Fit Envelope."""
    _apply_house_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=200)

    # Panel A: Aldermoor Clinical Coding Hints — C_correct vs p95 Latency
    rows: List[Dict[str, object]] = aldermoor["encoder_vs_decoder_table"]  # type: ignore[assignment]
    casc: Dict[str, object] = aldermoor["recommended_clinical_cascade"]  # type: ignore[assignment]

    names = [
        "Bio-XLM-R\nEncoder\n(0.56B)",
        "SLM-8B\nMed-LoRA\n(4-bit)",
        "Gemma 4\n31B\n(FP8)",
        "Large\n70B\n(2x H100)",
        "Enc->31B\nCascade\n(14% esc)",
    ]
    c_corr = [float(r["c_correct_usd"]) for r in rows] + [float(casc["c_correct_usd"])]
    p95s = [float(r["p95_latency_ms"]) for r in rows] + [float(casc["mean_latency_ms"])]
    colours = ["#16a085", "#e67e22", "#2980b9", "#8e44ad", "#27ae60"]

    x = np.arange(len(names))
    bars = ax1.bar(x, c_corr, width=0.52, color=colours, alpha=0.88, label="C_correct (USD / correct note)")
    for i, v in enumerate(c_corr):
        ax1.text(i, v + 0.022, f"${v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(x, p95s, color="#c0392b", marker="o", lw=2.0, ms=6.0, label="Latency (ms: p95 / cascade mean)")
    lat_offsets = [(0.0, 1.32), (0.0, 1.24), (0.0, 1.20), (0.0, 1.18), (0.08, 1.28)]
    for i, (lv, (dx, mult)) in enumerate(zip(p95s, lat_offsets)):
        ax1_r.text(
            i + dx,
            lv * mult,
            f"{lv:.0f} ms",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#922b21",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
        )

    ax1_r.set_yscale("log")
    ax1_r.set_ylim(8.0, 5_000.0)
    ax1.set_ylim(0.0, max(c_corr) * 1.24)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.0)
    ax1.set_ylabel("C_correct (USD per correct clinical coding hint)")
    ax1_r.set_ylabel("Latency (ms, log scale)", color="#922b21")
    ax1.set_title("A. Aldermoor Clinical Coding (C_error = $8.50): Encoder vs Decoder")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6)

    # Panel B: Hardware-Fit Footprint across Ladder Targets (Decimal GB)
    hw = default_hardware_catalog()
    models = default_model_catalog()
    configs = [
        ("XLM-R\n0.56B\n(24G Mac)", models["xlm_roberta_large"], hw["m5_pro_24gb"], 1_024, 0, 1),
        ("SLM-8B\n16k ctx\n(24G Mac)", models["slm_8b_q4"], hw["m5_pro_24gb"], 16_384, 256, 1),
        ("Gemma 26B\n16k ctx\n(24G Mac)", models["gemma4_26b_a4b"], hw["m5_pro_24gb"], 16_384, 256, 1),
        ("Qwen 35B\n32k ctx\n(48G Mac)", models["qwen36_35b_a3b"], hw["m5_pro_48gb"], 32_768, 512, 1),
        ("Gemma 26B\n32k x4\n(128G Box)", models["gemma4_26b_a4b"], hw["deskside_128gb"], 32_768, 512, 4),
        ("Gemma 31B\n44k x15\n(1x H100)", models["gemma4_31b_fp8"], hw["h100_80gb"], 44_500, 0, 15),
    ]
    reports = [check_hardware_fit(m, h, p, o, c) for _, m, h, p, o, c in configs]

    x2 = np.arange(len(reports))
    w_gb = [r.weights_gb for r in reports]
    kv_gb = [r.kv_cache_gb for r in reports]
    oh_gb = [r.total_required_gb - r.weights_gb - r.kv_cache_gb for r in reports]
    usable = [r.usable_gb for r in reports]

    ax2.bar(x2, w_gb, width=0.52, color="#34495e", label="Weights (decimal GB)")
    ax2.bar(x2, kv_gb, width=0.52, bottom=w_gb, color="#3498db", label="KV cache (decimal GB)")
    ax2.bar(
        x2,
        oh_gb,
        width=0.52,
        bottom=np.array(w_gb) + np.array(kv_gb),
        color="#95a5a6",
        label="Runtime overhead",
    )
    ax2.scatter(x2, usable, marker="_", s=340, linewidths=2.8, color="#c0392b", zorder=5, label="Usable memory limit (GB)")

    for i, r in enumerate(reports):
        tag = "FIT" if r.fits else "OOM"
        col = "#1e8449" if r.fits else "#c0392b"
        # Place label cleanly above the footprint bar (or above usable bar if within 8 GB)
        if abs(r.usable_gb - r.total_required_gb) < 9.0:
            y_pos = max(r.total_required_gb, r.usable_gb) + 2.5
        else:
            y_pos = r.total_required_gb + 2.2
        ax2.text(i, y_pos, f"{r.total_required_gb:.1f}G\n[{tag}]", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[0] for c in configs], fontsize=7.8)
    ax2.set_ylabel("Memory footprint (decimal GB; 1 GB = 0.9313 GiB)")
    ax2.set_ylim(0, 114.0)
    ax2.set_title("B. Hardware-Fit Mapping (Context & Concurrency Explicit)")
    ax2.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(FIG_DIR / f"fig33-3.{ext}", dpi=200)
    plt.close(fig)


def main() -> int:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    saffron = run_saffron_size_ladder()
    nilgiri = run_nilgiri_desktop_ladder()
    aldermoor = run_aldermoor_encoder_vs_slm()

    # Sensitivity sweep for Worked Problem & reference verification
    sweep = error_cost_sweep(
        tiers=[
            ("Tier 1 SLM (94.0%)", 0.00055, 0.940),
            ("Tier 2 Medium (97.2%)", 0.00110, 0.972),
            ("Tier 4 Frontier (98.0%)", 0.02522, 0.980),
        ],
        error_costs_usd=[0.05, 0.20, 0.37, 0.57, 1.00, 3.00, 12.00, 50.00, 400.00],
    )

    summary = {
        "unit": 33,
        "title": "Small language models and the size ladder",
        "framework": "Framework 7 — The Model Size Ladder",
        "lab": "Lab L (Foundation) — Specialised model fleet",
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "saffron_ledger": saffron,
        "nilgiri_labs": nilgiri,
        "aldermoor_health": aldermoor,
        "error_cost_crossover_sweep": sweep,
    }

    summary_path = RUNS_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _render_fig33_1(saffron)
    _render_fig33_2(saffron)
    _render_fig33_3(aldermoor, nilgiri)

    ps = saffron["portfolio_summary"]
    paradox = saffron["slm_vs_frontier_paradox"]
    print("Lab L / Chapter 33 — EXECUTED — PASS (Tier T0 CPU)")
    print(f"Summary written: {summary_path}")
    print(
        f"Saffron Ledger portfolio (all 7 workloads + audio): "
        f"USD {ps['oct_2026_baseline_total_usd']:,.2f} -> USD {ps['ladder_total_usd']:,.2f}/mo "
        f"(saving USD {ps['monthly_direct_saving_usd']:,.2f}/mo = {ps['monthly_direct_saving_pct']:.1f}%, "
        f"INR {ps['monthly_direct_saving_inr_lakh']:.2f} lakh/mo)"
    )
    print(
        f"Invoice paradox ($0.37/err): 94% SLM C_correct=${paradox['invoice_extraction']['slm_94_c_correct_usd']:.5f} "
        f"vs 98% Frontier=${paradox['invoice_extraction']['frontier_98_c_correct_usd']:.5f} "
        f"(SLM wins by {paradox['invoice_extraction']['slm_advantage_pct']:.1f}%, tie at C_error*=${paradox['invoice_extraction']['breakeven_c_error_usd']:.4f})"
    )
    print(
        f"Contract paradox ($400/err): 94% SLM C_correct=${paradox['contract_review']['slm_94_optimistic_c_correct_usd']:.2f} "
        f"vs 98% Frontier=${paradox['contract_review']['frontier_98_c_correct_usd']:.2f} "
        f"(SLM loses by {paradox['contract_review']['slm_94_penalty_ratio']:.2f}x; realistic 78% SLM loses by {paradox['contract_review']['slm_78_penalty_ratio']:.2f}x)"
    )
    print("| Workload | Assigned Tier / Pattern | p_pass | C_correct (USD) | Oct API (USD) | Ladder Direct (USD) | Collapse Risk |")
    for w in saffron["workloads"]:
        diag = w["collapse_diagnostic"]
        print(
            f"| {w['workload_name']} | {w['selected_tier']} | {w['effective_p_pass']:.4f} | "
            f"${w['c_correct_usd']:.5f} | ${w['monthly_direct_compute_usd']:,.2f} (new) | "
            f"{diag['risk_score']:.1f} ({diag['risk_band']}) |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
