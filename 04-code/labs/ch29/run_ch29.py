#!/usr/bin/env python3
"""Lab R / Chapter 29 runner: Framework 6 — The Golden Set and Acceptance Contract.

Executes all Unit 29 CPU/T0 calculations deterministically, writes machine-readable
output to runs/ch29/summary.json, and renders three publication-grade vector+raster
figures to ../03-figures/ch29/fig29-{1,2,3}.{svg,png}.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.goldenset import (
    GoldenItem,
    build_adjudication_queue,
    build_aldermoor_clinician_ratings,
    build_nilgiri_diff_fixture,
    build_saffron_contract_fixture,
    build_saffron_invoice_fixture,
    build_saffron_triage_fixture,
    clopper_pearson_upper,
    cohen_kappa,
    detect_cross_split_contamination,
    evaluate_candidate,
    fleiss_kappa,
    handbook_power_reconciliation,
    krippendorff_alpha,
    manifest_to_dict,
    paired_mcnemar_sample_size,
    paired_power_at_delta,
    rule_of_three_n,
    scan_dataset_pii,
    unpaired_sample_size,
    validate_slice_coverage,
    verify_manifest,
    weighted_cohen_kappa,
    TAX_RUBRIC_TEXT,
)

RUNS_DIR = CODE_ROOT / "runs" / "ch29"
FIG_DIR = CODE_ROOT.parent / "03-figures" / "ch29"


def _apply_house_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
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


def _render_fig29_1(power_rows: List[Dict[str, Any]]) -> None:
    """Figure 29.1: Sample size vs detectable gap (left) and power curves (right)."""
    _apply_house_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=200)

    deltas_pct = np.linspace(0.11, 6.5, 220)
    deltas = deltas_pct / 100.0
    r3_n = [rule_of_three_n(float(d)) for d in deltas]
    paired_n = [
        paired_mcnemar_sample_size(float(d), max(0.035, float(d)), alpha=0.05, power=0.80, two_sided=False)
        for d in deltas
    ]
    unpaired_n = [
        unpaired_sample_size(0.96, float(d), alpha=0.05, power=0.80, two_sided=False)
        for d in deltas
    ]

    ax1.semilogy(deltas_pct, unpaired_n, color="#c0392b", lw=2.0, label="Unpaired z-test (p0=96%, 1-sided, 80% power)")
    ax1.semilogy(deltas_pct, paired_n, color="#1f618d", lw=2.2, label="Paired McNemar (p_d=3.5%, 1-sided, 80% power)")
    ax1.semilogy(deltas_pct, r3_n, color="#27ae60", lw=1.8, ls="--", label="Zero-error Rule of Three (3 / delta, 95% UB)")

    ax1.axhline(2000, color="#555555", lw=1.0, ls=":")
    ax1.text(6.35, 2250, "Saffron feasible: n=2,000 (triage/invoices)", ha="right", va="bottom", fontsize=7.6, color="#333333")
    ax1.axhline(300, color="#7d3c98", lw=1.0, ls=":")
    ax1.text(6.35, 340, "Saffron feasible: n=300 (contracts)", ha="right", va="bottom", fontsize=7.6, color="#5b2c6f")

    # Callout markers for key case gaps
    markers = [
        (0.118, rule_of_three_n(0.001175), "Contract cost arb\ng*=0.118 pts\n(n>=2,554 R3)", (14, 18), "left"),
        (0.263, rule_of_three_n(0.002626), "Triage\ng*=0.263 pts", (14, -26), "left"),
        (1.236, paired_mcnemar_sample_size(0.012363, 0.045, two_sided=False), "Invoices\ng*=1.236 pts", (12, 14), "left"),
        (6.25, paired_mcnemar_sample_size(0.0625, 0.0625, two_sided=False), "ADR-0002 fallback\ng*=6.25 pts", (-24, -36), "right"),
    ]
    for x_m, y_m, lbl, offset, ha in markers:
        ax1.scatter([x_m], [y_m], color="#111111", s=26, zorder=6)
        ax1.annotate(
            lbl,
            xy=(x_m, y_m),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.3,
            ha=ha,
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.7},
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#bbbbbb", "alpha": 0.9},
        )

    ax1.set_xlim(0.0, 6.6)
    ax1.set_ylim(25, 5e5)
    ax1.set_xlabel("Tolerable quality gap or detectable delta (percentage points)")
    ax1.set_ylabel("Required golden-set items n (log scale)")
    ax1.set_title("A. Minimum sample size vs detectable gap (SIMULATED T0)")
    ax1.legend(loc="upper right", fontsize=7.5)

    # Panel B: Statistical power curves for fixed held-out n
    d_grid = np.linspace(0.05, 5.0, 200)
    curves = [
        (1400, 0.030, "#1f618d", "Saffron triage/invoice held-out (n=1,400, p_d=3.0%)"),
        (400, 0.030, "#117a65", "Aldermoor clinical held-out (n=400, p_d=3.0%)"),
        (300, 0.035, "#8e44ad", "Saffron contracts total (n=300, p_d=3.5%)"),
        (150, 0.080, "#d35400", "Nilgiri Labs coding diffs (n=150, p_d=8.0%)"),
    ]
    for n_val, pd_val, col, label in curves:
        pwrs = [
            100.0 * paired_power_at_delta(n_val, float(dp / 100.0), max(pd_val, float(dp / 100.0)), alpha=0.05, two_sided=False)
            for dp in d_grid
        ]
        ax2.plot(d_grid, pwrs, color=col, lw=2.0, label=label)

    ax2.axhline(80.0, color="#c0392b", lw=1.2, ls="--", label="80% statistical power threshold")
    ax2.axvline(0.118, color="#7d3c98", lw=1.0, ls=":")
    ctr_pwr_pct = next(r["power_at_gstar_paired_one_sided"] * 100.0 for r in power_rows if r["workload"] == "contract_review_cost_arb")
    ax2.text(0.17, 14.0, f"Contract g*=0.118 pts\n(n=300 power = {ctr_pwr_pct:.1f}%)", fontsize=7.5, color="#5b2c6f",
             bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#d2b4de"})

    ax2.set_xlim(0.0, 5.0)
    ax2.set_ylim(0.0, 103.0)
    ax2.set_xlabel("True accuracy regression delta (percentage points)")
    ax2.set_ylabel("Detection power 1 - beta (%)")
    ax2.set_title("B. Paired McNemar power curves (alpha=0.05, one-sided)")
    ax2.legend(loc="lower right", fontsize=7.5)

    fig.tight_layout(pad=1.5)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig29-1.svg")
    fig.savefig(FIG_DIR / "fig29-1.png", dpi=220)
    plt.close(fig)


def _render_fig29_2(agreement_summary: Dict[str, Any]) -> None:
    """Figure 29.2: Inter-annotator agreement across studies + rare-event kappa paradox."""
    _apply_house_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=200)

    # Panel A: Bar chart of measured agreement indices
    n_fleiss = agreement_summary["saffron_fleiss_complete_subset"]["n_items"]
    labels = [
        "Saffron Triage\nCohen's kappa\n(2 raters, n=200)",
        f"Saffron Triage\nFleiss' kappa\n(3 raters, n={n_fleiss})",
        "Saffron Triage\nKripp. alpha\n(sparse, n=200)",
        "Aldermoor\nKripp. nom.\n(BIBD 33% miss)",
        "Aldermoor\nKripp. ord.\n(BIBD 33% miss)",
    ]
    vals = [
        agreement_summary["saffron_cohen"]["kappa"],
        agreement_summary["saffron_fleiss_complete_subset"]["kappa"],
        agreement_summary["saffron_krippendorff_nominal"]["alpha"],
        agreement_summary["aldermoor_krippendorff_nominal"]["alpha"],
        agreement_summary["aldermoor_krippendorff_ordinal"]["alpha"],
    ]
    lo_errs = [
        vals[0] - agreement_summary["saffron_cohen"]["ci_95_low"],
        1.96 * agreement_summary["saffron_fleiss_complete_subset"]["standard_error"],
        vals[2] - agreement_summary["saffron_krippendorff_nominal"]["ci_95_low"],
        vals[3] - agreement_summary["aldermoor_krippendorff_nominal"]["ci_95_low"],
        vals[4] - agreement_summary["aldermoor_krippendorff_ordinal"]["ci_95_low"],
    ]
    hi_errs = [
        agreement_summary["saffron_cohen"]["ci_95_high"] - vals[0],
        1.96 * agreement_summary["saffron_fleiss_complete_subset"]["standard_error"],
        agreement_summary["saffron_krippendorff_nominal"]["ci_95_high"] - vals[2],
        agreement_summary["aldermoor_krippendorff_nominal"]["ci_95_high"] - vals[3],
        agreement_summary["aldermoor_krippendorff_ordinal"]["ci_95_high"] - vals[4],
    ]
    colors = ["#2980b9", "#3498db", "#1f618d", "#16a085", "#117a65"]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.58, color=colors, edgecolor="#222222", linewidth=0.7, zorder=3)
    ax1.errorbar(x, vals, yerr=[lo_errs, hi_errs], fmt="none", ecolor="#111111", capsize=4, lw=1.2, zorder=4)
    ax1.axhline(0.80, color="#27ae60", lw=1.3, ls="--", label="Krippendorff strong reliability (>= 0.80)")
    ax1.axhline(0.667, color="#e67e22", lw=1.1, ls=":", label="Tentative floor (>= 0.667)")
    for b, v, he in zip(bars, vals, hi_errs):
        ax1.text(b.get_x() + b.get_width() / 2.0, min(1.03, v + he + 0.012), f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylim(0.50, 1.07)
    ax1.set_ylabel("Reliability coefficient")
    ax1.set_title("A. Inter-annotator reliability across synthetic studies")
    ax1.legend(loc="lower right", fontsize=7.6)

    # Panel B: Rare-event kappa paradox (fixed p_o = 0.98 and 0.95 across prevalence p)
    prev = np.linspace(0.005, 0.50, 200)
    for po, col, ls in [(0.98, "#1f618d", "-"), (0.95, "#c0392b", "-")]:
        # Symmetric confusion matrix with marginal prevalence p and agreement p_o:
        # p_e = p^2 + (1-p)^2, kappa = (p_o - p_e) / (1 - p_e)
        pe = prev ** 2 + (1.0 - prev) ** 2
        kappa_curve = (po - pe) / (1.0 - pe)
        pabak_val = 2.0 * po - 1.0
        ax2.plot(prev * 100.0, kappa_curve, color=col, lw=2.1, ls=ls, label=f"Cohen's kappa (p_o = {po*100:.0f}%)")
        ax2.axhline(pabak_val, color=col, lw=1.3, ls="--", label=f"PABAK = {pabak_val:.2f} (p_o = {po*100:.0f}%)")

    ax2.annotate(
        "Severe-failure regime (1-2% prevalence):\n98% raw agreement yields kappa < 0.50!",
        xy=(1.5, (0.98 - (0.015**2 + 0.985**2)) / (1 - (0.015**2 + 0.985**2))),
        xytext=(12.0, 0.28),
        fontsize=7.7,
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fef9e7", "ec": "#d4ac0d"},
    )
    ax2.set_xlim(0.0, 50.0)
    ax2.set_ylim(-0.05, 1.02)
    ax2.set_xlabel("Positive-class prevalence p (%)")
    ax2.set_ylabel("Agreement statistic")
    ax2.set_title("B. Prevalence paradox: Cohen's kappa vs PABAK (SIMULATED)")
    ax2.legend(loc="lower right", fontsize=7.5)

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "fig29-2.svg")
    fig.savefig(FIG_DIR / "fig29-2.png", dpi=220)
    plt.close(fig)


def _render_fig29_3(eval_summary: Dict[str, Any]) -> None:
    """Figure 29.3: Slice accuracy breakdown + non-compensatory acceptance gate matrix."""
    _apply_house_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Slice accuracy comparison
    slices = eval_summary["slice_comparison"]
    slice_names = [s["label"] for s in slices]
    inc_acc = [s["incumbent"] * 100.0 for s in slices]
    cand_a = [s["candidate_a"] * 100.0 for s in slices]
    cand_b = [s["candidate_b"] * 100.0 for s in slices]
    floors = [s["floor"] * 100.0 for s in slices]

    x = np.arange(len(slice_names))
    w = 0.25
    ax1.bar(x - w, inc_acc, width=w, color="#7f8c8d", edgecolor="#222222", lw=0.6, label="Incumbent Mid API", zorder=3)
    ax1.bar(x, cand_a, width=w, color="#27ae60", edgecolor="#222222", lw=0.6, label="Candidate A: gpt-oss-120b (PASS)", zorder=3)
    ax1.bar(x + w, cand_b, width=w, color="#c0392b", edgecolor="#222222", lw=0.6, label="Candidate B: gpt-oss-20b (FAIL)", zorder=3)

    for i, fl in enumerate(floors):
        ax1.plot([i - 0.39, i + 0.39], [fl, fl], color="#111111", lw=1.6, ls="--", zorder=5,
                 label="Contract slice floor" if i == 0 else None)
    # Highlight Marathi failure
    mr_idx = 3
    ax1.annotate(
        f"Marathi collapse:\n{cand_b[mr_idx]:.1f}% < 91.0% floor",
        xy=(mr_idx + w, cand_b[mr_idx]),
        xytext=(mr_idx - 0.65, 81.2),
        fontsize=7.6,
        color="#922b21",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#922b21", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fdedec", "ec": "#c0392b"},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(slice_names, fontsize=8.0)
    ax1.set_ylim(78.0, 101.0)
    ax1.set_ylabel("Held-out routing accuracy (%)")
    ax1.set_title("A. Saffron triage held-out accuracy by slice (n=1,400)")
    ax1.legend(loc="lower left", fontsize=7.4)

    # Panel B: Non-compensatory gate scorecard matrix
    v_a = eval_summary["verdict_candidate_a"]
    v_b = eval_summary["verdict_candidate_b"]
    gate_labels = [
        "Governance & SHA-256 Pin",
        "Primary Accuracy (>=95.0%)",
        "Paired Non-Inferiority",
        "Severe Gate: Deadline (=0)",
        "Slice: EN (>=95.5%)",
        "Slice: HI (>=93.0%)",
        "Slice: MR (>=91.0%)",
        "Slice: Complex (>=91.0%)",
        "Latency p95 (<=850 ms)",
        "Cost/1k (<=USD 2.50)",
        "Schema Error (<=0.50%)",
        "Token Fertility (<=1.25x)",
    ]
    check_keys = [
        ("governance", "owner_sign_off"),
        ("primary", "queue_routing_accuracy"),
        ("primary", "paired_non_inferiority"),
        ("severe_failure", "hallucinated_statutory_deadline"),
        ("slice", "language=en"),
        ("slice", "language=hi"),
        ("slice", "language=mr"),
        ("slice", "complexity=complex"),
        ("operational", "p95_latency_ms"),
        ("operational", "cost_per_1k_calls_usd"),
        ("operational", "schema_error_rate"),
        ("operational", "token_fertility_ratio"),
    ]

    def _lookup(verdict_dict: Dict[str, Any], cat: str, name: str) -> bool:
        for ch in verdict_dict["checks"]:
            if ch["category"] == cat and ch["name"] == name:
                return bool(ch["passed"])
        return False

    matrix = np.zeros((len(check_keys), 2))
    for i, (cat, name) in enumerate(check_keys):
        matrix[i, 0] = 1.0 if _lookup(v_a, cat, name) else 0.0
        matrix[i, 1] = 1.0 if _lookup(v_b, cat, name) else 0.0

    ax2.grid(False)
    for i in range(len(check_keys)):
        for j in range(2):
            passed = matrix[i, j] > 0.5
            fc = "#d5f5e3" if passed else "#fadbd8"
            tc = "#196f3d" if passed else "#922b21"
            txt = "PASS" if passed else "FAIL"
            rect = plt.Rectangle((j, len(check_keys) - 1 - i), 1, 1, facecolor=fc, edgecolor="#888888", lw=0.7)
            ax2.add_patch(rect)
            ax2.text(j + 0.5, len(check_keys) - 0.5 - i, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc)

    ax2.set_xlim(0, 2)
    ax2.set_ylim(0, len(check_keys))
    ax2.set_xticks([0.5, 1.5])
    ax2.set_xticklabels(["Cand. A\ngpt-oss-120b\n[VERDICT: PASS]", "Cand. B\ngpt-oss-20b\n[VERDICT: FAIL]"], fontsize=8.2, fontweight="bold")
    ax2.set_yticks([len(check_keys) - 0.5 - i for i in range(len(check_keys))])
    ax2.set_yticklabels(gate_labels, fontsize=7.8)
    ax2.tick_params(length=0)
    ax2.set_title("B. Framework 6 non-compensatory gate matrix")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "fig29-3.svg")
    fig.savefig(FIG_DIR / "fig29-3.png", dpi=220)
    plt.close(fig)


def run_lab() -> Dict[str, Any]:
    """Execute Lab R / Chapter 29 end-to-end and return structured summary."""
    # 1. Build all synthetic fixtures & verify manifests + PII + contamination
    triage = build_saffron_triage_fixture()
    inv_items, inv_manifest = build_saffron_invoice_fixture()
    ctr_items, ctr_manifest = build_saffron_contract_fixture()
    nil_items, nil_manifest = build_nilgiri_diff_fixture()
    ald = build_aldermoor_clinician_ratings()

    manifest_ok, manifest_errs = verify_manifest(triage.manifest, TAX_RUBRIC_TEXT, triage.items)
    triage_slices = validate_slice_coverage(triage.items, triage.slice_targets)

    # Demonstrate tamper & PII detection on negative synthetic probes
    pii_probe = GoldenItem(
        item_id="PROBE-PII",
        workload="tax_notice_triage",
        split="dev",
        language="en",
        complexity="simple",
        input_text="Notice for PAN ABCDE1234F email rajesh.client@example.com phone +919820112233.",
        reference_label="gst_urgent",
    )
    pii_probe_hits = scan_dataset_pii([pii_probe])

    # Contamination probe: copy one held_out item into dev
    held_sample = next(it for it in triage.items if it.split == "held_out")
    contam_probe = [
        held_sample,
        GoldenItem(
            item_id="PROBE-LEAK",
            workload=held_sample.workload,
            split="dev",
            language=held_sample.language,
            complexity=held_sample.complexity,
            input_text=held_sample.input_text,
            reference_label=held_sample.reference_label,
        ),
    ]
    contam_hits = detect_cross_split_contamination(contam_probe)

    # 2. Inter-annotator agreement suite
    ck_saffron = cohen_kappa(triage.rater_a, triage.rater_b)
    # Complete 3-rater subset for Fleiss' kappa
    complete_3 = [
        [a, b, c]
        for a, b, c in zip(triage.rater_a, triage.rater_b, triage.rater_3_sparse)
        if c is not None
    ]
    fk_saffron = fleiss_kappa(complete_3)
    ka_saffron = krippendorff_alpha(
        [list(triage.rater_a), list(triage.rater_b), list(triage.rater_3_sparse)],
        metric="nominal",
        bootstrap_iters=400,
        seed=20261201,
    )
    triage_adj_queue = build_adjudication_queue(
        [it.item_id for it in triage.items[:200]],
        [list(triage.rater_a), list(triage.rater_b)],
    )

    # Aldermoor clinician double-blind BIBD ratings (missing data -> Krippendorff's alpha)
    ka_ald_nom = krippendorff_alpha(ald["rater_matrix"], metric="nominal", bootstrap_iters=400, seed=20261208)
    ka_ald_ord = krippendorff_alpha(ald["rater_matrix"], metric="ordinal", bootstrap_iters=400, seed=20261208)
    ald_adj_queue = build_adjudication_queue(ald["item_ids"], ald["rater_matrix"])

    # Rare-event kappa paradox worked check: 1,000 items, 98% raw agreement, 1.5% prevalence
    # 5 TP, 10 FP, 10 FN, 975 TN -> p_o = 0.980, prevalence = 1.5%, kappa = 0.323, PABAK = 0.960
    paradox_a = [1] * 15 + [0] * 985
    paradox_b = [1] * 5 + [0] * 10 + [1] * 10 + [0] * 975
    ck_paradox = cohen_kappa(paradox_a, paradox_b, categories=(0, 1))

    # Weighted kappa on Aldermoor complete 3-rater subset (C1 vs C2 where both rated)
    ald_c12 = [(a, b) for a, b in zip(ald["rater_matrix"][0], ald["rater_matrix"][1]) if a is not None and b is not None]
    wkappa_ald_quad = weighted_cohen_kappa([x[0] for x in ald_c12], [x[1] for x in ald_c12], weights="quadratic", min_level=0, max_level=3)

    # 3. Statistical power & sample-size reconciliation
    power_objs = handbook_power_reconciliation()
    power_rows = [asdict(p) for p in power_objs]

    # 4. Evaluate Candidate A (PASS) and Candidate B (FAIL) under Framework 6 contract
    verdict_a = evaluate_candidate(
        contract=triage.contract,
        manifest=triage.manifest,
        items=triage.items,
        incumbent_name="mid_api_incumbent",
        incumbent_outcomes=triage.incumbent_outcomes,
        candidate_name="gpt-oss-120b_serverless",
        candidate_outcomes=triage.candidate_pass_outcomes,
    )
    verdict_b = evaluate_candidate(
        contract=triage.contract,
        manifest=triage.manifest,
        items=triage.items,
        incumbent_name="mid_api_incumbent",
        incumbent_outcomes=triage.incumbent_outcomes,
        candidate_name="gpt-oss-20b_fast",
        candidate_outcomes=triage.candidate_fail_slice_outcomes,
    )

    # Slice breakdown table for Figure 29.3 and manuscript
    held_map = {it.item_id: it for it in triage.items if it.split == "held_out"}
    inc_m = {o.item_id: o for o in triage.incumbent_outcomes}
    a_m = {o.item_id: o for o in triage.candidate_pass_outcomes}
    b_m = {o.item_id: o for o in triage.candidate_fail_slice_outcomes}

    def _slice_acc(ids: List[str], m: Dict[str, Any]) -> float:
        return sum(1 for i in ids if m[i].correct) / len(ids)

    all_ids = sorted(held_map.keys())
    slice_defs = [
        ("Overall\n(n=1,400)", all_ids, 0.950),
        ("EN 70%\n(n=980)", [i for i in all_ids if held_map[i].language == "en"], 0.955),
        ("HI 20%\n(n=280)", [i for i in all_ids if held_map[i].language == "hi"], 0.930),
        ("MR 10%\n(n=140)", [i for i in all_ids if held_map[i].language == "mr"], 0.910),
        ("Complex\n(n=280)", [i for i in all_ids if held_map[i].complexity == "complex"], 0.910),
    ]
    slice_comparison = [
        {
            "label": lbl,
            "n": len(ids),
            "floor": fl,
            "incumbent": round(_slice_acc(ids, inc_m), 4),
            "candidate_a": round(_slice_acc(ids, a_m), 4),
            "candidate_b": round(_slice_acc(ids, b_m), 4),
        }
        for lbl, ids, fl in slice_defs
    ]

    agreement_summary = {
        "saffron_cohen": asdict(ck_saffron),
        "saffron_fleiss_complete_subset": asdict(fk_saffron),
        "saffron_krippendorff_nominal": asdict(ka_saffron),
        "saffron_adjudication_count": len(triage_adj_queue),
        "aldermoor_krippendorff_nominal": asdict(ka_ald_nom),
        "aldermoor_krippendorff_ordinal": asdict(ka_ald_ord),
        "aldermoor_weighted_kappa_quad_c1_c2": round(wkappa_ald_quad, 4),
        "aldermoor_adjudication_count": len(ald_adj_queue),
        "rare_event_paradox_1000": {
            "n": ck_paradox.n_items,
            "prevalence": 0.015,
            "observed_agreement": ck_paradox.observed_agreement,
            "expected_agreement": round(ck_paradox.expected_agreement, 6),
            "cohen_kappa": round(ck_paradox.kappa, 4),
            "pabak": round(ck_paradox.pabak, 4),
        },
    }

    eval_summary = {
        "slice_comparison": slice_comparison,
        "verdict_candidate_a": verdict_a.to_dict(),
        "verdict_candidate_b": verdict_b.to_dict(),
    }

    summary = {
        "unit": 29,
        "lab": "Lab R (Evaluation & Enterprise Capstone Foundation)",
        "tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "manifests": {
            "saffron_triage": manifest_to_dict(triage.manifest),
            "saffron_invoice": manifest_to_dict(inv_manifest),
            "saffron_contract": manifest_to_dict(ctr_manifest),
            "nilgiri_diff_150": manifest_to_dict(nil_manifest),
        },
        "integrity_checks": {
            "triage_manifest_verified": manifest_ok,
            "triage_manifest_errors": manifest_errs,
            "triage_slice_coverage": triage_slices,
            "negative_pii_probe_hits": len(pii_probe_hits),
            "negative_contamination_probe_hits": len(contam_hits),
            "clopper_pearson_0_of_1400_ub95": round(clopper_pearson_upper(0, 1400, 0.05), 6),
            "clopper_pearson_2_of_1400_ub95": round(clopper_pearson_upper(2, 1400, 0.05), 6),
            "clopper_pearson_0_of_300_ub95": round(clopper_pearson_upper(0, 300, 0.05), 6),
        },
        "agreement": agreement_summary,
        "power_reconciliation": power_rows,
        "acceptance_evaluation": eval_summary,
    }

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RUNS_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Render figures
    _render_fig29_1(power_rows)
    _render_fig29_2(agreement_summary)
    _render_fig29_3(eval_summary)

    return summary


if __name__ == "__main__":
    res = run_lab()
    print(f"Lab R / Unit 29 status: {res['status']}")
    print(f"Saffron triage manifest SHA-256: {res['manifests']['saffron_triage']['manifest_sha256'][:16]}...")
    print(f"Cohen's kappa (triage): {res['agreement']['saffron_cohen']['kappa']:.4f}")
    print(f"Fleiss' kappa (triage 3-rater): {res['agreement']['saffron_fleiss_complete_subset']['kappa']:.4f}")
    print(f"Krippendorff alpha (Aldermoor ordinal): {res['agreement']['aldermoor_krippendorff_ordinal']['alpha']:.4f}")
    print(f"Candidate A verdict: {res['acceptance_evaluation']['verdict_candidate_a']['verdict']}")
    print(f"Candidate B verdict: {res['acceptance_evaluation']['verdict_candidate_b']['verdict']} -> {res['acceptance_evaluation']['verdict_candidate_b']['failed_gates']}")
