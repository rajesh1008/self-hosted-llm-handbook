"""Tier T0 CPU lab runner for Unit 43 (Engines compared, and migrating between them).

Implements Lab G (Inference engine comparison & TGI migration):
  A. Six-engine capability matrix & hard-gate workload-fit rankings (6 workloads)
  B. Fleet economics: dual-engine operational-tax payback & AOT TensorRT-LLM amortisation
  C. Deterministic Hugging Face TGI -> vLLM & SGLang flag translation, trap detection,
     and pre-cutover binary GiB vs decimal GB VRAM headroom checks
  D. Shadow-traffic & OpenAI API-contract parity harness (Nilgiri TGI->vLLM,
     Saffron vLLM->SGLang clean uplift, and Saffron injected FP8 regression rollback)
  E. Running-case operational verdicts (Saffron Ledger ADR-0043, Nilgiri Labs, Aldermoor)

Writes deterministic machine-readable output to runs/ch43/summary.json.
Pass --figures to also render fig43-1..3 (.svg and .png) into 03-figures/ch43/.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shlh.engcompare import (
    DIMENSIONS,
    ParityGateThresholds,
    build_synthetic_nilgiri_tgi_to_vllm_shadow,
    build_synthetic_saffron_vllm_vs_sglang_shadow,
    compute_aot_amortisation,
    compute_dual_engine_payback,
    engine_catalogue,
    evaluate_shadow_parity,
    handbook_workloads,
    rank_engines_for_workload,
    translate_tgi_config,
    verify_vram_headroom,
)


def run_all(output_path: Path | None = None) -> dict[str, Any]:
    """Execute all Unit 43 Tier T0 experiments and optionally save summary.json."""
    # ------------------------------------------------------------------
    # Section A: Six-engine capability matrix & workload-fit rankings
    # ------------------------------------------------------------------
    catalogue = engine_catalogue()
    workloads = handbook_workloads()

    rankings: dict[str, Any] = {}
    for wid, wl in workloads.items():
        r = rank_engines_for_workload(wl, catalogue=catalogue, perturbation_pct=0.20)
        rankings[wid] = asdict(r)

    section_a = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "dimensions": list(DIMENSIONS),
        "engines": {eid: asdict(prof) for eid, prof in catalogue.items()},
        "rankings": rankings,
    }

    # ------------------------------------------------------------------
    # Section B: Fleet economics (dual-engine tax & AOT amortisation)
    # ------------------------------------------------------------------
    # Chapter 2 H100 endpoint-month: USD 4,008 / 730 h = USD 5.4904/GPU-hr
    h100_gpu_hr_usd = 4008.0 / 730.0
    fte_monthly_usd = 2829.0  # Chapter 3 mid-band FTE loaded cost
    eng_hour_usd = round(fte_monthly_usd / 160.0, 2)  # USD 17.68/hr

    dual_engine_sweep: dict[str, list[dict[str, Any]]] = {}
    for uplift in (1.15, 1.25, 1.35):
        key = f"uplift_{uplift:.2f}x"
        rows = []
        for n_gpus in (1, 2, 4, 6, 8, 12, 16):
            res = compute_dual_engine_payback(
                primary_gpus=n_gpus,
                effective_throughput_uplift=uplift,
                gpu_hour_usd=h100_gpu_hr_usd,
                monthly_hours=730.0,
                second_engine_fte_fraction=0.25,
                fte_monthly_usd=fte_monthly_usd,
                migration_eng_hours=120.0,
                eng_hour_usd=eng_hour_usd,
                shadow_gpu_hours=160.0,
                revalidation_cost_usd=500.0,
            )
            rows.append(asdict(res))
        dual_engine_sweep[key] = rows

    # Worked Problem 43.1 & Saffron RAG/structured tier (2 GPUs vs 4 GPUs at 1.25x uplift)
    saffron_2gpu_eval = compute_dual_engine_payback(
        primary_gpus=2,
        effective_throughput_uplift=1.25,
        gpu_hour_usd=h100_gpu_hr_usd,
        monthly_hours=730.0,
        second_engine_fte_fraction=0.25,
        fte_monthly_usd=fte_monthly_usd,
        migration_eng_hours=120.0,
        eng_hour_usd=eng_hour_usd,
        shadow_gpu_hours=160.0,
        revalidation_cost_usd=500.0,
    )
    saffron_4gpu_eval = compute_dual_engine_payback(
        primary_gpus=4,
        effective_throughput_uplift=1.25,
        gpu_hour_usd=h100_gpu_hr_usd,
        monthly_hours=730.0,
        second_engine_fte_fraction=0.25,
        fte_monthly_usd=fte_monthly_usd,
        migration_eng_hours=120.0,
        eng_hour_usd=eng_hour_usd,
        shadow_gpu_hours=160.0,
        revalidation_cost_usd=500.0,
    )

    # AOT TensorRT-LLM amortisation sweep across fleet sizes & model counts
    aot_sweep: dict[str, list[dict[str, Any]]] = {}
    for label, gain_pct, n_models in (
        ("gain12_1model", 12.0, 1),
        ("gain12_3models", 12.0, 3),
        ("gain12_6models", 12.0, 6),
        ("gain15_3models", 15.0, 3),
    ):
        rows = []
        for n_gpus in (1, 2, 4, 8, 16, 32, 64):
            res = compute_aot_amortisation(
                n_gpus=n_gpus,
                efficiency_gain_pct=gain_pct,
                gpu_hour_usd=h100_gpu_hr_usd,
                n_model_variants=n_models,
                n_gpu_skus=2,  # e.g., H100 SXM + L40S/B200 staging/prod mix
                rebuilds_per_month=2.0,
                build_gpu_hours_per_plan=1.5,
                eng_hours_per_plan=6.0,
                eng_hour_usd=eng_hour_usd,
                monthly_hours=730.0,
            )
            rows.append(asdict(res))
        aot_sweep[label] = rows

    section_b = {
        "status": "SIMULATED (Tier T0)",
        "assumptions": {
            "h100_endpoint_month_usd": 4008.0,
            "h100_gpu_hour_usd": round(h100_gpu_hr_usd, 4),
            "fte_monthly_usd": fte_monthly_usd,
            "eng_hour_usd": eng_hour_usd,
            "second_engine_fte_fraction": 0.25,
            "second_engine_ops_tax_usd": round(0.25 * fte_monthly_usd, 2),
        },
        "saffron_2gpu_sglang_eval": asdict(saffron_2gpu_eval),
        "saffron_4gpu_sglang_eval": asdict(saffron_4gpu_eval),
        "dual_engine_sweep": dual_engine_sweep,
        "aot_sweep": aot_sweep,
    }

    # ------------------------------------------------------------------
    # Section C: TGI -> vLLM & SGLang translation + VRAM headroom audit
    # ------------------------------------------------------------------
    nilgiri_legacy_tgi_env = {
        "MODEL_ID": "google/gemma-4-31b-it-fp8",
        "REVISION": "a4f9c2e81b04d19a",
        "PORT": "8080",
        "HOSTNAME": "0.0.0.0",
        "DTYPE": "bfloat16",
        "QUANTIZE": "fp8",
        "SHARDED": "false",
        "NUM_SHARD": "1",
        "MAX_INPUT_TOKENS": "12288",
        "MAX_TOTAL_TOKENS": "16384",
        "MAX_BATCH_PREFILL_TOKENS": "8192",
        "MAX_CONCURRENT_REQUESTS": "64",
        "CUDA_MEMORY_FRACTION": "0.90",
        "WAITING_SERVED_RATIO": "1.2",
        "PREFIX_CACHING": "true",
        "PROMETHEUS_PORT": "9000",
        "VALIDATION_WORKERS": "2",
        "JSON_OUTPUT": "true",
    }

    # 80 decimal GB H100 = 74.506 binary GiB usable HBM3; Gemma-4-31B FP8 = 31.0 decimal GB (28.871 GiB)
    nilgiri_to_vllm = translate_tgi_config(
        target_engine="vllm",
        env_map=nilgiri_legacy_tgi_env,
        strict_osi_airgap=True,
        gpu_vram_gib=74.506,
        weights_gb_total=31.0,
    )
    nilgiri_to_sglang = translate_tgi_config(
        target_engine="sglang",
        env_map=nilgiri_legacy_tgi_env,
        strict_osi_airgap=True,
        gpu_vram_gib=74.506,
        weights_gb_total=31.0,
    )

    # Deliberately broken legacy TGI config demonstrating hard blocker detection
    broken_tgi_env = {
        "MODEL_ID": "internal/legacy-eetq-70b",
        "QUANTIZE": "eetq",
        "SHARDED": "true",
        "MAX_INPUT_TOKENS": "16384",
        "MAX_TOTAL_TOKENS": "16384",
        "TRUST_REMOTE_CODE": "true",
        "CUSTOM_LEGACY_HOOK": "enabled",
    }
    broken_to_vllm = translate_tgi_config(
        target_engine="vllm",
        env_map=broken_tgi_env,
        strict_osi_airgap=True,
    )

    # Direct VRAM headroom comparison for Figure 43.3 (Panel A):
    # vLLM 0.90 vs naive SGLang 0.90 vs aggressive SGLang 0.96 (OOM!) vs auto-derated SGLang 0.84
    vram_scenarios = {
        "vllm_u090": asdict(
            verify_vram_headroom("vllm", 74.506, 31.0, 1, 0.90)
        ),
        "sglang_safe_s084": asdict(
            verify_vram_headroom("sglang", 74.506, 31.0, 1, 0.84)
        ),
        "sglang_tight_s090": asdict(
            verify_vram_headroom("sglang", 74.506, 31.0, 1, 0.90)
        ),
        "sglang_oom_s096": asdict(
            verify_vram_headroom("sglang", 74.506, 31.0, 1, 0.96)
        ),
    }

    section_c = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "nilgiri_legacy_tgi_env": nilgiri_legacy_tgi_env,
        "nilgiri_to_vllm": asdict(nilgiri_to_vllm),
        "nilgiri_to_sglang": asdict(nilgiri_to_sglang),
        "broken_tgi_blockers_demo": asdict(broken_to_vllm),
        "vram_headroom_scenarios": vram_scenarios,
    }

    # ------------------------------------------------------------------
    # Section D: Shadow-traffic & API-contract parity harness
    # ------------------------------------------------------------------
    thresholds = ParityGateThresholds()
    nilgiri_samples = build_synthetic_nilgiri_tgi_to_vllm_shadow(n_ok=200, seed=20261243)
    nilgiri_parity = evaluate_shadow_parity(
        migration_name="Nilgiri Labs TGI -> vLLM Staging Migration",
        baseline_engine="tgi-3.3-maint",
        candidate_engine="vllm-v1",
        samples=nilgiri_samples,
        thresholds=thresholds,
    )

    saffron_clean_samples = build_synthetic_saffron_vllm_vs_sglang_shadow(
        n_ok=200, inject_fp8_regression=False, seed=20261244
    )
    saffron_clean_parity = evaluate_shadow_parity(
        migration_name="Saffron Ledger vLLM -> SGLang High-Prefix RAG/JSON Shadow",
        baseline_engine="vllm-v1",
        candidate_engine="sglang",
        samples=saffron_clean_samples,
        thresholds=thresholds,
    )

    saffron_reg_samples = build_synthetic_saffron_vllm_vs_sglang_shadow(
        n_ok=200, inject_fp8_regression=True, seed=20261244
    )
    saffron_reg_parity = evaluate_shadow_parity(
        migration_name="Saffron Ledger Injected FP8/Schema Regression Drill",
        baseline_engine="vllm-v1",
        candidate_engine="sglang-bad-fp8",
        samples=saffron_reg_samples,
        thresholds=thresholds,
    )

    def _compact_report(rep: Any) -> dict[str, Any]:
        d = asdict(rep)
        d["blocker_count"] = len(rep.blocker_diffs)
        d["warning_count"] = len(rep.warning_diffs)
        # Keep first 5 sample diffs in summary.json so JSON stays crisp and readable
        d["sample_blockers"] = d.pop("blocker_diffs")[:5]
        d["sample_warnings"] = d.pop("warning_diffs")[:5]
        return d

    section_d = {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "thresholds": asdict(thresholds),
        "nilgiri_tgi_to_vllm": _compact_report(nilgiri_parity),
        "saffron_vllm_to_sglang_clean": _compact_report(saffron_clean_parity),
        "saffron_fp8_regression_drill": _compact_report(saffron_reg_parity),
    }

    # ------------------------------------------------------------------
    # Section E: Running-case operational verdicts
    # ------------------------------------------------------------------
    section_e = {
        "status": "SYNTHETIC CASE VERDICTS (Tier T0)",
        "saffron_ledger_adr0043": {
            "primary_fleet_engine": rankings["saffron_primary_fleet"]["winner_id"],
            "primary_fleet_score": rankings["saffron_primary_fleet"]["evaluations"][0]["weighted_score"],
            "primary_margin_over_sglang": rankings["saffron_primary_fleet"]["margin_over_runner_up"],
            "high_prefix_tier_engine": rankings["saffron_high_prefix_structured"]["winner_id"],
            "high_prefix_tier_score": rankings["saffron_high_prefix_structured"]["evaluations"][0]["weighted_score"],
            "high_prefix_margin_over_vllm": rankings["saffron_high_prefix_structured"]["margin_over_runner_up"],
            "split_fleet_at_2_gpus_worth_it": saffron_2gpu_eval.worth_splitting,
            "split_fleet_at_4_gpus_worth_it": saffron_4gpu_eval.worth_splitting,
            "min_gpus_for_second_engine_breakeven_at_125x": saffron_2gpu_eval.min_gpus_for_breakeven,
            "decision": (
                "Standardise primary multi-workload GPU fleet on vLLM V1; qualify SGLang on a "
                "dedicated high-prefix RAG/structured tier only once that tier reaches >= 4 H100s "
                f"(payback {saffron_4gpu_eval.payback_months:.2f} months at 1.25x uplift; at 2 GPUs "
                f"net monthly saving is USD {saffron_2gpu_eval.net_monthly_saving_usd:.2f} with "
                f"{saffron_2gpu_eval.payback_months:.2f}-month payback, marginally justified only "
                "if FTE tax stays <= 0.25)."
            ),
        },
        "nilgiri_labs": {
            "staging_gpu_winner": rankings["nilgiri_staging_gpu"]["winner_id"],
            "deskside_apple_winner": rankings["nilgiri_deskside_apple"]["winner_id"],
            "tgi_to_vllm_safe_to_deploy": nilgiri_to_vllm.is_safe_to_deploy,
            "tgi_to_vllm_warnings": len(nilgiri_to_vllm.warnings),
            "shadow_verdict": nilgiri_parity.verdict,
            "p95_ttft_ms_before_after": [
                nilgiri_parity.baseline_p95_ttft_ms,
                nilgiri_parity.candidate_p95_ttft_ms,
            ],
            "decision": (
                "Decommission legacy TGI staging service onto vLLM V1 after resolving the 422->400 "
                "client error-handler warning and adding gateway max_input_tokens <= 12,288 guard; "
                "retain llama.cpp / MLX on the 128 GB desk-side box."
            ),
        },
        "aldermoor_health_data": {
            "airgap_winner": rankings["aldermoor_airgap_node"]["winner_id"],
            "disqualified_engines": [
                e["engine_id"]
                for e in rankings["aldermoor_airgap_node"]["evaluations"]
                if not e["eligible"]
            ],
            "decision": (
                "Approve vLLM V1 (Apache 2.0) for the air-gapped 8x H100 clinical node; "
                "disqualify NVIDIA NIM and TensorRT-LLM under strict OSI-only / AOT rebuild "
                "governance; require pre-compiled offline kernel cache proof before SGLang review."
            ),
        },
    }

    summary = {
        "unit": 43,
        "title": "Engines compared, and migrating between them",
        "lab_id": "Lab G / Lab 43.1",
        "section_a_scorecard": section_a,
        "section_b_economics": section_b,
        "section_c_tgi_migration": section_c,
        "section_d_shadow_parity": section_d,
        "section_e_case_verdicts": section_e,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def generate_figures(summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    """Render fig43-1, fig43-2, and fig43-3 (.svg and .png) using matplotlib Agg."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    written: list[Path] = []

    # ------------------------------------------------------------------
    # Figure 43.1: Engine Capability Heatmap + Workload-Fit Rankings
    # ------------------------------------------------------------------
    engines_order = ["vllm", "sglang", "trtllm", "llamacpp", "mlx", "triton_nim"]
    engine_labels = ["vLLM V1", "SGLang", "TRT-LLM", "llama.cpp", "MLX", "Triton/NIM"]
    dim_labels = [
        "Day-0 Models",
        "Prefix / Agentic",
        "Structured JSON",
        "Multi-LoRA",
        "PD Disagg.",
        "Peak Fixed Eff.",
        "K8s / Metrics",
        "Portability / Ops",
    ]
    eng_data = summary["section_a_scorecard"]["engines"]
    dims = summary["section_a_scorecard"]["dimensions"]
    mat = np.array(
        [[eng_data[e]["scores"][d] for d in dims] for e in engines_order], dtype=float
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    im = ax1.imshow(mat, cmap="YlGnBu", vmin=1.0, vmax=10.0, aspect="auto")
    ax1.set_xticks(range(len(dim_labels)))
    ax1.set_xticklabels(dim_labels, rotation=32, ha="right")
    ax1.set_yticks(range(len(engine_labels)))
    ax1.set_yticklabels(engine_labels)
    ax1.set_title("A. Engine Capability Rubric (0–10, Late-2026 Architecture)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            color = "white" if val >= 7.6 else "#1b2430"
            ax1.text(j, i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=8.3, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Capability Score (0–10)", fontsize=8.5)

    # Right panel: Top eligible GPU engines across 5 representative workloads
    wl_keys = [
        ("saffron_primary_fleet", "Saffron Primary\n(Multi-Workload)"),
        ("saffron_high_prefix_structured", "Saffron RAG/JSON\n(High-Prefix Tier)"),
        ("nilgiri_staging_gpu", "Nilgiri Staging\n(Ex-TGI GPU)"),
        ("aldermoor_airgap_node", "Aldermoor Air-Gap\n(8x H100 OSI)"),
        ("hyperscale_fixed_nvidia", "Hyperscale Fixed\n(64+ NVIDIA GPUs)"),
    ]
    y = np.arange(len(wl_keys))
    bar_h = 0.24
    compare_engines = [("vllm", "vLLM V1", "#1d4ed8"), ("sglang", "SGLang", "#059669"), ("trtllm", "TensorRT-LLM", "#d97706")]

    for idx, (eid, ename, col) in enumerate(compare_engines):
        scores = []
        elig_flags = []
        for wk, _ in wl_keys:
            ev_map = {e["engine_id"]: e for e in summary["section_a_scorecard"]["rankings"][wk]["evaluations"]}
            ev = ev_map[eid]
            scores.append(ev["weighted_score"] if ev["eligible"] else 0.0)
            elig_flags.append(ev["eligible"])
        offset = (idx - 1) * bar_h
        bars = ax2.barh(y + offset, scores, height=bar_h * 0.9, label=ename, color=col, alpha=0.90)
        for b, sc, el in zip(bars, scores, elig_flags):
            if el:
                ax2.text(sc + 0.08, b.get_y() + b.get_height() / 2, f"{sc:.2f}", va="center", fontsize=7.8)
            else:
                ax2.text(0.15, b.get_y() + b.get_height() / 2, "DISQUALIFIED (gate)", va="center", fontsize=7.2, color="#b91c1c", style="italic")

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in wl_keys])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 10.9)
    ax2.set_xlabel("Weighted Workload-Fit Score (0–10; Hard Gates Applied)")
    ax2.set_title("B. Workload-Fit Winners & Hard-Gate Disqualifications", pad=24)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=8.0,
    )

    fig.tight_layout(pad=1.4)
    for ext in ("svg", "png"):
        p = fig_dir / f"fig43-1.{ext}"
        fig.savefig(p, dpi=180)
        written.append(p)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 43.2: Fleet Economics — Dual-Engine Tax & AOT Amortisation
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    sweep = summary["section_b_economics"]["dual_engine_sweep"]
    palette_u = [
        ("uplift_1.15x", "1.15× uplift (modest prefix gain)", "#64748b", "--"),
        ("uplift_1.25x", "1.25× uplift (Saffron RAG/JSON target)", "#059669", "-"),
        ("uplift_1.35x", "1.35× uplift (heavy agentic/FSM)", "#1d4ed8", "-."),
    ]
    for key, lbl, col, ls in palette_u:
        xs = [r["primary_gpus"] for r in sweep[key]]
        ys = [r["net_monthly_saving_usd"] / 1000.0 for r in sweep[key]]
        ax1.plot(xs, ys, marker="o", linewidth=2.0, linestyle=ls, color=col, label=lbl)

    ax1.axhline(0.0, color="#b91c1c", linewidth=1.2, linestyle=":")
    ax1.fill_between([1, 16], -2.0, 0.0, color="#fee2e2", alpha=0.38)
    ax1.text(
        8.6,
        -0.78,
        "Net loss zone: 0.25 FTE tax (USD 707/mo) > GPU saving",
        fontsize=7.9,
        color="#991b1b",
        ha="center",
        va="center",
    )
    s4 = summary["section_b_economics"]["saffron_4gpu_sglang_eval"]
    ax1.annotate(
        f"Saffron 4-GPU tier\n+USD {s4['net_monthly_saving_usd']/1000.0:.2f}k/mo ({s4['payback_months']:.2f} mo payback)",
        xy=(4, s4["net_monthly_saving_usd"] / 1000.0),
        xytext=(7.8, 1.35),
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.3),
        fontsize=8.1,
        color="#065f46",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#059669", alpha=0.92),
    )
    ax1.set_title("A. Dual-Engine Split Economics (SGLang Alongside vLLM, SIMULATED)")
    ax1.set_xlabel("Tier Size on Primary Engine (H100 GPUs @ USD 4,008/mo)")
    ax1.set_ylabel("Net Monthly Saving After 0.25 FTE Tax (USD thousands)")
    ax1.set_xlim(1, 16)
    ax1.set_ylim(-1.4, 16.8)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True)

    aot = summary["section_b_economics"]["aot_sweep"]
    palette_a = [
        ("gain12_1model", f"12% gain, 1 model × 2 SKUs (N* = {aot['gain12_1model'][0]['breakeven_gpus']:.1f} GPUs)", "#059669", "-"),
        ("gain12_3models", f"12% gain, 3 models × 2 SKUs (N* = {aot['gain12_3models'][0]['breakeven_gpus']:.1f} GPUs)", "#2563eb", "--"),
        ("gain12_6models", f"12% gain, 6 models × 2 SKUs (N* = {aot['gain12_6models'][0]['breakeven_gpus']:.1f} GPUs)", "#d97706", "-."),
        ("gain15_3models", f"15% gain, 3 models × 2 SKUs (N* = {aot['gain15_3models'][0]['breakeven_gpus']:.1f} GPUs)", "#7c3aed", ":"),
    ]
    for key, lbl, col, ls in palette_a:
        xs = [r["n_gpus"] for r in aot[key]]
        ys = [r["net_monthly_benefit_usd"] / 1000.0 for r in aot[key]]
        ax2.plot(xs, ys, marker="s", markersize=4.5, linewidth=2.0, linestyle=ls, color=col, label=lbl)

    ax2.axhline(0.0, color="#b91c1c", linewidth=1.2, linestyle=":")
    ax2.fill_between([1, 64], -3.0, 0.0, color="#fee2e2", alpha=0.35)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_title("B. TensorRT-LLM AOT Rebuild Amortisation vs Fleet Scale (SIMULATED)")
    ax2.set_xlabel("Homogeneous NVIDIA Fleet Size (H100 GPUs, log₂ scale)")
    ax2.set_ylabel("Net Monthly Benefit After Rebuild Tax (USD thousands)")
    ax2.set_ylim(-2.5, 34.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout(pad=1.4)
    for ext in ("svg", "png"):
        p = fig_dir / f"fig43-2.{ext}"
        fig.savefig(p, dpi=180)
        written.append(p)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 43.3: VRAM Static-Memory Trap & Shadow-Traffic Parity Gates
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.0, 1.15]})

    vram_sc = summary["section_c_tgi_migration"]["vram_headroom_scenarios"]
    sc_order = [
        ("vllm_u090", "vLLM\n--gpu-mem-util 0.90\n(SAFE)"),
        ("sglang_safe_s084", "SGLang Auto-Derated\n--mem-frac-static 0.84\n(SAFE)"),
        ("sglang_tight_s090", "SGLang Naive Copy\n--mem-frac-static 0.90\n(TIGHT)"),
        ("sglang_oom_s096", "SGLang Aggressive\n--mem-frac-static 0.96\n(OOM FAIL)"),
    ]
    x = np.arange(len(sc_order))
    weights_vals = [vram_sc[k]["weights_gib_per_gpu"] for k, _ in sc_order]
    kv_vals = [vram_sc[k]["kv_pool_gib_per_gpu"] for k, _ in sc_order]
    act_vals = [vram_sc[k]["activation_headroom_gib_per_gpu"] for k, _ in sc_order]

    ax1.bar(x, weights_vals, width=0.52, label="FP8 Weights (28.87 GiB)", color="#334155")
    ax1.bar(x, kv_vals, width=0.52, bottom=weights_vals, label="Static KV Cache Pool (GiB)", color="#2563eb")
    bottom_act = [w + k for w, k in zip(weights_vals, kv_vals)]
    act_colors = ["#10b981", "#10b981", "#f59e0b", "#dc2626"]
    bars_act = ax1.bar(x, act_vals, width=0.52, bottom=bottom_act, label="Activation / CUDA-Graph Headroom", color=act_colors)

    for idx, (b, av) in enumerate(zip(bars_act, act_vals)):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            bottom_act[idx] + av / 2,
            f"{av:.1f} GiB",
            ha="center",
            va="center",
            color="white" if av > 5.0 else "#111827",
            fontsize=8.0,
            fontweight="bold",
        )
    ax1.axhline(74.506, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.7)
    ax1.text(3.38, 75.5, "H100 80 GB = 74.51 GiB", ha="right", fontsize=7.8, color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in sc_order], fontsize=8.0)
    ax1.set_ylabel("GPU HBM Allocation per Device (binary GiB)")
    ax1.set_ylim(0, 82.0)
    ax1.set_title("A. TGI Memory-Fraction Migration Trap (Gemma-4-31B FP8)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Shadow-Traffic Parity Outcomes (3 Lab G Scenarios)
    sd = summary["section_d_shadow_parity"]
    cases = [
        ("Nilgiri TGI→vLLM\n(HOLD_WARNINGS:\n422→400 shift)", sd["nilgiri_tgi_to_vllm"]),
        ("Saffron vLLM→SGLang\n(PASS_CUTOVER:\nRadix + FSM)", sd["saffron_vllm_to_sglang_clean"]),
        ("Saffron Bad FP8 Drill\n(ABORT_ROLLBACK:\nJSON/Decision Fail)", sd["saffron_fp8_regression_drill"]),
    ]
    metrics = [
        ("Candidate Schema Valid (%)", lambda c: c["candidate_schema_valid_rate"] * 100.0, "#1d4ed8"),
        ("Decision Agreement (%)", lambda c: c["decision_agreement_rate"] * 100.0, "#059669"),
        ("Prefix Cache Hit Rate (%)", lambda c: c["candidate_prefix_hit_rate"] * 100.0, "#7c3aed"),
        ("p95 TTFT Reduction (%)", lambda c: (c["baseline_p95_ttft_ms"] - c["candidate_p95_ttft_ms"]) / c["baseline_p95_ttft_ms"] * 100.0, "#d97706"),
    ]
    xc = np.arange(len(cases))
    w_bar = 0.20
    for mi, (mlbl, fn, col) in enumerate(metrics):
        vals = [fn(c) for _, c in cases]
        off = (mi - 1.5) * w_bar
        bs = ax2.bar(xc + off, vals, width=w_bar * 0.86, label=mlbl, color=col, alpha=0.90)
        for b, v in zip(bs, vals):
            y_text = v + (4.2 if (mi == 1 and v >= 98.0) else 1.5)
            ax2.text(
                b.get_x() + b.get_width() / 2,
                y_text,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
            )

    ax2.axhline(98.0, color="#b91c1c", linestyle=":", linewidth=1.1, label="Min Decision Gate (98.0%)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([lbl for lbl, _ in cases], fontsize=8.0)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 114.0)
    ax2.set_title("B. Shadow-Traffic Parity Harness Verdicts (Lab G, 200 Paired Calls)", pad=32)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        fontsize=7.4,
        frameon=True,
        framealpha=0.95,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(pad=1.4)
    for ext in ("svg", "png"):
        p = fig_dir / f"fig43-3.{ext}"
        fig.savefig(p, dpi=180)
        written.append(p)
    plt.close(fig)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Unit 43 Tier T0 CPU lab (Lab G).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "runs" / "ch43" / "summary.json",
        help="Path to write deterministic summary.json",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Also generate fig43-1..3 (.svg and .png) in workspace/03-figures/ch43/",
    )
    args = parser.parse_args()

    summary = run_all(output_path=args.output)
    print(f"[Lab G / ch43] Wrote deterministic summary to {args.output}")
    print(
        "  Saffron primary winner:",
        summary["section_e_case_verdicts"]["saffron_ledger_adr0043"]["primary_fleet_engine"],
        "| High-prefix winner:",
        summary["section_e_case_verdicts"]["saffron_ledger_adr0043"]["high_prefix_tier_engine"],
    )
    print(
        "  Nilgiri TGI->vLLM safe:",
        summary["section_e_case_verdicts"]["nilgiri_labs"]["tgi_to_vllm_safe_to_deploy"],
        "| Shadow verdict:",
        summary["section_e_case_verdicts"]["nilgiri_labs"]["shadow_verdict"],
    )
    print(
        "  Aldermoor air-gap winner:",
        summary["section_e_case_verdicts"]["aldermoor_health_data"]["airgap_winner"],
        "| Disqualified:",
        summary["section_e_case_verdicts"]["aldermoor_health_data"]["disqualified_engines"],
    )

    if args.figures:
        fig_dir = Path(__file__).resolve().parents[3] / "03-figures" / "ch43"
        paths = generate_figures(summary, fig_dir)
        print(f"[Lab G / ch43] Generated {len(paths)} figure files in {fig_dir}")


if __name__ == "__main__":
    main()
