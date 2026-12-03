#!/usr/bin/env python3
"""Lab Q (Unit 25 / Ch. 24.2): The honest cost per million tokens (Tier T0 CPU).

Executes Framework 11 end-to-end on synthetic November 2026 planning assumptions
(case rate Rs 90/USD) and writes deterministic machine-readable results to:
  04-code/runs/ch25/summary.json

Run from 04-code/:
  PYTHONPATH=. ../.venv/bin/python labs/ch25/run_ch25.py
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

# Ensure 04-code is importable when invoked directly
ROOT_04 = Path(__file__).resolve().parents[2]
if str(ROOT_04) not in sys.path:
    sys.path.insert(0, str(ROOT_04))

from shlh.tokencost import (
    ComputeSpec,
    CurrencyConfig,
    LabourAndOpsSpec,
    WorkloadProfile,
    aldermoor_compliance_floor,
    api_cost_breakdown,
    baseline_h100_specs,
    compute_honest_token_cost,
    equal_quality_comparison,
    nilgiri_cash_constrained_analysis,
    run_tornado_analysis,
    saffron_cfo_scrutiny,
    saffron_overnight_batch_invoice,
    solve_breakeven_utilisation,
    utilisation_sweep,
)
from shlh.tokencost.sensitivity import FRONTIER_API, MID_API, SERVERLESS_OPEN_API


def run_lab() -> dict:
    """Execute all Unit 25 / Lab Q experiments and return structured summary dict."""
    currency = CurrencyConfig(inr_per_usd=90.0)
    specs = baseline_h100_specs(sustained_tok_per_sec=800.0, utilisation=0.40)

    # Reference blended enterprise workload (85% input with 40% cache hit, 15% output, 5:1 API ratio)
    ref_workload = WorkloadProfile(
        name="reference_enterprise_mix",
        monthly_requests=500_000,
        mean_input_tokens=1700.0,
        cached_prefix_tokens=1700.0,
        cache_hit_rate=0.40,
        mean_output_tokens=300.0,
        mean_reasoning_tokens=0.0,
        retry_rate=0.06,
        eval_replay_fraction=0.04,
        tokenizer_fertility_ratio=1.0,
    )

    api_frontier = api_cost_breakdown(FRONTIER_API, ref_workload, currency)
    api_mid = api_cost_breakdown(MID_API, ref_workload, currency)
    api_serverless = api_cost_breakdown(SERVERLESS_OPEN_API, ref_workload, currency)

    # Section A: Blueprint §14 #6 mandatory worked comparison at 15%, 40%, 75% utilisation
    key_utils = [0.15, 0.40, 0.75]
    sweep_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 0.85, 0.95]

    matrix_15_40_75: dict[str, dict[str, dict]] = {}
    full_sweeps: dict[str, list[dict]] = {}
    breakeven_vs_mid: dict[str, dict] = {}
    breakeven_vs_frontier: dict[str, dict] = {}
    breakeven_vs_serverless: dict[str, dict] = {}

    for mode_key in ("owned", "reserved_3yr", "reserved_1yr", "on_demand", "spot"):
        comp, fac, lab, ov = specs[mode_key]
        matrix_15_40_75[mode_key] = {}
        for u in key_utils:
            res = compute_honest_token_cost(comp, fac, lab, replace(ov, utilisation=u), currency)
            matrix_15_40_75[mode_key][f"{int(u * 100)}pct"] = {
                "utilisation": u,
                "useful_mtok_month": round(res.useful_mtok_month, 3),
                "total_monthly_usd": round(res.total_monthly_usd, 2),
                "total_monthly_inr_lakh": round(res.total_monthly_inr_lakh, 3),
                "honest_usd_per_mtok": round(res.honest_usd_per_mtok, 4),
                "honest_inr_per_mtok": round(res.honest_inr_per_mtok, 2),
                "raw_compute_only_usd_per_mtok": round(res.raw_compute_only_usd_per_mtok, 4),
                "hidden_cost_multiplier": round(res.hidden_cost_multiplier, 2),
                "equiv_input_usd_per_mtok": round(res.equiv_input_usd_per_mtok, 4),
                "equiv_output_usd_per_mtok": round(res.equiv_output_usd_per_mtok, 4),
                "ratio_vs_mid_api": round(
                    res.honest_usd_per_mtok / api_mid.blended_usd_per_useful_mtok, 3
                ),
                "ratio_vs_frontier_api": round(
                    res.honest_usd_per_mtok / api_frontier.blended_usd_per_useful_mtok, 3
                ),
                "breakdown_usd": {
                    "compute": round(res.breakdown.compute_monthly_usd, 2),
                    "power_cooling_fixed": round(res.breakdown.power_cooling_fixed_usd, 2),
                    "power_cooling_variable": round(res.breakdown.power_cooling_variable_usd, 2),
                    "colo_net_storage": round(res.breakdown.colo_net_storage_usd, 2),
                    "software_licence": round(res.breakdown.software_licence_usd, 2),
                    "labour_ops": round(res.breakdown.labour_ops_usd, 2),
                    "finetune_amort": round(res.breakdown.finetune_amort_usd, 2),
                },
            }

        pts = utilisation_sweep(
            comp, fac, lab, ov, sweep_grid, api_mid.blended_usd_per_useful_mtok, currency
        )
        full_sweeps[mode_key] = [
            {
                "utilisation": p.utilisation,
                "useful_mtok_month": round(p.useful_mtok_month, 3),
                "total_monthly_usd": round(p.total_monthly_usd, 2),
                "honest_usd_per_mtok": round(p.honest_usd_per_mtok, 4),
                "honest_inr_per_mtok": round(p.honest_inr_per_mtok, 2),
                "ratio_vs_mid_api": round(p.ratio_vs_api, 3),
            }
            for p in pts
        ]

        be_mid = solve_breakeven_utilisation(
            comp, fac, lab, ov, api_mid.blended_usd_per_useful_mtok, currency
        )
        be_front = solve_breakeven_utilisation(
            comp, fac, lab, ov, api_frontier.blended_usd_per_useful_mtok, currency
        )
        be_srv = solve_breakeven_utilisation(
            comp, fac, lab, ov, api_serverless.blended_usd_per_useful_mtok, currency
        )
        breakeven_vs_mid[mode_key] = asdict(be_mid)
        breakeven_vs_frontier[mode_key] = asdict(be_front)
        breakeven_vs_serverless[mode_key] = asdict(be_srv)

    # Section B: Standalone 1-GPU workload carrying full 1.0 FTE (Ch 3 "first self-operated workload")
    own_comp, own_fac, own_lab, own_ov = specs["owned"]
    standalone_1fte_15pct = compute_honest_token_cost(
        own_comp,
        own_fac,
        LabourAndOpsSpec(fte_count=1.0, fte_monthly_loaded_usd=2829.0, on_call_allowance_monthly_usd=200.0),
        replace(own_ov, utilisation=0.15),
        currency,
    )

    # Section C: Equal-quality hybrid escalation example (open model with k=1.15 fertility + 12% frontier escalation)
    eq_workload = replace(
        ref_workload,
        name="bilingual_high_stakes_hybrid",
        tokenizer_fertility_ratio=1.15,
        escalation_rate_to_api=0.12,
        error_rate_delta=0.001,
        cost_per_error_usd=3.0,
    )
    own_40 = compute_honest_token_cost(own_comp, own_fac, own_lab, replace(own_ov, utilisation=0.40), currency)
    equal_quality_eval = equal_quality_comparison(own_40, FRONTIER_API, eq_workload, currency)

    # Section D: Sensitivity tornado analysis around 40% owned baseline
    tornado_bars = run_tornado_analysis(own_comp, own_fac, own_lab, own_ov, currency)

    # Section E: Running cases (Saffron Ledger at 1x and 5x, Nilgiri Labs, Aldermoor Health Data)
    saffron_1x = [asdict(s) for s in saffron_cfo_scrutiny(volume_multiplier=1.0, currency=currency)]
    saffron_5x = [asdict(s) for s in saffron_cfo_scrutiny(volume_multiplier=5.0, currency=currency)]
    saffron_batched_inv = saffron_overnight_batch_invoice(currency=currency)
    nilgiri = nilgiri_cash_constrained_analysis(currency=currency)
    aldermoor = aldermoor_compliance_floor(currency=currency)

    summary = {
        "unit": 25,
        "consolidated_chapter": "24.2",
        "framework": "Framework 11 — The Honest Cost per Million Tokens",
        "lab": "Lab Q — Enterprise Economics",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "data_provenance": "SYNTHETIC / ILLUSTRATIVE PLANNING ASSUMPTIONS (Nov 2026; Rs 90/USD)",
        "currency": {"inr_per_usd": currency.inr_per_usd},
        "reference_api_benchmarks": {
            "frontier_cached_usd_per_mtok": round(api_frontier.blended_usd_per_useful_mtok, 4),
            "frontier_cached_inr_per_mtok": round(api_frontier.blended_inr_per_useful_mtok, 2),
            "frontier_cache_savings_pct": round(api_frontier.cache_savings_pct, 2),
            "mid_cached_usd_per_mtok": round(api_mid.blended_usd_per_useful_mtok, 4),
            "mid_cached_inr_per_mtok": round(api_mid.blended_inr_per_useful_mtok, 2),
            "mid_cache_savings_pct": round(api_mid.cache_savings_pct, 2),
            "serverless_open_usd_per_mtok": round(api_serverless.blended_usd_per_useful_mtok, 4),
            "serverless_open_inr_per_mtok": round(api_serverless.blended_inr_per_useful_mtok, 2),
            "output_to_input_ratio_commercial": FRONTIER_API.output_to_input_ratio,
        },
        "matrix_15_40_75": matrix_15_40_75,
        "full_utilisation_sweeps": full_sweeps,
        "breakeven_vs_mid_api": breakeven_vs_mid,
        "breakeven_vs_frontier_api": breakeven_vs_frontier,
        "breakeven_vs_serverless_open": breakeven_vs_serverless,
        "standalone_1fte_15pct_owned": {
            "total_monthly_usd": round(standalone_1fte_15pct.total_monthly_usd, 2),
            "total_monthly_inr_lakh": round(standalone_1fte_15pct.total_monthly_inr_lakh, 3),
            "honest_usd_per_mtok": round(standalone_1fte_15pct.honest_usd_per_mtok, 4),
            "honest_inr_per_mtok": round(standalone_1fte_15pct.honest_inr_per_mtok, 2),
            "ratio_vs_frontier_api": round(
                standalone_1fte_15pct.honest_usd_per_mtok / api_frontier.blended_usd_per_useful_mtok, 3
            ),
        },
        "equal_quality_hybrid_eval": {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in equal_quality_eval.items()
        },
        "tornado_sensitivity": [asdict(b) for b in tornado_bars],
        "saffron_ledger_1x": saffron_1x,
        "saffron_ledger_5x": saffron_5x,
        "saffron_invoice_overnight_batch": {
            k: round(v, 4) if isinstance(v, float) else v for k, v in saffron_batched_inv.items()
        },
        "nilgiri_labs": {
            k: round(v, 4) if isinstance(v, float) else v for k, v in nilgiri.items()
        },
        "aldermoor_health_data": {
            k: round(v, 4) if isinstance(v, float) else v for k, v in aldermoor.items()
        },
    }

    out_dir = ROOT_04 / "runs" / "ch25"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    summary = run_lab()
    print("=== Lab Q (Unit 25): Framework 11 — Honest Cost per Million Tokens ===")
    ref = summary["reference_api_benchmarks"]
    print(
        f"Reference API (85% in / 40% cached / 15% out, 5:1 ratio, 1.10x retry+eval):\n"
        f"  Frontier API : USD {ref['frontier_cached_usd_per_mtok']:.2f}/Mtok (Rs {ref['frontier_cached_inr_per_mtok']:.0f}/Mtok) [cache saves {ref['frontier_cache_savings_pct']:.1f}%]\n"
        f"  Mid-tier API : USD {ref['mid_cached_usd_per_mtok']:.2f}/Mtok (Rs {ref['mid_cached_inr_per_mtok']:.0f}/Mtok) [cache saves {ref['mid_cache_savings_pct']:.1f}%]\n"
        f"  Serverless OW: USD {ref['serverless_open_usd_per_mtok']:.2f}/Mtok (Rs {ref['serverless_open_inr_per_mtok']:.0f}/Mtok)\n"
    )
    print("Side-by-side 1x H100-80GB (800 tok/s sustained, Omega=1.15):")
    for mode in ("owned", "reserved_3yr", "reserved_1yr", "on_demand", "spot"):
        row = summary["matrix_15_40_75"][mode]
        print(
            f"  {mode:13s} | 15% U: ${row['15pct']['honest_usd_per_mtok']:6.2f}/Mtok"
            f" | 40% U: ${row['40pct']['honest_usd_per_mtok']:6.2f}/Mtok"
            f" | 75% U: ${row['75pct']['honest_usd_per_mtok']:6.2f}/Mtok"
            f" | Monthly @40%: ${row['40pct']['total_monthly_usd']:,.2f}"
        )
    s1 = summary["standalone_1fte_15pct_owned"]
    print(
        f"\nStandalone 1-GPU + 1.0 FTE at 15% U: USD {s1['honest_usd_per_mtok']:.2f}/Mtok "
        f"(Rs {s1['honest_inr_per_mtok']:.0f}/Mtok) = {s1['ratio_vs_frontier_api']:.2f}x Frontier API!"
    )
    print("\nTop 4 Tornado Drivers (around 40% Owned H100):")
    for bar in summary["tornado_sensitivity"][:4]:
        print(
            f"  {bar['factor']:35s}: ${bar['low_case_usd_per_mtok']:.2f} -> ${bar['high_case_usd_per_mtok']:.2f} "
            f"(swing ${bar['swing_usd_per_mtok']:.2f}/Mtok)"
        )
    print("\nSaffron Ledger CFO Scrutiny (1x Oct 2026 volume):")
    for s in summary["saffron_ledger_1x"]:
        srv_str = f"${s['serverless_monthly_usd']:,.0f}" if s["serverless_monthly_usd"] is not None else "BLOCKED"
        print(
            f"  {s['workload']:20s}: API=${s['api_monthly_usd']:,.0f} | Srv={srv_str:>8s} "
            f"| 1yrRes=${s['reserved_monthly_usd']:,.0f} (U={s['reserved_utilisation']*100:.0f}%) "
            f"| Owned=${s['owned_monthly_usd']:,.0f} -> Winner: {s['recommended_mode']}"
        )
    print(f"\nWrote runs/ch25/summary.json successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
