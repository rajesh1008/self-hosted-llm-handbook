#!/usr/bin/env python3
"""Lab Q (Unit 99): T0 CPU FinOps portfolio, utilisation audit & CFO variance lab.

Executes end-to-end on CPU without GPU hardware, verifies mathematical invariants,
and writes deterministic machine-readable results to:
    04-code/runs/ch99/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Ensure 04-code is importable even when invoked directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.finops.saffron_review import build_saffron_q4_review


def run_lab(output_path: Path) -> dict:
    """Execute Lab Q deterministically and persist summary.json."""
    summary = build_saffron_q4_review()

    # Self-verify critical mathematical invariants before emitting output
    wf = summary["variance_waterfall"]
    assert abs(wf["residual_usd"]) < 1e-10, f"Non-zero chained residual: {wf['residual_usd']}"
    assert abs(wf["lmdi_residual_usd"]) < 1e-10, f"Non-zero LMDI residual: {wf['lmdi_residual_usd']}"

    strats = summary["capacity_portfolio"]["strategies"]
    assert (
        strats["optimal_4tier_portfolio"]["total_cost_usd"]
        < strats["newsvendor_2tier_no_spot"]["total_cost_usd"]
        < strats["all_on_demand"]["total_cost_usd"]
    ), "Portfolio dominance invariant violated"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Unit 99 Lab Q (FinOps T0 CPU lab).")
    parser.add_argument(
        "--output",
        type=Path,
        default=CODE_ROOT / "runs" / "ch99" / "summary.json",
        help="Destination JSON path (default: 04-code/runs/ch99/summary.json)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress stdout summary")
    args = parser.parse_args(argv)

    summary = run_lab(args.output)
    if not args.quiet:
        u = summary["utilisation_hierarchy"]["estate_summary"]
        w = summary["waste_audit"]
        p = summary["capacity_portfolio"]["strategies"]
        wf = summary["variance_waterfall"]
        tco = summary["executive_tco_summary"]
        print("=== Lab Q (Unit 99): FinOps for Self-Hosted Inference [EXECUTED — PASS (Tier T0 CPU)] ===")
        print(
            f"1. 4-Level Utilisation (16 GPUs): U_alloc={u['weighted_u_alloc']:.1%}, "
            f"U_sm={u['weighted_u_sm']:.1%}, U_hbm_eff={u['weighted_u_hbm_effective']:.1%}, "
            f"U_good={u['weighted_u_good']:.1%} | {u['estate_goodput_mtok_per_usd']:.4f} Mtok/USD "
            f"(USD {u['estate_usd_per_mtok_goodput']:.4f}/Mtok)"
        )
        print(
            f"2. Fleet Waste Audit: Reclaimable USD {w['total_reclaimable_usd']:,.2f}/mo "
            f"(INR {w['total_reclaimable_inr']:,.0f}/mo, {w['total_reclaimable_gpu_hours']:,.1f} GPU-hrs) "
            f"| Categories: {w['counts_by_category']}"
        )
        print(
            f"3. Capacity Portfolio (720h): All-OD=${p['all_on_demand']['total_cost_usd']:,.2f} | "
            f"Peak-RI=${p['peak_reserved_1yr']['total_cost_usd']:,.2f} | "
            f"2-Tier NV=${p['newsvendor_2tier_no_spot']['total_cost_usd']:,.2f} | "
            f"4-Tier Opt=${p['optimal_4tier_portfolio']['total_cost_usd']:,.2f} "
            f"(R3={p['optimal_4tier_portfolio']['reserved_3yr_gpus']}, "
            f"R1={p['optimal_4tier_portfolio']['reserved_1yr_gpus']})"
        )
        print(
            f"4. CFO Unit-Cost Waterfall: ${wf['baseline_unit_cost_usd']:.4f} -> "
            f"${wf['target_unit_cost_usd']:.4f}/Mtok "
            f"(Mix {wf['mix_variance_usd']:+.4f}, Rate {wf['rate_variance_usd']:+.4f}, "
            f"Util {wf['utilisation_variance_usd']:+.4f}, Eff {wf['efficiency_variance_usd']:+.4f}, "
            f"Res {wf['residual_usd']:.2e})"
        )
        print(
            f"5. Executive All-In TCO: Oct API=${tco['oct_2026_commercial_api_usd']:,.2f} -> "
            f"Q4 Lift-and-Shift=${tco['q4_baseline_self_hosted_all_in_usd']:,.2f} -> "
            f"Q4 Optimised=${tco['q4_optimised_self_hosted_all_in_usd']:,.2f} "
            f"(-{tco['pct_reduction_vs_oct_api']:.1f}% vs Oct API)"
        )
        print(f"Saved deterministic output -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
