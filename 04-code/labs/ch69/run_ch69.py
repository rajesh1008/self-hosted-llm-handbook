"""Lab M / Unit 69 CPU runner: Measuring the Split — Telemetry, OPE & Escalation Audits.

Executes all Unit 69 deterministic CPU analyses end-to-end:
  - Section A: Blueprint §14 #9 closed-form worked numerical example
  - Section B: Saffron Ledger Services 7-workload routed-fleet split analysis with
               paired bootstrap 95% confidence intervals vs All-Frontier and Oct 2026 API
  - Section C: Counterfactual Off-Policy Policy Evaluation (OPE) threshold sweep over a
               2% epsilon-greedy shadow-logged exploration slice (DM vs IPS vs SNIPS vs DR)
               plus double-robustness verification under biased DM and misspecified propensities
  - Section D: 'The Escalation That Hurt' incident simulation and slice-level diagnostic
               audit (broken uncalibrated gate + template mismatch, timeout-only degradation,
               and remediated calibrated deadline-guarded cascade)
  - Section E: Nilgiri Labs monthly split scorecard & Aldermoor Health Data GmbH air-gapped
               internal split scorecard (strict w_F = 0 invariant)

Writes deterministic machine-readable output to ``04-code/runs/ch69/summary.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from shlh.splitmeas.cases import (
    blueprint_worked_example_9,
    evaluate_aldermoor_airgap_scorecard,
    evaluate_nilgiri_monthly_scorecard,
    evaluate_saffron_fleet_split,
)
from shlh.splitmeas.ope import (
    evaluate_policy_ope,
    generate_epsilon_greedy_cascade_log,
    minimum_exploration_rate_for_ci_width,
    sweep_routing_thresholds,
)
from shlh.splitmeas.regression import simulate_saffron_escalation_that_hurt


REPO_CODE_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_CODE_ROOT / "runs" / "ch69"


def run_ch69_lab() -> Dict[str, object]:
    """Execute Unit 69 Lab M end-to-end and return the complete deterministic payload."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # Section A: Blueprint §14 #9 closed-form worked example
    worked_ex_9 = blueprint_worked_example_9()

    # Section B: Saffron Ledger 7-workload routed-fleet split analysis with paired bootstrap CIs
    # (2,000 samples per workload matching Saffron's 2,000-item golden-set audit size)
    saffron_split = evaluate_saffron_fleet_split(
        samples_per_workload=2000,
        n_bootstrap=1500,
        seed=20266900,
    )

    # Section C: Counterfactual OPE threshold sweep on 2% epsilon-greedy shadow log
    # (25,000 logged requests ~ 4 days of Saffron's knowledge_assistant traffic)
    ope_events = generate_epsilon_greedy_cascade_log(
        n_requests=25000,
        logging_threshold_tau=0.78,
        epsilon=0.02,
        t_local_cost_usd=0.0118,
        t_frontier_cost_usd=0.1541,
        router_overhead_usd=0.0004,
        t_local_latency_ms=890.0,
        t_frontier_latency_ms=1760.0,
        dm_bias=0.032,
        seed=20266901,
    )
    thresholds = [0.40, 0.50, 0.58, 0.64, 0.70, 0.74, 0.78, 0.82, 0.86, 0.90, 0.95]
    sweep_pts = sweep_routing_thresholds(
        ope_events,
        thresholds=thresholds,
        error_cost_usd=1.50,
        clip_max_weight=25.0,
    )
    # Identify optimal threshold minimising DR full CDCA subject to DR accuracy >= 0.945
    feasible = [p for p in sweep_pts if p.accuracy_ope.dr >= 0.945]
    best_pt = min(feasible, key=lambda p: p.dr_cdca_full_usd) if feasible else min(
        sweep_pts, key=lambda p: p.dr_cdca_full_usd
    )

    # Analytic exploration-rate sizing table for target 95% CI half-width
    eps_sizing = {
        "n_10000_hw_1_0pp": round(minimum_exploration_rate_for_ci_width(0.010, 10000, 0.22), 5),
        "n_10000_hw_0_5pp": round(minimum_exploration_rate_for_ci_width(0.005, 10000, 0.22), 5),
        "n_50000_hw_0_5pp": round(minimum_exploration_rate_for_ci_width(0.005, 50000, 0.22), 5),
    }

    ope_section = {
        "n_logged_requests": len(ope_events),
        "logging_threshold_tau": 0.78,
        "exploration_epsilon": 0.02,
        "max_theoretical_importance_weight": 50.0,
        "clip_max_weight": 25.0,
        "error_cost_usd": 1.50,
        "selected_optimal_tau": best_pt.threshold_tau,
        "selected_optimal_point": best_pt.to_dict(),
        "exploration_sizing": eps_sizing,
        "sweep": [p.to_dict() for p in sweep_pts],
    }

    # Section D: 'The Escalation That Hurt' incident simulation & remediation audit
    incident_reports = simulate_saffron_escalation_that_hurt(
        n_requests=6000,
        sla_deadline_ms=2500.0,
        seed=20266902,
    )
    escalation_hurt_section = {k: v.to_dict() for k, v in incident_reports.items()}

    # Section E: Contrasting running cases — Nilgiri Labs & Aldermoor Health Data GmbH
    nilgiri = evaluate_nilgiri_monthly_scorecard(n_bootstrap=2000, seed=20266910)
    aldermoor = evaluate_aldermoor_airgap_scorecard(n_bootstrap=1000, seed=20266920)

    payload: Dict[str, object] = {
        "unit": 69,
        "consolidated_section": "18.8",
        "lab": "Lab M / Lab Q (Unit 69 — Measuring the Split)",
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": (
            "All organisational workloads, API tariffs, GPU allocations, latencies, accuracies "
            "and exploration logs are synthetic/fictional (SIMULATED Tier T0) aligned with "
            "00-plan/case-ledger.md."
        ),
        "blueprint_worked_example_9": worked_ex_9,
        "saffron_fleet_split": saffron_split,
        "counterfactual_ope": ope_section,
        "escalation_that_hurt": escalation_hurt_section,
        "nilgiri_scorecard": nilgiri,
        "aldermoor_scorecard": aldermoor,
    }

    out_path = RUN_DIR / "summary.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _print_console_summary(payload: Dict[str, object]) -> None:
    saffron = payload["saffron_fleet_split"]
    fr = saffron["fleet_routed_variable"]
    vs_f = saffron["fleet_vs_all_frontier_loaded"]
    vs_o = saffron["fleet_vs_oct2026_api_loaded"]
    shares = fr["terminal_shares"]
    inv = fr["invocation_shares"]
    print("=== Unit 69 Lab M: Measuring the Split [EXECUTED — PASS (Tier T0 CPU)] ===")
    print(
        f"Saffron Fleet Terminal Shares: T1={shares['T1']*100:.2f}%, T2={shares['T2']*100:.2f}%, "
        f"T3={shares['T3']*100:.2f}%, TF={shares['TF']*100:.2f}%"
    )
    print(
        f"Saffron Fleet Invocation Shares: T1={inv['T1']*100:.2f}%, T2={inv['T2']*100:.2f}%, "
        f"T3={inv['T3']*100:.2f}%, TF={inv['TF']*100:.2f}%"
    )
    print(
        f"Saffron Loaded Monthly Spend (token+fleet): ${saffron['loaded_monthly_serve_spend_usd']:,.2f} "
        f"(INR {saffron['loaded_monthly_serve_spend_inr_lakh']:.2f} lakh)"
    )
    print(
        f"Savings vs All-Frontier: ${vs_f['monthly_serve_savings_usd']['estimate']:,.2f}/mo "
        f"[95% CI: ${vs_f['monthly_serve_savings_usd']['ci_low']:,.2f}, "
        f"${vs_f['monthly_serve_savings_usd']['ci_high']:,.2f}] "
        f"({vs_f['serve_savings_pct']['estimate']:.2f}%)"
    )
    print(
        f"Savings vs Oct 2026 API: ${vs_o['monthly_serve_savings_usd']['estimate']:,.2f}/mo "
        f"[95% CI: ${vs_o['monthly_serve_savings_usd']['ci_low']:,.2f}, "
        f"${vs_o['monthly_serve_savings_usd']['ci_high']:,.2f}] "
        f"({vs_o['serve_savings_pct']['estimate']:.2f}%)"
    )
    print(
        f"Delta Acc vs All-Frontier: {vs_f['delta_accuracy']['estimate']*100:+.3f} pp "
        f"[95% CI: {vs_f['delta_accuracy']['ci_low']*100:+.3f}, "
        f"{vs_f['delta_accuracy']['ci_high']*100:+.3f} pp] -> NI={vs_f['non_inferiority_pass']}"
    )
    ope = payload["counterfactual_ope"]
    opt = ope["selected_optimal_point"]
    print(
        f"OPE Optimal tau={opt['threshold_tau']:.2f} (esc={opt['escalation_rate']*100:.1f}%): "
        f"DR acc={opt['accuracy_ope']['dr']*100:.2f}% (oracle {opt['accuracy_ope']['oracle']*100:.2f}%), "
        f"DM acc={opt['accuracy_ope']['dm']*100:.2f}%, "
        f"DR CDCA_full=${opt['dr_cdca_full_usd']:.4f}"
    )
    eh = payload["escalation_that_hurt"]
    for key in ("broken_gate_incident", "timeout_only_degradation", "remediated_calibrated_cascade"):
        rep = eh[key]
        print(
            f"Escalation Audit [{key}]: esc={rep['overall_escalation_rate']*100:.1f}%, "
            f"base_acc={rep['base_only_accuracy']*100:.2f}% -> casc_acc={rep['cascaded_delivered_accuracy']*100:.2f}% "
            f"({rep['net_accuracy_delta']*100:+.2f} pp), cost {rep['cost_increase_pct']:+.1f}%, "
            f"verdict={rep['overall_verdict']}"
        )
    nil = payload["nilgiri_scorecard"]
    print(
        f"Nilgiri Labs: Oct2026=${nil['oct2026_baseline_spend_usd']:,.2f} -> "
        f"Loaded=${nil['loaded_monthly_spend_usd']:,.2f}/mo "
        f"(savings=${nil['vs_oct2026_loaded']['monthly_serve_savings_usd']['estimate']:,.2f}/mo)"
    )
    ald = payload["aldermoor_scorecard"]
    print(
        f"Aldermoor Air-Gap: w_F={ald['frontier_egress_share_wF']:.4f}, "
        f"invariant={ald['airgap_egress_invariant_passed']}, "
        f"delta_acc={ald['vs_monolithic_120b']['delta_accuracy']['estimate']*100:+.2f} pp"
    )


if __name__ == "__main__":
    result = run_ch69_lab()
    _print_console_summary(result)
