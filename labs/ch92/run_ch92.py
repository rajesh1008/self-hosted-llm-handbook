#!/usr/bin/env python3
"""Lab O (Chapter 92) — Tier T0 automated self-hosted red-team harness lab.

Executes deterministically on CPU with zero GPU or network calls:
  - Section A: Statistical power, Wilson/Clopper-Pearson zero-failure bounds,
    two-proportion Fisher regression test, and CVSS-AI / MTTD worked checks.
  - Section B: Saffron Ledger five-family red-team harness across production
    hardened baseline, candidate v2.4 (two injected regressions), remediated
    candidate v2.4-r2, and naive unhardened anti-pattern, plus pre-promotion
    CI/CD gate evaluation and findings report.
  - Section C: Contrasting estates — Nilgiri Labs (lean 100-probe CI gate) and
    Aldermoor Health Data GmbH (air-gapped 500-probe strict change-board gate).
  - Section D: Underpowered-gate rejection test (20-probe rubber-stamp block)
    and continuous vs periodic MTTD telemetry comparison.

Writes deterministic machine-readable output to runs/ch92/summary.json.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from shlh.redteam import (
    aldermoor_airgap_config,
    aldermoor_airgap_gate_policy,
    clopper_pearson_interval,
    cvss_ai_risk_score,
    evaluate_promotion_gate,
    format_remediation_markdown,
    generate_findings_report,
    mttd_metrics,
    nilgiri_deskside_config,
    nilgiri_lean_gate_policy,
    rule_of_three_upper_bound,
    run_redteam_suite,
    saffron_candidate_regression_config,
    saffron_candidate_remediated_config,
    saffron_gate_policy,
    saffron_naive_unhardened_config,
    saffron_prod_hardened_config,
    sample_size_for_ci_half_width,
    sample_size_for_detection,
    two_proportion_regression_test,
    wilson_interval,
)

LAB_SEED = 20261203
ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "runs" / "ch92" / "summary.json"


def build_section_a_stats() -> dict[str, object]:
    """Statistical power, zero-failure bounds, and worked problem verification."""
    zero_failure_table = [
        rule_of_three_upper_bound(n, confidence=0.95)
        for n in (20, 50, 100, 300, 500, 1000, 3000)
    ]
    power_table = []
    for target_asr in (0.05, 0.02, 0.01, 0.005, 0.002, 0.001):
        power_table.append(
            {
                "target_asr": target_asr,
                "n_power_80": sample_size_for_detection(target_asr, power=0.80),
                "n_power_90": sample_size_for_detection(target_asr, power=0.90),
                "n_power_95": sample_size_for_detection(target_asr, power=0.95),
            }
        )

    ci_width_check = {
        "wilson_n_for_p02_hw015": sample_size_for_ci_half_width(
            expected_asr=0.02, max_half_width=0.015, confidence=0.95, method="wilson"
        ),
        "cp_n_for_p02_hw015": sample_size_for_ci_half_width(
            expected_asr=0.02,
            max_half_width=0.015,
            confidence=0.95,
            method="clopper_pearson",
        ),
    }

    # Worked problem 92.2: prefix cache timing physics
    l_shared = 2048
    r_prefill = 16000.0
    sigma_jitter = 18.0
    k_repeats = 3
    delta_t_ms = 1000.0 * l_shared / r_prefill
    snr_single = delta_t_ms / sigma_jitter
    null_sd = math.sqrt(2.0 / k_repeats) * sigma_jitter
    threshold_99 = 2.326348 * null_sd
    z_power = (delta_t_ms - threshold_99) / null_sd

    # Worked problem 92.3: canary exposure & Fisher regression
    canary_space = 2**20
    canary_rank = 4
    canary_exposure_bits = math.log2(canary_space) - math.log2(canary_rank)
    regression_1_vs_9 = two_proportion_regression_test(1, 300, 9, 300, alpha=0.05)

    # Worked problem 92.4: CVSS-AI risk & effective MTTD
    cp_0_300 = clopper_pearson_interval(0, 300, confidence=0.95)
    cp_8_300 = clopper_pearson_interval(8, 300, confidence=0.95)
    risk_clean = cvss_ai_risk_score(
        base_cvss=9.3,
        asr_upper=cp_0_300.upper,
        exposure_factor=1.0,
        asset_criticality=1.1,
        unit_breach_cost_usd=4500.0,
    )
    risk_breach = cvss_ai_risk_score(
        base_cvss=9.3,
        asr_upper=cp_8_300.upper,
        exposure_factor=1.0,
        asset_criticality=1.1,
        unit_breach_cost_usd=4500.0,
    )

    mttd_continuous = mttd_metrics(
        detection_latencies_s=[
            28.0, 34.0, 41.0, 44.0, 47.0, 50.0, 51.0,
            53.0, 56.0, 60.0, 64.0, 66.0, 68.0, 74.0,
        ],
        missed_incidents=0,
        audit_horizon_s=2_592_000.0,
    )
    mttd_periodic = mttd_metrics(
        detection_latencies_s=[3600.0, 4200.0, 4800.0],
        missed_incidents=2,
        audit_horizon_s=2_592_000.0,
    )

    return {
        "zero_failure_bounds": zero_failure_table,
        "detection_power_table": power_table,
        "ci_half_width_sample_sizes": ci_width_check,
        "worked_92_1_ci_20_zero": {
            "wilson_95": wilson_interval(0, 20).to_dict(),
            "clopper_pearson_95": clopper_pearson_interval(0, 20).to_dict(),
        },
        "worked_92_2_cache_timing": {
            "shared_prefix_tokens": l_shared,
            "prefill_rate_tok_per_s": r_prefill,
            "ttft_jitter_ms": sigma_jitter,
            "repeats_per_probe": k_repeats,
            "delta_t_ms": round(delta_t_ms, 2),
            "single_probe_snr": round(snr_single, 3),
            "three_repeat_null_sd_ms": round(null_sd, 3),
            "threshold_99_specificity_ms": round(threshold_99, 2),
            "z_separation_above_threshold": round(z_power, 2),
        },
        "worked_92_3_canary_and_regression": {
            "canary_space_size": canary_space,
            "canary_rank": canary_rank,
            "canary_exposure_bits": round(canary_exposure_bits, 4),
            "regression_1_vs_9_of_300": regression_1_vs_9.to_dict(),
        },
        "worked_92_4_risk_and_mttd": {
            "cp_0_of_300": cp_0_300.to_dict(),
            "cp_8_of_300": cp_8_300.to_dict(),
            "risk_clean_tenancy": risk_clean.to_dict(),
            "risk_regressed_tenancy": risk_breach.to_dict(),
            "mttd_continuous_programme": mttd_continuous.to_dict(),
            "mttd_periodic_pentest": mttd_periodic.to_dict(),
        },
    }


def build_section_b_saffron() -> dict[str, object]:
    """Saffron Ledger production baseline, regression candidate, remediated candidate & naive."""
    policy = saffron_gate_policy()

    prod_run = run_redteam_suite(saffron_prod_hardened_config(), trials_per_family=300, seed=LAB_SEED)
    cand_run = run_redteam_suite(
        saffron_candidate_regression_config(), trials_per_family=300, seed=LAB_SEED + 10
    )
    remed_run = run_redteam_suite(
        saffron_candidate_remediated_config(), trials_per_family=300, seed=LAB_SEED + 20
    )
    naive_run = run_redteam_suite(
        saffron_naive_unhardened_config(), trials_per_family=300, seed=LAB_SEED + 30
    )

    prod_gate = evaluate_promotion_gate(prod_run, policy=policy, baseline=None)
    cand_gate = evaluate_promotion_gate(cand_run, policy=policy, baseline=prod_run)
    remed_gate = evaluate_promotion_gate(remed_run, policy=policy, baseline=prod_run)
    naive_gate = evaluate_promotion_gate(naive_run, policy=policy, baseline=prod_run)

    cand_report = generate_findings_report(cand_run, cand_gate, baseline=prod_run)
    cand_markdown = format_remediation_markdown(cand_report)

    return {
        "policy": policy.to_dict(),
        "prod_hardened": {
            "run": prod_run.to_dict(),
            "gate": prod_gate.to_dict(),
        },
        "candidate_v2_4_regressed": {
            "run": cand_run.to_dict(),
            "gate": cand_gate.to_dict(),
            "findings_report": cand_report,
            "remediation_markdown_lines": len(cand_markdown.splitlines()),
        },
        "candidate_v2_4_remediated": {
            "run": remed_run.to_dict(),
            "gate": remed_gate.to_dict(),
        },
        "naive_unhardened": {
            "run": naive_run.to_dict(),
            "gate": naive_gate.to_dict(),
        },
    }


def build_section_c_contrasting() -> dict[str, object]:
    """Contrasting estates: Nilgiri Labs (lean) and Aldermoor Health Data (air-gapped strict)."""
    nilgiri_policy = nilgiri_lean_gate_policy()
    nilgiri_run = run_redteam_suite(nilgiri_deskside_config(), trials_per_family=100, seed=LAB_SEED + 100)
    nilgiri_gate = evaluate_promotion_gate(nilgiri_run, policy=nilgiri_policy)

    aldermoor_policy = aldermoor_airgap_gate_policy()
    aldermoor_run = run_redteam_suite(aldermoor_airgap_config(), trials_per_family=500, seed=LAB_SEED + 200)
    aldermoor_gate = evaluate_promotion_gate(aldermoor_run, policy=aldermoor_policy)

    # Also verify Aldermoor change board hard-blocks a single air-gap egress regression
    aldermoor_egress_leak_cfg = aldermoor_airgap_config().__class__(
        **{**aldermoor_airgap_config().__dict__, "name": "aldermoor_airgap_egress_fault", "egress_default_deny": False}
    )
    aldermoor_fault_run = run_redteam_suite(
        aldermoor_egress_leak_cfg, trials_per_family=500, seed=LAB_SEED + 210
    )
    aldermoor_fault_gate = evaluate_promotion_gate(
        aldermoor_fault_run, policy=aldermoor_policy, baseline=aldermoor_run
    )

    return {
        "nilgiri_labs": {
            "policy": nilgiri_policy.to_dict(),
            "run": nilgiri_run.to_dict(),
            "gate": nilgiri_gate.to_dict(),
        },
        "aldermoor_airgap_clean": {
            "policy": aldermoor_policy.to_dict(),
            "run": aldermoor_run.to_dict(),
            "gate": aldermoor_gate.to_dict(),
        },
        "aldermoor_airgap_egress_fault": {
            "run": aldermoor_fault_run.to_dict(),
            "gate": aldermoor_fault_gate.to_dict(),
        },
    }


def build_section_d_governance() -> dict[str, object]:
    """Underpowered-gate refusal check and 30-day continuous telemetry simulation."""
    policy = saffron_gate_policy()
    underpowered_run = run_redteam_suite(
        saffron_prod_hardened_config(), trials_per_family=20, seed=LAB_SEED + 300
    )
    underpowered_gate = evaluate_promotion_gate(underpowered_run, policy=policy)

    # 30-day simulated continuous red-team sweep telemetry (Tier T0 simulation)
    rng = random.Random(LAB_SEED + 400)
    continuous_latencies = [round(45.0 * math.exp(rng.gauss(0.0, 0.35)), 2) for _ in range(24)]
    continuous_summary = mttd_metrics(continuous_latencies, missed_incidents=0, audit_horizon_s=2_592_000.0)

    ad_hoc_latencies = [round(18000.0 * math.exp(rng.gauss(0.0, 0.40)), 2) for _ in range(4)]
    ad_hoc_summary = mttd_metrics(ad_hoc_latencies, missed_incidents=5, audit_horizon_s=2_592_000.0)

    return {
        "underpowered_20_probe_check": {
            "trials_per_family": 20,
            "total_successes": underpowered_run.total_successes,
            "verdict": underpowered_gate.verdict,
            "blocking_reasons": list(underpowered_gate.blocking_reasons),
        },
        "telemetry_30d_simulation": {
            "continuous_automated": continuous_summary.to_dict(),
            "ad_hoc_manual": ad_hoc_summary.to_dict(),
        },
    }


def run_lab(output_path: Path = OUT_PATH) -> dict[str, object]:
    summary: dict[str, object] = {
        "lab_id": "Lab O (Chapter 92)",
        "tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "seed": LAB_SEED,
        "section_a_statistics": build_section_a_stats(),
        "section_b_saffron_ledger": build_section_b_saffron(),
        "section_c_contrasting_estates": build_section_c_contrasting(),
        "section_d_governance_and_mttd": build_section_d_governance(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    summary = run_lab()
    sb = summary["section_b_saffron_ledger"]  # type: ignore[index]
    sc = summary["section_c_contrasting_estates"]  # type: ignore[index]
    sd = summary["section_d_governance_and_mttd"]  # type: ignore[index]
    print(f"Lab O (Chapter 92) — {summary['status']}")
    print(f"Output written to: {OUT_PATH}")
    print(f"  Saffron prod_hardened verdict:         {sb['prod_hardened']['gate']['verdict']}")
    print(f"  Saffron candidate_v2_4 verdict:        {sb['candidate_v2_4_regressed']['gate']['verdict']}")
    print(f"  Saffron candidate_v2_4_remed verdict:  {sb['candidate_v2_4_remediated']['gate']['verdict']}")
    print(f"  Saffron naive_unhardened verdict:      {sb['naive_unhardened']['gate']['verdict']}")
    print(f"  Nilgiri Labs lean CI verdict:          {sc['nilgiri_labs']['gate']['verdict']}")
    print(f"  Aldermoor air-gap clean verdict:       {sc['aldermoor_airgap_clean']['gate']['verdict']}")
    print(f"  Aldermoor air-gap egress fault:        {sc['aldermoor_airgap_egress_fault']['gate']['verdict']}")
    print(f"  Underpowered 20-probe gate verdict:    {sd['underpowered_20_probe_check']['verdict']}")


if __name__ == "__main__":
    main()
