"""Lab O (Unit 87) Tier T0 CPU runner: Threat-model & quantitative attack-tree lab.

Executes end-to-end on CPU without GPUs or network access and writes deterministic
machine-readable output to 04-code/runs/ch87/summary.json.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from shlh.threatmodel import (
    ControlCoverageAuditor,
    beta_sensitivity_sweep,
    build_aldermoor_airgap_estate,
    build_laptop_estate,
    build_managed_api_estate,
    build_nilgiri_deskside_estate,
    build_saffron_k8s_estate,
    canonical_adversaries,
    canonical_asset_inventory,
    canonical_controls,
    evaluate_architecture,
    exposure_summary,
)


def run_lab(output_dir: Path | None = None) -> Dict[str, Any]:
    """Execute all sections of Lab O and persist summary.json."""
    code_root = Path(__file__).resolve().parents[2]
    out_dir = output_dir if output_dir is not None else code_root / "runs" / "ch87"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Section A: DFD & trust-boundary topology audit across Tiers T0-API and T1-T5
    estates = [
        build_managed_api_estate(),
        build_saffron_k8s_estate(hardened=False),
        build_saffron_k8s_estate(hardened=True),
        build_aldermoor_airgap_estate(),
        build_nilgiri_deskside_estate(),
        build_laptop_estate(),
    ]
    dfd_summary = exposure_summary(estates)
    dfd_validation = {est.estate_id: est.validate() for est in estates}

    # Section B: STRIDE + OWASP LLM (2025/2026) + MITRE ATLAS coverage gap audit
    auditor = ControlCoverageAuditor()
    audit_reports: Dict[str, Any] = {}
    for est in estates:
        rep = auditor.audit_estate(est)
        audit_reports[est.estate_id] = {
            "applicable_threats": rep.applicable_threats,
            "covered_threats": rep.covered_threats,
            "partial_threats": rep.partial_threats,
            "unmitigated_threats": rep.unmitigated_threats,
            "mean_coverage_ratio": rep.mean_coverage_ratio,
            "stride_coverage": rep.stride_coverage,
            "owasp_coverage": rep.owasp_coverage,
            "atlas_coverage": rep.atlas_coverage,
            "top_gaps": [
                {
                    "threat_id": g.threat_id,
                    "title": g.title,
                    "status": g.status,
                    "base_severity": g.base_severity,
                    "missing_controls": list(g.missing_controls),
                    "coverage_ratio": g.coverage_ratio,
                }
                for g in rep.gaps
                if g.applicable and g.status != "covered"
            ],
        }

    risk_shifts = {
        mode: auditor.risk_shift_summary(mode)
        for mode in ("cloud_k8s", "airgapped_onprem", "deskside_box")
    }

    # Section C: Quantitative AND/OR attack-tree evaluation & ALE/ROSI across 4+1 estates
    estate_map = {e.estate_id: e for e in estates}
    eval_modes = [
        "managed_api",
        "cloud_k8s_baseline",
        "cloud_k8s_hardened",
        "airgapped_onprem",
        "deskside_box",
    ]
    profiles: Dict[str, Any] = {}
    for mode in eval_modes:
        prof = evaluate_architecture(mode, estate_map[mode].active_control_ids)
        profiles[mode] = {
            "mode": prof.mode,
            "active_control_ids": list(prof.active_control_ids),
            "total_inherent_ale_usd": round(prof.total_inherent_ale_usd, 2),
            "total_residual_ale_usd": round(prof.total_residual_ale_usd, 2),
            "risk_reduction_usd": round(prof.risk_reduction_usd, 2),
            "annual_control_opex_usd": round(prof.annual_control_opex_usd, 2),
            "rosi": round(prof.rosi, 4),
            "min_attack_cost_usd": round(prof.min_attack_cost_usd, 2),
            "mean_residual_prob": round(prof.mean_residual_prob, 5),
            "goals": [
                {
                    "goal_id": g.goal_id,
                    "title": g.title,
                    "sle_usd": g.sle_usd,
                    "inherent_prob": round(g.inherent_prob, 5),
                    "residual_prob": round(g.residual_prob, 5),
                    "naive_independent_prob": round(g.naive_independent_prob, 5),
                    "beta_illusion_gap": round(g.beta_illusion_gap, 5),
                    "inherent_cost_usd": round(g.inherent_cost_usd, 2),
                    "residual_cost_usd": round(g.residual_cost_usd, 2),
                    "inherent_ale_usd": round(g.inherent_ale_usd, 2),
                    "residual_ale_usd": round(g.residual_ale_usd, 2),
                    "cheapest_path": list(g.cheapest_path),
                    "min_cut_count": g.min_cut_count,
                }
                for g in prof.goals
            ],
        }

    # Section D: Incremental hardening ROI for Saffron Ledger (baseline -> hardened K8s)
    base_k8s = profiles["cloud_k8s_baseline"]
    hard_k8s = profiles["cloud_k8s_hardened"]
    incremental_opex = round(
        hard_k8s["annual_control_opex_usd"] - base_k8s["annual_control_opex_usd"], 2
    )
    incremental_risk_saved = round(
        base_k8s["total_residual_ale_usd"] - hard_k8s["total_residual_ale_usd"], 2
    )
    incremental_rosi = round(
        (incremental_risk_saved - incremental_opex) / incremental_opex, 4
    )

    # Section E: Common-cause coupling (beta) sensitivity sweep for Saffron Hardened K8s
    beta_sweep = beta_sensitivity_sweep(
        "cloud_k8s_hardened",
        estate_map["cloud_k8s_hardened"].active_control_ids,
    )

    # Section F: Marginal value of Confidential GPU (CTRL-CC-TEE) alone on Saffron Hardened K8s
    no_cc_controls = [
        c for c in estate_map["cloud_k8s_hardened"].active_control_ids if c != "CTRL-CC-TEE"
    ]
    prof_no_cc = evaluate_architecture("cloud_k8s_hardened", no_cc_controls)
    cc_ctrl = canonical_controls()["CTRL-CC-TEE"]
    cc_ale_saved = round(
        prof_no_cc.total_residual_ale_usd - hard_k8s["total_residual_ale_usd"], 2
    )
    cc_marginal_rosi = round(
        (cc_ale_saved - cc_ctrl.annual_opex_usd) / cc_ctrl.annual_opex_usd, 4
    )

    summary: Dict[str, Any] = {
        "unit": 87,
        "lab": "Lab O — Threat-Model & Quantitative Attack-Tree Lab",
        "tier": "T0 (CPU reference — synthetic case models)",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "exchange_rate_inr_per_usd": 90,
        "inventory_count": len(canonical_asset_inventory()),
        "adversary_count": len(canonical_adversaries()),
        "threat_catalogue_count": len(auditor.catalogue),
        "control_catalogue_count": len(canonical_controls()),
        "dfd_summary": dfd_summary,
        "dfd_validation": dfd_validation,
        "risk_shifts_vs_managed_api": risk_shifts,
        "audit_reports": audit_reports,
        "architecture_profiles": profiles,
        "saffron_hardening_delta": {
            "baseline_residual_ale_usd": base_k8s["total_residual_ale_usd"],
            "hardened_residual_ale_usd": hard_k8s["total_residual_ale_usd"],
            "incremental_risk_reduction_usd": incremental_risk_saved,
            "incremental_opex_usd": incremental_opex,
            "incremental_rosi": incremental_rosi,
            "incremental_opex_inr": round(incremental_opex * 90, 2),
            "payback_months": round(12.0 * incremental_opex / incremental_risk_saved, 2),
        },
        "saffron_cc_tee_marginal": {
            "without_cc_residual_ale_usd": round(prof_no_cc.total_residual_ale_usd, 2),
            "with_cc_residual_ale_usd": hard_k8s["total_residual_ale_usd"],
            "ale_saved_usd": cc_ale_saved,
            "annual_opex_usd": cc_ctrl.annual_opex_usd,
            "marginal_rosi": cc_marginal_rosi,
        },
        "beta_sensitivity_saffron_hardened": beta_sweep,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    summary = run_lab()
    print(f"Lab O status: {summary['status']}")
    print("Architecture residual ALE comparison (USD/year, synthetic):")
    for mode, prof in summary["architecture_profiles"].items():
        print(
            f"  {mode:20s} | inh ALE=${prof['total_inherent_ale_usd']:10,.0f} "
            f"| res ALE=${prof['total_residual_ale_usd']:10,.0f} "
            f"| opex=${prof['annual_control_opex_usd']:7,.0f} "
            f"| ROSI={prof['rosi']:6.2f} "
            f"| min_cost=${prof['min_attack_cost_usd']:8,.0f}"
        )
    delta = summary["saffron_hardening_delta"]
    print(
        f"Saffron K8s hardening delta: saved=${delta['incremental_risk_reduction_usd']:,.0f}/yr "
        f"for opex=${delta['incremental_opex_usd']:,.0f}/yr "
        f"(ROSI={delta['incremental_rosi']:.2f}, payback={delta['payback_months']:.2f} mo)"
    )


if __name__ == "__main__":
    main()
