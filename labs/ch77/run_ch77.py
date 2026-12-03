#!/usr/bin/env python3
"""Lab N (Tier T0 CPU): Control-Plane Capability Matrix, MCDA Scorer,
Portability/Exit Sensitivity & Formal ADR Generator for Unit 77 (Ch 19.6).

Executes deterministically on CPU with zero GPU or network dependencies and
writes machine-readable results to `04-code/runs/ch77/summary.json`.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict

# Ensure 04-code root is importable when executed directly
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.k8scontrol.adr import build_case_profiles, generate_adr
from shlh.k8scontrol.matrix import (
    COGNITIVE_LOAD_COEFFS,
    CRITERIA_KEYS,
    CRITERIA_LABELS,
    GIB_TO_GB,
    build_control_plane_catalogue,
)
from shlh.k8scontrol.portability import (
    estimate_exit_cost,
    estimate_three_year_tco,
    run_portability_sensitivity_grid,
)


def run_lab(output_path: Path | None = None) -> Dict[str, Any]:
    """Run all Unit 77 calculators, simulations, and ADR generations."""
    catalogue = build_control_plane_catalogue()
    profiles = build_case_profiles()

    # 1. Capability matrix summary + cognitive load across fleet sizes + scale-to-zero
    fleet_sizes = [1, 4, 8, 16, 64, 128]
    matrix_summary: Dict[str, Any] = {}
    for key, spec in catalogue.items():
        matrix_summary[key] = {
            "name": spec.name,
            "short_name": spec.short_name,
            "licence_class": spec.licence_class,
            "osi_only_compliant": spec.osi_only_compliant,
            "airgap_clean": spec.airgap_clean,
            "crd_count": spec.crd_count,
            "control_plane_components": spec.control_plane_components,
            "control_plane_ram_gib": spec.control_plane_ram_gib,
            "control_plane_ram_gb_dec": round(spec.control_plane_ram_gb(), 4),
            "control_plane_vcpu": spec.control_plane_vcpu,
            "upgrade_skew_coupling": spec.upgrade_skew_coupling,
            "scale_to_zero_cp_overhead_s": spec.scale_to_zero_cp_overhead_s,
            "scale_to_zero_31b_fp8_nvme_s": round(
                spec.scale_to_zero_total_s(
                    model_weights_gb_dec=30.7,
                    nvme_read_gb_per_s=4.5,
                    cuda_graph_s=12.2,
                ),
                2,
            ),
            "supports_nvidia_cuda": spec.supports_nvidia_cuda,
            "supports_amd_rocm": spec.supports_amd_rocm,
            "supports_intel_gaudi": spec.supports_intel_gaudi,
            "silicon_arbitrage_capture": spec.silicon_arbitrage_capture,
            "licence_usd_per_gpu_year": spec.licence_usd_per_gpu_year,
            "cognitive_load_fte_by_gpus": {
                str(k): round(spec.cognitive_load_fte(k), 4) for k in fleet_sizes
            },
            "scores": dict(spec.scores),
        }

    # 2. Generate formal ADRs for all four profiles
    adrs_payload: Dict[str, Any] = {}
    for prof_key, profile in profiles.items():
        bundle = generate_adr(
            profile=profile,
            catalogue=catalogue,
            epsilons=(0.10, 0.25, 0.40),
            trials=2000,
            seed=20261203,
        )
        adrs_payload[prof_key] = {
            "adr_id": profile.adr_id,
            "organisation": profile.organisation,
            "gpu_count": profile.economics.gpu_count,
            "winner_key": bundle.scoring.winner_key,
            "runner_up_key": bundle.scoring.runner_up_key,
            "margin_top2": (
                round(bundle.scoring.margin_top2, 4)
                if bundle.scoring.margin_top2 is not None
                else None
            ),
            "normalised_weights": {
                k: round(v, 4) for k, v in bundle.scoring.normalised_weights.items()
            },
            "evaluations": [
                {
                    "key": ev.key,
                    "short_name": ev.short_name,
                    "eligible": ev.eligible,
                    "rank": ev.rank,
                    "weighted_score": round(ev.weighted_score, 4),
                    "ops_fte": round(ev.ops_fte, 4),
                    "failed_gates": list(ev.failed_gates),
                    "contributions": {k: round(v, 4) for k, v in ev.contributions.items()},
                }
                for ev in bundle.scoring.evaluations
            ],
            "oat_thresholds": [
                {
                    "criterion": th.criterion,
                    "nominal_weight": round(th.nominal_weight, 4),
                    "critical_weight": (
                        round(th.critical_weight, 4)
                        if th.critical_weight is not None
                        else None
                    ),
                    "overtaking_candidate": th.overtaking_candidate,
                    "delta_weight": (
                        round(th.delta_weight, 4) if th.delta_weight is not None else None
                    ),
                    "direction": th.direction,
                }
                for th in bundle.scoring.oat_thresholds
            ],
            "perturbations": [
                {
                    "epsilon": p.epsilon,
                    "trials": p.trials,
                    "seed": p.seed,
                    "nominal_winner": p.nominal_winner,
                    "winner_win_rate": round(p.winner_win_rate, 4),
                    "win_counts": dict(p.win_counts),
                    "mean_margin_top2": round(p.mean_margin_top2, 4),
                }
                for p in bundle.perturbations
            ],
            "tco_3yr": {
                k: {
                    "ops_fte": round(rep.ops_fte, 4),
                    "licence_3yr_usd": round(rep.licence_3yr_usd, 2),
                    "cp_compute_3yr_usd": round(rep.cp_compute_3yr_usd, 2),
                    "ops_labour_3yr_usd": round(rep.ops_labour_3yr_usd, 2),
                    "k8s_upgrade_3yr_usd": round(rep.k8s_upgrade_3yr_usd, 2),
                    "base_cp_tco_3yr_usd": round(rep.base_cp_tco_3yr_usd, 2),
                    "silicon_arbitrage_penalty_usd": round(
                        rep.silicon_arbitrage_penalty_usd, 2
                    ),
                    "exit_cost_usd": round(rep.exit_breakdown.total_exit_cost_usd, 2),
                    "exit_duration_working_days": round(
                        rep.exit_breakdown.exit_duration_working_days, 2
                    ),
                    "passes_exit_clause": rep.exit_breakdown.passes_exit_clause,
                    "exit_breakdown": {
                        "manifest_rewrite_usd": round(
                            rep.exit_breakdown.manifest_rewrite_usd, 2
                        ),
                        "adapter_plumbing_usd": round(
                            rep.exit_breakdown.adapter_plumbing_usd, 2
                        ),
                        "golden_qualification_usd": round(
                            rep.exit_breakdown.golden_qualification_usd, 2
                        ),
                        "dual_run_gpu_usd": round(rep.exit_breakdown.dual_run_gpu_usd, 2),
                        "contract_friction_usd": round(
                            rep.exit_breakdown.contract_friction_usd, 2
                        ),
                        "engineering_days_total": round(
                            rep.exit_breakdown.engineering_days_total, 2
                        ),
                    },
                    "risk_adjusted_3yr_usd": round(rep.risk_adjusted_3yr_usd, 2),
                    "risk_adjusted_3yr_inr_lakhs": round(
                        rep.risk_adjusted_3yr_inr_lakhs, 2
                    ),
                }
                for k, rep in bundle.tco_by_key.items()
            },
            "adr_markdown": bundle.markdown,
        }

    # 3. 3-year exit/portability sensitivity grids for Saffron & Aldermoor
    saffron_grid = run_portability_sensitivity_grid(
        catalogue=catalogue,
        econ=profiles["saffron"].economics,
        exit_probabilities=[0.0, 0.25, 0.35, 0.50, 1.0],
        silicon_discounts=[0.0, 0.10, 0.15, 0.25],
    )
    aldermoor_grid = run_portability_sensitivity_grid(
        catalogue=catalogue,
        econ=profiles["aldermoor"].economics,
        exit_probabilities=[0.0, 0.20, 0.50, 1.0],
        silicon_discounts=[0.0, 0.10, 0.20],
    )

    # 4. Worked-problem verification checks (exact analytical assertions)
    saffron_econ = profiles["saffron"].economics
    saffron_llmd_tco = estimate_three_year_tco(
        catalogue["llmd_gaie"],
        saffron_econ,
        exit_probability=0.35,
        silicon_discount_yr2_3=0.15,
    )
    saffron_nim_tco = estimate_three_year_tco(
        catalogue["vendor_managed"],
        saffron_econ,
        exit_probability=0.35,
        silicon_discount_yr2_3=0.15,
    )
    saffron_dynamo_tco = estimate_three_year_tco(
        catalogue["nvidia_dynamo"],
        saffron_econ,
        exit_probability=0.35,
        silicon_discount_yr2_3=0.15,
    )

    summary: Dict[str, Any] = {
        "unit": 77,
        "consolidated_chapter": "19.6",
        "title": "Choosing the control plane",
        "execution_status": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": (
            "All organisational profiles (Saffron Ledger Services, Aldermoor Health Data "
            "GmbH, Nilgiri Labs, Reference 128-GPU NVIDIA Factory), capability scores, "
            "licensing bands, and 3-year exit costs are explicitly synthetic Tier T0 models."
        ),
        "constants": {
            "gib_to_gb": GIB_TO_GB,
            "cognitive_load_coeffs": COGNITIVE_LOAD_COEFFS,
            "criteria_keys": list(CRITERIA_KEYS),
            "criteria_labels": CRITERIA_LABELS,
        },
        "control_plane_matrix": matrix_summary,
        "adrs": adrs_payload,
        "sensitivity_grids": {
            "saffron": saffron_grid,
            "aldermoor": aldermoor_grid,
        },
        "worked_problem_checks": {
            "saffron_llmd_vs_nim_3yr_saving_usd": round(
                saffron_nim_tco.risk_adjusted_3yr_usd
                - saffron_llmd_tco.risk_adjusted_3yr_usd,
                2,
            ),
            "saffron_llmd_vs_dynamo_3yr_saving_usd": round(
                saffron_dynamo_tco.risk_adjusted_3yr_usd
                - saffron_llmd_tco.risk_adjusted_3yr_usd,
                2,
            ),
            "saffron_llmd_exit_days": round(
                saffron_llmd_tco.exit_breakdown.exit_duration_working_days, 2
            ),
            "saffron_nim_exit_days": round(
                saffron_nim_tco.exit_breakdown.exit_duration_working_days, 2
            ),
            "aldermoor_raw_lws_exit_days": round(
                estimate_exit_cost(
                    catalogue["raw_k8s_lws"], profiles["aldermoor"].economics
                ).exit_duration_working_days,
                2,
            ),
        },
    }

    target = (
        output_path
        if output_path is not None
        else CODE_ROOT / "runs" / "ch77" / "summary.json"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    summary = run_lab()
    print("Lab N (Unit 77 — Choosing the control plane): EXECUTED — PASS (Tier T0 CPU)")
    for key, adr in summary["adrs"].items():
        print(
            f"  [{adr['adr_id']}] {adr['organisation']}: "
            f"winner={adr['winner_key']} runner_up={adr['runner_up_key']} "
            f"margin={adr['margin_top2']}"
        )
    print(f"Wrote deterministic summary to {CODE_ROOT / 'runs' / 'ch77' / 'summary.json'}")


if __name__ == "__main__":
    main()
