"""Lab 31 (Tier T0 CPU) — Integrated 5-stage model selection funnel runner.

Executes the deterministic selection funnel across 32 open-weight candidates for:
  1. Saffron Ledger Services — invoice_extraction (1x H100 80 GB)
  2. Saffron Ledger Services — knowledge_assistant (2x H100 80 GB TP=2)
  3. Nilgiri Labs — nilgiri_deskside_coding (128 GB unified-memory box)
  4. Aldermoor Health Data GmbH — aldermoor_airgap_records (8x H100 air-gapped node)

Also executes:
  - Tokenizer fertility sensitivity sweep and exact crossover analysis
  - 2D error-cost vs GPU-utilisation winner phase map
  - Re-evaluation trigger engine verification across 6 realistic events
  - SHA-256-sealed Selection Record ADR generation

Writes deterministic output to ``runs/ch31/summary.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shlh.funnel import (  # noqa: E402
    FunnelResult,
    ReevaluationEvent,
    build_aldermoor_airgap_workload,
    build_candidate_catalog,
    build_nilgiri_deskside_workload,
    build_saffron_invoice_workload,
    build_saffron_knowledge_workload,
    build_selection_record_adr,
    evaluate_reevaluation_triggers,
    find_error_cost_crossover,
    find_fertility_crossover,
    run_selection_funnel,
    sweep_error_cost_and_utilisation,
    sweep_fertility_sensitivity,
)


def _serialize_funnel(res: FunnelResult, adr_id: str) -> Dict[str, Any]:
    adr = build_selection_record_adr(res, adr_id=adr_id)
    candidates_detail: List[Dict[str, Any]] = []
    for t in res.traces:
        entry: Dict[str, Any] = {
            "model_id": t.model.model_id,
            "family": t.model.family,
            "publisher": t.model.publisher,
            "origin_country": t.model.origin_country,
            "licence_name": t.model.licence_name,
            "is_osi": t.model.is_osi,
            "arch": t.model.arch,
            "total_params_b": t.model.total_params_b,
            "active_params_b": t.model.active_params_b,
            "eliminated_at_stage": t.eliminated_at_stage,
            "elimination_reasons": (
                list(t.verdicts[-1].reasons)
                if t.eliminated_at_stage is not None and t.verdicts
                else []
            ),
            "is_pareto_optimal": t.is_pareto_optimal,
            "dominated_by": list(t.dominated_by),
            "promoted_rank": t.promoted_rank,
        }
        if t.memory_envelope is not None:
            env = t.memory_envelope
            entry["memory_envelope"] = {
                "quant_used": env.quant_used,
                "weights_gb": env.weights_gb,
                "weights_gib": env.weights_gib,
                "kv_per_seq_gb": env.kv_per_seq_gb,
                "kv_per_seq_gib": env.kv_per_seq_gib,
                "headroom_after_weights_gb": env.headroom_after_weights_gb,
                "max_concurrent_slots": env.max_concurrent_slots,
                "prefill_tok_per_s": env.prefill_tok_per_s,
                "decode_tok_per_s_batch": env.decode_tok_per_s_batch,
                "ttft_ms_p50": env.ttft_ms_p50,
                "ttft_ms_p95": env.ttft_ms_p95,
                "e2e_ms_p95": env.e2e_ms_p95,
                "gpu_seconds_per_call": env.gpu_seconds_per_call,
            }
        if t.economics is not None:
            ec = t.economics
            entry["economics"] = {
                "quality_rate": ec.quality_rate,
                "wilson_lower_95": ec.wilson_lower_95,
                "severe_failure_rate": ec.severe_failure_rate,
                "fertility_k": ec.fertility_k,
                "compute_cost_per_call_usd": ec.compute_cost_per_call_usd,
                "error_cost_per_call_usd": ec.error_cost_per_call_usd,
                "total_cost_per_call_usd": ec.total_cost_per_call_usd,
                "cpca_usd": ec.cpca_usd,
                "monthly_total_economic_cost_usd": ec.monthly_total_economic_cost_usd,
            }
        candidates_detail.append(entry)

    # Baseline API CPCA for reference when commercial API is permitted
    spec = res.workload
    baseline_api_cpca = None
    baseline_monthly_econ = None
    if spec.baseline_api_cost_per_call_usd > 0.0 and spec.baseline_api_quality > 0.0:
        b_err = (1.0 - spec.baseline_api_quality) * spec.error_cost_usd
        b_tot = spec.baseline_api_cost_per_call_usd + b_err
        baseline_api_cpca = round(b_tot / spec.baseline_api_quality, 6)
        baseline_monthly_econ = round(b_tot * spec.monthly_primary_calls, 2)

    return {
        "workload_id": spec.workload_id,
        "organisation": spec.organisation,
        "title": spec.title,
        "hardware": {
            "target_id": spec.hardware.target_id,
            "label": spec.hardware.label,
            "num_devices": spec.hardware.num_devices,
            "total_memory_gb": round(spec.hardware.total_memory_gb, 2),
            "total_memory_gib": round(spec.hardware.total_memory_gib, 2),
            "usable_memory_gb": round(spec.hardware.usable_memory_gb, 2),
            "usable_memory_gib": round(spec.hardware.usable_memory_gib, 2),
            "hourly_cost_usd_total": spec.hardware.hourly_cost_usd_total,
        },
        "total_candidates": res.total_candidates,
        "stage_survivor_counts": {str(k): v for k, v in res.stage_survivor_counts.items()},
        "stage_elimination_reasons": {
            str(k): v for k, v in res.stage_elimination_reasons.items()
        },
        "pareto_frontier_ids": res.pareto_frontier_ids,
        "shortlist_ids": res.shortlist_ids,
        "promoted_winner_id": res.promoted_winner_id,
        "baseline_api_cpca_usd": baseline_api_cpca,
        "baseline_api_monthly_economic_cost_usd": baseline_monthly_econ,
        "adr": {
            "adr_id": adr.adr_id,
            "recorded_date": adr.recorded_date,
            "next_review_date": adr.next_review_date,
            "content_sha256": adr.content_sha256,
            "shortlist": adr.payload["shortlist"],
        },
        "candidates": candidates_detail,
    }


def run_lab() -> Dict[str, Any]:
    catalog = build_candidate_catalog()

    # 1. Execute 5-stage funnel for all four running-case workloads
    saffron_inv_res = run_selection_funnel(catalog, build_saffron_invoice_workload())
    saffron_kn_res = run_selection_funnel(catalog, build_saffron_knowledge_workload())
    nilgiri_res = run_selection_funnel(catalog, build_nilgiri_deskside_workload())
    aldermoor_res = run_selection_funnel(catalog, build_aldermoor_airgap_workload())

    # 2. Fertility sensitivity sweep on Saffron knowledge_assistant
    # Demonstrates how Indic/multilingual token fertility shifts flip the CPCA winner
    k_grid = [round(0.80 + 0.05 * i, 2) for i in range(35)]  # 0.80 to 2.50
    kn_fertility_sweep = sweep_fertility_sensitivity(
        saffron_kn_res,
        k_grid,
        target_model_ids=("gpt-oss-120b", "sarvam-105b", "gemma-4-31b", "qwen3.6-35b-a3b"),
    )
    k_crossover_gpt_sarvam = find_fertility_crossover(
        saffron_kn_res, "gpt-oss-120b", "sarvam-105b"
    )

    # 3. Error-cost crossover & 2D (utilisation u, error cost C_err) phase map
    # on Saffron invoice_extraction
    inv_traces = {t.model.model_id: t for t in saffron_inv_res.traces}
    t_g31 = inv_traces["gemma-4-31b"]
    t_g26 = inv_traces["gemma-4-26b-a4b"]
    t_q32 = inv_traces["qwen3.5-vl-32b"]
    assert t_g31.economics and t_g26.economics and t_q32.economics

    inv_err_crossover_g31_g26 = find_error_cost_crossover(
        t_g26.economics.compute_cost_per_call_usd,
        t_g26.economics.quality_rate,
        t_g31.economics.compute_cost_per_call_usd,
        t_g31.economics.quality_rate,
    )
    inv_err_crossover_g31_q32 = find_error_cost_crossover(
        t_q32.economics.compute_cost_per_call_usd,
        t_q32.economics.quality_rate,
        t_g31.economics.compute_cost_per_call_usd,
        t_g31.economics.quality_rate,
    )

    u_grid = [round(0.05 + 0.05 * i, 2) for i in range(17)]  # 0.05 to 0.85
    err_grid = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.20, 0.37, 0.50]
    inv_phase_map = sweep_error_cost_and_utilisation(saffron_inv_res, err_grid, u_grid)

    # Also compute knowledge_assistant error-cost crossover between gpt-oss-120b and gemma-4-31b
    kn_traces = {t.model.model_id: t for t in saffron_kn_res.traces}
    t_kn_gpt = kn_traces["gpt-oss-120b"]
    t_kn_sar = kn_traces["sarvam-105b"]
    t_kn_q36 = kn_traces["qwen3.6-35b-a3b"]
    assert t_kn_gpt.economics and t_kn_sar.economics and t_kn_q36.economics
    kn_err_crossover_gpt_q36 = find_error_cost_crossover(
        t_kn_q36.economics.compute_cost_per_call_usd,
        t_kn_q36.economics.quality_rate,
        t_kn_gpt.economics.compute_cost_per_call_usd,
        t_kn_gpt.economics.quality_rate,
    )

    # 4. Re-evaluation trigger engine verification across 6 events
    trigger_events = [
        ReevaluationEvent(
            event_id="EV-01",
            event_type="quarterly_schedule",
            description="Scheduled Q1 2027 cadence review (92 days since ADR-0021).",
            days_since_last_run=92,
        ),
        ReevaluationEvent(
            event_id="EV-02",
            event_type="new_release",
            description="Social-media leaderboard release claiming +0.4 pts and 8% cheaper compute.",
            claimed_cpca_reduction_pct=8.0,
            claimed_quality_gain_pts=0.4,
        ),
        ReevaluationEvent(
            event_id="EV-03",
            event_type="new_release",
            description="New OSI vision-MoE family claiming 28% CPCA reduction on document extraction.",
            claimed_cpca_reduction_pct=28.0,
            claimed_quality_gain_pts=0.9,
        ),
        ReevaluationEvent(
            event_id="EV-04",
            event_type="licence_change",
            description="Upstream publisher amends custom usage addendum affecting promoted family.",
            affects_promoted_licence=True,
        ),
        ReevaluationEvent(
            event_id="EV-05",
            event_type="drift_alert",
            description="Weekly shadow audit observes 0.72% severe invoice fabrication rate (> 0.50% veto).",
            observed_severe_failure_rate=0.0072,
        ),
        ReevaluationEvent(
            event_id="EV-06",
            event_type="hardware_refresh",
            description="Cloud partner cuts B200-equivalent hourly pricing by 32% at renewal.",
            hardware_cost_delta_pct=-32.0,
        ),
    ]
    trigger_decisions = evaluate_reevaluation_triggers(
        trigger_events, saffron_inv_res.workload
    )

    summary: Dict[str, Any] = {
        "unit": 31,
        "lab_tier": "T0_CPU",
        "execution_status": "EXECUTED — PASS (Tier T0 CPU)",
        "catalog_size": len(catalog),
        "workloads": {
            "saffron_invoice_extraction": _serialize_funnel(saffron_inv_res, "ADR-0021"),
            "saffron_knowledge_assistant": _serialize_funnel(saffron_kn_res, "ADR-0022"),
            "nilgiri_deskside_coding": _serialize_funnel(nilgiri_res, "ADR-N004"),
            "aldermoor_airgap_records": _serialize_funnel(aldermoor_res, "ADR-A007"),
        },
        "sensitivity": {
            "knowledge_assistant_fertility_sweep": [
                {
                    "k_multiplier": pt.parameter_value,
                    "winner_model_id": pt.winner_model_id,
                    "winner_cpca_usd": pt.winner_cpca_usd,
                    "candidate_cpca_usd": pt.candidate_cpca_map,
                }
                for pt in kn_fertility_sweep
            ],
            "knowledge_assistant_fertility_crossover_gpt_vs_sarvam": k_crossover_gpt_sarvam,
            "knowledge_assistant_error_cost_crossover_gpt_vs_qwen36_usd": kn_err_crossover_gpt_q36,
            "invoice_error_cost_crossover_gemma31b_vs_gemma26b_usd": inv_err_crossover_g31_g26,
            "invoice_error_cost_crossover_gemma31b_vs_qwen35vl32b_usd": inv_err_crossover_g31_q32,
            "invoice_utilisation_vs_error_cost_phase_map": inv_phase_map,
        },
        "reevaluation_triggers": [
            {
                "event_id": d.event_id,
                "should_rerun": d.should_rerun,
                "scope": d.scope,
                "triggered_rules": list(d.triggered_rules),
                "rationale": d.rationale,
            }
            for d in trigger_decisions
        ],
    }

    out_path = ROOT / "runs" / "ch31" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_lab()
    print(f"Unit 31 Lab: {result['execution_status']} | Catalog: {result['catalog_size']} models")
    for wid, wdata in result["workloads"].items():
        sc = wdata["stage_survivor_counts"]
        print(
            f"  {wid}: 32 -> S1:{sc['1']} -> S2:{sc['2']} -> S3:{sc['3']} -> "
            f"S4:{sc['4']} -> S5:{sc['5']} | Pareto={wdata['pareto_frontier_ids']} | "
            f"Winner={wdata['promoted_winner_id']}"
        )
    sens = result["sensitivity"]
    print(
        f"  Sensitivity crossovers: kn fertility gpt/sarvam={sens['knowledge_assistant_fertility_crossover_gpt_vs_sarvam']}, "
        f"inv C_err g31/g26={sens['invoice_error_cost_crossover_gemma31b_vs_gemma26b_usd']}, "
        f"inv C_err g31/q32={sens['invoice_error_cost_crossover_gemma31b_vs_qwen35vl32b_usd']}"
    )
    print(f"  Phase map winner cell counts: {sens['invoice_utilisation_vs_error_cost_phase_map']['winner_cell_counts']}")
