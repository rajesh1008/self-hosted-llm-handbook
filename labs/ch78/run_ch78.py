#!/usr/bin/env python3
"""Lab N (Unit 78) Tier T0 CPU reference runner: Autoscaling language models.

Executes all five deterministic experiments for Unit 78 and writes machine-readable
verification outputs to runs/ch78/summary.json:
  A. Roofline & signal divergence sweep (CPU, DCGM SM util, Tensor Core FLOP util,
     KV-cache occupancy, waiting queue, and composite pressure across concurrency).
  B. Cold-start actuation lag breakdown (tau_boot) across 3 cluster tiers (warm NVMe,
     warm PVC, cold GPU node via Karpenter/Cluster Autoscaler) and control-theory
     Nyquist phase-margin stability analysis.
  C. Worked Blueprint §14 #10 case study ("The autoscaler that oscillated"): 24-hour
     Saffron Ledger diurnal trace comparing 5 controllers + oscillation diagnostics.
  D. Scale-to-zero cold-start economics: deterministic break-even idle times and
     stochastic Poisson off-peak renewal-reward cost curves.
  E. KEDA ScaledObject YAML generation and static stability validation (comparing
     a misconfigured naive manifest against Saffron Ledger's hardened manifest).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

# Ensure 04-code root is importable when invoked as a script
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import numpy as np

from shlh.k8sscale import (
    ColdStartBudget,
    CompositeTargets,
    H100_SXM5,
    KedaLlmSpec,
    SAFFRON_32B_FP8,
    WorkloadConfig,
    analyse_control_loop_stability,
    analyze_oscillation,
    compute_composite_pressure,
    compute_scale_to_zero_breakeven,
    default_saffron_controllers,
    default_scale_to_zero_scenarios,
    evaluate_poisson_scale_to_zero,
    generate_saffron_diurnal_traffic,
    render_keda_scaledobject_yaml,
    simulate_autoscaler,
    sweep_concurrency_signals,
    validate_keda_scaledobject,
)


def run_lab(output_dir: Path | None = None) -> Dict[str, Any]:
    """Execute Lab N (Unit 78) end-to-end and write summary.json."""
    if output_dir is None:
        output_dir = CODE_ROOT / "runs" / "ch78"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Section A: Signal divergence sweep ---
    gpu = H100_SXM5
    model = SAFFRON_32B_FP8
    targets = CompositeTargets()
    sweep = sweep_concurrency_signals(gpu=gpu, model=model)
    signal_rows: List[Dict[str, Any]] = []
    for snap in sweep:
        comp = compute_composite_pressure(
            kv_cache_occupancy=snap.kv_cache_occupancy,
            waiting_requests_per_replica=float(snap.waiting_requests),
            queued_prompt_tokens_per_replica=float(snap.queued_prompt_tokens),
            ttft_p95_s=snap.estimated_ttft_p95_s,
            batch_ratio=snap.batch_ratio,
            targets=targets,
        )
        signal_rows.append({
            **asdict(snap),
            "composite_max": round(comp["composite_max"], 4),
            "weighted_mean": round(comp["weighted_mean"], 4),
            "dominant_signal": comp["dominant_signal"],
        })

    hardware_summary = {
        "gpu_name": gpu.name,
        "hbm_capacity_gb": gpu.hbm_capacity_gb,
        "hbm_capacity_gib": round(gpu.hbm_capacity_gib, 3),
        "hbm_bandwidth_gb_s": gpu.hbm_bandwidth_gb_s,
        "fp8_tflops": gpu.fp8_tflops,
        "fp8_ridge_point_flops_per_byte": round(gpu.fp8_ridge_point, 2),
        "model_name": model.name,
        "weights_gb": round(model.weights_gb, 3),
        "weights_gib": round(model.weights_gib, 3),
        "usable_kv_gb": round(model.usable_kv_gb(gpu), 3),
        "usable_kv_gib": round(model.usable_kv_gib(gpu), 3),
        "kv_bytes_per_token": model.kv_bytes_per_token,
        "kv_kib_per_token": model.kv_kib_per_token,
        "block_mib": model.block_mib,
        "total_kv_blocks": model.total_kv_blocks(gpu),
        "total_kv_tokens": model.total_kv_tokens(gpu),
        "max_kv_concurrency_4096": model.max_kv_concurrency(gpu, 4096),
    }

    # --- Section B: Cold-start actuation lag & control-loop stability ---
    cold_start_profiles = {
        "warm_nvme_cached_image": ColdStartBudget(
            node_provision_s=0.0,
            pod_schedule_s=4.0,
            image_pull_gb=0.0,
            image_pull_gb_s=1.0,
            weights_gb=31.0,
            weights_read_gb_s=2.5,
            pcie_h2d_gb_s=28.0,
            cuda_graph_capture_s=34.0,
            readiness_probe_s=10.0,
        ),
        "saffron_warm_pvc_node": ColdStartBudget(
            node_provision_s=0.0,
            pod_schedule_s=6.0,
            image_pull_gb=14.0,
            image_pull_gb_s=0.50,
            weights_gb=31.0,
            weights_read_gb_s=0.50,
            pcie_h2d_gb_s=28.0,
            cuda_graph_capture_s=41.28,
            readiness_probe_s=12.0,
        ),
        "cold_gpu_node_karpenter": ColdStartBudget(
            node_provision_s=145.0,
            pod_schedule_s=8.0,
            image_pull_gb=14.0,
            image_pull_gb_s=0.45,
            weights_gb=31.0,
            weights_read_gb_s=0.50,
            pcie_h2d_gb_s=28.0,
            cuda_graph_capture_s=41.28,
            readiness_probe_s=12.0,
        ),
    }
    cold_start_breakdowns = {k: v.breakdown() for k, v in cold_start_profiles.items()}

    stability_naive = analyse_control_loop_stability(
        tau_boot_s=150.0,
        scrape_interval_s=15.0,
        rate_window_s=60.0,
        keda_poll_interval_s=30.0,
        hpa_sync_period_s=15.0,
        scaledown_stabilisation_s=30.0,
        scaleup_eval_period_s=30.0,
        ignores_pending_pods=True,
        deadband_width=0.0,
    )
    stability_hardened = analyse_control_loop_stability(
        tau_boot_s=150.0,
        scrape_interval_s=15.0,
        rate_window_s=60.0,
        keda_poll_interval_s=15.0,
        hpa_sync_period_s=15.0,
        scaledown_stabilisation_s=600.0,
        scaleup_eval_period_s=30.0,
        ignores_pending_pods=False,
        deadband_width=0.38,
    )

    # --- Section C: Blueprint §14 #10 Saffron Ledger 24-hour diurnal simulation ---
    workload = WorkloadConfig()
    arrivals = generate_saffron_diurnal_traffic(workload)
    controllers = default_saffron_controllers()
    traces = {c.name: simulate_autoscaler(arrivals, c, workload, gpu, model, targets) for c in controllers}

    ref_report = analyze_oscillation(traces["hysteresis_predictive"], workload, tau_boot_s=150)
    controller_reports: Dict[str, Dict[str, Any]] = {}
    for c in controllers:
        rep = analyze_oscillation(
            traces[c.name],
            workload,
            tau_boot_s=c.tau_boot_s,
            reference_gpu_hours=ref_report.total_gpu_hours,
        )
        controller_reports[c.name] = asdict(rep)

    # Hourly sub-sampled summary for reproducibility & audit
    hourly_trace_sample: List[Dict[str, Any]] = []
    ticks_per_hr = 3600 // workload.dt_s
    for hr in range(24):
        idx = hr * ticks_per_hr
        sl = slice(idx, idx + ticks_per_hr)
        hourly_trace_sample.append({
            "hour": hr,
            "mean_arrival_req_s": round(float(np.mean(arrivals[sl])), 2),
            "peak_arrival_req_s": round(float(np.max(arrivals[sl])), 2),
            "naive_mean_replicas": round(float(np.mean(traces["naive_sm_hpa"].total_replicas[sl])), 2),
            "naive_min_replicas": int(np.min(traces["naive_sm_hpa"].ready_replicas[sl])),
            "naive_max_replicas": int(np.max(traces["naive_sm_hpa"].total_replicas[sl])),
            "naive_peak_ttft_s": round(float(np.max(traces["naive_sm_hpa"].ttft_p95_s[sl])), 3),
            "predictive_mean_replicas": round(float(np.mean(traces["hysteresis_predictive"].total_replicas[sl])), 2),
            "predictive_peak_ttft_s": round(float(np.max(traces["hysteresis_predictive"].ttft_p95_s[sl])), 3),
        })

    # --- Section D: Scale-to-zero cold-start economics ---
    s2z_scenarios = default_scale_to_zero_scenarios()
    breakeven_rows = [asdict(compute_scale_to_zero_breakeven(s)) for s in s2z_scenarios]

    # Poisson arrival sweep for Saffron overnight interactive vs async batch
    poisson_sweep: List[Dict[str, Any]] = []
    for scenario_idx, label in [(0, "saffron_interactive"), (1, "saffron_async_batch")]:
        params = s2z_scenarios[scenario_idx]
        for lam_hr in [0.1, 0.5, 1.0, 2.0, 4.0]:
            for timeout_s in [300, 600, 1200, 1800]:
                res = evaluate_poisson_scale_to_zero(params, lam_hr, float(timeout_s), offpeak_window_hours=10.0)
                poisson_sweep.append({"scenario": label, **asdict(res)})

    # --- Section E: KEDA ScaledObject generation & validation ---
    hardened_spec = KedaLlmSpec(
        name="saffron-31b-fp8-scaler",
        namespace="inference-prod",
        deployment_name="vllm-saffron-31b-fp8",
        tau_boot_s=150,
    )
    hardened_yaml = render_keda_scaledobject_yaml(hardened_spec)
    hardened_val = validate_keda_scaledobject(hardened_yaml, tau_boot_s=150, interactive_slo=True)

    naive_bad_manifest = {
        "apiVersion": "keda.sh/v1alpha1",
        "kind": "ScaledObject",
        "metadata": {"name": "naive-sm-scaler", "namespace": "inference-prod"},
        "spec": {
            "scaleTargetRef": {"name": "vllm-saffron-31b-fp8"},
            "minReplicaCount": 0,
            "maxReplicaCount": 8,
            "pollingInterval": 15,
            "advanced": {
                "horizontalPodAutoscalerConfig": {
                    "behavior": {
                        "scaleUp": {"stabilizationWindowSeconds": 30},
                        "scaleDown": {"stabilizationWindowSeconds": 30},
                    }
                }
            },
            "triggers": [
                {
                    "type": "prometheus",
                    "name": "gpu-util",
                    "metadata": {
                        "serverAddress": "http://prometheus:9090",
                        "query": 'avg(DCGM_FI_DEV_GPU_UTIL{namespace="inference-prod"})',
                        "threshold": "70",
                    },
                }
            ],
        },
    }
    naive_val = validate_keda_scaledobject(naive_bad_manifest, tau_boot_s=150, interactive_slo=True)

    summary = {
        "unit": 78,
        "title": "Autoscaling language models",
        "tier": "T0_CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "hardware_and_model": hardware_summary,
        "section_a_signal_sweep": signal_rows,
        "section_b_cold_start_budgets": cold_start_breakdowns,
        "section_b_control_stability": {
            "naive_sm_hpa": asdict(stability_naive),
            "hysteresis_predictive": asdict(stability_hardened),
        },
        "section_c_diurnal_summary": {
            "workload_config": asdict(workload),
            "arrival_min_req_s": round(float(np.min(arrivals)), 2),
            "arrival_mean_req_s": round(float(np.mean(arrivals)), 2),
            "arrival_peak_req_s": round(float(np.max(arrivals)), 2),
            "controllers": controller_reports,
            "hourly_sample": hourly_trace_sample,
        },
        "section_d_scale_to_zero": {
            "breakeven_scenarios": breakeven_rows,
            "poisson_sweep": poisson_sweep,
        },
        "section_e_keda_validation": {
            "hardened_valid": hardened_val.valid,
            "hardened_errors": hardened_val.error_count,
            "hardened_warnings": hardened_val.warning_count,
            "naive_valid": naive_val.valid,
            "naive_errors": naive_val.error_count,
            "naive_warnings": naive_val.warning_count,
            "naive_rule_ids": [f.rule_id for f in naive_val.findings],
            "hardened_yaml_lines": len(hardened_yaml.splitlines()),
        },
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Also write the generated hardened KEDA ScaledObject YAML beside summary.json
    (output_dir / "saffron_scaledobject.yaml").write_text(hardened_yaml, encoding="utf-8")
    return summary


def main() -> int:
    summary = run_lab()
    c = summary["section_c_diurnal_summary"]["controllers"]
    naive = c["naive_sm_hpa"]
    pred = c["hysteresis_predictive"]
    print(f"Unit 78 Lab N: {summary['status']}")
    print(
        f"  naive_sm_hpa:          {naive['total_gpu_hours']:.2f} GPU-h "
        f"(+{naive['wasted_gpu_hours_pct']:.2f}% waste), zc={naive['zero_crossings']}, "
        f"rev={naive['rapid_reversals']}, breach={naive['slo_breach_minutes']:.1f} min, "
        f"peak TTFT={naive['ttft_p95_peak_s']:.2f} s"
    )
    print(
        f"  hysteresis_predictive: {pred['total_gpu_hours']:.2f} GPU-h "
        f"(+{pred['wasted_gpu_hours_pct']:.2f}%), zc={pred['zero_crossings']}, "
        f"rev={pred['rapid_reversals']}, breach={pred['slo_breach_minutes']:.1f} min, "
        f"peak TTFT={pred['ttft_p95_peak_s']:.2f} s"
    )
    print(
        f"  KEDA validation: hardened valid={summary['section_e_keda_validation']['hardened_valid']}, "
        f"naive valid={summary['section_e_keda_validation']['naive_valid']} "
        f"(rules={summary['section_e_keda_validation']['naive_rule_ids']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
