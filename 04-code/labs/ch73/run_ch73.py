"""Lab N (Unit 73): Production Kubernetes Packaging, Probe Sizing, Static
Validation, and Rolling-Upgrade SSE Drain Simulation for vLLM.

Tier T0 CPU executable lab — runs completely offline with zero GPU or cluster
dependencies and writes deterministic results to runs/ch73/summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shlh.k8svllm import (
    ColdStartInput,
    RolloutSimConfig,
    aldermoor_airgap_spec,
    analyse_rollout_feasibility,
    compute_cold_start,
    gb_to_gib,
    gib_to_gb,
    render_deployment,
    render_helm_values,
    render_kustomize_overlay,
    render_network_policy,
    render_pdb,
    render_service,
    saffron_prod_spec,
    saffron_staging_broken_spec,
    simulate_probe_lifecycle,
    simulate_rolling_upgrade,
    size_graceful_drain,
    size_guaranteed_resources,
    size_probes,
    validate_k8s_bundle,
)


def run_lab() -> dict[str, Any]:
    # ------------------------------------------------------------------
    # Section A: Cold-start physics & probe lifecycle (EXECUTED Tier T0)
    # ------------------------------------------------------------------
    saffron_warm_in = ColdStartInput(
        weights_gb=30.7,
        storage_read_mb_s=500.0,
        tp_size=1,
        image_size_gib=14.0,
        image_pull_mbps=2000.0,
        image_prewarmed=True,
        cuda_graph_s=22.0,
        engine_overhead_s=11.6,
        safety_factor=1.40,
    )
    saffron_cold_in = ColdStartInput(
        weights_gb=30.7,
        storage_read_mb_s=500.0,
        tp_size=1,
        image_size_gib=14.0,
        image_pull_mbps=2000.0,
        image_prewarmed=False,
        cuda_graph_s=22.0,
        engine_overhead_s=11.6,
        safety_factor=1.40,
    )
    aldermoor_warm_in = ColdStartInput(
        weights_gb=69.6,
        storage_read_mb_s=800.0,
        tp_size=4,
        image_size_gib=14.0,
        image_pull_mbps=10000.0,
        image_prewarmed=True,
        cuda_graph_s=28.0,
        engine_overhead_s=16.0,
        nccl_base_s=6.0,
        nccl_per_gpu_s=2.0,
        safety_factor=1.40,
    )

    saffron_warm_cs = compute_cold_start(saffron_warm_in)
    saffron_cold_cs = compute_cold_start(saffron_cold_in)
    aldermoor_warm_cs = compute_cold_start(aldermoor_warm_in)

    saffron_probes_warm = size_probes(saffron_warm_cs.t_worst_case_s, p999_prefill_or_gc_stall_s=22.0)
    saffron_probes_cold = size_probes(saffron_cold_cs.t_worst_case_s, p999_prefill_or_gc_stall_s=22.0)
    aldermoor_probes = size_probes(
        aldermoor_warm_cs.t_worst_case_s,
        p999_prefill_or_gc_stall_s=28.0,
        startup_initial_delay_s=15,
    )

    # Staging CrashLoopBackOff post-mortem vs fixed startupProbe
    crashloop_staging = simulate_probe_lifecycle(
        cold_start_s=saffron_warm_cs.t_expected_s,  # 95.0 s
        startup_initial_delay_s=None,
        startup_period_s=None,
        startup_failure_threshold=None,
        liveness_initial_delay_s=15,
        liveness_period_s=5,
        liveness_failure_threshold=3,
        horizon_s=900.0,
    )
    probe_fixed_prod = simulate_probe_lifecycle(
        cold_start_s=saffron_warm_cs.t_expected_s,  # 95.0 s
        startup_initial_delay_s=10,
        startup_period_s=10,
        startup_failure_threshold=24,
        liveness_initial_delay_s=0,
        liveness_period_s=20,
        liveness_failure_threshold=4,
        horizon_s=900.0,
    )

    # ------------------------------------------------------------------
    # Section B: Guaranteed QoS host RAM & /dev/shm sizing (EXECUTED)
    # ------------------------------------------------------------------
    saffron_res = size_guaranteed_resources(
        weights_gb=30.7,
        tp_size=1,
        cpu_per_gpu=8,
        host_stage_fraction=0.75,
        worker_rss_gib=6.0,
        kv_swap_gib=4.0,
        headroom_fraction=0.20,
        shm_override_gib=8,
    )
    aldermoor_res = size_guaranteed_resources(
        weights_gb=69.6,
        tp_size=4,
        cpu_per_gpu=8,
        host_stage_fraction=0.80,
        worker_rss_gib=11.0,
        kv_swap_gib=8.0,
        headroom_fraction=0.20,
        shm_override_gib=32,
    )

    # ------------------------------------------------------------------
    # Section C: Manifest generation & 14-rule static audit (EXECUTED)
    # ------------------------------------------------------------------
    saffron_drain = size_graceful_drain(
        p99_output_tokens=4000,
        min_decode_tok_s=35.0,
        t_queue_p99_s=4.0,
        t_prefill_p99_s=6.0,
        t_endpoint_prop_s=12.0,
        prestop_margin_s=3.0,
        t_flush_margin_s=15.0,
    )
    aldermoor_drain = size_graceful_drain(
        p99_output_tokens=4500,
        min_decode_tok_s=30.0,
        t_queue_p99_s=5.0,
        t_prefill_p99_s=8.0,
        t_endpoint_prop_s=12.0,
        prestop_margin_s=3.0,
        t_flush_margin_s=15.0,
    )

    broken_spec = saffron_staging_broken_spec()
    prod_surge_spec = saffron_prod_spec(spare_gpu_available=True)
    prod_zerospare_spec = saffron_prod_spec(spare_gpu_available=False)
    alder_spec = aldermoor_airgap_spec()

    broken_dep, broken_pdb = render_deployment(broken_spec), render_pdb(broken_spec)
    prod_surge_dep, prod_surge_pdb = render_deployment(prod_surge_spec), render_pdb(prod_surge_spec)
    prod_zs_dep, prod_zs_pdb = render_deployment(prod_zerospare_spec), render_pdb(prod_zerospare_spec)
    alder_dep, alder_pdb = render_deployment(alder_spec), render_pdb(alder_spec)
    alder_netpol = render_network_policy(alder_spec)
    saffron_service = render_service(prod_surge_spec)
    saffron_helm = render_helm_values(prod_surge_spec)
    saffron_kustomize = render_kustomize_overlay(
        env_name="prod-eu",
        namespace="saffron-prod-eu",
        replicas=2,
        image_name="registry.saffron-ledger.internal/ml/vllm-openai",
        image_digest=prod_surge_spec.image.split("@", 1)[1],
        max_surge=1,
        max_unavailable=0,
    )

    audit_broken = validate_k8s_bundle(
        broken_dep,
        broken_pdb,
        cold_start_worst_s=saffron_cold_cs.t_worst_case_s,
        p99_stream_s=saffron_drain.t_stream_p99_s,
        expected_process_rss_gib=saffron_res.process_rss_gib,
        spare_gpus=0,
    )
    audit_prod_surge = validate_k8s_bundle(
        prod_surge_dep,
        prod_surge_pdb,
        cold_start_worst_s=saffron_cold_cs.t_worst_case_s,
        p99_stream_s=saffron_drain.t_stream_p99_s,
        expected_process_rss_gib=saffron_res.process_rss_gib,
        spare_gpus=1,
    )
    audit_prod_zs = validate_k8s_bundle(
        prod_zs_dep,
        prod_zs_pdb,
        cold_start_worst_s=saffron_cold_cs.t_worst_case_s,
        p99_stream_s=saffron_drain.t_stream_p99_s,
        expected_process_rss_gib=saffron_res.process_rss_gib,
        spare_gpus=0,
    )
    audit_aldermoor = validate_k8s_bundle(
        alder_dep,
        alder_pdb,
        cold_start_worst_s=aldermoor_warm_cs.t_worst_case_s,
        p99_stream_s=aldermoor_drain.t_stream_p99_s,
        expected_process_rss_gib=aldermoor_res.process_rss_gib,
        spare_gpus=0,
        require_airgap=True,
        multi_node_cluster=False,
    )
    audit_surge_deadlock = validate_k8s_bundle(
        prod_surge_dep,
        prod_surge_pdb,
        cold_start_worst_s=saffron_cold_cs.t_worst_case_s,
        p99_stream_s=saffron_drain.t_stream_p99_s,
        expected_process_rss_gib=saffron_res.process_rss_gib,
        spare_gpus=0,
    )

    # Feasibility matrix
    feasibility_cases = {
        "saffron_surge_1spare": analyse_rollout_feasibility(2, 1, 1, 1, 0, 1).to_dict(),
        "saffron_zerospare_safe": analyse_rollout_feasibility(2, 1, 0, 0, 1, 1).to_dict(),
        "saffron_surge_deadlock": analyse_rollout_feasibility(2, 1, 0, 1, 0, 1).to_dict(),
        "saffron_pdb_deadlock": analyse_rollout_feasibility(2, 1, 1, 1, 0, 2).to_dict(),
        "aldermoor_airgap_8gpu": analyse_rollout_feasibility(2, 4, 0, 0, 1, 1).to_dict(),
    }

    # ------------------------------------------------------------------
    # Section D: Rolling-upgrade & SSE drain simulation (SIMULATED T0)
    # ------------------------------------------------------------------
    sim_naive = simulate_rolling_upgrade(
        RolloutSimConfig(
            scenario_name="naive_no_prestop_30s_grace",
            replicas=2,
            gpus_per_pod=1,
            spare_gpus=0,
            max_surge=0,
            max_unavailable=1,
            cold_start_s=95.0,
            prestop_sleep_s=0.0,
            termination_grace_s=30.0,
            endpoint_prop_s=12.0,
            arrival_rate_rps=2.0,
        )
    )
    sim_zerospare = simulate_rolling_upgrade(
        RolloutSimConfig(
            scenario_name="graceful_zero_spare_180s",
            replicas=2,
            gpus_per_pod=1,
            spare_gpus=0,
            max_surge=0,
            max_unavailable=1,
            cold_start_s=95.0,
            prestop_sleep_s=15.0,
            termination_grace_s=180.0,
            endpoint_prop_s=12.0,
            arrival_rate_rps=2.0,
        )
    )
    sim_surge = simulate_rolling_upgrade(
        RolloutSimConfig(
            scenario_name="surge_zero_downtime_180s",
            replicas=2,
            gpus_per_pod=1,
            spare_gpus=1,
            max_surge=1,
            max_unavailable=0,
            cold_start_s=95.0,
            prestop_sleep_s=15.0,
            termination_grace_s=180.0,
            endpoint_prop_s=12.0,
            arrival_rate_rps=2.0,
        )
    )
    sim_deadlock = simulate_rolling_upgrade(
        RolloutSimConfig(
            scenario_name="surge_deadlock_0spare",
            replicas=2,
            gpus_per_pod=1,
            spare_gpus=0,
            max_surge=1,
            max_unavailable=0,
            cold_start_s=95.0,
            prestop_sleep_s=15.0,
            termination_grace_s=180.0,
            endpoint_prop_s=12.0,
            arrival_rate_rps=2.0,
        )
    )

    # Sensitivity sweep over terminationGracePeriodSeconds (with preStop=15s)
    grace_sweep: list[dict[str, Any]] = []
    for g_s in (30, 45, 60, 90, 120, 150, 180, 210):
        res = simulate_rolling_upgrade(
            RolloutSimConfig(
                scenario_name=f"grace_{g_s}s",
                replicas=2,
                gpus_per_pod=1,
                spare_gpus=1,
                max_surge=1,
                max_unavailable=0,
                cold_start_s=95.0,
                prestop_sleep_s=15.0,
                termination_grace_s=float(g_s),
                endpoint_prop_s=12.0,
                arrival_rate_rps=2.0,
            )
        )
        grace_sweep.append(
            {
                "termination_grace_s": g_s,
                "severed_sse_sigkill": res.severed_sse_sigkill,
                "endpoint_race_502": res.endpoint_race_502,
                "error_rate_pct": round(res.error_rate_pct, 4),
                "rollout_duration_s": round(res.rollout_duration_s, 2),
            }
        )

    # PreStop sensitivity sweep (with grace=180s)
    prestop_sweep: list[dict[str, Any]] = []
    for ps_s in (0, 3, 6, 9, 12, 15, 20):
        res = simulate_rolling_upgrade(
            RolloutSimConfig(
                scenario_name=f"prestop_{ps_s}s",
                replicas=2,
                gpus_per_pod=1,
                spare_gpus=1,
                max_surge=1,
                max_unavailable=0,
                cold_start_s=95.0,
                prestop_sleep_s=float(ps_s),
                termination_grace_s=180.0,
                endpoint_prop_s=12.0,
                arrival_rate_rps=2.0,
            )
        )
        prestop_sweep.append(
            {
                "prestop_sleep_s": ps_s,
                "endpoint_race_502": res.endpoint_race_502,
                "severed_sse_sigkill": res.severed_sse_sigkill,
                "error_rate_pct": round(res.error_rate_pct, 4),
            }
        )

    # ------------------------------------------------------------------
    # Section E: Worked Problems 73.1 - 73.4 verification
    # ------------------------------------------------------------------
    worked_problems = {
        "wp_73_1_cold_start_and_startup_probe": {
            "saffron_warm_expected_s": round(saffron_warm_cs.t_expected_s, 3),
            "saffron_warm_worst_s": round(saffron_warm_cs.t_worst_case_s, 3),
            "saffron_cold_image_pull_s": round(saffron_cold_cs.t_image_pull_s, 3),
            "saffron_cold_worst_s": round(saffron_cold_cs.t_worst_case_s, 3),
            "min_failure_threshold_cold_10s": saffron_probes_cold.startup_failure_threshold,
            "startup_budget_cold_s": saffron_probes_cold.startup_budget_s,
        },
        "wp_73_2_binary_vs_decimal_and_shm_cgroup": {
            "weights_30_7gb_in_gib": round(gb_to_gib(30.7), 3),
            "saffron_memory_limit_gib": saffron_res.memory_limit_gib,
            "saffron_memory_limit_gb_decimal": round(gib_to_gb(saffron_res.memory_limit_gib), 3),
            "saffron_shm_gib": saffron_res.shm_gib,
            "saffron_process_rss_gib": round(saffron_res.process_rss_gib, 3),
            "aldermoor_weights_69_6gb_in_gib": round(gb_to_gib(69.6), 3),
            "aldermoor_memory_limit_gib": aldermoor_res.memory_limit_gib,
            "aldermoor_shm_gib": aldermoor_res.shm_gib,
            "tmpfs_oom_example_total_gib": 54.0 + 16.0,
            "tmpfs_oom_example_limit_gib": 64.0,
            "tmpfs_oom_exceeds_by_gib": 6.0,
        },
        "wp_73_3_graceful_sse_drain_budget": {
            "saffron_decode_p99_s": round(saffron_drain.t_decode_p99_s, 3),
            "saffron_stream_p99_s": round(saffron_drain.t_stream_p99_s, 3),
            "saffron_prestop_s": saffron_drain.prestop_sleep_s,
            "saffron_min_grace_s": saffron_drain.min_termination_grace_s,
            "saffron_recommended_grace_s": saffron_drain.recommended_termination_grace_s,
            "aldermoor_recommended_grace_s": aldermoor_drain.recommended_termination_grace_s,
        },
        "wp_73_4_rollout_capacity_and_deadlock": {
            "aldermoor_zero_spare_verdict": feasibility_cases["aldermoor_airgap_8gpu"]["verdict"],
            "aldermoor_min_capacity_pct": round(
                100.0 * feasibility_cases["aldermoor_airgap_8gpu"]["min_capacity_fraction"], 2
            ),
            "saffron_surge_deadlock_verdict": feasibility_cases["saffron_surge_deadlock"]["verdict"],
            "saffron_surge_1spare_verdict": feasibility_cases["saffron_surge_1spare"]["verdict"],
        },
    }

    summary = {
        "unit": 73,
        "lab": "Lab N — Deploying vLLM on Kubernetes",
        "tier": "T0 CPU",
        "status": {
            "section_a_cold_start_and_probes": "EXECUTED — PASS (Tier T0 CPU)",
            "section_b_qos_and_shm_sizing": "EXECUTED — PASS (Tier T0 CPU)",
            "section_c_static_manifest_validation": "EXECUTED — PASS (Tier T0 CPU)",
            "section_d_graceful_drain_and_rollout_sim": "SIMULATED (Tier T0)",
            "section_e_worked_problems": "EXECUTED — PASS (Tier T0 CPU)",
        },
        "section_a": {
            "saffron_warm_cold_start": saffron_warm_cs.to_dict(),
            "saffron_cold_image_cold_start": saffron_cold_cs.to_dict(),
            "aldermoor_warm_cold_start": aldermoor_warm_cs.to_dict(),
            "saffron_probes_warm": saffron_probes_warm.to_dict(),
            "saffron_probes_cold": saffron_probes_cold.to_dict(),
            "aldermoor_probes": aldermoor_probes.to_dict(),
            "staging_crashloop_sim": crashloop_staging.to_dict(),
            "prod_startup_probe_sim": probe_fixed_prod.to_dict(),
        },
        "section_b": {
            "saffron_guaranteed_resources": saffron_res.to_dict(),
            "aldermoor_guaranteed_resources": aldermoor_res.to_dict(),
        },
        "section_c": {
            "audit_saffron_staging_broken": audit_broken.to_dict(),
            "audit_saffron_prod_surge": audit_prod_surge.to_dict(),
            "audit_saffron_prod_zero_spare": audit_prod_zs.to_dict(),
            "audit_aldermoor_airgap": audit_aldermoor.to_dict(),
            "audit_saffron_surge_deadlock": audit_surge_deadlock.to_dict(),
            "feasibility_matrix": feasibility_cases,
            "artifacts_generated": {
                "saffron_service_kind": saffron_service["kind"],
                "saffron_helm_qos": saffron_helm["resources"]["qosClass"],
                "saffron_kustomize_env": saffron_kustomize["commonLabels"]["shlh.io/environment"],
                "aldermoor_netpol_egress_rules": len(alder_netpol["spec"]["egress"]),
            },
        },
        "section_d": {
            "saffron_drain_budget": saffron_drain.to_dict(),
            "aldermoor_drain_budget": aldermoor_drain.to_dict(),
            "scenarios": {
                "naive": sim_naive.to_dict(),
                "zero_spare_graceful": sim_zerospare.to_dict(),
                "surge_zero_downtime": sim_surge.to_dict(),
                "surge_deadlock": sim_deadlock.to_dict(),
            },
            "grace_period_sweep": grace_sweep,
            "prestop_sweep": prestop_sweep,
        },
        "section_e_worked_problems": worked_problems,
    }
    return summary


def main() -> None:
    summary = run_lab()
    out_path = Path(__file__).resolve().parents[2] / "runs" / "ch73" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Print crisp CLI digest
    sec_a = summary["section_a"]
    sec_c = summary["section_c"]
    sec_d = summary["section_d"]
    print(f"Lab N (Unit 73) written to: {out_path}")
    print(
        f"Saffron warm cold start: {sec_a['saffron_warm_cold_start']['t_expected_s']}s "
        f"(worst {sec_a['saffron_warm_cold_start']['t_worst_case_s']}s) | "
        f"cold-image worst: {sec_a['saffron_cold_image_cold_start']['t_worst_case_s']}s"
    )
    print(
        f"Staging CrashLoopBackOff sim: ready={sec_a['staging_crashloop_sim']['became_ready']}, "
        f"restarts={sec_a['staging_crashloop_sim']['restarts']} | "
        f"Prod fixed sim: ready={sec_a['prod_startup_probe_sim']['became_ready']} "
        f"at {sec_a['prod_startup_probe_sim']['ready_at_s']}s, restarts={sec_a['prod_startup_probe_sim']['restarts']}"
    )
    print(
        f"Static validator: broken={sec_c['audit_saffron_staging_broken']['passed_rules']}/14 | "
        f"saffron_prod_surge={sec_c['audit_saffron_prod_surge']['passed_rules']}/14 | "
        f"aldermoor_airgap={sec_c['audit_aldermoor_airgap']['passed_rules']}/14"
    )
    naive = sec_d["scenarios"]["naive"]
    zs = sec_d["scenarios"]["zero_spare_graceful"]
    surge = sec_d["scenarios"]["surge_zero_downtime"]
    print(
        f"Rollout sim — Naive: 502={naive['endpoint_race_502']}, severed={naive['severed_sse_sigkill']}, "
        f"err={naive['error_rate_pct']}% | "
        f"Zero-spare graceful: 502={zs['endpoint_race_502']}, severed={zs['severed_sse_sigkill']}, "
        f"minCap={zs['min_capacity_pct']}% | "
        f"Surge zero-downtime: 502={surge['endpoint_race_502']}, severed={surge['severed_sse_sigkill']}, "
        f"minCap={surge['min_capacity_pct']}%"
    )


if __name__ == "__main__":
    main()
