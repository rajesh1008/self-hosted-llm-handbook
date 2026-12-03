"""Rigorous test suite for Unit 78 (Autoscaling language models) — shlh.k8sscale & Lab N."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from shlh.k8sscale import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    ColdStartBudget,
    CompositeTargets,
    ControllerConfig,
    H100_SXM5,
    KedaLlmSpec,
    SAFFRON_32B_FP8,
    ScaleToZeroParams,
    WorkloadConfig,
    analyse_control_loop_stability,
    analyze_oscillation,
    build_keda_scaledobject_dict,
    compute_composite_pressure,
    compute_scale_to_zero_breakeven,
    default_saffron_controllers,
    default_scale_to_zero_scenarios,
    evaluate_poisson_scale_to_zero,
    evaluate_signals_at_state,
    generate_saffron_diurnal_traffic,
    render_keda_scaledobject_yaml,
    simulate_autoscaler,
    sweep_concurrency_signals,
    validate_keda_scaledobject,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Hardware, decimal GB vs binary GiB, and KV-cache geometry
# ---------------------------------------------------------------------------

def test_decimal_gb_vs_binary_gib_conversions() -> None:
    """Verify exact decimal GB vs binary GiB unit conversions on H100 and 31B FP8 weights."""
    assert math.isclose(H100_SXM5.hbm_capacity_gib, 80.0 * BYTES_PER_GB / BYTES_PER_GIB, rel_tol=1e-9)
    assert math.isclose(SAFFRON_32B_FP8.weights_gb, 31.0, rel_tol=1e-9)
    assert math.isclose(SAFFRON_32B_FP8.weights_gib, 31.0 * BYTES_PER_GB / BYTES_PER_GIB, rel_tol=1e-9)
    # 2 * 64 layers * 8 KV heads * 128 head_dim * 2 bytes = 262,144 B = 256 KiB/token
    assert SAFFRON_32B_FP8.kv_bytes_per_token == 262_144
    assert math.isclose(SAFFRON_32B_FP8.kv_kib_per_token, 256.0, rel_tol=1e-9)
    assert math.isclose(SAFFRON_32B_FP8.block_mib, 4.0, rel_tol=1e-9)
    assert SAFFRON_32B_FP8.max_kv_concurrency(H100_SXM5, 4096) == 38


def test_h100_fp8_ridge_point_and_low_batch_signal_pathology() -> None:
    """Prove low-concurrency decode triggers false-positive DCGM GPU util (>70%) at <1% FLOP util."""
    assert math.isclose(H100_SXM5.fp8_ridge_point, 1979e12 / 3350e9, rel_tol=1e-6)
    snap_b1 = evaluate_signals_at_state(batch_size=1, mean_seq_tokens=4096, waiting_requests=0)
    assert snap_b1.decode_arithmetic_intensity < 3.0
    assert snap_b1.tensor_flop_util < 0.01          # < 1% Tensor Core FLOP util
    assert snap_b1.dcgm_gpu_util > 0.78             # > 78% DCGM warp-active GPU util!
    assert snap_b1.kv_cache_occupancy < 0.05        # < 5% KV occupancy
    assert snap_b1.cpu_util < 0.15


def test_kv_saturated_queue_pathology_vs_composite_signal() -> None:
    """Verify saturated KV + waiting queue explodes TTFT & composite pressure while CPU/FLOP stay low."""
    snap_sat = evaluate_signals_at_state(batch_size=38, mean_seq_tokens=4096, waiting_requests=25)
    assert snap_sat.kv_cache_occupancy > 0.95
    assert snap_sat.tensor_flop_util < 0.06         # Still decode-bandwidth-bound (<6% FP8 FLOPs)
    assert snap_sat.cpu_util < 0.30                 # CPU remains low
    assert snap_sat.estimated_ttft_p95_s > 7.0      # Tail TTFT severely breached
    # Preemption/scheduler stall depresses DCGM GPU util below B=32 warm peak
    snap_b32 = evaluate_signals_at_state(batch_size=32, mean_seq_tokens=4096, waiting_requests=0)
    assert snap_sat.dcgm_gpu_util < snap_b32.dcgm_gpu_util

    comp = compute_composite_pressure(
        kv_cache_occupancy=snap_sat.kv_cache_occupancy,
        waiting_requests_per_replica=float(snap_sat.waiting_requests),
        queued_prompt_tokens_per_replica=float(snap_sat.queued_prompt_tokens),
        ttft_p95_s=snap_sat.estimated_ttft_p95_s,
        batch_ratio=snap_sat.batch_ratio,
    )
    assert comp["composite_max"] > 5.0
    # Max-of-ratios never dilutes an acute bottleneck like weighted mean does
    assert comp["composite_max"] > comp["weighted_mean"]


def test_evaluate_signals_boundary_and_validation_errors() -> None:
    """Zero batch returns idle state cleanly; negative inputs raise ValueError."""
    idle = evaluate_signals_at_state(batch_size=0, mean_seq_tokens=4096, waiting_requests=0)
    assert idle.dcgm_gpu_util == 0.0
    assert idle.kv_cache_occupancy == 0.0
    assert idle.total_decode_tok_s == 0.0
    with pytest.raises(ValueError):
        evaluate_signals_at_state(batch_size=-1)
    with pytest.raises(ValueError):
        evaluate_signals_at_state(batch_size=1, mean_seq_tokens=0)
    with pytest.raises(ValueError):
        evaluate_signals_at_state(batch_size=1, waiting_requests=-3)


def test_concurrency_sweep_monotonic_kv_and_throughput() -> None:
    """KV occupancy rises monotonically up to saturation across the default sweep."""
    sweep = sweep_concurrency_signals()
    assert len(sweep) == 11
    kvs = [s.kv_cache_occupancy for s in sweep]
    assert kvs == sorted(kvs)
    assert kvs[-1] > 0.98


# ---------------------------------------------------------------------------
# 2. Cold-start lag budget & control-theory Nyquist stability
# ---------------------------------------------------------------------------

def test_cold_start_budget_exact_arithmetic() -> None:
    """Verify tau_boot decomposition for Saffron warm PVC node equals 150.0 s."""
    budget = ColdStartBudget(
        node_provision_s=0.0,
        pod_schedule_s=6.0,
        image_pull_gb=14.0,
        image_pull_gb_s=0.50,
        weights_gb=31.0,
        weights_read_gb_s=0.50,
        pcie_h2d_gb_s=28.0,
        cuda_graph_capture_s=41.28,
        readiness_probe_s=12.0,
    )
    assert math.isclose(budget.image_pull_s, 28.0, rel_tol=1e-9)
    expected_w = 31.0 / 0.50 + 0.65 * (31.0 / 28.0)
    assert math.isclose(budget.weights_load_s, expected_w, rel_tol=1e-9)
    assert math.isclose(budget.tau_boot_s, 150.0, abs_tol=0.02)


def test_control_loop_stability_naive_unstable_vs_hardened_stable() -> None:
    """Naive delayed loop violates K*tau_eff < pi/2; pending-aware deadband loop passes."""
    naive = analyse_control_loop_stability(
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
    hardened = analyse_control_loop_stability(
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
    assert naive.delay_gain_product > math.pi / 2.0
    assert naive.phase_margin_deg < 0.0
    assert not naive.is_stable

    assert hardened.delay_gain_product < math.pi / 2.0
    assert hardened.phase_margin_deg > 45.0
    assert hardened.is_stable
    assert hardened.recommended_min_scaledown_window_s >= 600


def test_control_loop_invalid_timing_raises() -> None:
    with pytest.raises(ValueError):
        analyse_control_loop_stability(tau_boot_s=-10.0)
    with pytest.raises(ValueError):
        analyse_control_loop_stability(tau_boot_s=120.0, scaleup_eval_period_s=0.0)


# ---------------------------------------------------------------------------
# 3. Discrete-time simulator & Blueprint §14 #10 oscillation case study
# ---------------------------------------------------------------------------

def test_diurnal_traffic_is_deterministic_and_peaked() -> None:
    """Traffic generator is deterministic for fixed seed and peaks during EU-overlap hours."""
    w = WorkloadConfig()
    a1 = generate_saffron_diurnal_traffic(w)
    a2 = generate_saffron_diurnal_traffic(w)
    assert np.array_equal(a1, a2)
    assert len(a1) == w.num_steps == 2880
    assert float(np.min(a1)) >= 0.8
    assert float(np.max(a1)) > 16.0
    peak_hr = float(np.argmax(a1)) * (w.dt_s / 3600.0)
    assert 14.0 <= peak_hr <= 17.5


def test_blueprint_14_10_naive_oscillates_and_wastes_38pct_gpu_hours() -> None:
    """Reproduce Blueprint §14 #10: naive HPA oscillates 2..8, wastes ~38% GPU-h, breaches SLO."""
    w = WorkloadConfig()
    arr = generate_saffron_diurnal_traffic(w)
    ctrls = {c.name: c for c in default_saffron_controllers()}

    tr_naive = simulate_autoscaler(arr, ctrls["naive_sm_hpa"], w)
    tr_pred = simulate_autoscaler(arr, ctrls["hysteresis_predictive"], w)

    rep_pred = analyze_oscillation(tr_pred, w, tau_boot_s=150)
    rep_naive = analyze_oscillation(tr_naive, w, tau_boot_s=150, reference_gpu_hours=rep_pred.total_gpu_hours)

    assert rep_naive.min_replicas_observed == 2
    assert rep_naive.max_replicas_observed == 8
    assert 35.0 <= rep_naive.wasted_gpu_hours_pct <= 42.0
    assert rep_naive.zero_crossings > 100
    assert rep_naive.rapid_reversals > 100
    assert rep_naive.slo_breach_minutes > 0.0
    assert rep_naive.ttft_p95_peak_s > w.ttft_slo_s

    # Hardened predictive controller eliminates rapid reversals and SLO breaches
    assert rep_pred.rapid_reversals == 0
    assert rep_pred.slo_breach_minutes == 0.0
    assert rep_pred.slo_compliance_pct == 100.0
    assert rep_pred.booting_gpu_hours < 1.0


def test_composite_reactive_proves_metric_alone_is_insufficient() -> None:
    """Composite metric without hysteresis/stabilisation still oscillates and breaches TTFT."""
    w = WorkloadConfig()
    arr = generate_saffron_diurnal_traffic(w)
    ctrls = {c.name: c for c in default_saffron_controllers()}
    tr_comp = simulate_autoscaler(arr, ctrls["composite_reactive"], w)
    rep_comp = analyze_oscillation(tr_comp, w, tau_boot_s=150)
    assert rep_comp.rapid_reversals > 100
    assert rep_comp.slo_breach_minutes > 20.0


def test_predictive_prewarming_eliminates_hysteresis_ramp_breach() -> None:
    """Diurnal pre-warming removes the sharp 08:30 ramp breach at negligible GPU-hour cost."""
    w = WorkloadConfig()
    arr = generate_saffron_diurnal_traffic(w)
    ctrls = {c.name: c for c in default_saffron_controllers()}
    rep_asym = analyze_oscillation(simulate_autoscaler(arr, ctrls["hysteresis_asymmetric"], w), w)
    rep_pred = analyze_oscillation(simulate_autoscaler(arr, ctrls["hysteresis_predictive"], w), w)

    assert rep_asym.rapid_reversals == 0
    assert rep_asym.slo_breach_minutes > 0.0
    assert rep_pred.slo_breach_minutes == 0.0
    # Marginal GPU-hour cost of pre-warming is < 1% of daily fleet spend
    assert abs(rep_pred.total_gpu_hours - rep_asym.total_gpu_hours) < 1.0


def test_static_peak_has_zero_oscillation_and_exact_gpu_hours() -> None:
    """Static 8-replica cluster bills exactly 8 * 24 = 192.0 GPU-hours with zero reversals."""
    w = WorkloadConfig()
    arr = generate_saffron_diurnal_traffic(w)
    ctrls = {c.name: c for c in default_saffron_controllers()}
    rep_static = analyze_oscillation(simulate_autoscaler(arr, ctrls["static_peak"], w), w)
    assert math.isclose(rep_static.total_gpu_hours, 192.0, abs_tol=1e-6)
    assert rep_static.booting_gpu_hours == 0.0
    assert rep_static.zero_crossings == 0
    assert rep_static.total_variation == 0


def test_replica_bounds_strictly_respected() -> None:
    """Every controller strictly respects [min_replicas, max_replicas] at every tick."""
    w = WorkloadConfig()
    arr = generate_saffron_diurnal_traffic(w)
    for c in default_saffron_controllers():
        tr = simulate_autoscaler(arr, c, w)
        assert int(np.min(tr.total_replicas)) >= c.min_replicas
        assert int(np.max(tr.total_replicas)) <= c.max_replicas
        assert np.all(tr.total_replicas == tr.ready_replicas + tr.booting_replicas)


# ---------------------------------------------------------------------------
# 4. Scale-to-zero cold-start economics
# ---------------------------------------------------------------------------

def test_scale_to_zero_breakeven_closed_form() -> None:
    """Check closed-form t_idle* = tau_boot + 3600 * c_penalty / c_gpu when c_snap = 0."""
    p = ScaleToZeroParams(
        name="cloud-test",
        gpu_hourly_cost_usd=3.60,
        gpu_idle_power_w=70.0,
        gpu_active_power_w=450.0,
        electricity_usd_per_kwh=0.15,
        tau_boot_s=120.0,
        cold_start_sla_penalty_usd=0.90,
        warm_snapshot_usd_per_hr=0.0,
    )
    res = compute_scale_to_zero_breakeven(p)
    # 120 + 3600 * 0.90 / 3.60 = 120 + 900 = 1020 s = 17.0 min
    assert math.isclose(res.break_even_idle_s, 1020.0, abs_tol=0.1)
    assert math.isclose(res.break_even_idle_min, 17.0, abs_tol=0.01)
    assert res.scale_to_zero_viable


def test_sunk_capex_aldermoor_scale_to_zero_not_viable() -> None:
    """On Aldermoor's sunk-CapEx air-gapped node, scale-to-zero break-even exceeds 5 days."""
    scenarios = default_scale_to_zero_scenarios()
    aldermoor = compute_scale_to_zero_breakeven(scenarios[3])
    assert not aldermoor.scale_to_zero_viable
    assert aldermoor.break_even_idle_min > 7000.0  # > 116 hours


def test_scale_to_zero_nonpositive_saving_returns_inf() -> None:
    """If warm snapshot fee >= warm GPU hourly rate, break-even is infinite and non-viable."""
    p = ScaleToZeroParams(
        name="bad-snap",
        gpu_hourly_cost_usd=2.0,
        gpu_idle_power_w=70.0,
        gpu_active_power_w=400.0,
        electricity_usd_per_kwh=0.15,
        tau_boot_s=120.0,
        cold_start_sla_penalty_usd=0.0,
        warm_snapshot_usd_per_hr=2.5,
    )
    res = compute_scale_to_zero_breakeven(p)
    assert math.isinf(res.break_even_idle_s)
    assert not res.scale_to_zero_viable


def test_poisson_renewal_reward_identities() -> None:
    """Verify P_cold = exp(-lambda*T), warm_frac + zero_frac == 1, and zero-arrival boundary."""
    p = default_scale_to_zero_scenarios()[1]  # async batch, zero SLA penalty
    res = evaluate_poisson_scale_to_zero(p, arrival_rate_per_hr=1.0, idle_timeout_s=900.0, offpeak_window_hours=10.0)
    expected_p_cold = math.exp(-(1.0 / 3600.0) * 900.0)
    assert math.isclose(res.cold_start_prob, expected_p_cold, abs_tol=1e-4)
    assert math.isclose(res.warm_fraction + res.zero_fraction, 1.0, abs_tol=1e-4)
    assert res.net_savings_usd > 0.0

    zero_arr = evaluate_poisson_scale_to_zero(p, arrival_rate_per_hr=0.0, idle_timeout_s=600.0, offpeak_window_hours=10.0)
    assert zero_arr.expected_cold_starts_per_window == 0.0
    assert zero_arr.net_savings_pct > 90.0

    with pytest.raises(ValueError):
        evaluate_poisson_scale_to_zero(p, arrival_rate_per_hr=-1.0, idle_timeout_s=600.0)


# ---------------------------------------------------------------------------
# 5. KEDA ScaledObject YAML generator & static validator
# ---------------------------------------------------------------------------

def test_hardened_keda_yaml_roundtrip_and_passes_validation() -> None:
    """Generated Saffron KEDA ScaledObject parses cleanly as YAML and passes all rules."""
    spec = KedaLlmSpec(
        name="saffron-31b-fp8-scaler",
        namespace="inference-prod",
        deployment_name="vllm-saffron-31b-fp8",
        tau_boot_s=150,
    )
    yaml_text = render_keda_scaledobject_yaml(spec)
    parsed = yaml.safe_load(yaml_text)
    assert parsed["kind"] == "ScaledObject"
    assert len(parsed["spec"]["triggers"]) == 5  # 3 Prometheus + 2 cron

    report = validate_keda_scaledobject(yaml_text, tau_boot_s=150, interactive_slo=True)
    assert report.valid
    assert report.error_count == 0
    assert report.warning_count == 0


def test_keda_validator_catches_naive_gpu_util_and_short_window() -> None:
    """Validator flags raw DCGM_FI_DEV_GPU_UTIL, minReplicaCount=0, short scaleDown, and missing fallback."""
    bad = {
        "apiVersion": "keda.sh/v1alpha1",
        "kind": "ScaledObject",
        "metadata": {"name": "bad-scaler"},
        "spec": {
            "scaleTargetRef": {"name": "vllm"},
            "minReplicaCount": 0,
            "maxReplicaCount": 32,
            "advanced": {
                "horizontalPodAutoscalerConfig": {
                    "behavior": {
                        "scaleUp": {"stabilizationWindowSeconds": 30},
                        "scaleDown": {"stabilizationWindowSeconds": 45},
                    }
                }
            },
            "triggers": [
                {
                    "type": "prometheus",
                    "name": "bad-gpu",
                    "metadata": {"query": "avg(DCGM_FI_DEV_GPU_UTIL)", "threshold": "70"},
                },
                {"type": "cpu", "metadata": {"value": "70"}},
            ],
        },
    }
    report = validate_keda_scaledobject(bad, tau_boot_s=150, interactive_slo=True, max_cluster_gpus=16)
    rule_ids = {f.rule_id for f in report.findings}
    assert not report.valid
    assert {"KEDA-002", "KEDA-003", "KEDA-004", "KEDA-007", "KEDA-008", "KEDA-009", "KEDA-010"}.issubset(rule_ids)


def test_keda_validator_rejects_malformed_document() -> None:
    report = validate_keda_scaledobject("not_a_mapping", tau_boot_s=150)
    assert not report.valid
    assert report.findings[0].rule_id == "KEDA-001"


# ---------------------------------------------------------------------------
# 6. End-to-end Lab N runner & summary.json schema verification
# ---------------------------------------------------------------------------

def test_lab_runner_cli_produces_valid_summary_json() -> None:
    """Running labs/ch78/run_ch78.py exits 0 and writes complete deterministic summary.json."""
    script = CODE_ROOT / "labs" / "ch78" / "run_ch78.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout

    summary_path = CODE_ROOT / "runs" / "ch78" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 78
    assert data["tier"] == "T0_CPU"
    for key in (
        "hardware_and_model",
        "section_a_signal_sweep",
        "section_b_cold_start_budgets",
        "section_b_control_stability",
        "section_c_diurnal_summary",
        "section_d_scale_to_zero",
        "section_e_keda_validation",
    ):
        assert key in data

    assert data["section_e_keda_validation"]["hardened_valid"] is True
    assert data["section_e_keda_validation"]["naive_valid"] is False
    naive_c = data["section_c_diurnal_summary"]["controllers"]["naive_sm_hpa"]
    pred_c = data["section_c_diurnal_summary"]["controllers"]["hysteresis_predictive"]
    assert 35.0 <= naive_c["wasted_gpu_hours_pct"] <= 42.0
    assert pred_c["slo_breach_minutes"] == 0.0
