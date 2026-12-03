"""Comprehensive test suite for Unit 75 (Gateway API Inference Extension).

Covers analytical formulas, decimal GB vs binary GiB conversions, EPP composite
scoring, criticality-aware load shedding, discrete-event simulation invariants,
stale-scrape thundering-herd mitigation, GAIE YAML generation & static linting,
and end-to-end lab summary schema verification.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from shlh.gaie import (
    CriticalityTier,
    EPPConfig,
    InferenceRequest,
    ObjectiveSpec,
    PodTelemetry,
    PoolManifestSpec,
    ReplicaSpec,
    compute_composite_score,
    effective_cluster_kv_capacity,
    generate_saffron_workload,
    heterogeneous_work_ratio,
    is_pod_saturated_for_tier,
    kv_memory_bytes,
    lint_gaie_yaml,
    multi_turn_unique_replicas_visited,
    random_routing_prefix_hit_prob,
    render_gaie_yaml,
    score_candidates,
    simulate_cluster,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Analytical formulas & unit distinctions (GB vs GiB)
# ---------------------------------------------------------------------------


def test_kv_memory_bytes_distinguishes_gb_and_gib() -> None:
    res = kv_memory_bytes(tokens=228_000, bytes_per_token=131_072)
    expected_bytes = 228_000 * 131_072
    assert res["bytes"] == expected_bytes
    assert math.isclose(res["gb_decimal"], expected_bytes / 1e9, rel_tol=1e-9)
    assert math.isclose(res["gib_binary"], expected_bytes / float(1024 ** 3), rel_tol=1e-9)
    # 1 GiB = 1.073741824 GB, so decimal GB is strictly larger than binary GiB
    assert res["gb_decimal"] > res["gib_binary"]
    assert math.isclose(res["gb_decimal"] / res["gib_binary"], 1.073741824, rel_tol=1e-9)


def test_kv_memory_bytes_rejects_negative_inputs() -> None:
    with pytest.raises(ValueError):
        kv_memory_bytes(-1, 131_072)
    with pytest.raises(ValueError):
        kv_memory_bytes(100, -8)


def test_random_routing_prefix_hit_prob_decay() -> None:
    assert math.isclose(random_routing_prefix_hit_prob(1, 1.0), 1.0)
    assert math.isclose(random_routing_prefix_hit_prob(4, 1.0), 0.25)
    assert math.isclose(random_routing_prefix_hit_prob(4, 0.85), 0.2125)
    assert math.isclose(random_routing_prefix_hit_prob(8, 1.0), 0.125)
    with pytest.raises(ValueError):
        random_routing_prefix_hit_prob(0, 1.0)
    with pytest.raises(ValueError):
        random_routing_prefix_hit_prob(4, 1.2)


def test_multi_turn_duplication_and_effective_kv_capacity() -> None:
    # Single replica has duplication factor 1.0 regardless of turns
    assert math.isclose(multi_turn_unique_replicas_visited(12, 1), 1.0)
    # 4 replicas over 12 turns: 4 * (1 - (3/4)^12) = 3.87329...
    d4 = multi_turn_unique_replicas_visited(12, 4)
    assert math.isclose(d4, 4.0 * (1.0 - 0.75 ** 12), rel_tol=1e-9)
    eff = effective_cluster_kv_capacity(4, 228_000, d4)
    # Effective unique capacity collapses near a single replica's 228k tokens
    assert 228_000 < eff < 240_000


def test_heterogeneous_work_ratio_exceeds_100x_with_attention() -> None:
    res = heterogeneous_work_ratio(
        short_prefill_tokens=250,
        long_prefill_tokens=25_000,
        prefill_tok_per_s=22_000.0,
        quadratic_coeff_s_per_tok2=4.0e-10,
    )
    assert math.isclose(res["token_ratio"], 100.0)
    # Quadratic attention term pushes compute time ratio above 100x
    assert res["work_time_ratio"] > 120.0
    assert res["long_prefill_ms"] > 1_300.0
    assert res["short_prefill_ms"] < 15.0


# ---------------------------------------------------------------------------
# 2. EPP Configuration, Composite Scoring & Shedding Gate
# ---------------------------------------------------------------------------


def test_epp_config_validation_catches_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        EPPConfig(w_queue=-0.1).validate()
    with pytest.raises(ValueError):
        EPPConfig(w_queue=0.0, w_kv=0.0, w_prefix=0.0, w_lora=0.0).validate()
    with pytest.raises(ValueError):
        EPPConfig(kv_floor=0.8, kv_ceil=0.7).validate()
    with pytest.raises(ValueError):
        EPPConfig(queue_norm=0.0).validate()
    with pytest.raises(ValueError):
        EPPConfig(scrape_interval_ms=-10.0).validate()


def test_composite_score_matches_exact_hand_calculation() -> None:
    cfg = EPPConfig(w_queue=0.30, w_kv=0.22, w_prefix=0.44, w_lora=0.04, queue_norm=6.0, running_weight=0.25, kv_floor=0.0, kv_ceil=0.90)
    req = InferenceRequest(
        request_id="r1",
        arrival_time_s=0.0,
        workload="coding_assistant",
        session_id="s1",
        turn_index=7,
        criticality=CriticalityTier.CRITICAL,
        model_name="qwen3.6-35b-a3b",
        lora_adapter="saffron-code-lora",
        prefix_blocks=("b0", "b1"),
        prompt_tokens=16_384,
        output_tokens=280,
    )
    pod = PodTelemetry(
        pod_id="vllm-pod-0",
        queue_waiting=1,
        requests_running=8,
        kv_cache_usage_perc=0.58,
        warm_cache_usage_perc=0.0,
        active_loras=("saffron-code-lora",),
    )
    out = compute_composite_score(req, pod, prefix_hit_fraction=0.90, cfg=cfg)
    # eff_queue = 1 + 0.25*8 = 3.0 -> s_queue = 1 - 3/6 = 0.5
    # s_kv = 1 - 0.58 / 0.90 = 0.355556
    # s_prefix = 0.90, s_lora = 1.0
    expected = 0.30 * 0.5 + 0.22 * (1.0 - 0.58 / 0.90) + 0.44 * 0.90 + 0.04 * 1.0
    assert math.isclose(out["s_queue"], 0.5, abs_tol=1e-6)
    assert math.isclose(out["s_kv"], 1.0 - 0.58 / 0.90, abs_tol=1e-5)
    assert math.isclose(out["s_prefix"], 0.90, abs_tol=1e-6)
    assert math.isclose(out["s_lora"], 1.0, abs_tol=1e-6)
    assert math.isclose(out["composite"], expected, abs_tol=1e-5)


def test_score_candidates_prefers_warm_moderate_pod_over_cold_idle_and_hot_warm() -> None:
    cfg = EPPConfig()
    req = InferenceRequest(
        request_id="worked",
        arrival_time_s=10.0,
        workload="coding_assistant",
        session_id="s0",
        turn_index=7,
        criticality=CriticalityTier.CRITICAL,
        model_name="qwen3.6-35b-a3b",
        lora_adapter="saffron-code-lora",
        prefix_blocks=("b0", "b1"),
        prompt_tokens=16_384,
        output_tokens=280,
    )
    pods = [
        PodTelemetry("vllm-pod-0", queue_waiting=1, requests_running=8, kv_cache_usage_perc=0.58, active_loras=("saffron-code-lora",)),
        PodTelemetry("vllm-pod-1", queue_waiting=0, requests_running=4, kv_cache_usage_perc=0.40, active_loras=("saffron-tax-lora",)),
        PodTelemetry("vllm-pod-2", queue_waiting=4, requests_running=16, kv_cache_usage_perc=0.84, active_loras=("saffron-code-lora",)),
        PodTelemetry("vllm-pod-3", queue_waiting=2, requests_running=10, kv_cache_usage_perc=0.66, active_loras=("saffron-policy-lora",)),
    ]
    hits = {"vllm-pod-0": 0.90, "vllm-pod-1": 0.0, "vllm-pod-2": 0.90, "vllm-pod-3": 0.25}
    chosen, was_shed, breakdown = score_candidates(req, pods, hits, cfg)
    assert not was_shed
    assert chosen == "vllm-pod-0"
    assert breakdown["vllm-pod-0"]["composite"] > breakdown["vllm-pod-2"]["composite"]
    assert breakdown["vllm-pod-2"]["composite"] > breakdown["vllm-pod-1"]["composite"]


def test_criticality_shedding_tier_hierarchy() -> None:
    cfg = EPPConfig(
        enable_shedding=True,
        sheddable_kv_thresh=0.72,
        sheddable_queue_thresh=3,
        standard_kv_thresh=0.88,
        standard_queue_thresh=10,
        critical_kv_thresh=0.98,
        critical_queue_thresh=24,
    )
    hot_pods = [
        PodTelemetry("pod-0", queue_waiting=5, requests_running=14, kv_cache_usage_perc=0.80),
        PodTelemetry("pod-1", queue_waiting=6, requests_running=15, kv_cache_usage_perc=0.82),
    ]

    def _req(tier: CriticalityTier) -> InferenceRequest:
        return InferenceRequest("r", 0.0, "w", "s", 1, tier, "m", None, ("b0",), 1024, 128)

    # Sheddable must be shed (both pods exceed kv=0.72 and q=3)
    pod_s, shed_s, _ = score_candidates(_req(CriticalityTier.SHEDDABLE), hot_pods, {}, cfg)
    assert shed_s is True and pod_s is None

    # Standard must still be admitted (pods below kv=0.88 and q=10)
    pod_std, shed_std, _ = score_candidates(_req(CriticalityTier.STANDARD), hot_pods, {}, cfg)
    assert shed_std is False and pod_std == "pod-0"

    # Critical must still be admitted
    pod_c, shed_c, _ = score_candidates(_req(CriticalityTier.CRITICAL), hot_pods, {}, cfg)
    assert shed_c is False and pod_c == "pod-0"


def test_score_candidates_returns_shed_when_no_healthy_pods() -> None:
    cfg = EPPConfig()
    req = InferenceRequest("r", 0.0, "w", "s", 1, CriticalityTier.CRITICAL, "m", None, ("b0",), 512, 64)
    unhealthy = [PodTelemetry("pod-0", healthy=False), PodTelemetry("pod-1", healthy=False)]
    chosen, was_shed, breakdown = score_candidates(req, unhealthy, {}, cfg)
    assert chosen is None
    assert was_shed is True
    assert breakdown == {}


def test_shedding_disabled_admits_sheddable_even_when_saturated() -> None:
    cfg = EPPConfig(enable_shedding=False, sheddable_kv_thresh=0.50)
    req = InferenceRequest("r", 0.0, "w", "s", 1, CriticalityTier.SHEDDABLE, "m", None, ("b0",), 512, 64)
    pods = [PodTelemetry("pod-0", queue_waiting=8, kv_cache_usage_perc=0.90)]
    chosen, was_shed, _ = score_candidates(req, pods, {}, cfg)
    assert not was_shed
    assert chosen == "pod-0"


# ---------------------------------------------------------------------------
# 3. Discrete-event simulator invariants & physical laws
# ---------------------------------------------------------------------------


def test_simulator_is_strictly_deterministic_with_seed() -> None:
    wl = generate_saffron_workload(seed=99, duration_s=60.0, arrival_scale=0.5)
    s1, o1 = simulate_cluster(wl, policy="gaie_epp", num_replicas=4, seed=99)
    s2, o2 = simulate_cluster(wl, policy="gaie_epp", num_replicas=4, seed=99)
    assert s1 == s2
    assert len(o1) == len(o2) == len(wl)
    assert [x.ttft_ms for x in o1] == [x.ttft_ms for x in o2]


def test_simulator_rejects_invalid_policy_and_replica_count() -> None:
    wl = generate_saffron_workload(seed=1, duration_s=20.0, arrival_scale=0.25)
    with pytest.raises(ValueError):
        simulate_cluster(wl, policy="magic_router", num_replicas=4)
    with pytest.raises(ValueError):
        simulate_cluster(wl, policy="round_robin", num_replicas=0)


def test_single_replica_nilgiri_equivalence_zero_routing_gain() -> None:
    wl = generate_saffron_workload(seed=20270320, duration_s=120.0, arrival_scale=0.25)
    spec = ReplicaSpec(replica_id="desk-0", kv_capacity_tokens=228_000)
    rr, _ = simulate_cluster(wl, policy="round_robin", num_replicas=1, replica_template=spec)
    lc, _ = simulate_cluster(wl, policy="least_connections", num_replicas=1, replica_template=spec)
    epp, _ = simulate_cluster(wl, policy="gaie_epp", num_replicas=1, replica_template=spec)
    assert math.isclose(rr.prefix_cache_hit_rate, epp.prefix_cache_hit_rate, abs_tol=1e-9)
    assert math.isclose(rr.lora_cache_hit_rate, epp.lora_cache_hit_rate, abs_tol=1e-9)
    assert math.isclose(rr.prefix_cache_hit_rate, lc.prefix_cache_hit_rate, abs_tol=1e-9)
    # EPP adds small ext-proc overhead (1.8 ms vs 0.4 ms) with zero cache benefit at R=1
    assert epp.critical_p95_ttft_ms > rr.critical_p95_ttft_ms


def test_four_replica_gaie_epp_beats_rr_lc_and_p2c() -> None:
    wl = generate_saffron_workload(seed=20270319, duration_s=180.0, arrival_scale=1.0)
    spec = ReplicaSpec(
        replica_id="pod-0",
        kv_capacity_tokens=228_000,
        prefill_tok_per_s=26_000.0,
        decode_tok_per_s_base=80.0,
    )
    rr, _ = simulate_cluster(wl, "round_robin", num_replicas=4, replica_template=spec, seed=20270319)
    lc, _ = simulate_cluster(wl, "least_connections", num_replicas=4, replica_template=spec, seed=20270319)
    p2c, _ = simulate_cluster(wl, "p2c", num_replicas=4, replica_template=spec, seed=20270319)
    epp, _ = simulate_cluster(wl, "gaie_epp", num_replicas=4, replica_template=spec, seed=20270319)

    assert epp.prefix_cache_hit_rate > rr.prefix_cache_hit_rate + 0.50
    assert epp.prefix_cache_hit_rate > lc.prefix_cache_hit_rate + 0.50
    assert epp.prefix_cache_hit_rate > p2c.prefix_cache_hit_rate + 0.50
    assert epp.lora_cache_hit_rate > rr.lora_cache_hit_rate + 0.25
    assert epp.critical_p95_ttft_ms < rr.critical_p95_ttft_ms * 0.50
    assert epp.critical_slo_attainment > 0.90
    assert rr.critical_slo_attainment < 0.50


def test_overload_shedding_protects_critical_tier_with_zero_critical_sheds() -> None:
    wl = generate_saffron_workload(seed=20270401, duration_s=180.0, arrival_scale=0.95, include_surge_batch=True)
    spec = ReplicaSpec(
        replica_id="pod-0",
        kv_capacity_tokens=222_000,
        prefill_tok_per_s=24_000.0,
        decode_tok_per_s_base=75.0,
        max_running_batch=20,
    )
    cfg = EPPConfig(sheddable_kv_thresh=0.22, sheddable_queue_thresh=1)
    rr, _ = simulate_cluster(wl, "round_robin", num_replicas=4, replica_template=spec, epp_config=cfg)
    no_shed, _ = simulate_cluster(wl, "epp_no_shed", num_replicas=4, replica_template=spec, epp_config=cfg)
    epp, _ = simulate_cluster(wl, "gaie_epp", num_replicas=4, replica_template=spec, epp_config=cfg)

    assert epp.critical_shed_count == 0
    assert epp.sheddable_shed_count > 50
    assert epp.critical_p95_ttft_ms < no_shed.critical_p95_ttft_ms * 0.25
    assert epp.critical_p95_ttft_ms < rr.critical_p95_ttft_ms * 0.05
    assert epp.critical_slo_attainment > no_shed.critical_slo_attainment + 0.30


def test_optimistic_inflight_suppresses_stale_scrape_thundering_herd() -> None:
    burst = [
        InferenceRequest(
            request_id=f"b-{w}-{j}",
            arrival_time_s=round(0.5 + w * 2.5 + j * 0.005, 6),
            workload="tax_notice_triage",
            session_id=f"s-{w}-{j}",
            turn_index=1,
            criticality=CriticalityTier.CRITICAL,
            model_name="qwen3.6-35b-a3b",
            lora_adapter="saffron-tax-lora",
            prefix_blocks=tuple(
                f"w{w}_j{j}_b{k}" for k in range(16 + ((w * 7 + j * 3) % 17))
            ),
            prompt_tokens=(16 + ((w * 7 + j * 3) % 17)) * 256,
            output_tokens=180,
            ttft_slo_ms=800.0,
        )
        for w in range(12)
        for j in range(12)
    ]
    spec = ReplicaSpec(replica_id="pod-0", kv_capacity_tokens=222_000, prefill_tok_per_s=26_000.0)
    s_opt, _ = simulate_cluster(
        burst,
        "gaie_epp",
        num_replicas=4,
        replica_template=spec,
        epp_config=EPPConfig(scrape_interval_ms=500.0, optimistic_inflight=True, enable_shedding=False),
    )
    s_stale, _ = simulate_cluster(
        burst,
        "gaie_epp",
        num_replicas=4,
        replica_template=spec,
        epp_config=EPPConfig(scrape_interval_ms=500.0, optimistic_inflight=False, enable_shedding=False),
    )
    assert s_opt.critical_p95_ttft_ms < s_stale.critical_p95_ttft_ms * 0.40


# ---------------------------------------------------------------------------
# 4. GAIE Kubernetes YAML generator & static linter
# ---------------------------------------------------------------------------


def _sample_pool(failure_mode: str = "FailClose", air_gapped: bool = False) -> PoolManifestSpec:
    return PoolManifestSpec(
        namespace="saffron-inference",
        gateway_name="saffron-gw",
        gateway_class="envoy-gateway-gaie",
        pool_name="qwen36-pool",
        selector_labels={"app": "vllm-qwen36"},
        epp_failure_mode=failure_mode,
        air_gapped=air_gapped,
    )


def _sample_objectives() -> list[ObjectiveSpec]:
    return [
        ObjectiveSpec("coding-crit", "qwen36-pool", "saffron/coder", CriticalityTier.CRITICAL, (("code-lora", 100),)),
        ObjectiveSpec("batch-shed", "qwen36-pool", "saffron/batch", CriticalityTier.SHEDDABLE, (("inv-lora", 100),)),
    ]


def test_generated_saffron_yaml_is_valid_and_lint_clean() -> None:
    text = render_gaie_yaml(_sample_pool(), _sample_objectives())
    docs = list(yaml.safe_load_all(text))
    kinds = [d["kind"] for d in docs]
    assert kinds == ["Gateway", "InferencePool", "InferenceObjective", "InferenceObjective", "HTTPRoute"]
    assert docs[1]["apiVersion"] == "inference.networking.k8s.io/v1"
    assert docs[2]["apiVersion"] == "inference.networking.x-k8s.io/v1alpha2"
    assert lint_gaie_yaml(text) == []


def test_linter_flags_fail_open_in_air_gapped_enclave() -> None:
    text = render_gaie_yaml(_sample_pool(failure_mode="FailOpen", air_gapped=True), _sample_objectives())
    findings = lint_gaie_yaml(text, require_air_gap_fail_close=True)
    codes = {f.code for f in findings}
    assert "GAIE-006" in codes


def test_linter_flags_service_bypass_and_missing_timeout() -> None:
    bad_yaml = """
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: raw-route
spec:
  rules:
    - backendRefs:
        - kind: Service
          name: vllm-svc
          port: 8000
"""
    codes = {f.code for f in lint_gaie_yaml(bad_yaml)}
    assert "GAIE-016" in codes
    assert "GAIE-014" in codes


def test_linter_flags_dangling_pool_ref_and_uniform_priorities() -> None:
    bad_yaml = """
apiVersion: inference.networking.k8s.io/v1
kind: InferencePool
metadata:
  name: real-pool
spec:
  targetPorts: [{number: 8000}]
  selector:
    matchLabels: {app: vllm}
  endpointPickerRef:
    name: epp
    port: {number: 9002}
    failureMode: FailClose
---
apiVersion: inference.networking.x-k8s.io/v1alpha2
kind: InferenceObjective
metadata:
  name: obj-a
spec:
  priority: 0
  poolRef: {name: real-pool}
  targetModels: [{name: m1, weight: 100}]
---
apiVersion: inference.networking.x-k8s.io/v1alpha2
kind: InferenceObjective
metadata:
  name: obj-b
spec:
  priority: 0
  poolRef: {name: real-pool}
  targetModels: [{name: m2, weight: 100}]
---
apiVersion: inference.networking.x-k8s.io/v1alpha2
kind: InferenceObjective
metadata:
  name: obj-dangling
spec:
  priority: -10
  poolRef: {name: ghost-pool}
  targetModels: [{name: m3, weight: 100}]
"""
    codes = {f.code for f in lint_gaie_yaml(bad_yaml)}
    assert "GAIE-008" in codes
    assert "GAIE-012" in codes


def test_linter_flags_empty_selector_missing_epp_and_bad_lora_weights() -> None:
    bad_yaml = """
apiVersion: inference.networking.k8s.io/v1
kind: InferencePool
metadata:
  name: empty-pool
  annotations:
    shlh.io/epp-replicas: "1"
spec:
  selector: {}
---
apiVersion: inference.networking.x-k8s.io/v1alpha2
kind: InferenceObjective
metadata:
  name: bad-weights
spec:
  priority: 10
  poolRef: {name: empty-pool}
  targetModels:
    - {name: lora-a, weight: 40}
    - {name: lora-b, weight: 30}
"""
    codes = {f.code for f in lint_gaie_yaml(bad_yaml)}
    assert {"GAIE-002", "GAIE-003", "GAIE-004", "GAIE-007", "GAIE-011"}.issubset(codes)


def test_linter_flags_short_streaming_timeout() -> None:
    pool = PoolManifestSpec(
        namespace="ns",
        gateway_name="gw",
        gateway_class="gc",
        pool_name="p",
        selector_labels={"app": "vllm"},
        request_timeout="15s",
        backend_request_timeout="15s",
    )
    text = render_gaie_yaml(pool, _sample_objectives())
    codes = {f.code for f in lint_gaie_yaml(text)}
    assert "GAIE-015" in codes


def test_criticality_default_priorities_strictly_ordered() -> None:
    assert CriticalityTier.CRITICAL.default_priority > CriticalityTier.STANDARD.default_priority
    assert CriticalityTier.STANDARD.default_priority > CriticalityTier.SHEDDABLE.default_priority


# ---------------------------------------------------------------------------
# 5. End-to-end Lab N runner & summary.json verification
# ---------------------------------------------------------------------------


def test_lab_runner_executes_cleanly_and_writes_valid_summary_json() -> None:
    lab_script = CODE_ROOT / "labs" / "ch75" / "run_ch75.py"
    proc = subprocess.run(
        [sys.executable, str(lab_script)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab failed: {proc.stderr}"

    summary_path = CODE_ROOT / "runs" / "ch75" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 75
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["simulation_label"] == "SIMULATED (Tier T0)"
    for section in (
        "analytical",
        "worked_scoring",
        "saffron_nominal",
        "overload_shedding",
        "scrape_staleness",
        "replica_scaling",
        "manifests",
    ):
        assert section in data

    # Verify headline simulation assertions
    hg = data["saffron_nominal"]["headline_gains_epp_vs_rr"]
    assert hg["rr_prefix_hit_rate"] < 0.28
    assert hg["epp_prefix_hit_rate"] > 0.78
    assert hg["interactive_p95_ttft_reduction_pct"] > 50.0

    # Verify manifest lint results
    assert data["manifests"]["saffron_lint_findings"] == []
    assert data["manifests"]["aldermoor_lint_findings"] == []
    assert len(data["manifests"]["broken_sample_findings"]) >= 4


def test_replica_spec_gb_and_gib_properties() -> None:
    spec = ReplicaSpec(replica_id="pod-0", kv_capacity_tokens=228_000, kv_bytes_per_token=131_072)
    assert spec.kv_capacity_bytes == 29_884_416_000
    assert math.isclose(spec.kv_capacity_gb, 29.884416, rel_tol=1e-6)
    assert math.isclose(spec.kv_capacity_gib, 27.83203125, rel_tol=1e-6)
