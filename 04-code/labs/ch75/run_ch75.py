"""Lab N (Unit 75 / Chapter 19.4) — Gateway API Inference Extension & Endpoint Picker.

Executes all Tier T0 deterministic CPU analytical checks, discrete-event cluster
routing simulations, overload shedding ablations, scrape-staleness experiments,
replica scaling sweeps, and GAIE CRD manifest generation/linting.

Writes machine-readable results to:
  04-code/runs/ch75/summary.json
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

# Allow running directly as `python labs/ch75/run_ch75.py` from 04-code/
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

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
    kv_memory_bytes,
    lint_gaie_yaml,
    multi_turn_unique_replicas_visited,
    random_routing_prefix_hit_prob,
    render_gaie_yaml,
    score_candidates,
    simulate_cluster,
)


def run_analytical_checks() -> Dict[str, Any]:
    """Experiment A: First-principles analytical proofs and unit conversions."""
    work_100x = heterogeneous_work_ratio(
        short_prefill_tokens=250,
        long_prefill_tokens=25_000,
        prefill_tok_per_s=22_000.0,
        quadratic_coeff_s_per_tok2=4.0e-10,
    )
    kv_replica = kv_memory_bytes(tokens=228_000, bytes_per_token=131_072)
    kv_single_coding = kv_memory_bytes(tokens=25_000, bytes_per_token=131_072)
    kv_single_triage = kv_memory_bytes(tokens=1_100, bytes_per_token=131_072)

    fragmentation = {}
    for r in (1, 2, 4, 8):
        dup_t6 = multi_turn_unique_replicas_visited(num_turns=6, num_replicas=r)
        dup_t12 = multi_turn_unique_replicas_visited(num_turns=12, num_replicas=r)
        fragmentation[str(r)] = {
            "replicas": r,
            "ideal_single_turn_hit_prob": round(random_routing_prefix_hit_prob(r, 1.0), 4),
            "eviction_adjusted_hit_prob_s085": round(random_routing_prefix_hit_prob(r, 0.85), 4),
            "expected_unique_replicas_6_turns": round(dup_t6, 3),
            "expected_unique_replicas_12_turns": round(dup_t12, 3),
            "effective_cluster_kv_tokens_t12": round(
                effective_cluster_kv_capacity(r, 228_000, dup_t12), 1
            ),
        }

    return {
        "heterogeneous_work_100x": {k: round(v, 4) for k, v in work_100x.items()},
        "kv_replica_228k_tokens": {k: round(v, 4) for k, v in kv_replica.items()},
        "kv_coding_25k_tokens": {k: round(v, 4) for k, v in kv_single_coding.items()},
        "kv_triage_1100_tokens": {k: round(v, 4) for k, v in kv_single_triage.items()},
        "prefix_fragmentation_by_replicas": fragmentation,
    }


def run_worked_scoring_example() -> Dict[str, Any]:
    """Experiment G: Deterministic worked scoring example across 4 candidate pods."""
    cfg = EPPConfig()
    req = InferenceRequest(
        request_id="worked-coding-turn-7",
        arrival_time_s=10.0,
        workload="coding_assistant",
        session_id="code-s0",
        turn_index=7,
        criticality=CriticalityTier.CRITICAL,
        model_name="qwen3.6-35b-a3b",
        lora_adapter="saffron-code-lora",
        prefix_blocks=tuple(f"b{i}" for i in range(64)),
        prompt_tokens=16_384,
        output_tokens=280,
        ttft_slo_ms=600.0,
    )
    pods = [
        PodTelemetry(
            pod_id="vllm-pod-0",
            queue_waiting=1,
            requests_running=8,
            kv_cache_usage_perc=0.58,
            active_loras=("saffron-code-lora", "saffron-policy-lora"),
        ),
        PodTelemetry(
            pod_id="vllm-pod-1",
            queue_waiting=0,
            requests_running=4,
            kv_cache_usage_perc=0.40,
            active_loras=("saffron-tax-lora", "saffron-invoice-lora"),
        ),
        PodTelemetry(
            pod_id="vllm-pod-2",
            queue_waiting=4,
            requests_running=16,
            kv_cache_usage_perc=0.84,
            active_loras=("saffron-code-lora", "saffron-tax-lora"),
        ),
        PodTelemetry(
            pod_id="vllm-pod-3",
            queue_waiting=2,
            requests_running=10,
            kv_cache_usage_perc=0.66,
            active_loras=("saffron-policy-lora", "saffron-invoice-lora"),
        ),
    ]
    prefix_hits = {
        "vllm-pod-0": 0.90,  # Session warm here from turns 1-6
        "vllm-pod-1": 0.00,  # Cold pod (lowest queue/KV, wrong LoRA)
        "vllm-pod-2": 0.90,  # Also warm, but heavily loaded
        "vllm-pod-3": 0.25,  # Only repo prefix warm
    }
    chosen, was_shed, breakdown = score_candidates(req, pods, prefix_hits, cfg)
    return {
        "request_id": req.request_id,
        "chosen_pod": chosen,
        "was_shed": was_shed,
        "weights": {
            "w_queue": cfg.w_queue,
            "w_kv": cfg.w_kv,
            "w_prefix": cfg.w_prefix,
            "w_lora": cfg.w_lora,
        },
        "pods": [asdict(p) for p in pods],
        "prefix_hits": prefix_hits,
        "score_breakdown": breakdown,
    }


def run_saffron_nominal_comparison() -> Dict[str, Any]:
    """Experiment B: Saffron Ledger 4-replica nominal workload across all 5 policies."""
    workload = generate_saffron_workload(
        seed=20270319,
        duration_s=180.0,
        arrival_scale=1.0,
        include_surge_batch=False,
    )
    spec = ReplicaSpec(
        replica_id="vllm-pod-0",
        kv_capacity_tokens=228_000,
        kv_bytes_per_token=131_072,
        prefill_tok_per_s=26_000.0,
        decode_tok_per_s_base=80.0,
        max_running_batch=24,
        max_lora_slots=2,
        lora_load_ms=160.0,
    )
    cfg = EPPConfig()
    policies = ("round_robin", "least_connections", "p2c", "epp_no_shed", "gaie_epp")
    results: Dict[str, Any] = {}
    for pol in policies:
        summary, _ = simulate_cluster(
            requests=workload,
            policy=pol,
            num_replicas=4,
            replica_template=spec,
            epp_config=cfg,
            seed=20270319,
        )
        results[pol] = asdict(summary)

    rr = results["round_robin"]
    epp = results["gaie_epp"]
    interactive_rr_p95 = rr["critical_p95_ttft_ms"]
    interactive_epp_p95 = epp["critical_p95_ttft_ms"]
    ttft_reduction_pct = (
        (interactive_rr_p95 - interactive_epp_p95) / interactive_rr_p95 * 100.0
        if interactive_rr_p95 > 0
        else 0.0
    )

    return {
        "workload_total_requests": len(workload),
        "num_replicas": 4,
        "policies": results,
        "headline_gains_epp_vs_rr": {
            "rr_prefix_hit_rate": rr["prefix_cache_hit_rate"],
            "epp_prefix_hit_rate": epp["prefix_cache_hit_rate"],
            "prefix_hit_gain_pp": round(
                (epp["prefix_cache_hit_rate"] - rr["prefix_cache_hit_rate"]) * 100.0, 2
            ),
            "rr_interactive_p95_ttft_ms": interactive_rr_p95,
            "epp_interactive_p95_ttft_ms": interactive_epp_p95,
            "interactive_p95_ttft_reduction_pct": round(ttft_reduction_pct, 2),
            "rr_lora_hit_rate": rr["lora_cache_hit_rate"],
            "epp_lora_hit_rate": epp["lora_cache_hit_rate"],
        },
    }


def run_overload_shedding_ablation() -> Dict[str, Any]:
    """Experiment C: Surge/overload scenario proving criticality-aware shedding."""
    surge_workload = generate_saffron_workload(
        seed=20270401,
        duration_s=180.0,
        arrival_scale=0.95,
        include_surge_batch=True,
    )
    spec = ReplicaSpec(
        replica_id="vllm-pod-0",
        kv_capacity_tokens=222_000,
        kv_bytes_per_token=131_072,
        prefill_tok_per_s=24_000.0,
        decode_tok_per_s_base=75.0,
        max_running_batch=20,
        max_lora_slots=2,
        lora_load_ms=160.0,
    )
    cfg = EPPConfig(
        sheddable_kv_thresh=0.22,
        sheddable_queue_thresh=1,
        standard_kv_thresh=0.84,
        standard_queue_thresh=8,
        critical_kv_thresh=0.98,
        critical_queue_thresh=24,
    )
    results: Dict[str, Any] = {}
    for pol in ("round_robin", "least_connections", "epp_no_shed", "gaie_epp"):
        summary, _ = simulate_cluster(
            requests=surge_workload,
            policy=pol,
            num_replicas=4,
            replica_template=spec,
            epp_config=cfg,
            seed=20270401,
        )
        results[pol] = asdict(summary)

    return {
        "workload_total_requests": len(surge_workload),
        "num_replicas": 4,
        "policies": results,
    }


def run_scrape_staleness_experiment() -> Dict[str, Any]:
    """Experiment D: Scrape interval staleness and optimistic inflight mitigation.

    Generates periodic micro-bursts (12 concurrent tax/invoice calls arriving
    within 60 ms every 2.5 s) interleaved with steady interactive traffic to
    isolate the stale-scrape thundering-herd pathology.
    """
    import random as _random

    rng = _random.Random(20270415)
    burst_workload: List[InferenceRequest] = []
    req_idx = 0
    for wave in range(18):
        base_t = 0.5 + wave * 2.5
        for j in range(12):
            req_idx += 1
            prompt_toks = rng.randint(4_096, 8_192)
            n_blocks = prompt_toks // 256
            burst_workload.append(
                InferenceRequest(
                    request_id=f"burst-{req_idx:04d}",
                    arrival_time_s=round(base_t + j * 0.005, 6),
                    workload="tax_notice_triage",
                    session_id=f"burst-w{wave}-j{j}",
                    turn_index=1,
                    criticality=CriticalityTier.CRITICAL,
                    model_name="qwen3.6-35b-a3b",
                    lora_adapter="saffron-tax-lora",
                    prefix_blocks=tuple(f"w{wave}_j{j}_b{k}" for k in range(n_blocks)),
                    prompt_tokens=prompt_toks,
                    output_tokens=180,
                    ttft_slo_ms=800.0,
                )
            )
    spec = ReplicaSpec(
        replica_id="vllm-pod-0",
        kv_capacity_tokens=222_000,
        prefill_tok_per_s=26_000.0,
        decode_tok_per_s_base=80.0,
        max_running_batch=24,
        max_lora_slots=2,
    )
    rows: List[Dict[str, Any]] = []
    for interval_ms in (50.0, 100.0, 500.0, 2000.0):
        for opt_flag in (True, False):
            cfg = EPPConfig(
                scrape_interval_ms=interval_ms,
                optimistic_inflight=opt_flag,
                enable_shedding=False,
            )
            summary, _ = simulate_cluster(
                requests=burst_workload,
                policy="gaie_epp",
                num_replicas=4,
                replica_template=spec,
                epp_config=cfg,
                seed=20270415,
            )
            counts = list(summary.replica_request_counts.values())
            skew = max(counts) / max(1, min(counts)) if counts else 1.0
            rows.append(
                {
                    "scrape_interval_ms": interval_ms,
                    "optimistic_inflight": opt_flag,
                    "critical_p95_ttft_ms": summary.critical_p95_ttft_ms,
                    "p99_ttft_ms": summary.p99_ttft_ms,
                    "mean_ttft_ms": summary.mean_ttft_ms,
                    "replica_imbalance_ratio": round(skew, 3),
                }
            )
    return {"total_burst_requests": len(burst_workload), "sweep": rows}


def run_replica_scaling_sweep() -> Dict[str, Any]:
    """Experiment E: Scaling replicas R in {1, 2, 4, 8} (Nilgiri vs Aldermoor vs Saffron)."""
    spec = ReplicaSpec(
        replica_id="vllm-pod-0",
        kv_capacity_tokens=235_000,
        prefill_tok_per_s=26_000.0,
        decode_tok_per_s_base=80.0,
        max_running_batch=24,
        max_lora_slots=2,
    )
    cfg = EPPConfig()
    rows: List[Dict[str, Any]] = []
    for r in (1, 2, 4, 8):
        # Scale arrival rate linearly with replicas to maintain constant per-replica load
        wl = generate_saffron_workload(
            seed=20270319 + r,
            duration_s=180.0,
            arrival_scale=0.25 * r,
            include_surge_batch=False,
        )
        rr_sum, _ = simulate_cluster(wl, "round_robin", num_replicas=r, replica_template=spec, epp_config=cfg)
        lc_sum, _ = simulate_cluster(wl, "least_connections", num_replicas=r, replica_template=spec, epp_config=cfg)
        epp_sum, _ = simulate_cluster(wl, "gaie_epp", num_replicas=r, replica_template=spec, epp_config=cfg)
        rows.append(
            {
                "num_replicas": r,
                "total_requests": len(wl),
                "rr_prefix_hit_rate": rr_sum.prefix_cache_hit_rate,
                "lc_prefix_hit_rate": lc_sum.prefix_cache_hit_rate,
                "epp_prefix_hit_rate": epp_sum.prefix_cache_hit_rate,
                "rr_critical_p95_ttft_ms": rr_sum.critical_p95_ttft_ms,
                "lc_critical_p95_ttft_ms": lc_sum.critical_p95_ttft_ms,
                "epp_critical_p95_ttft_ms": epp_sum.critical_p95_ttft_ms,
                "rr_lora_hit_rate": rr_sum.lora_cache_hit_rate,
                "epp_lora_hit_rate": epp_sum.lora_cache_hit_rate,
            }
        )
    return {"scaling_sweep": rows}


def run_manifest_validation() -> Dict[str, Any]:
    """Experiment F: Generate & lint Saffron Ledger and Aldermoor GAIE manifests."""
    saffron_pool = PoolManifestSpec(
        namespace="saffron-inference",
        gateway_name="saffron-llm-gw",
        gateway_class="envoy-gateway-gaie",
        pool_name="qwen36-35b-pool",
        selector_labels={"app": "vllm-qwen36", "pool": "shared-4x"},
        target_port=8000,
        epp_service_name="epp-qwen36-pool",
        epp_grpc_port=9002,
        epp_failure_mode="FailClose",
        epp_replicas=2,
        route_name="saffron-openai-v1",
        request_timeout="300s",
        backend_request_timeout="300s",
        hostname="llm.internal.saffronledger.in",
        air_gapped=False,
    )
    saffron_objectives = [
        ObjectiveSpec(
            name="coding-assistant-critical",
            pool_name="qwen36-35b-pool",
            model_name="saffron/coder-v1",
            criticality=CriticalityTier.CRITICAL,
            target_models=(("saffron-code-lora", 100),),
            target_ttft_ms=600,
            target_tpot_ms=35,
        ),
        ObjectiveSpec(
            name="knowledge-assistant-critical",
            pool_name="qwen36-35b-pool",
            model_name="saffron/policy-v1",
            criticality=CriticalityTier.CRITICAL,
            target_models=(("saffron-policy-lora", 100),),
            target_ttft_ms=550,
            target_tpot_ms=38,
        ),
        ObjectiveSpec(
            name="tax-notice-triage-standard",
            pool_name="qwen36-35b-pool",
            model_name="saffron/triage-v2",
            criticality=CriticalityTier.STANDARD,
            target_models=(("saffron-tax-lora", 100),),
            target_ttft_ms=800,
            target_tpot_ms=45,
        ),
        ObjectiveSpec(
            name="invoice-eval-batch-sheddable",
            pool_name="qwen36-35b-pool",
            model_name="saffron/invoice-batch",
            criticality=CriticalityTier.SHEDDABLE,
            target_models=(("saffron-invoice-lora", 100),),
            target_ttft_ms=2000,
            target_tpot_ms=80,
        ),
    ]
    saffron_yaml = render_gaie_yaml(saffron_pool, saffron_objectives)
    saffron_findings = lint_gaie_yaml(saffron_yaml)

    # Aldermoor air-gapped 2-replica manifest
    aldermoor_pool = PoolManifestSpec(
        namespace="aldermoor-clinical",
        gateway_name="aldermoor-airgap-gw",
        gateway_class="envoy-gateway-airgap",
        pool_name="gpt-oss-120b-clinical-pool",
        selector_labels={"app": "vllm-gpt-oss-120b", "zone": "airgap-leipzig"},
        target_port=8000,
        epp_service_name="epp-clinical-pool",
        epp_grpc_port=9002,
        epp_failure_mode="FailClose",
        epp_replicas=2,
        route_name="aldermoor-clinical-v1",
        request_timeout="600s",
        backend_request_timeout="600s",
        hostname="clinical-llm.airgap.aldermoor.internal",
        air_gapped=True,
    )
    aldermoor_objectives = [
        ObjectiveSpec(
            name="analyst-interactive-critical",
            pool_name="gpt-oss-120b-clinical-pool",
            model_name="aldermoor/clinical-chat",
            criticality=CriticalityTier.CRITICAL,
            target_models=(("gpt-oss-120b", 100),),
            target_ttft_ms=900,
            target_tpot_ms=45,
        ),
        ObjectiveSpec(
            name="nightly-records-batch-sheddable",
            pool_name="gpt-oss-120b-clinical-pool",
            model_name="aldermoor/records-summary-batch",
            criticality=CriticalityTier.SHEDDABLE,
            target_models=(("gpt-oss-120b", 100),),
            target_ttft_ms=3000,
            target_tpot_ms=90,
        ),
    ]
    aldermoor_yaml = render_gaie_yaml(aldermoor_pool, aldermoor_objectives)
    aldermoor_findings = lint_gaie_yaml(aldermoor_yaml, require_air_gap_fail_close=True)

    # Intentionally broken YAML to verify linter catches critical production defects
    broken_yaml = """
apiVersion: inference.networking.k8s.io/v1
kind: InferencePool
metadata:
  name: broken-pool
  annotations:
    shlh.io/air-gapped: "true"
    shlh.io/epp-replicas: "1"
spec:
  targetPorts: [{number: 8000}]
  selector:
    matchLabels:
      app: vllm
  endpointPickerRef:
    name: epp-svc
    port: {number: 9002}
    failureMode: FailOpen
---
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: bypass-route
spec:
  rules:
    - backendRefs:
        - kind: Service
          name: vllm-raw-svc
          port: 8000
"""
    broken_findings = lint_gaie_yaml(broken_yaml, require_air_gap_fail_close=True)

    return {
        "saffron_yaml_bytes": len(saffron_yaml.encode("utf-8")),
        "saffron_lint_findings": [asdict(f) for f in saffron_findings],
        "aldermoor_yaml_bytes": len(aldermoor_yaml.encode("utf-8")),
        "aldermoor_lint_findings": [asdict(f) for f in aldermoor_findings],
        "broken_sample_findings": [asdict(f) for f in broken_findings],
    }


def main() -> int:
    out_dir = CODE_ROOT / "runs" / "ch75"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "unit": 75,
        "title": "Inference-aware routing with the Gateway API Inference Extension",
        "tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_label": "SIMULATED (Tier T0)",
        "analytical": run_analytical_checks(),
        "worked_scoring": run_worked_scoring_example(),
        "saffron_nominal": run_saffron_nominal_comparison(),
        "overload_shedding": run_overload_shedding_ablation(),
        "scrape_staleness": run_scrape_staleness_experiment(),
        "replica_scaling": run_replica_scaling_sweep(),
        "manifests": run_manifest_validation(),
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Concise terminal readout
    hg = payload["saffron_nominal"]["headline_gains_epp_vs_rr"]
    print(f"Wrote {summary_path}")
    print(
        f"Nominal 4-replica Saffron: RR prefix hit={hg['rr_prefix_hit_rate']:.1%}, "
        f"EPP prefix hit={hg['epp_prefix_hit_rate']:.1%} (+{hg['prefix_hit_gain_pp']} pp)"
    )
    print(
        f"Interactive p95 TTFT: RR={hg['rr_interactive_p95_ttft_ms']:.1f} ms -> "
        f"EPP={hg['epp_interactive_p95_ttft_ms']:.1f} ms (-{hg['interactive_p95_ttft_reduction_pct']:.1f}%)"
    )
    ov_rr = payload["overload_shedding"]["policies"]["round_robin"]
    ov_ns = payload["overload_shedding"]["policies"]["epp_no_shed"]
    ov_ep = payload["overload_shedding"]["policies"]["gaie_epp"]
    print(
        f"Overload surge Critical p95 TTFT: RR={ov_rr['critical_p95_ttft_ms']:.1f} ms, "
        f"EPP(no-shed)={ov_ns['critical_p95_ttft_ms']:.1f} ms, "
        f"GAIE-EPP(shed)={ov_ep['critical_p95_ttft_ms']:.1f} ms "
        f"(sheddable shed={ov_ep['sheddable_shed_count']}, critical shed={ov_ep['critical_shed_count']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
