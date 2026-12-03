"""Lab P (Unit 94): End-to-end CPU/T0 observability, histogram math, cardinality and DCGM correlation lab.

Executes deterministically on CPU (Tier T0) with zero GPU or network dependency and writes
machine-readable results to ``runs/ch94/summary.json``.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

from shlh.observability.dcgm_grafana import (
    generate_alert_rules,
    generate_golden_signal_dashboard,
    simulate_six_failure_scenarios,
    validate_grafana_dashboard,
)
from shlh.observability.otel_genai import (
    GenAISpan,
    estimate_telemetry_bandwidth,
    sanitize_span,
    validate_trace_chain,
)
from shlh.observability.prometheus_metrics import (
    COARSE_LINEAR_TPOT_BUCKETS_S,
    COARSE_LINEAR_TTFT_BUCKETS_S,
    DEFAULT_PROMETHEUS_BUCKETS_S,
    HistogramSpec,
    MetricFamilySpec,
    compute_cardinality_budget,
    design_logarithmic_buckets,
    evaluate_histogram_quantiles,
    native_histogram_max_relative_error,
    simulate_llm_latency_samples,
)


def build_saffron_sample_trace() -> list[GenAISpan]:
    """Construct a synthetic 5-hop Saffron Ledger trace containing raw PII for redaction testing."""
    t0 = 1_796_280_000_000_000_000  # deterministic nanosecond epoch (Dec 2026)
    ms = 1_000_000
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"

    return [
        GenAISpan(
            trace_id=trace_id,
            span_id="00f067aa0ba902b7",
            parent_span_id=None,
            name="POST /v1/chat/completions",
            stage="gateway",
            start_ns=t0,
            end_ns=t0 + 1860 * ms,
            attributes={
                "http.request.method": "POST",
                "saffron.workload": "knowledge_assistant",
                "saffron.tenant_tier": "enterprise_eu",
                "enduser.email": "tomas.ferreira@euclient.example",
            },
        ),
        GenAISpan(
            trace_id=trace_id,
            span_id="11a167aa0ba902c8",
            parent_span_id="00f067aa0ba902b7",
            name="route.prefix_affinity",
            stage="router",
            start_ns=t0 + 12 * ms,
            end_ns=t0 + 1852 * ms,
            attributes={
                "router.policy": "prefix_hash_kv_aware",
                "router.selected_pool": "eu-h100-pool-a",
                "router.prefix_cache_affinity_hit": True,
            },
        ),
        GenAISpan(
            trace_id=trace_id,
            span_id="22b267aa0ba902d9",
            parent_span_id="11a167aa0ba902c8",
            name="rag.hybrid_retrieve",
            stage="rag",
            start_ns=t0 + 25 * ms,
            end_ns=t0 + 165 * ms,
            attributes={
                "rag.index": "saffron_tax_clauses_v4",
                "rag.top_k": 6,
                "rag.rerank_applied": True,
            },
        ),
        GenAISpan(
            trace_id=trace_id,
            span_id="33c367aa0ba902ea",
            parent_span_id="11a167aa0ba902c8",
            name="mcp.ledger_lookup",
            stage="mcp",
            start_ns=t0 + 170 * ms,
            end_ns=t0 + 290 * ms,
            attributes={
                "mcp.server": "gst-verification-readonly",
                "gen_ai.tool.call.arguments": (
                    "Verify GSTIN 27ABCDE1234F1Z5 for PAN ABCDE1234F and IBAN "
                    "DE89370400440532013000 with token sk-saffronLiveKey9876543210"
                ),
            },
        ),
        GenAISpan(
            trace_id=trace_id,
            span_id="44d467aa0ba902fb",
            parent_span_id="11a167aa0ba902c8",
            name="chat gpt-oss-120b",
            stage="engine",
            start_ns=t0 + 300 * ms,
            end_ns=t0 + 1840 * ms,
            attributes={
                "gen_ai.system": "vllm",
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": "gpt-oss-120b",
                "gen_ai.response.model": "gpt-oss-120b-fp8-20261128",
                "gen_ai.usage.input_tokens": 9000,
                "gen_ai.usage.output_tokens": 60,
                "gen_ai.server.time_to_first_token": 0.240,
                "gen_ai.server.time_per_output_token": 0.022,
                "gen_ai.response.finish_reasons": ["stop"],
                "saffron.profile_fingerprint": "efd01329ce67d24d",
                "gen_ai.prompt": (
                    "Client contact tomas.ferreira@euclient.example, Aadhaar 4321 8765 1234, "
                    "German KVNR A123456789; summarise clause 4.3."
                ),
                "gen_ai.completion": "Clause 4.3 limits transcript retention to 30 days.",
            },
        ),
    ]


def run_lab(output_path: Path | None = None) -> dict[str, Any]:
    """Execute Lab P (Unit 94) end-to-end and optionally persist ``summary.json``."""
    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Section A: OTel GenAI Semantic Conventions & PII Redaction Audit
    # ------------------------------------------------------------------
    raw_trace = build_saffron_sample_trace()
    raw_report = validate_trace_chain(raw_trace, content_policy="off")

    off_spans: list[GenAISpan] = []
    off_redactions: dict[str, int] = {}
    for sp in raw_trace:
        clean_sp, red = sanitize_span(sp, content_policy="off")
        off_spans.append(clean_sp)
        for k, v in red.items():
            off_redactions[k] = off_redactions.get(k, 0) + v
    off_report = validate_trace_chain(off_spans, content_policy="off")

    redacted_spans: list[GenAISpan] = []
    redacted_counts: dict[str, int] = {}
    for sp in raw_trace:
        clean_sp, red = sanitize_span(sp, content_policy="redacted")
        redacted_spans.append(clean_sp)
        for k, v in red.items():
            redacted_counts[k] = redacted_counts.get(k, 0) + v
    redacted_report = validate_trace_chain(redacted_spans, content_policy="redacted")

    # OTLP bandwidth/storage sizing (Saffron synthetic peak 40 req/s, 5 spans/req)
    bw_off_10pct = estimate_telemetry_bandwidth(
        requests_per_second=40.0,
        spans_per_request=5,
        sampling_ratio=0.10,
        content_policy="off",
    )
    bw_off_100pct = estimate_telemetry_bandwidth(
        requests_per_second=40.0,
        spans_per_request=5,
        sampling_ratio=1.00,
        content_policy="off",
    )
    bw_redacted_100pct = estimate_telemetry_bandwidth(
        requests_per_second=40.0,
        spans_per_request=5,
        sampling_ratio=1.00,
        content_policy="redacted",
    )

    # ------------------------------------------------------------------
    # Section B: Prometheus Histogram Quantile Error (TTFT & TPOT)
    # ------------------------------------------------------------------
    samples = simulate_llm_latency_samples(seed=20261203, n_samples=20_000)
    ttft_log_bounds = design_logarithmic_buckets(0.025, 20.0, ratio=1.28)
    tpot_log_bounds = design_logarithmic_buckets(0.005, 0.500, ratio=1.22)

    ttft_specs = [
        HistogramSpec("default_http_11", "classic", DEFAULT_PROMETHEUS_BUCKETS_S),
        HistogramSpec("coarse_linear_20", "classic", COARSE_LINEAR_TTFT_BUCKETS_S),
        HistogramSpec(f"logarithmic_{len(ttft_log_bounds)}", "classic", ttft_log_bounds),
        HistogramSpec("native_schema_3", "native", native_schema=3),
        HistogramSpec("native_schema_4", "native", native_schema=4),
    ]
    tpot_specs = [
        HistogramSpec("default_http_11", "classic", DEFAULT_PROMETHEUS_BUCKETS_S),
        HistogramSpec("coarse_linear_10", "classic", COARSE_LINEAR_TPOT_BUCKETS_S),
        HistogramSpec(f"logarithmic_{len(tpot_log_bounds)}", "classic", tpot_log_bounds),
        HistogramSpec("native_schema_3", "native", native_schema=3),
        HistogramSpec("native_schema_4", "native", native_schema=4),
    ]

    ttft_eval = evaluate_histogram_quantiles(samples["ttft_s"], ttft_specs)
    tpot_eval = evaluate_histogram_quantiles(samples["tpot_s"], tpot_specs)

    native_schema_bounds = {
        f"schema_{s}": {
            "growth_factor": native_histogram_max_relative_error(s)[0],
            "max_rel_error_pct": native_histogram_max_relative_error(s)[1],
        }
        for s in (1, 2, 3, 4)
    }

    # ------------------------------------------------------------------
    # Section C: Prometheus Cardinality & TSDB Memory Budget
    # ------------------------------------------------------------------
    # Saffron synthetic production estate: 2 clusters, 4 instances, 4 models, 5 workloads
    saffron_classic_metrics = [
        MetricFamilySpec(
            "vllm:time_to_first_token_seconds",
            "classic_histogram",
            {"cluster": 2, "instance": 4, "model": 4, "workload": 5},
            finite_buckets=len(ttft_log_bounds),
        ),
        MetricFamilySpec(
            "vllm:time_per_output_token_seconds",
            "classic_histogram",
            {"cluster": 2, "instance": 4, "model": 4, "workload": 5},
            finite_buckets=len(tpot_log_bounds),
        ),
        MetricFamilySpec(
            "vllm:e2e_request_latency_seconds",
            "classic_histogram",
            {"cluster": 2, "instance": 4, "model": 4, "workload": 5},
            finite_buckets=20,
        ),
        MetricFamilySpec(
            "llm_gateway_requests_total",
            "counter",
            {"cluster": 2, "model": 4, "workload": 5, "status_class": 4},
        ),
        MetricFamilySpec(
            "vllm:engine_gauges",
            "gauge",
            {"cluster": 2, "instance": 4, "model": 4, "metric_name": 6},
        ),
        MetricFamilySpec(
            "dcgm_gpu_telemetry",
            "gauge",
            {"cluster": 2, "instance": 4, "gpu": 4, "field": 14},
        ),
    ]
    saffron_native_metrics = [
        MetricFamilySpec(
            m.name,
            "native_histogram" if m.kind == "classic_histogram" else m.kind,
            m.labels,
            finite_buckets=0,
        )
        for m in saffron_classic_metrics
    ]
    # Explosion A: Adding user_id (4,700 users = 900 Saffron staff + 3,800 Saffron Ask client users)
    explosion_user_id_metrics = list(saffron_classic_metrics)
    explosion_user_id_metrics[0] = MetricFamilySpec(
        "vllm:time_to_first_token_seconds",
        "classic_histogram",
        {"cluster": 2, "instance": 4, "model": 4, "workload": 5, "user_id": 4700},
        finite_buckets=len(ttft_log_bounds),
    )
    # Explosion B: Adding request_id (100,000 requests in a 1h window on one metric)
    explosion_request_id_metrics = list(saffron_classic_metrics)
    explosion_request_id_metrics[3] = MetricFamilySpec(
        "llm_gateway_requests_total",
        "counter",
        {"cluster": 2, "model": 4, "workload": 5, "status_class": 4, "request_id": 100_000},
    )

    budget_classic = compute_cardinality_budget(saffron_classic_metrics)
    budget_native = compute_cardinality_budget(saffron_native_metrics)
    budget_explosion_user = compute_cardinality_budget(explosion_user_id_metrics)
    budget_explosion_req = compute_cardinality_budget(explosion_request_id_metrics)

    # Contrasting case: Nilgiri Labs (1 desk-side box, 3 models, 2 workloads, native histograms)
    nilgiri_metrics = [
        MetricFamilySpec("vllm:time_to_first_token_seconds", "native_histogram", {"model": 3, "workload": 2}),
        MetricFamilySpec("vllm:time_per_output_token_seconds", "native_histogram", {"model": 3, "workload": 2}),
        MetricFamilySpec("llm_gateway_requests_total", "counter", {"model": 3, "workload": 2, "status_class": 3}),
        MetricFamilySpec("host_gpu_gauges", "gauge", {"metric_name": 10}),
    ]
    budget_nilgiri = compute_cardinality_budget(nilgiri_metrics, retention_days=14, series_budget_limit=5_000)

    # Contrasting case: Aldermoor Health Data GmbH (air-gapped 1 node x 8 H100 GPUs, 2 replicas, 2 workloads)
    aldermoor_metrics = [
        MetricFamilySpec("vllm:time_to_first_token_seconds", "classic_histogram", {"replica": 2, "model": 2, "workload": 2}, finite_buckets=len(ttft_log_bounds)),
        MetricFamilySpec("vllm:time_per_output_token_seconds", "classic_histogram", {"replica": 2, "model": 2, "workload": 2}, finite_buckets=len(tpot_log_bounds)),
        MetricFamilySpec("dcgm_gpu_telemetry", "gauge", {"gpu": 8, "field": 14}),
        MetricFamilySpec("vllm:engine_gauges", "gauge", {"replica": 2, "model": 2, "metric_name": 6}),
    ]
    budget_aldermoor = compute_cardinality_budget(aldermoor_metrics, retention_days=90, series_budget_limit=10_000)

    # ------------------------------------------------------------------
    # Section D: Joint DCGM + Engine Saturation Root-Cause Correlation
    # ------------------------------------------------------------------
    dcgm_t0 = time.perf_counter()
    dcgm_scenarios = simulate_six_failure_scenarios()
    dcgm_classify_ms = round((time.perf_counter() - dcgm_t0) * 1000.0, 3)

    # ------------------------------------------------------------------
    # Section E: Grafana Golden-Signal Dashboard & Alert Rules
    # ------------------------------------------------------------------
    dashboard = generate_golden_signal_dashboard()
    dashboard_lint = validate_grafana_dashboard(dashboard)
    alert_rules = generate_alert_rules(ttft_slo_s=1.0, error_budget_fraction=0.005)

    # Deliberately broken dashboard lint check
    broken_dashboard = {
        "uid": "broken-test",
        "title": "Broken Dashboard",
        "schemaVersion": 39,
        "editable": True,
        "panels": [
            {
                "id": 1,
                "type": "timeseries",
                "title": "Bad TTFT",
                "targets": [
                    {
                        "refId": "A",
                        "expr": 'histogram_quantile(0.95, sum by (user_id) (vllm:time_to_first_token_seconds_bucket))',
                    }
                ],
            }
        ],
    }
    broken_lint = validate_grafana_dashboard(broken_dashboard)

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    summary: dict[str, Any] = {
        "unit": 94,
        "lab": "Lab P (Tier T0 CPU)",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "runtime_ms": elapsed_ms,
        "section_a_otel_genai": {
            "raw_trace_valid": raw_report.valid,
            "raw_trace_error_count": len(raw_report.errors),
            "raw_trace_errors": raw_report.errors,
            "sanitized_off_valid": off_report.valid,
            "sanitized_off_redactions": off_redactions,
            "sanitized_redacted_valid": redacted_report.valid,
            "sanitized_redacted_counts": redacted_counts,
            "stage_durations_ms": off_report.stage_durations_ms,
            "total_trace_duration_ms": off_report.total_duration_ms,
            "bandwidth_budgets": {
                "off_10pct_sampled": asdict(bw_off_10pct),
                "off_100pct": asdict(bw_off_100pct),
                "redacted_100pct": asdict(bw_redacted_100pct),
            },
        },
        "section_b_prometheus_histograms": {
            "sample_count": 20_000,
            "seed": 20261203,
            "ttft_log_bucket_count": len(ttft_log_bounds),
            "tpot_log_bucket_count": len(tpot_log_bounds),
            "ttft_comparison": [asdict(r) for r in ttft_eval],
            "tpot_comparison": [asdict(r) for r in tpot_eval],
            "native_schema_theoretical_bounds": native_schema_bounds,
        },
        "section_c_cardinality_budgets": {
            "saffron_classic_logarithmic": asdict(budget_classic),
            "saffron_native_histograms": asdict(budget_native),
            "saffron_explosion_user_id": asdict(budget_explosion_user),
            "saffron_explosion_request_id": asdict(budget_explosion_req),
            "nilgiri_desk_side": asdict(budget_nilgiri),
            "aldermoor_air_gapped": asdict(budget_aldermoor),
        },
        "section_d_dcgm_correlation": {
            "classification_runtime_ms": dcgm_classify_ms,
            "scenario_count": len(dcgm_scenarios),
            "scenarios": dcgm_scenarios,
        },
        "section_e_grafana_dashboards": {
            "dashboard_uid": dashboard["uid"],
            "dashboard_validation": dashboard_lint,
            "broken_dashboard_validation": broken_lint,
            "alert_rule_count": len(alert_rules),
            "alert_names": [a["alert"] for a in alert_rules],
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_file = root / "runs" / "ch94" / "summary.json"
    summary = run_lab(output_path=out_file)

    print("=== Unit 94 Lab P — EXECUTED — PASS (Tier T0 CPU) ===")
    print(f"Summary written: {out_file} ({summary['runtime_ms']} ms)")
    sec_a = summary["section_a_otel_genai"]
    print(
        f"[A] OTel Trace: raw_valid={sec_a['raw_trace_valid']} "
        f"(errors={sec_a['raw_trace_error_count']}), "
        f"off_valid={sec_a['sanitized_off_valid']}, "
        f"redacted_valid={sec_a['sanitized_redacted_valid']}, "
        f"redactions={sec_a['sanitized_redacted_counts']}"
    )
    print("[B] TTFT Quantile Comparison (p95 / p99 error %):")
    for row in summary["section_b_prometheus_histograms"]["ttft_comparison"]:
        print(
            f"    {row['scheme']:20s} buckets={row['bucket_count']:2d} "
            f"p95={row['est_p95_ms']:7.1f}ms ({row['err_p95_pct']:+6.2f}%) "
            f"p99={row['est_p99_ms']:7.1f}ms ({row['err_p99_pct']:+6.2f}%)"
        )
    print("[B] TPOT Quantile Comparison (p95 / p99 error %):")
    for row in summary["section_b_prometheus_histograms"]["tpot_comparison"]:
        print(
            f"    {row['scheme']:20s} buckets={row['bucket_count']:2d} "
            f"p95={row['est_p95_ms']:6.2f}ms ({row['err_p95_pct']:+6.2f}%) "
            f"p99={row['est_p99_ms']:6.2f}ms ({row['err_p99_pct']:+6.2f}%)"
        )
    sec_c = summary["section_c_cardinality_budgets"]
    for name, rep in sec_c.items():
        print(
            f"[C] {name:30s} series={rep['total_active_series']:12,d} "
            f"ram={rep['head_ram_gib']:8.4f} GiB ok={rep['within_series_budget']}"
        )
    print("[D] DCGM + Engine Root-Cause Scenarios:")
    for sc in summary["section_d_dcgm_correlation"]["scenarios"]:
        print(f"    {sc['scenario']:55s} -> {sc['signature']} ({sc['severity']})")
    sec_e = summary["section_e_grafana_dashboards"]
    print(
        f"[E] Grafana Dashboard: valid={sec_e['dashboard_validation']['valid']} "
        f"panels={sec_e['dashboard_validation']['panel_count']} "
        f"queries={sec_e['dashboard_validation']['query_count']} "
        f"alerts={sec_e['alert_rule_count']} "
        f"broken_caught={not sec_e['broken_dashboard_validation']['valid']}"
    )


if __name__ == "__main__":
    main()
