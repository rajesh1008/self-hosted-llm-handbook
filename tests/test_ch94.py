"""Unit 94 pytest suite: OpenTelemetry GenAI, Prometheus histograms, DCGM correlation and Grafana."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from labs.ch94.run_ch94 import build_saffron_sample_trace, run_lab
from shlh.observability.dcgm_grafana import (
    FAILURE_SIGNATURES,
    DCGMSnapshot,
    EngineSnapshot,
    classify_saturation_root_cause,
    decode_throttle_reasons,
    decode_xid_code,
    generate_alert_rules,
    generate_golden_signal_dashboard,
    simulate_six_failure_scenarios,
    validate_grafana_dashboard,
)
from shlh.observability.otel_genai import (
    GenAISpan,
    estimate_telemetry_bandwidth,
    redact_pii,
    sanitize_span,
    validate_genai_span,
    validate_trace_chain,
)
from shlh.observability.prometheus_metrics import (
    COARSE_LINEAR_TTFT_BUCKETS_S,
    DEFAULT_PROMETHEUS_BUCKETS_S,
    HistogramSpec,
    MetricFamilySpec,
    compute_cardinality_budget,
    design_logarithmic_buckets,
    evaluate_histogram_quantiles,
    histogram_quantile_classic,
    histogram_quantile_native,
    native_histogram_max_relative_error,
    simulate_llm_latency_samples,
)


# ---------------------------------------------------------------------------
# 1. OpenTelemetry GenAI & PII Redaction Tests
# ---------------------------------------------------------------------------


def test_redact_pii_detects_all_enterprise_identifiers() -> None:
    payload = (
        "PAN ABCDE1234F, GSTIN 27ABCDE1234F1Z5, Aadhaar 4321 8765 1234, "
        "IBAN DE89370400440532013000, KVNR A123456789, email meera@saffron.example, "
        "secret sk-liveToken1234567890abcd"
    )
    res = redact_pii(payload)
    for expected in ("PAN", "GSTIN", "AADHAAR", "EU_IBAN", "DE_KVNR", "EMAIL", "API_SECRET"):
        assert res.redaction_counts.get(expected, 0) == 1
    assert "ABCDE1234F" not in res.redacted_text
    assert "DE89370400440532013000" not in res.redacted_text
    assert "sk-liveToken" not in res.redacted_text
    assert len(res.sha256_prefix) == 16


def test_sanitize_span_policies_and_validation() -> None:
    raw = build_saffron_sample_trace()
    raw_report = validate_trace_chain(raw, content_policy="off")
    assert not raw_report.valid
    assert len(raw_report.errors) >= 6

    off_spans = [sanitize_span(s, content_policy="off")[0] for s in raw]
    off_report = validate_trace_chain(off_spans, content_policy="off")
    assert off_report.valid
    engine_off = [s for s in off_spans if s.stage == "engine"][0]
    assert "gen_ai.prompt" not in engine_off.attributes
    assert "gen_ai.prompt.sha256_prefix" in engine_off.attributes
    assert "gen_ai.prompt.char_len" in engine_off.attributes

    red_spans = [sanitize_span(s, content_policy="redacted")[0] for s in raw]
    red_report = validate_trace_chain(red_spans, content_policy="redacted")
    assert red_report.valid
    engine_red = [s for s in red_spans if s.stage == "engine"][0]
    assert "[REDACTED:AADHAAR]" in engine_red.attributes["gen_ai.prompt"]
    assert "[REDACTED:DE_KVNR]" in engine_red.attributes["gen_ai.prompt"]

    eph_span, _ = sanitize_span(raw[-1], content_policy="debug_ephemeral")
    assert eph_span.attributes["telemetry.retention_class"] == "ephemeral_24h"

    with pytest.raises(ValueError):
        sanitize_span(raw[-1], content_policy="raw_unredacted")


def test_validate_genai_span_catches_missing_mandatory_and_timing_invariants() -> None:
    t0 = 1_000_000_000
    bad_span = GenAISpan(
        trace_id="0" * 32,  # invalid all-zero W3C trace_id
        span_id="abcd1234",  # too short
        parent_span_id=None,
        name="chat broken",
        stage="engine",
        start_ns=t0,
        end_ns=t0 + 200_000_000,  # 200 ms
        attributes={
            "gen_ai.system": "vllm",
            "gen_ai.usage.input_tokens": -5,
            "gen_ai.server.time_to_first_token": 0.500,  # exceeds 200 ms duration
        },
    )
    rep = validate_genai_span(bad_span, content_policy="off")
    assert not rep.valid
    joined = "\n".join(rep.errors)
    assert "Invalid W3C trace_id" in joined
    assert "Invalid W3C span_id" in joined
    assert "Missing mandatory GenAI attribute" in joined
    assert "must be a non-negative integer" in joined
    assert "exceeds engine span duration" in joined


def test_validate_trace_chain_catches_broken_propagation_and_orphans() -> None:
    clean = [sanitize_span(s, content_policy="off")[0] for s in build_saffron_sample_trace()]
    # Break trace_id on engine span to simulate dropped traceparent header
    broken_engine = GenAISpan(
        trace_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        span_id=clean[-1].span_id,
        parent_span_id="deadbeefcafebabe",  # missing parent
        name=clean[-1].name,
        stage=clean[-1].stage,
        start_ns=clean[-1].start_ns,
        end_ns=clean[-1].end_ns,
        attributes=clean[-1].attributes,
    )
    rep = validate_trace_chain([*clean[:-1], broken_engine], content_policy="off")
    assert not rep.valid
    assert any("multiple trace_ids" in e for e in rep.errors)
    assert any("Orphan span" in e for e in rep.errors)


def test_estimate_telemetry_bandwidth_binary_vs_decimal_units() -> None:
    bw_10 = estimate_telemetry_bandwidth(40.0, spans_per_request=5, sampling_ratio=0.10, content_policy="off")
    bw_100 = estimate_telemetry_bandwidth(40.0, spans_per_request=5, sampling_ratio=1.00, content_policy="off")
    bw_red = estimate_telemetry_bandwidth(40.0, spans_per_request=5, sampling_ratio=1.00, content_policy="redacted")

    # 100% sampling is exactly 10x 10% sampling
    assert math.isclose(bw_100.daily_storage_gb, 10.0 * bw_10.daily_storage_gb, rel_tol=1e-3)
    # Decimal GB is larger than binary GiB by 1024^3 / 10^9 = 1.073741824
    ratio = bw_100.daily_storage_gb / bw_100.daily_storage_gib
    assert math.isclose(ratio, (1024**3) / 1e9, rel_tol=1e-3)
    # Exporting redacted prompt+completion text increases storage substantially
    assert bw_red.daily_storage_gib > 2.0 * bw_100.daily_storage_gib


# ---------------------------------------------------------------------------
# 2. Prometheus Histogram Quantile Math & Cardinality Budget Tests
# ---------------------------------------------------------------------------


def test_histogram_quantile_classic_exact_interpolation_and_clamping() -> None:
    # 10 samples: 5 in (0, 1.0], 4 in (1.0, 2.0], 1 in (2.0, +Inf)
    samples = [0.2, 0.3, 0.4, 0.5, 0.8, 1.1, 1.2, 1.5, 1.8, 5.0]
    bounds = [1.0, 2.0]
    # p70 -> rank = 7.0; falls in (1.0, 2.0] which has C_0=5, C_1=9
    # linear interpolation: 1.0 + (2.0 - 1.0) * (7 - 5) / (9 - 5) = 1.5
    q70 = histogram_quantile_classic(samples, bounds, 0.70)
    assert math.isclose(q70, 1.5, rel_tol=1e-9)

    # p95 -> rank = 9.5; falls in +Inf bucket (> 9), Prometheus clamps to highest finite bound 2.0
    q95 = histogram_quantile_classic(samples, bounds, 0.95)
    assert math.isclose(q95, 2.0, rel_tol=1e-9)

    assert math.isnan(histogram_quantile_classic([], bounds, 0.95))
    with pytest.raises(ValueError):
        histogram_quantile_classic(samples, bounds, 1.2)


def test_native_histogram_theoretical_bounds() -> None:
    b1, err1 = native_histogram_max_relative_error(1)
    assert math.isclose(b1, math.sqrt(2.0), rel_tol=1e-5)
    assert math.isclose(err1, (math.sqrt(2.0) - 1.0) * 100.0, rel_tol=1e-4)

    b3, err3 = native_histogram_max_relative_error(3)
    assert math.isclose(b3, 2.0 ** (1.0 / 8.0), rel_tol=1e-5)
    assert err3 < 9.1

    b4, err4 = native_histogram_max_relative_error(4)
    assert math.isclose(b4, 2.0 ** (1.0 / 16.0), rel_tol=1e-5)
    assert err4 < 4.5

    with pytest.raises(ValueError):
        native_histogram_max_relative_error(10)


def test_default_and_linear_buckets_distort_llm_quantiles_while_native_is_accurate() -> None:
    samples = simulate_llm_latency_samples(seed=20261203, n_samples=20_000)
    ttft_log = design_logarithmic_buckets(0.025, 20.0, ratio=1.28)
    rows = evaluate_histogram_quantiles(
        samples["ttft_s"],
        [
            HistogramSpec("default_http_11", "classic", DEFAULT_PROMETHEUS_BUCKETS_S),
            HistogramSpec("coarse_linear_20", "classic", COARSE_LINEAR_TTFT_BUCKETS_S),
            HistogramSpec("logarithmic", "classic", ttft_log),
            HistogramSpec("native_s3", "native", native_schema=3),
            HistogramSpec("native_s4", "native", native_schema=4),
        ],
    )
    by_name = {r.scheme: r for r in rows}

    # Default HTTP buckets severely distort TTFT p95 (> 20%)
    assert abs(by_name["default_http_11"].err_p95_pct) > 20.0
    # Coarse linear buckets severely distort TTFT p50 (> 80%)
    assert abs(by_name["coarse_linear_20"].err_p50_pct) > 80.0
    # Logarithmic classic buckets stay under 3% across p50/p95/p99
    assert abs(by_name["logarithmic"].err_p50_pct) < 3.0
    assert abs(by_name["logarithmic"].err_p95_pct) < 3.0
    assert abs(by_name["logarithmic"].err_p99_pct) < 3.0
    # Native histograms stay under 0.5% across p50/p95/p99 with 1 series per label tuple
    for scheme in ("native_s3", "native_s4"):
        assert by_name[scheme].series_per_label_tuple == 1
        assert abs(by_name[scheme].err_p50_pct) < 0.5
        assert abs(by_name[scheme].err_p95_pct) < 0.5
        assert abs(by_name[scheme].err_p99_pct) < 0.5


def test_tpot_default_buckets_distort_p99() -> None:
    samples = simulate_llm_latency_samples(seed=20261203, n_samples=20_000)
    rows = evaluate_histogram_quantiles(
        samples["tpot_s"],
        [
            HistogramSpec("default_http_11", "classic", DEFAULT_PROMETHEUS_BUCKETS_S),
            HistogramSpec("native_s3", "native", native_schema=3),
        ],
    )
    assert abs(rows[0].err_p99_pct) > 20.0
    assert abs(rows[1].err_p99_pct) < 1.0


def test_histogram_quantile_native_zero_bucket_and_edge_cases() -> None:
    # Half zeros, half at 1.0 s -> p40 should be 0.0, p75 should be near 1.0
    arr = np.array([0.0] * 50 + [1.0] * 50)
    assert histogram_quantile_native(arr, schema=3, quantile=0.40) == 0.0
    q75 = histogram_quantile_native(arr, schema=3, quantile=0.75)
    assert 0.90 <= q75 <= 1.10


def test_cardinality_budget_series_formula_and_explosion_guard() -> None:
    # Classic histogram with 20 finite buckets => 23 series per label tuple
    m_classic = MetricFamilySpec(
        "ttft",
        "classic_histogram",
        {"cluster": 2, "model": 5},
        finite_buckets=20,
    )
    assert m_classic.series_count() == 2 * 5 * 23

    m_native = MetricFamilySpec(
        "ttft",
        "native_histogram",
        {"cluster": 2, "model": 5},
    )
    assert m_native.series_count() == 10

    rep_ok = compute_cardinality_budget([m_classic], scrape_interval_s=15.0, retention_days=30)
    assert rep_ok.total_active_series == 230
    assert rep_ok.within_series_budget
    assert rep_ok.forbidden_labels_found == []
    assert rep_ok.retention_disk_gb > rep_ok.retention_disk_gib

    # Larger fleet verifies binary GiB vs decimal GB separation cleanly at 4 decimals
    m_fleet = MetricFamilySpec("ttft_fleet", "classic_histogram", {"cluster": 2, "instance": 8, "model": 5, "workload": 6}, finite_buckets=25)
    rep_fleet = compute_cardinality_budget([m_fleet], scrape_interval_s=15.0, retention_days=30)
    assert rep_fleet.head_ram_gb > rep_fleet.head_ram_gib

    # Forbidden label triggers budget failure even if series count were small
    m_bad = MetricFamilySpec("req_total", "counter", {"user_id": 50, "model": 2})
    rep_bad = compute_cardinality_budget([m_bad], series_budget_limit=100_000)
    assert not rep_bad.within_series_budget
    assert "req_total:user_id" in rep_bad.forbidden_labels_found


def test_cardinality_budget_rejects_invalid_inputs() -> None:
    bad_metric = MetricFamilySpec("bad", "counter", {"model": 0})
    with pytest.raises(ValueError):
        bad_metric.series_count()
    good_metric = MetricFamilySpec("good", "counter", {"model": 2})
    with pytest.raises(ValueError):
        compute_cardinality_budget([good_metric], scrape_interval_s=0.0)
    with pytest.raises(ValueError):
        compute_cardinality_budget([good_metric], retention_days=0)


def test_trace_chain_rejects_empty_and_catches_clock_skew() -> None:
    with pytest.raises(ValueError):
        validate_trace_chain([])
    clean = [sanitize_span(s, content_policy="off")[0] for s in build_saffron_sample_trace()]
    # Push child start 50 ms before parent start
    skewed_router = GenAISpan(
        trace_id=clean[1].trace_id,
        span_id=clean[1].span_id,
        parent_span_id=clean[1].parent_span_id,
        name=clean[1].name,
        stage=clean[1].stage,
        start_ns=clean[0].start_ns - 50_000_000,
        end_ns=clean[1].end_ns,
        attributes=clean[1].attributes,
    )
    rep = validate_trace_chain([clean[0], skewed_router, *clean[2:]], content_policy="off")
    assert not rep.valid
    assert any("starts before parent" in e for e in rep.errors)


def test_thermal_throttling_detected_even_when_bitmask_zero_at_high_temp() -> None:
    dcgm = DCGMSnapshot(
        gr_engine_active=0.85,
        dram_active=0.55,
        pipe_tensor_active=0.40,
        fb_used_mib=60_000.0,
        fb_total_mib=81_559.0,
        xid_error_code=0,
        ecc_dbe_volatile=0,
        power_usage_w=550.0,
        power_limit_w=700.0,
        gpu_temp_c=86.5,
        throttle_reasons_bitmask=0,
        pcie_throughput_gbps=2.0,
        nvlink_throughput_gbps=120.0,
    )
    eng = EngineSnapshot(
        num_requests_running=20,
        num_requests_waiting=10,
        gpu_cache_usage_perc=0.60,
        preemption_rate_per_s=0.0,
        prefix_cache_hit_rate=0.65,
        ttft_p95_ms=950.0,
        tpot_p95_ms=48.0,
    )
    diag = classify_saturation_root_cause(dcgm, eng)
    assert diag.signature == "THERMAL_OR_POWER_THROTTLING"
    assert diag.severity == "P1_HIGH"


def test_design_logarithmic_buckets_invariants() -> None:
    bounds = design_logarithmic_buckets(0.01, 10.0, ratio=1.5)
    assert bounds[0] == 0.01
    assert bounds[-1] == 10.0
    assert all(bounds[i] < bounds[i + 1] for i in range(len(bounds) - 1))
    with pytest.raises(ValueError):
        design_logarithmic_buckets(10.0, 1.0, ratio=1.5)
    with pytest.raises(ValueError):
        design_logarithmic_buckets(0.01, 10.0, ratio=1.0)


# ---------------------------------------------------------------------------
# 3. Joint DCGM + Engine Root-Cause Classifier & Grafana Tests
# ---------------------------------------------------------------------------


def test_six_dcgm_engine_failure_signatures_isolated_accurately() -> None:
    scenarios = simulate_six_failure_scenarios()
    assert len(scenarios) == 7
    signatures = [s["signature"] for s in scenarios]
    assert signatures[0] == "HEALTHY_NOMINAL"
    for expected in FAILURE_SIGNATURES:
        assert expected in signatures


def test_xid_priority_overrides_all_other_symptoms() -> None:
    # Simultaneous XID 79 + thermal throttle + 98% KV cache -> MUST classify as HARDWARE_XID_OR_ECC_FAULT
    dcgm = DCGMSnapshot(
        gr_engine_active=0.90,
        dram_active=0.80,
        pipe_tensor_active=0.50,
        fb_used_mib=79_000.0,
        fb_total_mib=81_559.0,
        xid_error_code=79,
        ecc_dbe_volatile=1,
        power_usage_w=680.0,
        power_limit_w=700.0,
        gpu_temp_c=89.0,
        throttle_reasons_bitmask=0x28,
        pcie_throughput_gbps=25.0,
        nvlink_throughput_gbps=0.0,
    )
    eng = EngineSnapshot(
        num_requests_running=40,
        num_requests_waiting=50,
        gpu_cache_usage_perc=0.98,
        preemption_rate_per_s=4.0,
        prefix_cache_hit_rate=0.05,
        ttft_p95_ms=5000.0,
        tpot_p95_ms=120.0,
        error_rate_pct=12.0,
    )
    diag = classify_saturation_root_cause(dcgm, eng)
    assert diag.signature == "HARDWARE_XID_OR_ECC_FAULT"
    assert diag.severity == "P0_CRITICAL"


def test_decode_throttle_reasons_and_xid_catalogue() -> None:
    flags = decode_throttle_reasons(0x000000000000002C)  # SW_POWER_CAP | HW_SLOWDOWN | SW_THERMAL_SLOWDOWN
    assert flags == ["SW_POWER_CAP", "HW_SLOWDOWN", "SW_THERMAL_SLOWDOWN"]
    assert decode_throttle_reasons(0) == []
    with pytest.raises(ValueError):
        decode_throttle_reasons(-1)

    assert "Double-bit ECC" in decode_xid_code(48)
    assert "PCIe bus" in decode_xid_code(79)
    assert decode_xid_code(0) == "No XID error"
    assert "Unclassified" in decode_xid_code(999)


def test_grafana_dashboard_generation_and_linter_rules() -> None:
    dash = generate_golden_signal_dashboard()
    lint = validate_grafana_dashboard(dash)
    assert lint["valid"] is True
    assert lint["errors"] == []
    assert lint["warnings"] == []
    assert lint["panel_count"] >= 12
    assert lint["query_count"] >= 20

    # Broken dashboard: duplicate panel id, missing rate(), missing 'le', forbidden label
    broken = {
        "uid": "bad",
        "title": "Bad",
        "schemaVersion": 39,
        "editable": True,
        "panels": [
            {
                "id": 1,
                "type": "timeseries",
                "targets": [{"expr": "histogram_quantile(0.95, sum by (user_id) (metric_bucket))"}],
            },
            {
                "id": 1,
                "type": "timeseries",
                "targets": [{"expr": ""}],
            },
        ],
    }
    bad_lint = validate_grafana_dashboard(broken)
    assert bad_lint["valid"] is False
    joined = "\n".join(bad_lint["errors"])
    assert "Duplicate panel id" in joined
    assert "without rate()/increase()" in joined
    assert "preserving 'le'" in joined
    assert "forbidden high-cardinality label 'user_id'" in joined
    assert "empty PromQL" in joined


def test_prometheus_alert_rules_multi_window_burn_and_hardware_alerts() -> None:
    rules = generate_alert_rules(ttft_slo_s=1.0, error_budget_fraction=0.005)
    names = {r["alert"] for r in rules}
    assert {
        "LLMInferenceTTFTFastBurn",
        "LLMInferenceTTFTSlowBurn",
        "VLLMKVCachePreemptionStorm",
        "DCGMHardwareXIDError",
        "DCGMThermalOrPowerThrottling",
        "PrometheusCardinalityBudgetExceeded",
    }.issubset(names)

    fast = next(r for r in rules if r["alert"] == "LLMInferenceTTFTFastBurn")
    # 14.4 * 0.005 = 0.072
    assert "0.072" in fast["expr"]
    assert fast["labels"]["severity"] == "page"


# ---------------------------------------------------------------------------
# 4. End-to-End Lab Runner Schema & Determinism Tests
# ---------------------------------------------------------------------------


def test_lab_p_runner_deterministic_and_writes_valid_summary(tmp_path: Path) -> None:
    out1 = tmp_path / "summary1.json"
    out2 = tmp_path / "summary2.json"
    s1 = run_lab(output_path=out1)
    s2 = run_lab(output_path=out2)

    assert out1.exists()
    loaded = json.loads(out1.read_text(encoding="utf-8"))
    assert loaded["unit"] == 94
    assert loaded["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert loaded["section_a_otel_genai"]["sanitized_off_valid"] is True
    assert loaded["section_a_otel_genai"]["sanitized_redacted_valid"] is True
    assert loaded["section_e_grafana_dashboards"]["dashboard_validation"]["valid"] is True
    assert loaded["section_e_grafana_dashboards"]["broken_dashboard_validation"]["valid"] is False

    # Exclude non-deterministic runtime_ms fields when checking determinism
    s1_det = {k: v for k, v in s1.items() if k != "runtime_ms"}
    s2_det = {k: v for k, v in s2.items() if k != "runtime_ms"}
    s1_det["section_d_dcgm_correlation"] = {
        k: v for k, v in s1_det["section_d_dcgm_correlation"].items() if k != "classification_runtime_ms"
    }
    s2_det["section_d_dcgm_correlation"] = {
        k: v for k, v in s2_det["section_d_dcgm_correlation"].items() if k != "classification_runtime_ms"
    }
    assert s1_det == s2_det
