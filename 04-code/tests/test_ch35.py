"""Comprehensive pytest suite for Unit 35 (Your first vLLM endpoint / Lab F)."""
from __future__ import annotations

import json
from pathlib import Path
import urllib.error
import urllib.request

import pytest

from labs.ch35.run_ch35 import (
    ALDERMOOR_TP4_HEALTHY_LOG,
    PINNED_VLLM_IMAGE,
    SAFFRON_BF16_FALLBACK_LOG,
    SAFFRON_CUDAGRAPH_OOM_LOG,
    SAFFRON_HEALTHY_BOOT_LOG,
    build_aldermoor_airgap_config,
    build_saffron_prod_config,
    run_lab,
)
from shlh.membudget.catalog import BINARY_GIB, DECIMAL_GB, bytes_to_gb, bytes_to_gib
from shlh.vllmserve.config import (
    VllmServeConfig,
    estimate_cuda_graph_capture_bytes,
    evaluate_dedicated_vllm_vs_serverless,
    parse_version_pair,
    render_cli_args,
    render_yaml_config,
    validate_vllm_config,
)
from shlh.vllmserve.logparse import (
    diagnose_health_and_metrics,
    parse_prometheus_metrics,
    parse_vllm_startup_log,
    reconcile_startup_log_with_framework4,
)
from shlh.vllmserve.sse_client import (
    IncrementalSSEParser,
    LoopbackVllmServer,
    consume_openai_sse_chunks,
    run_api_conformance_suite,
)


def test_01_saffron_baseline_passes_all_checks() -> None:
    cfg = build_saffron_prod_config()
    rep = validate_vllm_config(cfg)
    assert rep.passed is True
    assert rep.errors == ()
    assert rep.warnings == ()
    assert rep.framework4_budget.fits is True
    # 80 GB * 0.88 = 70.40 GB = 65.565 GiB
    assert pytest.approx(bytes_to_gb(rep.vllm_pool_bytes), rel=1e-4) == 70.4
    assert pytest.approx(bytes_to_gib(rep.vllm_pool_bytes), rel=1e-3) == 65.565
    # Exact binary/decimal ratio 1.073741824
    assert pytest.approx(bytes_to_gb(rep.available_kv_cache_bytes) / bytes_to_gib(rep.available_kv_cache_bytes), rel=1e-6) == BINARY_GIB / DECIMAL_GB


def test_02_unpinned_container_image_rejected() -> None:
    rep_latest = validate_vllm_config(
        build_saffron_prod_config(container_image="vllm/vllm-openai:latest")
    )
    assert not rep_latest.passed
    assert any(e.code == "ERR_UNPINNED_IMAGE" for e in rep_latest.errors)

    rep_tag_only = validate_vllm_config(
        build_saffron_prod_config(container_image="vllm/vllm-openai:v0.11.2")
    )
    assert not rep_tag_only.passed
    assert any(e.code == "ERR_UNPINNED_IMAGE" for e in rep_tag_only.errors)


def test_03_driver_cuda_compatibility_boundary() -> None:
    # CUDA 12.8 requires Linux driver >= 570.26
    rep_fail = validate_vllm_config(
        build_saffron_prod_config(host_driver_version="570.25", cuda_runtime_version="12.8")
    )
    assert any(e.code == "ERR_DRIVER_CUDA_MISMATCH" for e in rep_fail.errors)

    rep_pass = validate_vllm_config(
        build_saffron_prod_config(host_driver_version="570.26", cuda_runtime_version="12.8")
    )
    assert not any(e.code == "ERR_DRIVER_CUDA_MISMATCH" for e in rep_pass.errors)

    with pytest.raises(ValueError):
        parse_version_pair("570")


def test_04_rope_ceiling_and_rope_scaling_override() -> None:
    # Gemma 4 31B native max_context = 262,144
    rep_over = validate_vllm_config(build_saffron_prod_config(max_model_len=300000))
    assert any(e.code == "ERR_MAX_MODEL_LEN_EXCEEDS_ROPE" for e in rep_over.errors)

    rep_scaled = validate_vllm_config(
        build_saffron_prod_config(max_model_len=300000, rope_scaling_factor=2.0)
    )
    assert not any(e.code == "ERR_MAX_MODEL_LEN_EXCEEDS_ROPE" for e in rep_scaled.errors)


def test_05_max_model_len_exceeds_available_kv_vram() -> None:
    # gpt-oss-120b at TP=1 on H100 has ~69.7 GB weights -> leaves tiny KV cache; 65536 cannot fit 1 seq
    cfg = VllmServeConfig(
        name="120b-tp1-oom",
        model_key="gpt_oss_120b",
        accelerator_key="h100_sxm_80gb",
        model_path="/srv/models/gpt-oss-120b",
        served_model_name="test/120b",
        container_image=PINNED_VLLM_IMAGE,
        host_driver_version="570.124.06",
        cuda_runtime_version="12.8",
        weight_precision_key="mxfp4",
        kv_precision_key="bf16",
        quantization="mxfp4",
        tensor_parallel_size=1,
        max_model_len=65536,
        gpu_memory_utilization=0.90,
    )
    rep = validate_vllm_config(cfg)
    assert not rep.passed
    assert any(e.code == "ERR_MAX_MODEL_LEN_EXCEEDS_VRAM" for e in rep.errors)
    assert rep.max_concurrency_at_max_model_len < 1.0


def test_06_silent_cuda_graph_oom_vs_enforce_eager() -> None:
    # At u=0.98, outside headroom = 1.49 GiB < CUDA graph (~2.05 GiB) -> silent CUDA graph OOM
    rep_graph = validate_vllm_config(
        build_saffron_prod_config(gpu_memory_utilization=0.98, enforce_eager=False)
    )
    assert not rep_graph.passed
    assert any(e.code == "ERR_SILENT_CUDA_GRAPH_OOM" for e in rep_graph.errors)

    # With enforce_eager=True, graph pool drops to 0 bytes
    assert estimate_cuda_graph_capture_bytes(5376, 60, 64, enforce_eager=True) == 0
    rep_eager = validate_vllm_config(
        build_saffron_prod_config(gpu_memory_utilization=0.96, enforce_eager=True)
    )
    assert rep_eager.passed is True


def test_07_sidecar_vram_triggers_headroom_failure() -> None:
    # At u=0.92 with no sidecar -> passes; adding a 3.0 GiB sidecar triggers headroom error
    rep_clean = validate_vllm_config(
        build_saffron_prod_config(gpu_memory_utilization=0.92, sidecar_vram_gib=0.0)
    )
    assert rep_clean.passed is True

    rep_sidecar = validate_vllm_config(
        build_saffron_prod_config(gpu_memory_utilization=0.92, sidecar_vram_gib=3.0)
    )
    assert not rep_sidecar.passed
    assert any(
        e.code in ("ERR_ZERO_HEADROOM_OOM", "ERR_SILENT_CUDA_GRAPH_OOM")
        for e in rep_sidecar.errors
    )


def test_08_missing_served_model_name_and_unauth_public_bind() -> None:
    rep_name = validate_vllm_config(build_saffron_prod_config(served_model_name=None))
    assert any(e.code == "ERR_MISSING_SERVED_MODEL_NAME" for e in rep_name.errors)

    rep_pub = validate_vllm_config(
        build_saffron_prod_config(host="0.0.0.0", api_key_env=None, behind_tls_proxy=False)
    )
    codes = {e.code for e in rep_pub.errors}
    assert "ERR_UNAUTH_PUBLIC_BIND" in codes
    assert "ERR_PLAINTEXT_PUBLIC_BIND" in codes


def test_09_inline_api_key_warns_and_never_renders_in_cli_or_yaml() -> None:
    cfg = build_saffron_prod_config(api_key_inline="sk-leak-secret-12345")
    rep = validate_vllm_config(cfg)
    assert any(w.code == "WARN_INLINE_API_KEY" for w in rep.warnings)

    cli_str = " ".join(render_cli_args(cfg))
    yaml_str = render_yaml_config(cfg)
    assert "sk-leak-secret-12345" not in cli_str
    assert "sk-leak-secret-12345" not in yaml_str
    assert "--served-model-name saffron/gemma4-31b-fp8" in cli_str
    assert "served-model-name: saffron/gemma4-31b-fp8" in yaml_str


def test_10_batched_tokens_invariant_and_prefix_cache_warning() -> None:
    rep_bad = validate_vllm_config(
        build_saffron_prod_config(max_num_seqs=128, max_num_batched_tokens=64)
    )
    assert any(e.code == "ERR_BATCHED_TOKENS_LT_SEQS" for e in rep_bad.errors)

    rep_nopc = validate_vllm_config(
        build_saffron_prod_config(enable_prefix_caching=False, workload_expected_prefix_hit=0.65)
    )
    assert any(w.code == "WARN_PREFIX_CACHING_DISABLED" for w in rep_nopc.warnings)


def test_11_aldermoor_airgap_validation_passes_and_rejects_online_config() -> None:
    rep_ok = validate_vllm_config(build_aldermoor_airgap_config())
    assert rep_ok.passed is True
    assert rep_ok.max_concurrency_at_max_model_len > 150.0

    rep_bad = validate_vllm_config(
        build_aldermoor_airgap_config(
            model_path="openai/gpt-oss-120b",
            hf_hub_offline=False,
            weight_manifest_sha256="not-a-valid-sha",
        )
    )
    codes = {e.code for e in rep_bad.errors}
    assert codes == {
        "ERR_AIRGAP_ONLINE_RESOLVE",
        "ERR_AIRGAP_HUB_ENV_UNSET",
        "ERR_AIRGAP_MANIFEST_UNVERIFIED",
    }


def test_12_startup_log_parser_extracts_exact_fields() -> None:
    tel = parse_vllm_startup_log(SAFFRON_HEALTHY_BOOT_LOG)
    assert tel.vllm_version == "0.11.2"
    assert tel.model_weights_gib == pytest.approx(30.241)
    assert tel.total_gpu_memory_gib == pytest.approx(74.51)
    assert tel.gpu_memory_utilization == pytest.approx(0.88)
    assert tel.pool_limit_gib == pytest.approx(65.57)
    assert tel.kv_cache_gib == pytest.approx(32.23)
    assert tel.kv_cache_tokens == 373504
    assert tel.gpu_blocks == 23344
    assert tel.max_model_len_reported == 16384
    assert tel.max_concurrency_reported == pytest.approx(22.80)
    assert tel.cuda_graph_gib == pytest.approx(2.18)
    assert tel.listen_url == "http://127.0.0.1:8000"
    assert tel.oom_detected is False


def test_13_startup_log_reconciliation_healthy_vs_bf16_fallback_anomaly() -> None:
    tel_ok = parse_vllm_startup_log(SAFFRON_HEALTHY_BOOT_LOG)
    rec_ok = reconcile_startup_log_with_framework4(
        tel_ok, "gemma4_31b", "h100_sxm_80gb", "fp8", "bf16", tp_degree=1
    )
    assert rec_ok.status == "MATCH"
    assert abs(rec_ok.weights_delta_pct) < 2.0
    assert abs(rec_ok.kv_cache_delta_pct) < 3.0

    tel_bf16 = parse_vllm_startup_log(SAFFRON_BF16_FALLBACK_LOG)
    rec_bf16 = reconcile_startup_log_with_framework4(
        tel_bf16, "gemma4_31b", "h100_sxm_80gb", "fp8", "bf16", tp_degree=1
    )
    assert rec_bf16.status == "ANOMALY"
    assert rec_bf16.weights_delta_pct > 80.0
    assert rec_bf16.kv_cache_delta_pct < -80.0


def test_14_oom_log_detected_and_refuses_normal_reconciliation() -> None:
    tel_oom = parse_vllm_startup_log(SAFFRON_CUDAGRAPH_OOM_LOG)
    assert tel_oom.oom_detected is True
    assert len(tel_oom.oom_lines) == 1
    assert tel_oom.listen_url is None
    with pytest.raises(ValueError, match="OOM"):
        reconcile_startup_log_with_framework4(
            tel_oom, "gemma4_31b", "h100_sxm_80gb", "fp8", "bf16", tp_degree=1
        )


def test_15_aldermoor_tp4_boot_reconciles_within_tolerance() -> None:
    tel = parse_vllm_startup_log(ALDERMOOR_TP4_HEALTHY_LOG)
    rec = reconcile_startup_log_with_framework4(
        tel, "gpt_oss_120b", "h100_sxm_80gb", "mxfp4", "bf16", tp_degree=4
    )
    assert rec.status == "MATCH"
    assert abs(rec.weights_delta_pct) < 2.0
    assert abs(rec.kv_cache_delta_pct) < 3.0
    assert rec.residual_free_after_graph_gib is not None
    assert rec.residual_free_after_graph_gib > 5.0


def test_16_prometheus_metrics_parser_and_four_probe_states() -> None:
    txt = (
        "# HELP vllm:num_requests_running running\n"
        'vllm:num_requests_running{model_name="m"} 5\n'
        'vllm:num_requests_waiting{model_name="m"} 0\n'
        'vllm:kv_cache_usage_perc{model_name="m"} 0.25\n'
        'vllm:num_preemptions_total{model_name="m"} 0\n'
    )
    parsed = parse_prometheus_metrics(txt)
    assert parsed["vllm:num_requests_running"] == 5.0
    assert parsed["vllm:kv_cache_usage_perc"] == pytest.approx(0.25)

    st_boot = diagnose_health_and_metrics(503, "")
    assert st_boot.state == "STARTING_OR_DRAINING"
    assert st_boot.ready_for_traffic is False
    assert st_boot.liveness_ok is True

    st_ok = diagnose_health_and_metrics(200, txt, seconds_since_last_token_completed=0.1)
    assert st_ok.state == "HEALTHY"
    assert st_ok.ready_for_traffic is True

    st_sat = diagnose_health_and_metrics(
        200,
        'vllm:num_requests_running 20\nvllm:num_requests_waiting 50\nvllm:kv_cache_usage_perc 0.95\n',
        seconds_since_last_token_completed=0.5,
    )
    assert st_sat.state == "SATURATED_BACKPRESSURE"
    assert st_sat.liveness_ok is True  # Do NOT kill saturated pod

    st_wedged = diagnose_health_and_metrics(
        200,
        'vllm:num_requests_running 6\nvllm:num_requests_waiting 12\nvllm:kv_cache_usage_perc 0.55\n',
        seconds_since_last_token_completed=120.0,
    )
    assert st_wedged.state == "WEDGED_WORKER"
    assert st_wedged.liveness_ok is False


def test_17_sse_parser_handles_every_chunk_size_1_to_64_with_utf8() -> None:
    raw = (
        b": ping\n\n"
        b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"\xe0\xa4\xa8\xe0\xa4\xae\xe0\xa4\xb8\xe0\xa5\x8d\xe0\xa4\xa4\xe0\xa5\x87 \xe2\x82\xac500"},"finish_reason":null}]}\n\n'
        b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":7,"total_tokens":49}}\n\n'
        b"data: [DONE]\n\n"
    )
    for size in range(1, 65):
        chunks = [raw[i : i + size] for i in range(0, len(raw), size)]
        res = consume_openai_sse_chunks(chunks)
        assert res.text == "नमस्ते €500", f"Failed at chunk size {size}"
        assert res.saw_done_sentinel is True
        assert res.finish_reason == "stop"
        assert res.usage == {"prompt_tokens": 42, "completion_tokens": 7, "total_tokens": 49}
        assert res.parse_errors == []


def test_18_sse_parser_reports_malformed_json_frame_without_crashing() -> None:
    parser = IncrementalSSEParser()
    events = parser.feed(b"data: {broken_json\n\ndata: [DONE]\n\n") + parser.finish()
    assert len(events) == 2
    assert events[0].payload is None
    assert events[1].is_done is True

    summary = consume_openai_sse_chunks([b"data: {broken_json\n\ndata: [DONE]\n\n"])
    assert len(summary.parse_errors) == 1
    assert summary.saw_done_sentinel is True


def test_19_loopback_vllm_server_full_conformance_and_503_boot_gate() -> None:
    with LoopbackVllmServer(
        served_model_name="saffron/gemma4-31b-fp8",
        api_key="sk-test-xyz",
    ) as srv:
        # Simulate initializing state -> /health returns 503
        srv.state.ready = False
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{srv.base_url}/health", timeout=3.0)
        assert exc_info.value.code == 503

        # Transition to ready -> all 10 conformance checks pass
        srv.state.ready = True
        report = run_api_conformance_suite(
            base_url=srv.base_url,
            api_key="sk-test-xyz",
            served_model_name="saffron/gemma4-31b-fp8",
            split_chunk_size_bytes=5,
        )
        assert report["all_passed"] is True
        assert report["passed_count"] == 10
        assert report["total_checks"] == 10
        assert "GST नोटिस" in str(report["sse_reassembled_text"])


def test_20_nilgiri_vs_saffron_dedicated_economics() -> None:
    nilgiri = evaluate_dedicated_vllm_vs_serverless(
        organisation="Nilgiri Labs",
        monthly_input_mtok=120.0,
        monthly_output_mtok=24.0,
        current_api_spend_usd=1900.0,
        ops_fte_fraction=0.25,
    )
    assert nilgiri.serverless_monthly_usd == pytest.approx(32.40)
    assert nilgiri.dedicated_total_monthly_usd > nilgiri.current_api_spend_usd * 2.0
    assert nilgiri.gpu_effective_utilisation_pct < 2.0
    assert nilgiri.recommendation == "DO_NOT_SELF_HOST_VLLM_USE_SERVERLESS_OR_LOCAL_BOX"

    # High-volume tenant (> 20B input tokens/mo) crosses break-even to DEDICATED_VLLM
    large = evaluate_dedicated_vllm_vs_serverless(
        organisation="High-volume enterprise",
        monthly_input_mtok=20000.0,
        monthly_output_mtok=4000.0,
        current_api_spend_usd=60000.0,
        ops_fte_fraction=0.25,
    )
    assert large.recommendation == "DEDICATED_VLLM"
    assert large.dedicated_total_monthly_usd < large.serverless_monthly_usd


def test_21_config_boundary_validation_raises_on_invalid_params() -> None:
    with pytest.raises(ValueError):
        build_saffron_prod_config(gpu_memory_utilization=1.05)
    with pytest.raises(ValueError):
        build_saffron_prod_config(tensor_parallel_size=0)
    with pytest.raises(ValueError):
        build_saffron_prod_config(max_model_len=64)
    with pytest.raises(ValueError):
        build_saffron_prod_config(port=70000)


def test_22_lab_runner_and_summary_json_schema_invariants() -> None:
    summary = run_lab()
    assert summary["unit"] == 35
    assert summary["section_a_saffron_baseline"]["validation"]["passed"] is True
    assert all(not r["passed"] for r in summary["section_b_failure_traps"])
    assert summary["section_c_startup_logs"]["saffron_healthy_reconciliation"]["status"] == "MATCH"
    assert summary["section_c_startup_logs"]["saffron_bf16_fallback_reconciliation"]["status"] == "ANOMALY"
    assert summary["section_c_startup_logs"]["aldermoor_tp4_reconciliation"]["status"] == "MATCH"
    assert summary["section_d_api_and_probes"]["loopback_conformance"]["all_passed"] is True
    assert summary["section_d_api_and_probes"]["sse_multibyte_split_sizes_passed"] == 64

    summary_path = Path(__file__).resolve().parents[1] / "runs" / "ch35" / "summary.json"
    assert summary_path.exists()
    disk_data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert disk_data["unit"] == 35
    assert disk_data["execution_status"]["live_gpu_vllm_serving"].startswith("NOT EXECUTED")
