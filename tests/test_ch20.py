"""Rigorous test suite for Chapter 20: desk-side tier calculators, queueing simulator, TCO, and Lab 20.1."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest

from shlh.deskside import (
    DESKSIDE_CATALOGUE,
    GB,
    GIB,
    MODELS_BY_NAME,
    CloudAlternative,
    DesksideTCOConfig,
    TeamWorkload,
    active_read_bytes,
    allreduce_step_overhead_ms,
    attention_prefill_flops,
    audit_proxy_hygiene,
    compute_deskside_monthly_tco,
    decode_metrics,
    find_concurrency_ceiling,
    fit_check,
    max_params_billion,
    mg1_mean_wait_s,
    monthly_api_spend_usd,
    payback_months,
    prefill_time_s,
    ridge_point_flops_per_byte,
    roofline_attainable_tflops,
    serverless_breakeven_mtok,
    simulate_team_workload,
    ups_runtime_minutes,
    weight_bytes,
)


def test_decimal_gb_vs_binary_gib_and_usable_memory():
    mac128 = DESKSIDE_CATALOGUE["mac_studio_m5_max_128"]
    gb10 = DESKSIDE_CATALOGUE["dgx_spark_gb10_128"]
    rtx5090 = DESKSIDE_CATALOGUE["workstation_2x_rtx5090_64"]

    assert math.isclose(mac128.usable_memory_gb, 96.0, rel_tol=1e-9)
    assert math.isclose(mac128.total_memory_gib, 128.0 * GB / GIB, rel_tol=1e-9)
    assert mac128.total_memory_gib < mac128.total_memory_gb
    assert math.isclose(gb10.usable_memory_gb, 108.8, rel_tol=1e-9)
    assert math.isclose(rtx5090.usable_memory_gb, 64.0 * 0.92, rel_tol=1e-9)


def test_nilgiri_128gb_max_params_and_qwen397_rejection():
    mac128 = DESKSIDE_CATALOGUE["mac_studio_m5_max_128"]
    assert math.isclose(max_params_billion(96.0, 4.25), 180.70588, rel_tol=1e-4)

    qwen397 = MODELS_BY_NAME["Qwen3.5-397B-A17B"]
    w_gb = weight_bytes(qwen397, "MXFP4 (g32)") / GB
    assert math.isclose(w_gb, 210.90625, rel_tol=1e-5)

    res_qwen = fit_check(mac128, qwen397, "MXFP4 (g32)", 16384, slots=1)
    assert res_qwen["fits"] is False
    assert res_qwen["max_slots"] == 0

    for name, fmt in (
        ("gpt-oss-20b", "MXFP4 (g32)"),
        ("Gemma 4 26B-A4B", "MLX 4-bit (g64)"),
        ("Gemma 4 31B", "MLX 4-bit (g64)"),
    ):
        res = fit_check(mac128, MODELS_BY_NAME[name], fmt, 16384, slots=4, shared_prefix_tokens=2500)
        assert res["fits"] is True
        assert res["max_slots"] >= 100


def test_roofline_ridge_point_and_attainable_knee():
    mac128 = DESKSIDE_CATALOGUE["mac_studio_m5_max_128"]
    gb10 = DESKSIDE_CATALOGUE["dgx_spark_gb10_128"]

    ridge_mac = ridge_point_flops_per_byte(mac128, use_effective_bw=True)
    ridge_gb10 = ridge_point_flops_per_byte(gb10, use_effective_bw=True)
    assert math.isclose(ridge_mac, 43.0 * 1e3 / (614.0 * 0.75), rel_tol=1e-9)
    assert math.isclose(ridge_gb10, 110.0 * 1e3 / (273.0 * 0.76), rel_tol=1e-9)
    # DGX Spark has >5x higher arithmetic-intensity ridge than M5 Max (strong compute, narrow LPDDR5X)
    assert ridge_gb10 > 5.0 * ridge_mac

    # Below ridge: strictly linear in intensity; at/above ridge: clamped at achieved_prefill_tflops
    half_ridge = ridge_mac / 2.0
    assert math.isclose(
        roofline_attainable_tflops(mac128, half_ridge),
        mac128.achieved_prefill_tflops / 2.0,
        rel_tol=1e-9,
    )
    assert math.isclose(
        roofline_attainable_tflops(mac128, ridge_mac * 3.0),
        mac128.achieved_prefill_tflops,
        rel_tol=1e-9,
    )


def test_moe_vs_dense_active_weight_reads_across_batch():
    g31 = MODELS_BY_NAME["Gemma 4 31B"]
    g26 = MODELS_BY_NAME["Gemma 4 26B-A4B"]

    # Dense reads identical weight bytes regardless of batch size
    w1_dense = active_read_bytes(g31, "MLX 4-bit (g64)", batch_size=1)
    w16_dense = active_read_bytes(g31, "MLX 4-bit (g64)", batch_size=16)
    assert math.isclose(w1_dense, w16_dense, rel_tol=1e-12)

    # MoE reads strictly more experts as batch grows, bounded by total weight bytes
    reads = [active_read_bytes(g26, "MLX 4-bit (g64)", batch_size=b) for b in (1, 2, 4, 8, 16, 64)]
    total_w = weight_bytes(g26, "MLX 4-bit (g64)")
    assert all(reads[i] < reads[i + 1] for i in range(len(reads) - 1))
    assert reads[-1] <= total_w
    # At batch=16 on 128-expert top-8 MoE, activated weights exceed 4x batch=1 weights
    assert reads[4] > 4.0 * reads[0]


def test_incremental_attention_prefill_flops_additivity():
    # Splitting prompt A+B into chunk A (from 0) + chunk B (after cached A) must sum identically
    for name in ("Gemma 4 31B", "Gemma 4 26B-A4B", "gpt-oss-20b", "Qwen3.6-35B-A3B"):
        m = MODELS_BY_NAME[name]
        whole = attention_prefill_flops(m, 6000, cached_prefix_tokens=0)
        part1 = attention_prefill_flops(m, 2500, cached_prefix_tokens=0)
        part2 = attention_prefill_flops(m, 3500, cached_prefix_tokens=2500)
        assert math.isclose(whole, part1 + part2, rel_tol=1e-12)


def test_allreduce_overhead_single_vs_multi_device():
    single = DESKSIDE_CATALOGUE["mac_studio_m5_ultra_512"]
    tb5 = DESKSIDE_CATALOGUE["mac_studio_2x_m5_ultra_tb5"]
    rtx5090 = DESKSIDE_CATALOGUE["workstation_2x_rtx5090_64"]

    assert allreduce_step_overhead_ms(single, "Qwen3.5-397B-A17B", 1) == 0.0
    ar_tb5_b1 = allreduce_step_overhead_ms(tb5, "Qwen3.5-397B-A17B", 1)
    ar_tb5_b8 = allreduce_step_overhead_ms(tb5, "Qwen3.5-397B-A17B", 8)
    ar_pcie_b1 = allreduce_step_overhead_ms(rtx5090, "Gemma 4 31B", 1)

    assert ar_tb5_b1 > 2.0  # 120 collectives x 18 us = 2.16 ms latency floor alone
    assert ar_tb5_b8 > ar_tb5_b1
    assert ar_pcie_b1 < ar_tb5_b1


def test_prefix_sharing_increases_memory_slot_capacity():
    mac128 = DESKSIDE_CATALOGUE["mac_studio_m5_max_128"]
    g31 = MODELS_BY_NAME["Gemma 4 31B"]

    no_share = fit_check(mac128, g31, "MLX 4-bit (g64)", 16384, slots=8, shared_prefix_tokens=0)
    shared = fit_check(mac128, g31, "MLX 4-bit (g64)", 16384, slots=8, shared_prefix_tokens=8000)

    assert shared["kv_total_gb"] < no_share["kv_total_gb"]
    assert shared["max_slots"] > no_share["max_slots"]


def test_dgx_spark_vs_mac_studio_prefill_decode_inversion():
    mac128 = DESKSIDE_CATALOGUE["mac_studio_m5_max_128"]
    gb10 = DESKSIDE_CATALOGUE["dgx_spark_gb10_128"]
    g31 = MODELS_BY_NAME["Gemma 4 31B"]

    pp_mac = prefill_time_s(mac128, g31, 8192, fmt="MLX 4-bit (g64)")
    pp_gb10 = prefill_time_s(gb10, g31, 8192, fmt="MLX 4-bit (g64)")
    dec_mac = decode_metrics(mac128, g31, "MLX 4-bit (g64)", 8192, batch_size=1)["per_user_tok_s"]
    dec_gb10 = decode_metrics(gb10, g31, "MLX 4-bit (g64)", 8192, batch_size=1)["per_user_tok_s"]

    # Fundamental roofline trade-off: GB10 prefills >2x faster, Mac Studio decodes >2x faster
    assert pp_gb10 * 2.0 < pp_mac
    assert dec_mac > 2.0 * dec_gb10


def test_mg1_pollaczek_khinchine_formula_and_instability():
    # At rho = 0.5, E[S] = 4.0, C_s = 1.0 (M/M/1): W_q = (0.5 * 4 / 1.0) * (1 + 1) / 2 = 2.0?
    # Exact: (rho * E[S] / (2*(1-rho))) * (1 + C_s^2) = (0.5 * 4 / 1.0) * 2 = 4.0 s!
    assert math.isclose(mg1_mean_wait_s(0.125, 4.0, service_cv=1.0), 4.0, rel_tol=1e-9)
    # Deterministic service (C_s = 0, M/D/1) cuts mean wait in half
    assert math.isclose(mg1_mean_wait_s(0.125, 4.0, service_cv=0.0), 2.0, rel_tol=1e-9)
    # Zero arrivals -> zero wait
    assert mg1_mean_wait_s(0.0, 4.0, service_cv=0.5) == 0.0
    # Unstable queue rho >= 1 -> inf
    assert math.isinf(mg1_mean_wait_s(0.25, 4.0, service_cv=0.5))
    assert math.isinf(mg1_mean_wait_s(0.30, 4.0, service_cv=0.5))


def test_simulation_determinism_and_memory_rejection():
    mac128 = DESKSIDE_CATALOGUE["mac_studio_m5_max_128"]
    g26 = MODELS_BY_NAME["Gemma 4 26B-A4B"]
    qwen397 = MODELS_BY_NAME["Qwen3.5-397B-A17B"]
    wl = TeamWorkload("det_test", 6, 12.0, 4096, 2000, 250, 16384)

    r1 = simulate_team_workload(mac128, g26, "MLX 4-bit (g64)", wl, configured_slots=4, num_requests=60, seed=42)
    r2 = simulate_team_workload(mac128, g26, "MLX 4-bit (g64)", wl, configured_slots=4, num_requests=60, seed=42)
    assert r1 == r2
    assert r1.fits_memory is True
    assert r1.requests_completed == 60

    r_oom = simulate_team_workload(mac128, qwen397, "MXFP4 (g32)", wl, configured_slots=2, num_requests=60, seed=42)
    assert r_oom.fits_memory is False
    assert r_oom.sla_pass is False
    assert r_oom.binding_bottleneck == "memory_slots"


def test_radix_prefix_cache_outperforms_naive_slot_eviction():
    mac128 = DESKSIDE_CATALOGUE["mac_studio_m5_max_128"]
    g26 = MODELS_BY_NAME["Gemma 4 26B-A4B"]
    wl = TeamWorkload("nilgiri_6u", 6, 12.0, 4096, 2500, 350, 16384, burst_multiplier=1.5)

    radix = simulate_team_workload(
        mac128, g26, "MLX 4-bit (g64)", wl, configured_slots=4, radix_prefix_cache=True, chunked_prefill_tokens=512, num_requests=150
    )
    naive = simulate_team_workload(
        mac128, g26, "MLX 4-bit (g64)", wl, configured_slots=4, radix_prefix_cache=False, chunked_prefill_tokens=0, num_requests=150
    )
    assert radix.effective_prefix_hit_rate > 0.95
    assert naive.effective_prefix_hit_rate < 0.60
    assert radix.ttft_p50_s < naive.ttft_p50_s


def test_chunked_prefill_eliminates_multi_second_itl_freezes():
    ultra256 = DESKSIDE_CATALOGUE["mac_studio_m5_ultra_256"]
    g31 = MODELS_BY_NAME["Gemma 4 31B"]
    wl = TeamWorkload("interference_24u", 24, 10.0, 8000, 2000, 300, 16384, burst_multiplier=1.2)

    no_chunk = simulate_team_workload(
        ultra256, g31, "MLX 4-bit (g64)", wl, configured_slots=6, chunked_prefill_tokens=0, num_requests=120
    )
    chunked = simulate_team_workload(
        ultra256, g31, "MLX 4-bit (g64)", wl, configured_slots=6, chunked_prefill_tokens=512, num_requests=120
    )
    # Chunking slashes worst-case inter-token stall by >10x
    assert chunked.itl_max_ms * 10.0 < no_chunk.itl_max_ms


def test_saffron_45_engineer_ceiling_triggers_datacentre_transition():
    g26 = MODELS_BY_NAME["Gemma 4 26B-A4B"]
    wl = TeamWorkload("saffron_45", 45, 27.0, 14000, 9000, 800, 24576, ttft_p95_sla_s=3.0, min_per_user_tok_s=15.0, burst_multiplier=1.4)

    ultra_res = find_concurrency_ceiling(
        DESKSIDE_CATALOGUE["mac_studio_m5_ultra_256"], g26, "MLX 4-bit (g64)", wl, [12, 24, 30, 45], configured_slots=8, num_requests=120
    )
    h100_res = find_concurrency_ceiling(
        DESKSIDE_CATALOGUE["ref_h100_sxm_80"], g26, "MLX 4-bit (g64)", wl, [12, 24, 30, 45], configured_slots=16, num_requests=120
    )
    assert ultra_res["max_passing_users"] < 45
    assert h100_res["max_passing_users"] == 45


def test_aldermoor_single_analyst_mac_studio_boundary():
    ultra512 = DESKSIDE_CATALOGUE["mac_studio_m5_ultra_512"]
    h100 = DESKSIDE_CATALOGUE["ref_h100_sxm_80"]
    gpt120 = MODELS_BY_NAME["gpt-oss-120b"]
    qwen397 = MODELS_BY_NAME["Qwen3.5-397B-A17B"]

    assert fit_check(ultra512, gpt120, "MXFP4 (g32)", 32768, slots=1)["fits"] is True
    assert fit_check(ultra512, qwen397, "MXFP4 (g32)", 32768, slots=1)["fits"] is True

    mac_pp = prefill_time_s(ultra512, gpt120, 32768, fmt="MXFP4 (g32)")
    h100_pp = prefill_time_s(h100, gpt120, 32768, fmt="MXFP4 (g32)")
    mac_b32 = decode_metrics(ultra512, gpt120, "MXFP4 (g32)", 32768, batch_size=32)

    assert mac_pp > 5.0 * h100_pp
    assert mac_b32["per_user_tok_s"] < 12.0


def test_deskside_monthly_tco_accounting_identity():
    mac128 = DESKSIDE_CATALOGUE["mac_studio_m5_max_128"]
    cfg = DesksideTCOConfig(
        amortisation_months=36,
        ups_capex_usd=450.0,
        network_capex_usd=250.0,
        warranty_annual_usd=150.0,
        duty_cycle_load=0.30,
        electricity_usd_per_kwh=0.12,
        office_cooling_factor=1.25,
        ops_fte_fraction=0.05,
        fte_monthly_usd=2829.0,
    )
    tco = compute_deskside_monthly_tco(mac128, cfg, inr_per_usd=90.0)
    parts_sum = (
        tco.hardware_amort_usd
        + tco.infra_amort_usd
        + tco.warranty_monthly_usd
        + tco.electricity_monthly_usd
        + tco.ops_monthly_usd
    )
    assert math.isclose(tco.total_monthly_usd, parts_sum, abs_tol=0.03)
    assert math.isclose(tco.total_monthly_inr, tco.total_monthly_usd * 90.0, abs_tol=1.5)
    assert tco.capex_total_usd == 4900.0


def test_serverless_breakeven_closed_form_identity():
    alt = CloudAlternative("serverless", "serverless_api", fixed_monthly_usd=50.0, input_usd_per_mtok=0.15, cached_input_usd_per_mtok=0.03, output_usd_per_mtok=0.60)
    target_usd = 350.0
    mtok = serverless_breakeven_mtok(target_usd, alt, input_share=0.45, cached_share=0.40, output_share=0.15)
    check_usd = monthly_api_spend_usd(alt, mtok * 0.45, mtok * 0.40, mtok * 0.15)
    assert math.isclose(check_usd, target_usd, rel_tol=1e-9)


def test_payback_months_boundary_cases():
    assert math.isclose(payback_months(4900.0, 1000.0), 4.9, rel_tol=1e-9)
    assert math.isinf(payback_months(4900.0, 0.0))
    assert math.isinf(payback_months(4900.0, -50.0))
    with pytest.raises(ValueError):
        payback_months(-100.0, 500.0)


def test_ups_runtime_sizing_and_overload():
    # 4x RTX 4090 (1,850 W + 40 W switch) overloads a 1,500 VA (1,350 W) UPS
    assert ups_runtime_minutes(1500, 0.9, 1890.0) == 0.0
    # Same tower gets >7 minutes on a 3,000 VA (2,700 W) online UPS
    assert ups_runtime_minutes(3000, 0.9, 1890.0) > 7.0
    # Mac Studio M5 Max gets >40 minutes on 1,500 VA
    assert ups_runtime_minutes(1500, 0.9, 185.0) > 40.0


def test_proxy_hygiene_audit_controls():
    hardened = {
        "engine_bind": "127.0.0.1",
        "tls_enabled": True,
        "auth_mode": "oidc",
        "max_concurrent_per_user": 2,
        "rpm_limit": 20,
        "max_tokens_cap": 2048,
        "audit_log_days": 30,
        "egress_blocked": True,
    }
    ok = audit_proxy_hygiene(hardened)
    assert ok["passed"] is True
    assert ok["checks_passed"] == 7
    assert ok["findings"] == []

    # Breaking a single control (binding raw engine to 0.0.0.0) fails specifically
    broken = dict(hardened, engine_bind="0.0.0.0")
    bad = audit_proxy_hygiene(broken)
    assert bad["passed"] is False
    assert bad["checks_passed"] == 6
    assert len(bad["findings"]) == 1
    assert "0.0.0.0" in bad["findings"][0]


def test_invalid_inputs_raise_value_error():
    mac128 = DESKSIDE_CATALOGUE["mac_studio_m5_max_128"]
    g31 = MODELS_BY_NAME["Gemma 4 31B"]

    with pytest.raises(ValueError):
        weight_bytes(g31, "NONEXISTENT_FMT")
    with pytest.raises(ValueError):
        active_read_bytes(g31, "MLX 4-bit (g64)", batch_size=0)
    with pytest.raises(ValueError):
        fit_check(mac128, g31, "MLX 4-bit (g64)", 4096, slots=1, shared_prefix_tokens=8192)
    with pytest.raises(ValueError):
        serverless_breakeven_mtok(300.0, CloudAlternative("x", "serverless_api", 0, 0.15, 0.03, 0.6), input_share=0.5, cached_share=0.5, output_share=0.5)
    with pytest.raises(ValueError):
        compute_deskside_monthly_tco(mac128, DesksideTCOConfig(duty_cycle_load=1.5))


def test_lab_ch20_cli_and_summary_json_invariants():
    code_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lab_script = os.path.join(code_root, "labs", "ch20", "run_ch20.py")
    summary_path = os.path.join(code_root, "runs", "ch20", "summary.json")

    env = dict(os.environ, PYTHONPATH=code_root)
    proc = subprocess.run([sys.executable, lab_script], cwd=code_root, env=env, capture_output=True, text=True, check=True)
    assert "EXECUTED — PASS" in proc.stdout
    assert os.path.isfile(summary_path)

    with open(summary_path, encoding="utf-8") as fh:
        data = json.load(fh)

    assert data["unit"] == 20
    assert len(data["section_a_catalogue"]) == 9
    assert math.isclose(data["section_b_nilgiri"]["max_params_mxfp4_b_at_96gb"], 180.71, abs_tol=0.02)
    assert data["section_f_economics"]["proxy_hygiene_hardened"]["passed"] is True
    assert data["section_f_economics"]["proxy_hygiene_naive"]["checks_passed"] == 0
    assert data["section_f_economics"]["nilgiri_economics"]["cash_payback_months"] < 6.0
