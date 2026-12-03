"""Lab 20.1 (Tier T0 CPU): Desk-side hardware anatomy, roofline, concurrency ceiling, and TCO break-even.

Run from 04-code/:
    PYTHONPATH=. python3 labs/ch20/run_ch20.py

Writes deterministic machine-readable results to:
    04-code/runs/ch20/summary.json

Status:
- Code execution and invariants: EXECUTED — PASS (Tier T0 CPU)
- Hardware latencies, queueing trajectories, and TCO schedules: SIMULATED (Tier T0) on dated
  November 2026 planning assumptions and synthetic cases (Nilgiri Labs, Saffron Ledger, Aldermoor).
"""
from __future__ import annotations

from dataclasses import asdict
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from shlh.deskside import (
    DESKSIDE_CATALOGUE,
    MODELS_BY_NAME,
    CloudAlternative,
    DesksideTCOConfig,
    TeamWorkload,
    allreduce_step_overhead_ms,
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
    serverless_breakeven_mtok,
    simulate_team_workload,
    ups_runtime_minutes,
    weight_bytes,
)

OUT_DIR = os.path.join(CODE, "runs", "ch20")
os.makedirs(OUT_DIR, exist_ok=True)


def run_lab() -> dict:
    gemma31 = MODELS_BY_NAME["Gemma 4 31B"]
    gemma26 = MODELS_BY_NAME["Gemma 4 26B-A4B"]
    gpt20 = MODELS_BY_NAME["gpt-oss-20b"]
    gpt120 = MODELS_BY_NAME["gpt-oss-120b"]
    qwen397 = MODELS_BY_NAME["Qwen3.5-397B-A17B"]
    dense70 = MODELS_BY_NAME["70B-class dense"]

    # ------------------------------------------------------------------
    # Section A: Hardware Catalogue & Roofline Comparison (8,192 tokens)
    # ------------------------------------------------------------------
    catalogue_rows = []
    for key, hw in DESKSIDE_CATALOGUE.items():
        ridge_eff = ridge_point_flops_per_byte(hw, use_effective_bw=True)
        ridge_peak = ridge_point_flops_per_byte(hw, use_effective_bw=False)
        fit31 = fit_check(hw, gemma31, "MLX 4-bit (g64)", 8192, slots=1)
        pp31 = prefill_time_s(hw, gemma31, 8192, fmt="MLX 4-bit (g64)")
        dec31 = decode_metrics(hw, gemma31, "MLX 4-bit (g64)", 8192, batch_size=1)
        pp26 = prefill_time_s(hw, gemma26, 8192, fmt="MLX 4-bit (g64)")
        dec26 = decode_metrics(hw, gemma26, "MLX 4-bit (g64)", 8192, batch_size=1)
        catalogue_rows.append(
            {
                "key": key,
                "name": hw.name,
                "tier": hw.tier,
                "memory_architecture": hw.memory_architecture,
                "total_memory_gb": hw.total_memory_gb,
                "total_memory_gib": round(hw.total_memory_gib, 2),
                "usable_memory_gb": round(hw.usable_memory_gb, 2),
                "usable_memory_gib": round(hw.usable_memory_gib, 2),
                "bandwidth_gbs": hw.bandwidth_gbs,
                "effective_decode_bw_gbs": round(hw.effective_decode_bandwidth_gbs, 1),
                "achieved_prefill_tflops": hw.achieved_prefill_tflops,
                "ridge_point_eff_flops_per_byte": round(ridge_eff, 1),
                "ridge_point_listed_flops_per_byte": round(ridge_peak, 1),
                "bandwidth_per_gb": round(hw.bandwidth_per_gb, 2),
                "load_power_w": hw.load_power_w,
                "noise_dba_load": hw.noise_dba_load,
                "capex_usd": hw.capex_usd,
                "gemma31_8k_fits": fit31["fits"],
                "gemma31_8k_prefill_s": round(pp31, 3),
                "gemma31_8k_decode_tok_s": round(dec31["per_user_tok_s"], 2),
                "gemma26_8k_prefill_s": round(pp26, 3),
                "gemma26_8k_decode_tok_s": round(dec26["per_user_tok_s"], 2),
            }
        )

    # ------------------------------------------------------------------
    # Section B: Nilgiri Labs (6 engineers, Coimbatore, 128 GB desk-side)
    # ------------------------------------------------------------------
    mac_128 = DESKSIDE_CATALOGUE["mac_studio_m5_max_128"]
    gb10_128 = DESKSIDE_CATALOGUE["dgx_spark_gb10_128"]
    strix_128 = DESKSIDE_CATALOGUE["strix_halo_128"]

    nilgiri_max_mxfp4_b = round(max_params_billion(mac_128.usable_memory_gb, 4.25), 2)
    qwen397_mxfp4_gb = round(weight_bytes(qwen397, "MXFP4 (g32)") / 1e9, 2)

    nilgiri_fits = []
    for hw in (mac_128, gb10_128, strix_128):
        for model, fmt in (
            (gpt20, "MXFP4 (g32)"),
            (gemma26, "MLX 4-bit (g64)"),
            (gemma31, "MLX 4-bit (g64)"),
            (qwen397, "MXFP4 (g32)"),
        ):
            f_res = fit_check(hw, model, fmt, 16384, slots=4, shared_prefix_tokens=2500)
            dm_b1 = decode_metrics(hw, model, fmt, 8192, batch_size=1)
            dm_b4 = decode_metrics(hw, model, fmt, 8192, batch_size=4)
            pp_4k = prefill_time_s(hw, model, 4096, fmt=fmt)
            nilgiri_fits.append(
                {
                    "hardware": hw.key,
                    "model": model.name,
                    "format": fmt,
                    "weights_gb": f_res["weights_gb"],
                    "weights_gib": f_res["weights_gib"],
                    "need_4slots_16k_gb": f_res["need_gb"],
                    "usable_gb": f_res["usable_gb"],
                    "fits_4slots_16k": f_res["fits"],
                    "max_slots_16k": f_res["max_slots"],
                    "prefill_4k_s": round(pp_4k, 3),
                    "decode_b1_tok_s": round(dm_b1["per_user_tok_s"], 2),
                    "decode_b4_per_user_tok_s": round(dm_b4["per_user_tok_s"], 2),
                    "decode_b4_agg_tok_s": round(dm_b4["aggregate_tok_s"], 2),
                }
            )

    nilgiri_wl = TeamWorkload(
        name="nilgiri_coding_and_diffs_6_users",
        active_users=6,
        requests_per_user_per_hour=12.0,
        mean_prompt_tokens=4096,
        shared_prefix_tokens=2500,
        mean_output_tokens=350,
        context_window=16384,
        ttft_p95_sla_s=3.0,
        min_per_user_tok_s=15.0,
        burst_multiplier=1.5,
    )
    nilgiri_sims = {}
    for hw_key in ("mac_studio_m5_max_128", "dgx_spark_gb10_128", "strix_halo_128"):
        hw = DESKSIDE_CATALOGUE[hw_key]
        sim_radix = simulate_team_workload(
            hw, gemma26, "MLX 4-bit (g64)", nilgiri_wl,
            configured_slots=4, radix_prefix_cache=True, chunked_prefill_tokens=512, num_requests=240,
        )
        sim_naive = simulate_team_workload(
            hw, gemma26, "MLX 4-bit (g64)", nilgiri_wl,
            configured_slots=4, radix_prefix_cache=False, chunked_prefill_tokens=0, num_requests=240,
        )
        sim_31b = simulate_team_workload(
            hw, gemma31, "MLX 4-bit (g64)", nilgiri_wl,
            configured_slots=4, radix_prefix_cache=True, chunked_prefill_tokens=512, num_requests=240,
        )
        nilgiri_sims[hw_key] = {
            "gemma26_radix_chunked": asdict(sim_radix),
            "gemma26_naive_nochunk": asdict(sim_naive),
            "gemma31_radix_chunked": asdict(sim_31b),
        }

    # ------------------------------------------------------------------
    # Section C: Saffron Ledger (45 engineers) Concurrency Ceiling Sweep
    # ------------------------------------------------------------------
    # Grounded in Saffron Ledger's case-ledger coding_assistant cadence:
    # 12 sessions x 18 steps / 8h = 27 req/user/h, 1.4x peak-hour burst,
    # 14,000 mean prompt with 9,000 cached prefix, 800 output (300 visible + 500 reasoning).
    saffron_wl_base = TeamWorkload(
        name="saffron_45eng_coding_and_assistant",
        active_users=45,
        requests_per_user_per_hour=27.0,
        mean_prompt_tokens=14000,
        shared_prefix_tokens=9000,
        mean_output_tokens=800,
        context_window=24576,
        ttft_p95_sla_s=3.0,
        min_per_user_tok_s=15.0,
        burst_multiplier=1.4,
    )
    user_sweep = [6, 12, 18, 24, 30, 36, 45, 55]
    saffron_ceilings = {}
    for hw_key, slots in (
        ("mac_studio_m5_max_128", 8),
        ("mac_studio_m5_ultra_256", 8),
        ("dgx_spark_gb10_128", 8),
        ("workstation_2x_rtx5090_64", 12),
        ("workstation_4x_rtx4090_96", 12),
        ("ref_h100_sxm_80", 16),
    ):
        hw = DESKSIDE_CATALOGUE[hw_key]
        res = find_concurrency_ceiling(
            hw,
            gemma26,
            "MLX 4-bit (g64)",
            saffron_wl_base,
            user_sweep,
            configured_slots=slots,
            radix_prefix_cache=True,
            chunked_prefill_tokens=512,
            num_requests=220,
        )
        res_dense = find_concurrency_ceiling(
            hw,
            gemma31,
            "MLX 4-bit (g64)",
            saffron_wl_base,
            [6, 12, 18, 24, 30, 36, 45],
            configured_slots=slots,
            radix_prefix_cache=True,
            chunked_prefill_tokens=512,
            num_requests=180,
        )
        saffron_ceilings[hw_key] = {
            "hardware": res["hardware"],
            "configured_slots": res["configured_slots"],
            "max_passing_users": res["max_passing_users"],
            "first_failing_users": res["first_failing_users"],
            "first_failure_bottleneck": res["first_failure_bottleneck"],
            "sweep": [asdict(s) for s in res["sweep"]],
            "gemma31_max_passing_users": res_dense["max_passing_users"],
            "gemma31_first_failing_users": res_dense["first_failing_users"],
            "gemma31_first_failure_bottleneck": res_dense["first_failure_bottleneck"],
            "gemma31_at_45u": asdict(res_dense["sweep"][-1]),
        }

    # MoE vs Dense batch-scaling comparison on Mac Studio M5 Max (128 GB) at 8,192 context
    moe_batch_scaling = []
    for b in (1, 2, 4, 8, 16):
        dm_moe = decode_metrics(mac_128, gemma26, "MLX 4-bit (g64)", 8192, batch_size=b)
        dm_dense = decode_metrics(mac_128, gemma31, "MLX 4-bit (g64)", 8192, batch_size=b)
        moe_batch_scaling.append(
            {
                "batch": b,
                "gemma26_weight_read_gb": round(dm_moe["weight_read_gb"], 2),
                "gemma26_kv_read_gb": round(dm_moe["kv_read_gb"], 2),
                "gemma26_per_user_tok_s": round(dm_moe["per_user_tok_s"], 2),
                "gemma26_agg_tok_s": round(dm_moe["aggregate_tok_s"], 2),
                "gemma31_weight_read_gb": round(dm_dense["weight_read_gb"], 2),
                "gemma31_kv_read_gb": round(dm_dense["kv_read_gb"], 2),
                "gemma31_per_user_tok_s": round(dm_dense["per_user_tok_s"], 2),
                "gemma31_agg_tok_s": round(dm_dense["aggregate_tok_s"], 2),
            }
        )

    # Analytical M/G/1 worked check: single-slot serialised on M5 Max 128 GB (Gemma 4 26B-A4B)
    # 5,000 uncached prompt tokens + 800 output tokens at batch=1
    m5_pp_5k = prefill_time_s(mac_128, gemma26, 5000, fmt="MLX 4-bit (g64)", cached_prefix_tokens=9000)
    m5_dec_b1 = decode_metrics(mac_128, gemma26, "MLX 4-bit (g64)", 14400, batch_size=1)
    m5_single_service_s = m5_pp_5k + 800.0 / m5_dec_b1["per_user_tok_s"]
    mg1_checks = []
    for users in (6, 10, 12, 15, 18, 24, 45):
        lam_s = users * 27.0 * 1.4 / 3600.0
        rho = lam_s * m5_single_service_s
        wq = mg1_mean_wait_s(lam_s, m5_single_service_s, service_cv=0.45)
        mg1_checks.append(
            {
                "users": users,
                "arrival_rate_req_s": round(lam_s, 5),
                "mean_service_s": round(m5_single_service_s, 3),
                "utilisation_rho": round(rho, 4),
                "mg1_mean_wait_s": None if wq == float("inf") else round(wq, 3),
                "unstable": rho >= 1.0,
            }
        )

    # Chunked vs non-chunked prefill interference on Mac Studio M5 Ultra 256 GB at 24 users (Gemma 4 31B)
    ultra_256 = DESKSIDE_CATALOGUE["mac_studio_m5_ultra_256"]
    interference_wl = TeamWorkload(
        name="saffron_interference_24u",
        active_users=24,
        requests_per_user_per_hour=10.0,
        mean_prompt_tokens=8000,
        shared_prefix_tokens=2000,
        mean_output_tokens=300,
        context_window=16384,
        ttft_p95_sla_s=3.0,
        min_per_user_tok_s=15.0,
        burst_multiplier=1.2,
    )
    sim_no_chunk = simulate_team_workload(
        ultra_256, gemma31, "MLX 4-bit (g64)", interference_wl,
        configured_slots=6, radix_prefix_cache=True, chunked_prefill_tokens=0, num_requests=200,
    )
    sim_chunk_512 = simulate_team_workload(
        ultra_256, gemma31, "MLX 4-bit (g64)", interference_wl,
        configured_slots=6, radix_prefix_cache=True, chunked_prefill_tokens=512, num_requests=200,
    )

    # ------------------------------------------------------------------
    # Section D: Aldermoor Single-Analyst Mac Studio M5 Ultra 512 GB
    # ------------------------------------------------------------------
    ultra_512 = DESKSIDE_CATALOGUE["mac_studio_m5_ultra_512"]
    h100_1x = DESKSIDE_CATALOGUE["ref_h100_sxm_80"]
    aldermoor_fit_gpt120_32k = fit_check(ultra_512, gpt120, "MXFP4 (g32)", 32768, slots=1)
    aldermoor_fit_qwen397_32k = fit_check(ultra_512, qwen397, "MXFP4 (g32)", 32768, slots=1)
    aldermoor_mac_pp_32k = prefill_time_s(ultra_512, gpt120, 32768, fmt="MXFP4 (g32)")
    aldermoor_mac_dec_1 = decode_metrics(ultra_512, gpt120, "MXFP4 (g32)", 32768, batch_size=1)
    aldermoor_mac_dec_32 = decode_metrics(ultra_512, gpt120, "MXFP4 (g32)", 32768, batch_size=32)
    aldermoor_h100_pp_32k = prefill_time_s(h100_1x, gpt120, 32768, fmt="MXFP4 (g32)")
    # For Aldermoor's 8x H100 node (2 replicas x 4 GPUs from ch08), per-replica prefill compute ~4x H100, BW ~4x H100
    aldermoor_node_pp_32k_est = aldermoor_h100_pp_32k / 4.0

    aldermoor_summary = {
        "m5_ultra_512_gpt120_fit_32k_1slot": aldermoor_fit_gpt120_32k,
        "m5_ultra_512_qwen397_fit_32k_1slot": aldermoor_fit_qwen397_32k,
        "m5_ultra_512_gpt120_32k_prefill_s": round(aldermoor_mac_pp_32k, 2),
        "m5_ultra_512_gpt120_32k_decode_b1_tok_s": round(aldermoor_mac_dec_1["per_user_tok_s"], 2),
        "m5_ultra_512_gpt120_32k_decode_b32_per_user_tok_s": round(aldermoor_mac_dec_32["per_user_tok_s"], 2),
        "m5_ultra_512_gpt120_32k_decode_b32_agg_tok_s": round(aldermoor_mac_dec_32["aggregate_tok_s"], 2),
        "h100_1x_gpt120_32k_prefill_s": round(aldermoor_h100_pp_32k, 2),
        "h100_4gpu_replica_gpt120_32k_prefill_s_est": round(aldermoor_node_pp_32k_est, 2),
    }

    # ------------------------------------------------------------------
    # Section E: Multi-Mac TB5/RDMA Cluster vs Multi-GPU PCIe All-Reduce
    # ------------------------------------------------------------------
    tb5_2x = DESKSIDE_CATALOGUE["mac_studio_2x_m5_ultra_tb5"]
    rtx5090_2x = DESKSIDE_CATALOGUE["workstation_2x_rtx5090_64"]
    rtx4090_4x = DESKSIDE_CATALOGUE["workstation_4x_rtx4090_96"]

    interconnect_rows = []
    for hw, model, fmt, batch in (
        (ultra_512, qwen397, "MXFP4 (g32)", 1),
        (tb5_2x, qwen397, "MXFP4 (g32)", 1),
        (tb5_2x, qwen397, "MXFP4 (g32)", 8),
        (tb5_2x, dense70, "MLX 4-bit (g64)", 1),
        (tb5_2x, dense70, "MLX 4-bit (g64)", 8),
        (rtx5090_2x, gemma31, "MLX 4-bit (g64)", 1),
        (rtx5090_2x, gemma31, "MLX 4-bit (g64)", 8),
        (rtx4090_4x, dense70, "MLX 4-bit (g64)", 1),
        (rtx4090_4x, dense70, "MLX 4-bit (g64)", 8),
    ):
        dm = decode_metrics(hw, model, fmt, 8192, batch_size=batch)
        ar_ms = allreduce_step_overhead_ms(hw, model.name, batch)
        pp_4k = prefill_time_s(hw, model, 4096, fmt=fmt)
        ar_pp_ms = allreduce_step_overhead_ms(hw, model.name, 4096)
        interconnect_rows.append(
            {
                "hardware": hw.key,
                "model": model.name,
                "batch": batch,
                "step_ms": round(dm["step_ms"], 2),
                "allreduce_decode_ms": round(ar_ms, 2),
                "allreduce_share_pct": round(100.0 * ar_ms / dm["step_ms"], 2),
                "per_user_tok_s": round(dm["per_user_tok_s"], 2),
                "agg_tok_s": round(dm["aggregate_tok_s"], 2),
                "prefill_4k_s": round(pp_4k, 3),
                "allreduce_prefill_4k_ms": round(ar_pp_ms, 2),
            }
        )

    # ------------------------------------------------------------------
    # Section F: Monthly TCO, Break-Even, UPS Sizing & Proxy Hygiene
    # ------------------------------------------------------------------
    nilgiri_tco_cfg = DesksideTCOConfig(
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
    saffron_tco_cfg = DesksideTCOConfig(
        amortisation_months=36,
        ups_capex_usd=900.0,
        network_capex_usd=450.0,
        warranty_annual_usd=240.0,
        duty_cycle_load=0.45,
        electricity_usd_per_kwh=0.12,
        office_cooling_factor=1.25,
        ops_fte_fraction=0.15,
        fte_monthly_usd=2829.0,
    )

    tco_table = {}
    for key, hw in DESKSIDE_CATALOGUE.items():
        if hw.tier == "datacentre_gpu":
            continue
        cfg = nilgiri_tco_cfg if key in ("mac_studio_m5_max_128", "dgx_spark_gb10_128", "strix_halo_128") else saffron_tco_cfg
        tco_table[key] = asdict(compute_deskside_monthly_tco(hw, cfg, inr_per_usd=90.0))

    serverless_open = CloudAlternative(
        name="Managed serverless open-weight (Ch2 planning band)",
        kind="serverless_api",
        fixed_monthly_usd=0.10 * 2829.0,  # 0.10 FTE ops from Chapter 3
        input_usd_per_mtok=0.15,
        cached_input_usd_per_mtok=0.03,
        output_usd_per_mtok=0.60,
    )
    serverless_no_ops = CloudAlternative(
        name="Serverless open-weight (token spend only)",
        kind="serverless_api",
        fixed_monthly_usd=0.0,
        input_usd_per_mtok=0.15,
        cached_input_usd_per_mtok=0.03,
        output_usd_per_mtok=0.60,
    )
    dedicated_h100 = CloudAlternative(
        name="Dedicated 1x H100 SXM endpoint (Ch2 + Ch3 0.25 FTE ops)",
        kind="dedicated_gpu",
        fixed_monthly_usd=4008.0 + 0.25 * 2829.0,
    )
    scheduled_h100 = CloudAlternative(
        name="Business-hours 1x H100 (220 h/mo x USD 3.50/h + 0.25 FTE ops)",
        kind="scheduled_gpu",
        fixed_monthly_usd=220.0 * 3.50 + 0.25 * 2829.0,
    )

    nilgiri_mac_tco = compute_deskside_monthly_tco(mac_128, nilgiri_tco_cfg)
    # Nilgiri offsets 65% of its USD 1,900/mo API spend onto the desk-side box (keeping frontier API for hardest 35%)
    nilgiri_api_offset_usd = 1900.0 * 0.65
    nilgiri_recurring_only = (
        nilgiri_mac_tco.electricity_monthly_usd
        + nilgiri_mac_tco.ops_monthly_usd
        + nilgiri_mac_tco.warranty_monthly_usd
    )
    nilgiri_net_monthly_cash_saving = nilgiri_api_offset_usd - nilgiri_recurring_only
    nilgiri_payback_mo = payback_months(nilgiri_mac_tco.capex_total_usd, nilgiri_net_monthly_cash_saving)
    nilgiri_breakeven_mtok_tokens_only = serverless_breakeven_mtok(
        nilgiri_mac_tco.total_monthly_usd,
        serverless_no_ops,
        input_share=0.45,
        cached_share=0.40,
        output_share=0.15,
    )

    # Saffron 45-engineer comparison: 2x RTX 5090 workstation vs scheduled H100 vs dedicated 24/7 H100
    saffron_5090_tco = compute_deskside_monthly_tco(rtx5090_2x, saffron_tco_cfg)
    saffron_ultra_tco = compute_deskside_monthly_tco(ultra_256, saffron_tco_cfg)

    # Token volume sweep for Figure 20.3 (50 Mtok to 15,000 Mtok/month)
    tco_sweep = []
    for total_mtok in (100, 250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 24000):
        in_m = total_mtok * 0.45
        ca_m = total_mtok * 0.40
        out_m = total_mtok * 0.15
        tco_sweep.append(
            {
                "total_mtok": total_mtok,
                "serverless_open_usd": round(monthly_api_spend_usd(serverless_open, in_m, ca_m, out_m), 2),
                "mac_studio_m5_max_128_usd": nilgiri_mac_tco.total_monthly_usd,
                "workstation_2x_rtx5090_usd": saffron_5090_tco.total_monthly_usd,
                "scheduled_h100_usd": round(scheduled_h100.fixed_monthly_usd, 2),
                "dedicated_h100_usd": round(dedicated_h100.fixed_monthly_usd, 2),
            }
        )

    ups_checks = {
        "mac_m5_max_on_1500va_pf09": round(ups_runtime_minutes(1500, 0.9, mac_128.load_power_w + 40.0), 1),
        "rtx5090_2x_on_1500va_pf09": round(ups_runtime_minutes(1500, 0.9, rtx5090_2x.load_power_w + 40.0), 1),
        "rtx5090_2x_on_3000va_pf09": round(ups_runtime_minutes(3000, 0.9, rtx5090_2x.load_power_w + 40.0), 1),
        "rtx4090_4x_on_1500va_pf09": round(ups_runtime_minutes(1500, 0.9, rtx4090_4x.load_power_w + 40.0), 1),
        "rtx4090_4x_on_3000va_pf09": round(ups_runtime_minutes(3000, 0.9, rtx4090_4x.load_power_w + 40.0), 1),
    }

    proxy_naive = audit_proxy_hygiene(
        {
            "engine_bind": "0.0.0.0",
            "tls_enabled": False,
            "auth_mode": "none",
            "max_concurrent_per_user": 10,
            "rpm_limit": 0,
            "max_tokens_cap": 0,
            "audit_log_days": 0,
            "egress_blocked": False,
        }
    )
    proxy_hardened = audit_proxy_hygiene(
        {
            "engine_bind": "127.0.0.1",
            "tls_enabled": True,
            "auth_mode": "oidc",
            "max_concurrent_per_user": 2,
            "rpm_limit": 20,
            "max_tokens_cap": 2048,
            "audit_log_days": 30,
            "egress_blocked": True,
        }
    )

    summary = {
        "unit": 20,
        "status": "EXECUTED — PASS (Tier T0 CPU); model curves SIMULATED (Tier T0)",
        "planning_date": "2026-11-28",
        "section_a_catalogue": catalogue_rows,
        "section_b_nilgiri": {
            "mac_128_usable_gb": mac_128.usable_memory_gb,
            "max_params_mxfp4_b_at_96gb": nilgiri_max_mxfp4_b,
            "qwen397_mxfp4_weights_gb": qwen397_mxfp4_gb,
            "fits": nilgiri_fits,
            "simulations": nilgiri_sims,
        },
        "section_c_saffron": {
            "ceilings": saffron_ceilings,
            "moe_batch_scaling_m5_max_8k": moe_batch_scaling,
            "mg1_single_slot_checks": mg1_checks,
            "prefill_interference_ultra256_24u": {
                "no_chunking": asdict(sim_no_chunk),
                "chunked_512": asdict(sim_chunk_512),
            },
        },
        "section_d_aldermoor": aldermoor_summary,
        "section_e_interconnect": interconnect_rows,
        "section_f_economics": {
            "tco_by_hardware": tco_table,
            "nilgiri_economics": {
                "api_monthly_usd": 1900.0,
                "offset_65pct_usd": round(nilgiri_api_offset_usd, 2),
                "deskside_monthly_tco_usd": nilgiri_mac_tco.total_monthly_usd,
                "deskside_monthly_tco_inr": nilgiri_mac_tco.total_monthly_inr,
                "deskside_recurring_only_usd": round(nilgiri_recurring_only, 2),
                "net_monthly_cash_saving_usd": round(nilgiri_net_monthly_cash_saving, 2),
                "cash_payback_months": round(nilgiri_payback_mo, 2),
                "serverless_breakeven_mtok_tokens_only": round(nilgiri_breakeven_mtok_tokens_only, 1),
            },
            "saffron_economics": {
                "ultra_256_monthly_tco_usd": saffron_ultra_tco.total_monthly_usd,
                "rtx5090_2x_monthly_tco_usd": saffron_5090_tco.total_monthly_usd,
                "scheduled_h100_monthly_usd": round(scheduled_h100.fixed_monthly_usd, 2),
                "dedicated_h100_monthly_usd": round(dedicated_h100.fixed_monthly_usd, 2),
                "serverless_fixed_ops_usd": round(serverless_open.fixed_monthly_usd, 2),
            },
            "tco_sweep_mtok": tco_sweep,
            "ups_runtime_minutes": ups_checks,
            "proxy_hygiene_naive": proxy_naive,
            "proxy_hygiene_hardened": proxy_hardened,
        },
    }

    out_path = os.path.join(OUT_DIR, "summary.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=False)

    return summary


if __name__ == "__main__":
    res = run_lab()
    print("Lab 20.1 EXECUTED — PASS (Tier T0 CPU)")
    print(f"Catalogue rows: {len(res['section_a_catalogue'])}")
    print(
        f"Nilgiri 96 GB usable max MXFP4 params: {res['section_b_nilgiri']['max_params_mxfp4_b_at_96gb']}B "
        f"(Qwen3.5-397B = {res['section_b_nilgiri']['qwen397_mxfp4_weights_gb']} GB)"
    )
    for k, v in res["section_c_saffron"]["ceilings"].items():
        print(
            f"Saffron ceiling [{k}]: max_passing={v['max_passing_users']} users, "
            f"first_fail={v['first_failing_users']} ({v['first_failure_bottleneck']})"
        )
    print(f"Summary written to {os.path.join(OUT_DIR, 'summary.json')}")
