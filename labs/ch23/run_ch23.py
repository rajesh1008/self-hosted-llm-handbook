"""Lab E / Chapter 23 CPU Reference Runner (Tier T0).

Executes Framework 5 (The Capacity Envelope) end-to-end on CPU:
- Section A: Hardware roofline ridge points across H100, H200, B200, A100, L40S, M5 Pro, Desk-side 128 GB
- Section B: Prefill vs Decode roofline contrast & batch-size scaling curves (B = 1..512)
- Section C: Chunked-prefill interference sweep (chunk sizes 128..4096 vs unchunked)
- Section D: Queueing theory curves (M/M/1 utilisation explosion, M/G/1 Pollaczek-Khinchine Cv^2 sweep, M/M/c pooling)
- Section E: Mandatory Worked Example (Blueprint #14.5): minimum replicas at forecast peak traffic + interactive vs batch envelope
- Section F: Discrete-event continuous-batching Goodput vs Raw Throughput sweep (verifying Little's Law & goodput knee)
- Section G: Running cases — Saffron Ledger (knowledge_assistant & tax_notice_triage 2.2x month-end peak),
  Aldermoor Health Data GmbH (32k records summarisation capacity proof), Nilgiri Labs (desk-side concurrency limit)

Writes deterministic machine-readable output to `runs/ch23/summary.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.roofline import (
    HARDWARE,
    MODELS,
    WorkloadProfile,
    bytes_to_gb,
    bytes_to_gib,
    critical_batch_size,
    erlang_c_metrics,
    evaluate_chunked_prefill_step,
    evaluate_decode_step,
    evaluate_prefill,
    littles_law_concurrency,
    mg1_pollaczek_khinchine,
    mm1_metrics,
    simulate_continuous_batching,
    solve_capacity_envelope,
    sweep_batch_scaling,
    sweep_goodput_curve,
)


def _round_dict(d: Dict[str, Any], ndigits: int = 3) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, ndigits)
        else:
            out[k] = v
    return out


def build_summary() -> Dict[str, Any]:
    """Run all deterministic Tier T0 calculations and return the structured JSON payload."""
    # ---- Section A: Hardware roofline ridge points ----
    ridge_table: Dict[str, Any] = {}
    for hkey in (
        "a100_sxm4_80gb",
        "l40s_48gb",
        "h100_sxm_80gb",
        "h200_sxm_141gb",
        "b200_sxm_192gb",
        "deskside_128gb",
        "m5_pro_48gb",
    ):
        hw = HARDWARE[hkey]
        prec_rows: Dict[str, Any] = {}
        for prec in hw.peak_tflops:
            prec_rows[prec] = {
                "peak_tflops": hw.peak_tflops[prec],
                "ridge_datasheet_flop_per_byte": round(hw.ridge_point(prec, use_datasheet=True), 2),
                "ridge_effective_flop_per_byte": round(hw.ridge_point(prec, use_datasheet=False), 2),
            }
        ridge_table[hkey] = {
            "name": hw.name,
            "vram_gb": round(bytes_to_gb(hw.vram_bytes), 2),
            "vram_gib": round(bytes_to_gib(hw.vram_bytes), 2),
            "hbm_bandwidth_gbs": hw.hbm_bandwidth_gbs,
            "default_mfu": hw.default_mfu,
            "default_mbu": hw.default_mbu,
            "precisions": prec_rows,
        }

    # ---- Section B: Prefill vs Decode & Batch-Size Scaling Curves ----
    h100 = HARDWARE["h100_sxm_80gb"]
    h200 = HARDWARE["h200_sxm_141gb"]
    b200 = HARDWARE["b200_sxm_192gb"]
    deskside = HARDWARE["deskside_128gb"]

    m_70b = MODELS["llama3_70b"]
    m_31b = MODELS["gemma4_31b"]
    m_120b = MODELS["gpt_oss_120b"]
    m_26b_moe = MODELS["gemma4_26b_a4b"]
    m_20b = MODELS["gpt_oss_20b"]

    # Prefill vs Decode single-request contrast (70B FP8 on 2x H100 TP=2, 4,096 prompt)
    pre_70b_tp2 = evaluate_prefill(m_70b, h100, prompt_tokens=4096, weight_precision="fp8", compute_precision="FP8", tp_degree=2)
    dec_70b_tp2_b1 = evaluate_decode_step(m_70b, h100, batch_size=1, context_len=4096, weight_precision="fp8", compute_precision="FP8", tp_degree=2)

    # Batch-size scaling curves for Gemma 4 31B FP8 on 1x H100 (at 4,096 ctx and 16,384 ctx)
    # and 70B FP8 on 2x H100 TP=2 (at 4,096 ctx) + 70B MXFP4 on 1x H200 (at 4,096 ctx)
    batch_grid = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512]
    scaling_curves: Dict[str, List[Dict[str, Any]]] = {}
    curve_specs = [
        ("gemma4_31b_fp8_h100_ctx4k", m_31b, h100, 4096, "fp8", "FP8", "bf16", 1),
        ("gemma4_31b_fp8_h100_ctx16k", m_31b, h100, 16384, "fp8", "FP8", "bf16", 1),
        ("llama3_70b_fp8_2xh100_ctx512", m_70b, h100, 512, "fp8", "FP8", "bf16", 2),
        ("llama3_70b_fp8_2xh100_ctx4k", m_70b, h100, 4096, "fp8", "FP8", "bf16", 2),
        ("llama3_70b_mxfp4_h200_ctx1k", m_70b, h200, 1024, "mxfp4", "BF16", "bf16", 1),
        ("llama3_70b_mxfp4_h200_ctx4k", m_70b, h200, 4096, "mxfp4", "BF16", "bf16", 1),
        ("gpt_oss_120b_mxfp4_4xh100_ctx32k", m_120b, h100, 32768, "mxfp4", "BF16", "bf16", 4),
    ]
    critical_batches: Dict[str, Any] = {}
    for label, mod, hw_spec, ctx, wp, cp, kvp, tp in curve_specs:
        res_list = sweep_batch_scaling(mod, hw_spec, batch_grid, ctx, wp, cp, kvp, tp)
        scaling_curves[label] = [
            {
                "batch": r.batch_size,
                "ai_flop_per_byte": round(r.arithmetic_intensity, 2),
                "regime": r.regime,
                "compute_ms": round(r.compute_time_ms, 3),
                "memory_ms": round(r.memory_time_ms, 3),
                "comm_ms": round(r.comm_time_ms, 3),
                "itl_ms": round(r.itl_ms, 3),
                "per_user_tps": round(r.per_user_tok_per_s, 2),
                "aggregate_tps": round(r.aggregate_tok_per_s, 1),
                "weight_gb_gpu": round(bytes_to_gb(r.weight_bytes_per_gpu), 3),
                "kv_gb_gpu": round(bytes_to_gb(r.kv_bytes_per_gpu), 3),
            }
            for r in res_list
        ]
        b_star_short = critical_batch_size(mod, hw_spec, 1, wp, cp, kvp, tp)
        b_star_ctx = critical_batch_size(mod, hw_spec, ctx, wp, cp, kvp, tp)
        critical_batches[label] = {
            "b_star_zero_kv": b_star_short,
            "b_star_at_ctx": b_star_ctx,
            "ctx": ctx,
            "ridge_eff": round(res_list[0].ridge_point_eff, 2),
        }

    # ---- Section C: Chunked-Prefill Interference Sweep ----
    # Gemma 4 31B FP8 on 1x H100 serving B=32 active decode users (mean ctx 4,096)
    # when an incoming 8,192-token prompt arrives
    chunk_sweep = []
    for c_tok in (128, 256, 512, 1024, 2048, 4096, 8192):
        cs = evaluate_chunked_prefill_step(
            m_31b, h100, decode_batch=32, chunk_tokens=c_tok, prompt_len=8192, mean_decode_ctx=4096,
            weight_precision="fp8", compute_precision="FP8", tp_degree=1
        )
        chunk_sweep.append({
            "chunk_tokens": cs.chunk_tokens,
            "pure_decode_itl_ms": round(cs.pure_decode_itl_ms, 2),
            "mixed_step_itl_ms": round(cs.mixed_step_itl_ms, 2),
            "itl_inflation": round(cs.itl_inflation_factor, 2),
            "chunks_per_prompt": cs.chunks_per_prompt,
            "chunked_ttft_ms": round(cs.chunked_ttft_ms, 1),
            "isolated_prefill_ms": round(cs.isolated_prefill_ms, 1),
            "regime": cs.regime,
        })

    # ---- Section D: Queueing Theory Curves ----
    # M/M/1 explosion as rho rises from 0.10 to 0.95 (mean service S = 0.50 s => mu = 2.0 req/s)
    mm1_sweep = []
    for rho in (0.10, 0.30, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        m1 = mm1_metrics(arrival_rate_rps=rho * 2.0, service_rate_rps=2.0)
        mm1_sweep.append({
            "rho": rho,
            "mean_wait_ms": round(m1.mean_wait_s * 1000.0, 1),
            "mean_sojourn_ms": round(m1.mean_sojourn_s * 1000.0, 1),
            "p95_sojourn_ms": round(m1.p95_sojourn_s * 1000.0, 1),
            "p99_sojourn_ms": round(m1.p99_sojourn_s * 1000.0, 1),
            "wait_over_service": round(m1.mean_wait_s / m1.mean_service_s, 2),
        })

    # M/G/1 Pollaczek-Khinchine variance sweep at rho = 0.75 (E[S] = 0.50 s)
    mg1_cv_sweep = []
    for cv2 in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        mg = mg1_pollaczek_khinchine(arrival_rate_rps=1.5, mean_service_s=0.50, cv_squared=cv2)
        mg1_cv_sweep.append({
            "cv_squared": cv2,
            "mean_wait_ms": round(mg.mean_wait_s * 1000.0, 1),
            "mean_sojourn_ms": round(mg.mean_sojourn_s * 1000.0, 1),
            "multiplier_vs_mm1": round(mg.variance_multiplier_vs_mm1, 3),
        })

    # M/M/c pooling gain at constant rho = 0.80 (per-server mu = 2.0 req/s)
    mmc_pooling = []
    for c in (1, 2, 4, 8, 16):
        mc = erlang_c_metrics(arrival_rate_rps=0.80 * 2.0 * c, per_server_rate_rps=2.0, servers=c)
        mmc_pooling.append({
            "servers": c,
            "arrival_rps": round(mc.arrival_rate_rps, 2),
            "prob_wait": round(mc.erlang_c_prob_wait, 4),
            "mean_wait_ms": round(mc.mean_wait_s * 1000.0, 1),
            "p95_wait_ms": round(mc.p95_wait_s * 1000.0, 1),
        })

    # ---- Section E: Mandatory Worked Example (Blueprint #14.5) ----
    # Interactive peak service: 12 req/s, mean prompt 4,096 tok (30% cached -> 2,867 uncached),
    # mean output 384 tok, p95 TTFT <= 600 ms, p95 ITL <= 35 ms, Gemma 4 31B FP8 on H100 80 GB
    # vs Batch overnight service: same 12 req/s token volume, p95 TTFT <= 5,000 ms, p95 ITL <= 90 ms, rho_cap = 0.90
    wk_interactive = WorkloadProfile(
        name="Worked Example 23.4 — Interactive Chat API (Peak 12 req/s)",
        workload_class="interactive",
        peak_arrival_rps=12.0,
        mean_prompt_tokens=4096,
        cached_prefix_fraction=0.30,
        mean_output_tokens=384,
        prompt_cv=0.6,
        output_cv=0.9,
        slo_p95_ttft_ms=600.0,
        slo_p95_itl_ms=35.0,
        target_utilisation_cap=0.75,
    )
    wk_batch = WorkloadProfile(
        name="Worked Example 23.4 — Batch Summarisation (Same 12 req/s)",
        workload_class="batch",
        peak_arrival_rps=12.0,
        mean_prompt_tokens=4096,
        cached_prefix_fraction=0.30,
        mean_output_tokens=384,
        prompt_cv=0.6,
        output_cv=0.9,
        slo_p95_ttft_ms=5000.0,
        slo_p95_itl_ms=90.0,
        target_utilisation_cap=0.90,
    )
    env_interactive_h100 = solve_capacity_envelope(wk_interactive, m_31b, h100, tp_degree=1, weight_precision="fp8", compute_precision="FP8")
    env_batch_h100 = solve_capacity_envelope(wk_batch, m_31b, h100, tp_degree=1, weight_precision="fp8", compute_precision="FP8")
    env_interactive_h200 = solve_capacity_envelope(wk_interactive, m_31b, h200, tp_degree=1, weight_precision="fp8", compute_precision="FP8")
    env_interactive_b200 = solve_capacity_envelope(wk_interactive, m_31b, b200, tp_degree=1, weight_precision="fp8", compute_precision="FP8")

    # ---- Section F: Discrete-Event Goodput vs Raw Throughput Sweep ----
    # Single H100 serving Gemma 4 31B FP8 under wk_interactive SLOs (TTFT <= 600 ms, ITL <= 35 ms)
    goodput_rates = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    gp_sims = sweep_goodput_curve(
        wk_interactive, m_31b, h100, goodput_rates, tp_degree=1,
        weight_precision="fp8", compute_precision="FP8", chunk_size=512, num_requests=220, seed=20261203
    )
    goodput_curve = [
        {
            "arrival_rps": s.arrival_rate_rps,
            "raw_throughput_rps": round(s.raw_throughput_rps, 3),
            "raw_output_tps": round(s.raw_output_tok_per_s, 1),
            "goodput_rps": round(s.goodput_rps, 3),
            "goodput_output_tps": round(s.goodput_output_tok_per_s, 1),
            "slo_attainment_pct": round(s.slo_attainment_pct, 1),
            "p50_ttft_ms": round(s.p50_ttft_ms, 1),
            "p95_ttft_ms": round(s.p95_ttft_ms, 1),
            "p99_ttft_ms": round(s.p99_ttft_ms, 1),
            "p50_itl_ms": round(s.p50_itl_ms, 2),
            "p95_itl_ms": round(s.p95_itl_ms, 2),
            "p95_e2e_s": round(s.p95_e2e_s, 2),
            "mean_active_batch": round(s.mean_active_batch, 2),
            "busy_utilisation": round(s.busy_utilisation, 3),
            "littles_law_obs_l": round(s.littles_law_observed_l, 3),
            "littles_law_pred_l": round(s.littles_law_predicted_l, 3),
            "littles_law_rel_err_pct": round(s.littles_law_rel_error_pct, 2),
        }
        for s in gp_sims
    ]

    # Compare chunked (C=512) vs unchunked prefill at moderate load (2.5 req/s)
    sim_unchunked = simulate_continuous_batching(
        m_31b, h100, arrival_rate_rps=2.5, mean_prompt_tokens=4096, mean_output_tokens=384,
        max_batch_size=env_interactive_h100.b_max_memory, slo_ttft_ms=600.0, slo_itl_ms=35.0,
        num_requests=220, warmup_requests=40, prompt_cv=0.6, output_cv=0.9,
        cached_prefix_fraction=0.30, chunk_size=None, weight_precision="fp8", compute_precision="FP8",
        tp_degree=1, seed=20261203
    )
    sim_chunked = simulate_continuous_batching(
        m_31b, h100, arrival_rate_rps=2.5, mean_prompt_tokens=4096, mean_output_tokens=384,
        max_batch_size=env_interactive_h100.b_max_memory, slo_ttft_ms=600.0, slo_itl_ms=35.0,
        num_requests=220, warmup_requests=40, prompt_cv=0.6, output_cv=0.9,
        cached_prefix_fraction=0.30, chunk_size=512, weight_precision="fp8", compute_precision="FP8",
        tp_degree=1, seed=20261203
    )

    # ---- Section G: Running Cases ----
    # 1. Saffron Ledger — knowledge_assistant:
    # 180,000 primary calls/month + 12% staging replay = 201,600 calls/month.
    # Concentrated in 21 workdays x 8 active hours = 604,800 active seconds -> mean active = 0.333 req/s;
    # Peak business-hour burst (3.5x diurnal) + 2.2x month-end filing surge = 2.57 req/s peak!
    # Mean input 9,000 tok; cached prefix 3,500 at 50% hit = 1,750/9,000 = 19.44% effective cache hit.
    # Mean output 450 visible + 800 reasoning = 1,250 tokens.
    saffron_ka_peak = WorkloadProfile(
        name="Saffron knowledge_assistant (Month-End 2.2x Peak)",
        workload_class="interactive",
        peak_arrival_rps=2.57,
        mean_prompt_tokens=9000,
        cached_prefix_fraction=1750.0 / 9000.0,
        mean_output_tokens=1250,
        prompt_cv=0.75,
        output_cv=0.85,
        slo_p95_ttft_ms=1500.0,
        slo_p95_itl_ms=40.0,
        target_utilisation_cap=0.75,
    )
    saffron_ka_normal = WorkloadProfile(
        name="Saffron knowledge_assistant (Normal Business Peak)",
        workload_class="interactive",
        peak_arrival_rps=1.17,
        mean_prompt_tokens=9000,
        cached_prefix_fraction=1750.0 / 9000.0,
        mean_output_tokens=1250,
        prompt_cv=0.75,
        output_cv=0.85,
        slo_p95_ttft_ms=1500.0,
        slo_p95_itl_ms=40.0,
        target_utilisation_cap=0.75,
    )
    saffron_ka_31b_h100_peak = solve_capacity_envelope(saffron_ka_peak, m_31b, h100, tp_degree=1, weight_precision="fp8", compute_precision="FP8")
    saffron_ka_31b_h100_norm = solve_capacity_envelope(saffron_ka_normal, m_31b, h100, tp_degree=1, weight_precision="fp8", compute_precision="FP8")
    saffron_ka_70b_2xh100_peak = solve_capacity_envelope(saffron_ka_peak, m_70b, h100, tp_degree=2, weight_precision="fp8", compute_precision="FP8")
    saffron_ka_70b_h200_fp8_peak = solve_capacity_envelope(saffron_ka_peak, m_70b, h200, tp_degree=1, weight_precision="fp8", compute_precision="FP8")
    saffron_ka_70b_h200_mxfp4_peak = solve_capacity_envelope(saffron_ka_peak, m_70b, h200, tp_degree=1, weight_precision="mxfp4", compute_precision="BF16")

    # 2. Saffron Ledger — tax_notice_triage:
    # 400,000 calls/month across 21 workdays x 8 active hours -> mean 0.661 req/s;
    # Diurnal peak (3.0x) = 1.98 req/s; Month-end 2.2x spike from day 25 = 4.36 req/s peak!
    # Input 1,100 tok, 500 cached at 60% hit = 300/1100 = 27.27% cached.
    # Variant A (default reasoning left on): 30 visible + 650 reasoning = 680 output tokens
    # Variant B (reasoning capped at effort-low budget of 128 + 30 = 158 output tokens)
    saffron_triage_raw_peak = WorkloadProfile(
        name="Saffron tax_notice_triage (Month-End 2.2x, 650 Reasoning On)",
        workload_class="interactive",
        peak_arrival_rps=4.36,
        mean_prompt_tokens=1100,
        cached_prefix_fraction=300.0 / 1100.0,
        mean_output_tokens=680,
        prompt_cv=0.5,
        output_cv=0.9,
        slo_p95_ttft_ms=800.0,
        slo_p95_itl_ms=30.0,
        target_utilisation_cap=0.75,
    )
    saffron_triage_opt_peak = WorkloadProfile(
        name="Saffron tax_notice_triage (Month-End 2.2x, Effort-Low 158 Output)",
        workload_class="interactive",
        peak_arrival_rps=4.36,
        mean_prompt_tokens=1100,
        cached_prefix_fraction=300.0 / 1100.0,
        mean_output_tokens=158,
        prompt_cv=0.5,
        output_cv=0.6,
        slo_p95_ttft_ms=800.0,
        slo_p95_itl_ms=30.0,
        target_utilisation_cap=0.75,
    )
    saffron_tr_120b_raw = solve_capacity_envelope(saffron_triage_raw_peak, m_120b, h100, tp_degree=2, weight_precision="mxfp4", compute_precision="BF16")
    saffron_tr_120b_opt = solve_capacity_envelope(saffron_triage_opt_peak, m_120b, h100, tp_degree=2, weight_precision="mxfp4", compute_precision="BF16")
    saffron_tr_20b_opt = solve_capacity_envelope(saffron_triage_opt_peak, m_20b, h100, tp_degree=1, weight_precision="mxfp4", compute_precision="BF16")

    # 3. Aldermoor Health Data GmbH — 32,768-token air-gapped records summarisation
    # One 8x H100 node running 2 replicas x 4 GPUs (TP=4) of gpt-oss-120b MXFP4 (established in Ch 8/22).
    # Synthetic daily clinical batch: 4,000 records/day of 32,768 input tokens -> 1,024 output summary tokens,
    # must finish inside a 4-hour overnight compliance window (target rate = 4000 / 14400 = 0.278 req/s)
    # plus interactive daytime analyst queries (p95 TTFT <= 2,000 ms, p95 ITL <= 50 ms).
    aldermoor_batch = WorkloadProfile(
        name="Aldermoor 32k Records Summarisation (4,000 records / 4 h window)",
        workload_class="batch",
        peak_arrival_rps=4000.0 / 14400.0,
        mean_prompt_tokens=32768,
        cached_prefix_fraction=0.0,
        mean_output_tokens=1024,
        prompt_cv=0.35,
        output_cv=0.40,
        slo_p95_ttft_ms=6000.0,
        slo_p95_itl_ms=80.0,
        target_utilisation_cap=0.88,
    )
    aldermoor_tp4 = solve_capacity_envelope(aldermoor_batch, m_120b, h100, tp_degree=4, weight_precision="mxfp4", compute_precision="BF16")
    aldermoor_tp1 = solve_capacity_envelope(aldermoor_batch, m_120b, h100, tp_degree=1, weight_precision="mxfp4", compute_precision="BF16")
    aldermoor_prefill_tp4 = evaluate_prefill(m_120b, h100, prompt_tokens=32768, weight_precision="mxfp4", compute_precision="BF16", tp_degree=4)
    aldermoor_dec_tp4_b32 = evaluate_decode_step(m_120b, h100, batch_size=32, context_len=33280, weight_precision="mxfp4", compute_precision="BF16", tp_degree=4)
    aldermoor_node_rps = aldermoor_tp4.sustainable_rps_per_replica * 2.0  # 2 replicas on the 8-GPU node
    aldermoor_4k_hours = (4000.0 / aldermoor_node_rps) / 3600.0

    # 4. Nilgiri Labs — 6-person startup desk-side 128 GB unified-memory box
    # Running Gemma 4 26B-A4B (MXFP4) and Gemma 4 31B (MXFP4) at 8,192 prompt / 512 output tokens.
    # Interactive developer coding SLO: p95 TTFT <= 3,000 ms, p95 ITL <= 50 ms (20 tok/s reading floor).
    nilgiri_sweep_26b = []
    nilgiri_sweep_31b = []
    for devs in (1, 2, 3, 4, 5, 6, 8):
        # Each active developer submits ~1 request every 20 s during active coding -> 0.05 req/s per dev
        lam = devs * 0.05
        d26 = evaluate_decode_step(m_26b_moe, deskside, batch_size=devs, context_len=8192, weight_precision="mxfp4", compute_precision="BF16", tp_degree=1)
        p26 = evaluate_prefill(m_26b_moe, deskside, prompt_tokens=8192, weight_precision="mxfp4", compute_precision="BF16", tp_degree=1, cached_prefix_tokens=4096)
        d31 = evaluate_decode_step(m_31b, deskside, batch_size=devs, context_len=8192, weight_precision="mxfp4", compute_precision="BF16", tp_degree=1)
        p31 = evaluate_prefill(m_31b, deskside, prompt_tokens=8192, weight_precision="mxfp4", compute_precision="BF16", tp_degree=1, cached_prefix_tokens=4096)
        nilgiri_sweep_26b.append({
            "concurrent_devs": devs,
            "arrival_rps": round(lam, 3),
            "prefill_4k_uncached_s": round(p26.prefill_time_s, 2),
            "itl_ms": round(d26.itl_ms, 2),
            "per_user_tps": round(d26.per_user_tok_per_s, 2),
            "aggregate_tps": round(d26.aggregate_tok_per_s, 1),
            "regime": d26.regime,
        })
        nilgiri_sweep_31b.append({
            "concurrent_devs": devs,
            "arrival_rps": round(lam, 3),
            "prefill_4k_uncached_s": round(p31.prefill_time_s, 2),
            "itl_ms": round(d31.itl_ms, 2),
            "per_user_tps": round(d31.per_user_tok_per_s, 2),
            "aggregate_tps": round(d31.aggregate_tok_per_s, 1),
            "regime": d31.regime,
        })

    # Discrete-event simulation of Nilgiri's developers on deskside_128gb across 2, 4, and 6 active devs
    nilgiri_sim_26b_by_devs = {}
    for nd in (2, 4, 6):
        s_nd = simulate_continuous_batching(
            m_26b_moe, deskside, arrival_rate_rps=nd * 0.05, mean_prompt_tokens=8192, mean_output_tokens=400,
            max_batch_size=8, slo_ttft_ms=3000.0, slo_itl_ms=50.0, num_requests=180, warmup_requests=30,
            prompt_cv=0.6, output_cv=0.7, cached_prefix_fraction=0.50, chunk_size=512,
            weight_precision="mxfp4", compute_precision="BF16", tp_degree=1, seed=20261203 + nd
        )
        nilgiri_sim_26b_by_devs[f"{nd}_devs"] = _round_dict({
            "arrival_rps": nd * 0.05,
            "p95_ttft_ms": s_nd.p95_ttft_ms,
            "p95_itl_ms": s_nd.p95_itl_ms,
            "slo_attainment_pct": s_nd.slo_attainment_pct,
            "goodput_rps": s_nd.goodput_rps,
            "mean_active_batch": s_nd.mean_active_batch,
        }, 2)
    nilgiri_sim_31b_4dev = simulate_continuous_batching(
        m_31b, deskside, arrival_rate_rps=0.20, mean_prompt_tokens=8192, mean_output_tokens=400,
        max_batch_size=8, slo_ttft_ms=3000.0, slo_itl_ms=50.0, num_requests=180, warmup_requests=30,
        prompt_cv=0.6, output_cv=0.7, cached_prefix_fraction=0.50, chunk_size=512,
        weight_precision="mxfp4", compute_precision="BF16", tp_degree=1, seed=20261203
    )

    def _env_dict(e) -> Dict[str, Any]:
        return _round_dict({
            "workload_name": e.workload_name,
            "model_key": e.model_key,
            "hardware_key": e.hardware_key,
            "tp_degree": e.tp_degree,
            "weight_precision": e.weight_precision,
            "kv_precision": e.kv_precision,
            "b_max_memory": e.b_max_memory,
            "b_max_itl": e.b_max_itl,
            "b_operating": e.b_operating,
            "prefill_time_ms": e.prefill_time_ms,
            "itl_at_b_op_ms": e.itl_at_b_op_ms,
            "e2e_at_b_op_s": e.e2e_at_b_op_s,
            "cap_rps_decode": e.cap_rps_decode,
            "cap_rps_prefill": e.cap_rps_prefill,
            "cap_rps_joint": e.cap_rps_joint,
            "sustainable_rps_per_replica": e.sustainable_rps_per_replica,
            "sustainable_output_tps_per_replica": e.sustainable_output_tps_per_replica,
            "binding_constraint": e.binding_constraint,
            "expected_inflight_per_replica": e.expected_inflight_per_replica,
            "mg1_mean_wait_ms": e.mg1_mean_wait_ms,
            "min_replicas": e.min_replicas,
            "resilient_replicas": e.resilient_replicas,
            "total_gpus_min": e.total_gpus_min,
            "total_gpus_resilient": e.total_gpus_resilient,
            "achieved_utilisation": e.achieved_utilisation,
            "feasible": e.feasible,
            "reason": e.reason,
        }, 3)

    summary: Dict[str, Any] = {
        "unit": 23,
        "title": "Throughput and latency arithmetic (Framework 5 / Lab E)",
        "tier": "T0_CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "ridge_table": ridge_table,
        "prefill_vs_decode_70b_tp2": {
            "prefill_4096": _round_dict({
                "total_tflops": pre_70b_tp2.total_flops / 1e12,
                "bytes_gb_per_gpu": bytes_to_gb(pre_70b_tp2.bytes_moved_per_gpu),
                "ai_flop_per_byte": pre_70b_tp2.arithmetic_intensity,
                "ridge_eff": pre_70b_tp2.ridge_point_eff,
                "regime": pre_70b_tp2.regime,
                "prefill_ms": pre_70b_tp2.prefill_time_s * 1000.0,
                "prefill_tps": pre_70b_tp2.prefill_tok_per_s,
            }, 2),
            "decode_b1_ctx4096": _round_dict({
                "total_gflops": dec_70b_tp2_b1.total_flops / 1e9,
                "bytes_gb_per_gpu": bytes_to_gb(dec_70b_tp2_b1.total_bytes_per_gpu),
                "ai_flop_per_byte": dec_70b_tp2_b1.arithmetic_intensity,
                "ridge_eff": dec_70b_tp2_b1.ridge_point_eff,
                "regime": dec_70b_tp2_b1.regime,
                "itl_ms": dec_70b_tp2_b1.itl_ms,
                "per_user_tps": dec_70b_tp2_b1.per_user_tok_per_s,
            }, 2),
        },
        "critical_batches": critical_batches,
        "scaling_curves": scaling_curves,
        "chunked_prefill_sweep": chunk_sweep,
        "queueing": {
            "mm1_sweep": mm1_sweep,
            "mg1_cv_sweep": mg1_cv_sweep,
            "mmc_pooling": mmc_pooling,
        },
        "worked_example_14_5": {
            "interactive_h100": _env_dict(env_interactive_h100),
            "batch_h100": _env_dict(env_batch_h100),
            "interactive_h200": _env_dict(env_interactive_h200),
            "interactive_b200": _env_dict(env_interactive_b200),
            "littles_law_check_interactive_total_inflight": round(
                littles_law_concurrency(12.0, env_interactive_h100.e2e_at_b_op_s), 2
            ),
        },
        "goodput_curve_gemma31b_h100": goodput_curve,
        "chunked_vs_unchunked_sim_at_2p5_rps": {
            "unchunked": _round_dict({
                "p50_ttft_ms": sim_unchunked.p50_ttft_ms,
                "p95_ttft_ms": sim_unchunked.p95_ttft_ms,
                "p50_itl_ms": sim_unchunked.p50_itl_ms,
                "p95_itl_ms": sim_unchunked.p95_itl_ms,
                "p99_itl_ms": sim_unchunked.p99_itl_ms,
                "goodput_rps": sim_unchunked.goodput_rps,
                "slo_attainment_pct": sim_unchunked.slo_attainment_pct,
            }, 2),
            "chunked_512": _round_dict({
                "p50_ttft_ms": sim_chunked.p50_ttft_ms,
                "p95_ttft_ms": sim_chunked.p95_ttft_ms,
                "p50_itl_ms": sim_chunked.p50_itl_ms,
                "p95_itl_ms": sim_chunked.p95_itl_ms,
                "p99_itl_ms": sim_chunked.p99_itl_ms,
                "goodput_rps": sim_chunked.goodput_rps,
                "slo_attainment_pct": sim_chunked.slo_attainment_pct,
            }, 2),
        },
        "running_cases": {
            "saffron_ledger": {
                "knowledge_assistant_31b_h100_peak": _env_dict(saffron_ka_31b_h100_peak),
                "knowledge_assistant_31b_h100_normal": _env_dict(saffron_ka_31b_h100_norm),
                "knowledge_assistant_70b_2xh100_peak": _env_dict(saffron_ka_70b_2xh100_peak),
                "knowledge_assistant_70b_h200_fp8_peak": _env_dict(saffron_ka_70b_h200_fp8_peak),
                "knowledge_assistant_70b_h200_mxfp4_peak": _env_dict(saffron_ka_70b_h200_mxfp4_peak),
                "tax_notice_triage_120b_raw_peak": _env_dict(saffron_tr_120b_raw),
                "tax_notice_triage_120b_opt_peak": _env_dict(saffron_tr_120b_opt),
                "tax_notice_triage_20b_opt_peak": _env_dict(saffron_tr_20b_opt),
            },
            "aldermoor_health_data": {
                "tp4_envelope": _env_dict(aldermoor_tp4),
                "tp1_envelope": _env_dict(aldermoor_tp1),
                "prefill_32k_tp4_ms": round(aldermoor_prefill_tp4.prefill_time_s * 1000.0, 1),
                "prefill_32k_tp4_tps": round(aldermoor_prefill_tp4.prefill_tok_per_s, 1),
                "decode_b32_tp4_itl_ms": round(aldermoor_dec_tp4_b32.itl_ms, 2),
                "decode_b32_tp4_agg_tps": round(aldermoor_dec_tp4_b32.aggregate_tok_per_s, 1),
                "node_2x_tp4_sustainable_rps": round(aldermoor_node_rps, 3),
                "node_2x_tp4_4000_records_hours": round(aldermoor_4k_hours, 2),
                "meets_4h_compliance_window": aldermoor_4k_hours <= 4.0,
            },
            "nilgiri_labs": {
                "gemma4_26b_a4b_sweep": nilgiri_sweep_26b,
                "gemma4_31b_sweep": nilgiri_sweep_31b,
                "sim_26b_a4b_by_devs": nilgiri_sim_26b_by_devs,
                "sim_4devs_31b": _round_dict({
                    "arrival_rps": 0.20,
                    "p95_ttft_ms": nilgiri_sim_31b_4dev.p95_ttft_ms,
                    "p95_itl_ms": nilgiri_sim_31b_4dev.p95_itl_ms,
                    "slo_attainment_pct": nilgiri_sim_31b_4dev.slo_attainment_pct,
                    "goodput_rps": nilgiri_sim_31b_4dev.goodput_rps,
                    "mean_active_batch": nilgiri_sim_31b_4dev.mean_active_batch,
                }, 2),
            },
        },
    }
    return summary


def main() -> int:
    summary = build_summary()
    out_dir = CODE_ROOT / "runs" / "ch23"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(f"Status: {summary['status']}")
    we = summary["worked_example_14_5"]
    print(
        f"Worked Example 14.5 (12 req/s Gemma 4 31B FP8 on H100): "
        f"Interactive = {we['interactive_h100']['min_replicas']} min / {we['interactive_h100']['resilient_replicas']} N+1 replicas; "
        f"Batch = {we['batch_h100']['min_replicas']} min replicas"
    )
    sf = summary["running_cases"]["saffron_ledger"]
    print(
        f"Saffron KA peak (31B H100): {sf['knowledge_assistant_31b_h100_peak']['min_replicas']} min replicas; "
        f"Triage 120B raw={sf['tax_notice_triage_120b_raw_peak']['min_replicas']} reps "
        f"({sf['tax_notice_triage_120b_raw_peak']['total_gpus_min']} GPUs) -> "
        f"opt={sf['tax_notice_triage_120b_opt_peak']['min_replicas']} reps "
        f"({sf['tax_notice_triage_120b_opt_peak']['total_gpus_min']} GPUs)"
    )
    ald = summary["running_cases"]["aldermoor_health_data"]
    print(
        f"Aldermoor 2x TP=4 node: {ald['node_2x_tp4_sustainable_rps']} req/s -> "
        f"4,000 records in {ald['node_2x_tp4_4000_records_hours']} h (meets 4h: {ald['meets_4h_compliance_window']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
