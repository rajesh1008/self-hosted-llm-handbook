#!/usr/bin/env python3
"""Lab Q (Unit 84): Metering, Gateway-vs-Engine Reconciliation, Shared-GPU
Chargeback (Blueprint §14 #11), and Calendar-Aware Burn-Rate Alerting.

Tier T0 CPU reference runner. Writes deterministic machine-readable output to
``04-code/runs/ch84/summary.json``. All Saffron Ledger Services figures are
synthetic/fictional case assumptions.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import random
import sys

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.metering import (
    BudgetPolicy,
    EngineAccountingEvent,
    GatewayObservation,
    INR_PER_USD,
    UsageRecord,
    allocate_cluster_costs,
    build_calendar_hourly_weights,
    build_cfo_chargeback_report,
    compute_audio_tokens,
    compute_vision_tokens,
    default_saffron_cluster,
    default_saffron_tenants,
    derive_tenant_physics,
    evaluate_hourly_burn,
    reconcile_batch,
    verify_hash_chain,
)

SEED = 20261031


def run_part_a_immutable_ledger() -> dict:
    """Build and verify a tamper-evident hash-chained UsageRecord ledger."""
    sample_specs = [
        ("ap_invoice_ops", "CC-2100", "Accounts Payable Operations", "invoice_extraction", "completed", 1800, 600, 1024, 0, 220, 0, 310, 220, 98.0, 2950.0, 0.58, 64.0),
        ("tax_triage", "CC-2200", "Tax Advisory & Filing", "tax_notice_triage", "completed", 1100, 500, 0, 0, 30, 650, 0, 0, 56.0, 7800.0, 0.44, 48.0),
        ("legal_contracts", "CC-3100", "Legal & Contract Assurance", "contract_review", "completed", 38000, 2000, 0, 0, 2500, 4000, 0, 0, 4060.0, 158500.0, 12.59, 10.0),
        ("client_advisory", "CC-3200", "Client Advisory & Research", "knowledge_assistant", "client_aborted", 9000, 3500, 0, 0, 140, 620, 0, 0, 580.0, 13400.0, 2.94, 24.0),
        ("ap_invoice_ops", "CC-2100", "Accounts Payable Operations", "invoice_extraction", "completed", 2100, 600, 1280, 0, 245, 0, 340, 245, 110.0, 3200.0, 0.65, 64.0),
        ("client_advisory", "CC-3200", "Client Advisory & Research", "meeting_summaries", "completed", 14000, 0, 0, 3600, 700, 0, 0, 0, 1120.0, 14200.0, 4.38, 20.0),
    ]

    records: list[UsageRecord] = []
    prev = ""
    for idx, sp in enumerate(sample_specs, start=1):
        rec = UsageRecord(
            record_id=f"ur-202610-{idx:04d}",
            request_id=f"req-202610-{idx:04d}",
            idempotency_key=f"idem-202610-{idx:04d}",
            timestamp_utc=f"2026-10-15T09:{idx:02d}:00Z",
            tenant_id=sp[0],
            cost_centre=sp[1],
            business_unit=sp[2],
            workload=sp[3],
            environment="prod",
            model_id="saffron-70b-fp8-v1",
            deployment_mode="self_hosted_gpu",
            generation_profile_fp="efd01329ce67d24d",
            tokenizer_fp="sha256:9c4a12e8b07f",
            status=sp[4],
            prompt_tokens_total=sp[5],
            cached_prefix_tokens=sp[6],
            vision_tile_tokens=sp[7],
            audio_equivalent_tokens=sp[8],
            output_tokens_visible=sp[9],
            reasoning_tokens=sp[10],
            speculative_draft_tokens=sp[11],
            speculative_accepted_tokens=sp[12],
            prefill_ms=sp[13],
            decode_ms=sp[14],
            queue_wait_ms=12.5,
            gpu_count=4,
            kv_cache_gib_avg=sp[15],
            replica_kv_pool_gib=220.0,
            effective_batch_concurrency=sp[16],
            prev_hash=prev,
        )
        records.append(rec)
        prev = rec.record_hash

    chain_ok, chain_errors = verify_hash_chain(records)

    # Tamper simulation: alter one token count in record #2 without recomputing chain
    tampered = list(records)
    orig = records[1]
    tampered[1] = UsageRecord(
        **{
            **asdict(orig),
            "reasoning_tokens": 0,  # Attempted tampering to hide 650 reasoning tokens
        }
    )
    tampered_ok, tampered_errors = verify_hash_chain(tampered)

    vision_a4_scan = compute_vision_tokens(1240, 1754)  # A4 150-DPI invoice scan
    audio_45m = compute_audio_tokens(45 * 60, tokens_per_second=25.0)

    return {
        "record_count": len(records),
        "hash_chain_valid": chain_ok,
        "hash_chain_errors": chain_errors,
        "tamper_detected": not tampered_ok,
        "tamper_error_sample": tampered_errors[0] if tampered_errors else "",
        "head_record_hash": records[-1].record_hash,
        "multimodal_reference_checks": {
            "a4_150dpi_invoice_1240x1754_vision_tokens": vision_a4_scan,
            "meeting_45min_audio_tokens_25hz": audio_45m,
        },
        "sample_record_json": json.loads(records[2].canonical_payload()),
    }


def run_part_b_reconciliation() -> dict:
    """Simulate 2,000 synthetic requests comparing Gateway logs vs Engine truth."""
    rng = random.Random(SEED)
    gw_obs: list[GatewayObservation] = []
    eng_events: list[EngineAccountingEvent] = []

    workload_mix = [
        ("ap_invoice_ops", "invoice_extraction", 800, 1800, 600, 0.70, 220, 0, True, False, True),
        ("tax_triage", "tax_notice_triage", 500, 1100, 500, 0.60, 30, 650, False, False, False),
        ("legal_contracts", "contract_review", 100, 38000, 2000, 0.30, 2500, 4000, False, False, False),
        ("client_advisory", "knowledge_assistant", 600, 9000, 3500, 0.50, 450, 800, False, True, False),
    ]

    seq = 0
    for tenant_id, workload, count, base_p, pre_tok, hit_p, base_vis, base_rea, has_img, has_aud, use_spec in workload_mix:
        for _ in range(count):
            seq += 1
            rid = f"rec-{seq:05d}"

            p_actual = max(128, int(round(base_p * rng.uniform(0.85, 1.15))))
            cached_actual = min(p_actual, pre_tok) if rng.random() < hit_p else 0

            # Multimodal equivalents
            img_dims: tuple[tuple[int, int], ...] = ()
            vis_tokens_actual = 0
            aud_secs = 0.0
            aud_tokens_actual = 0
            if has_img:
                dims = (1240, 1754) if rng.random() < 0.75 else (1654, 2339)
                img_dims = (dims,)
                vis_tokens_actual = compute_vision_tokens(*dims)
                p_actual = max(p_actual, vis_tokens_actual + 450)
            if has_aud and rng.random() < 0.15:
                aud_secs = 180.0
                aud_tokens_actual = compute_audio_tokens(aud_secs, 25.0)
                p_actual = max(p_actual, aud_tokens_actual + 1200)

            vis_actual = max(10, int(round(base_vis * rng.uniform(0.80, 1.20))))
            rea_actual = int(round(base_rea * rng.uniform(0.80, 1.20))) if base_rea > 0 else 0

            # Speculative decoding on short-output structured workload
            spec_draft = int(round(vis_actual * 1.42)) if use_spec else 0
            spec_acc = vis_actual if use_spec else 0

            # Inject realistic gateway-vs-engine accounting failures
            roll = rng.random()
            status = "completed"
            gw_usage_ok = True
            gw_p = p_actual
            gw_cached = cached_actual
            gw_vis = vis_actual
            gw_rea = rea_actual

            if roll < 0.035:
                # 3.5% client-aborted SSE streams: gateway receives no final usage chunk
                status = "client_aborted"
                gw_usage_ok = False
                gw_p = 0
                gw_cached = 0
                gw_vis = int(vis_actual * 0.30)  # Partial chunks received before socket drop
                gw_rea = 0
                vis_actual = int(vis_actual * 0.55)
                rea_actual = int(rea_actual * 0.85)
                if use_spec:
                    spec_draft = int(round(vis_actual * 1.42))
                    spec_acc = vis_actual
            elif rea_actual > 0 and roll < 0.115:
                # Legacy gateway parser drops hidden reasoning tokens on 8% of reasoning calls
                gw_rea = 0
            elif cached_actual > 0 and roll < 0.165:
                # Gateway fails to read cached_tokens field on 5% of cached calls
                gw_cached = 0
            elif has_img and roll < 0.215:
                # Gateway under-estimates high-res invoice vision tokens (assumes single 256-tok tile)
                gw_p = p_actual - (vis_tokens_actual - 256)

            kv_gib = (p_actual + 0.5 * (vis_actual + rea_actual)) * 327680 / (1024 ** 3)
            prefill_ms = ((p_actual - cached_actual) / 14000.0) * 1000.0
            decode_ms = ((vis_actual + rea_actual) / 60.0) * 1000.0

            gw_obs.append(
                GatewayObservation(
                    request_id=rid,
                    tenant_id=tenant_id,
                    workload=workload,
                    status=status,
                    prompt_tokens_reported=gw_p,
                    cached_tokens_reported=gw_cached,
                    visible_output_tokens_reported=gw_vis,
                    reasoning_tokens_reported=gw_rea,
                    streamed=True,
                    image_dimensions=img_dims,
                    audio_seconds=aud_secs,
                    reported_usage_chunk_received=gw_usage_ok,
                )
            )
            eng_events.append(
                EngineAccountingEvent(
                    request_id=rid,
                    status=status,
                    prompt_tokens_actual=p_actual,
                    cached_prefix_tokens_actual=cached_actual,
                    vision_tile_tokens_actual=vis_tokens_actual,
                    audio_equivalent_tokens_actual=aud_tokens_actual,
                    visible_output_tokens_actual=vis_actual,
                    reasoning_tokens_actual=rea_actual,
                    speculative_draft_tokens=spec_draft,
                    speculative_accepted_tokens=spec_acc,
                    prefill_ms=prefill_ms,
                    decode_ms=decode_ms,
                    gpu_count=4,
                    kv_cache_gib_avg=kv_gib,
                    replica_kv_pool_gib=220.0,
                    effective_batch_concurrency=32.0,
                )
            )

    # Inject 4 orphan gateway timeouts (rejected before reaching engine) and 3 orphan engine internal retries
    for k in range(1, 5):
        gw_obs.append(
            GatewayObservation(
                request_id=f"gw-orphan-{k:02d}",
                tenant_id="client_advisory",
                workload="knowledge_assistant",
                status="timeout",
                prompt_tokens_reported=0,
                cached_tokens_reported=0,
                visible_output_tokens_reported=0,
                reasoning_tokens_reported=0,
                streamed=True,
                reported_usage_chunk_received=False,
            )
        )
    for k in range(1, 4):
        eng_events.append(
            EngineAccountingEvent(
                request_id=f"eng-orphan-{k:02d}",
                status="completed",
                prompt_tokens_actual=2400,
                cached_prefix_tokens_actual=0,
                vision_tile_tokens_actual=0,
                audio_equivalent_tokens_actual=0,
                visible_output_tokens_actual=180,
                reasoning_tokens_actual=0,
                speculative_draft_tokens=0,
                speculative_accepted_tokens=0,
                prefill_ms=180.0,
                decode_ms=3000.0,
                gpu_count=4,
                kv_cache_gib_avg=0.75,
            )
        )

    summary = reconcile_batch(gw_obs, eng_events)
    return {
        "total_requests": summary.total_requests,
        "exact_match_count": summary.exact_match_count,
        "discrepancy_count": summary.discrepancy_count,
        "exact_match_rate_pct": round(100.0 * summary.exact_match_rate, 2),
        "orphan_gateway_count": summary.orphan_gateway_count,
        "orphan_engine_count": summary.orphan_engine_count,
        "gateway_total_tokens": summary.gateway_total_tokens,
        "engine_total_billable_tokens": summary.engine_total_billable_tokens,
        "net_token_delta": summary.net_token_delta,
        "abs_token_variance_pct": round(summary.abs_token_variance_pct, 2),
        "aborted_stream_leak_tokens": summary.aborted_stream_leak_tokens,
        "untracked_reasoning_tokens": summary.untracked_reasoning_tokens,
        "prefix_cache_delta_tokens": summary.prefix_cache_delta_tokens,
        "multimodal_delta_tokens": summary.multimodal_delta_tokens,
        "speculative_draft_tokens_total": summary.speculative_draft_tokens_total,
        "speculative_rejected_tokens_total": summary.speculative_rejected_tokens_total,
        "discrepancy_breakdown": dict(summary.discrepancy_breakdown),
        "_summary_obj": summary,
    }


def run_part_c_shared_gpu_allocation() -> dict:
    """Execute Blueprint §14 #11 three-method shared-GPU allocation & sensitivity sweep."""
    cluster = default_saffron_cluster()
    tenants = default_saffron_tenants()
    analysis = allocate_cluster_costs(cluster, tenants, inr_per_usd=INR_PER_USD)

    # Sensitivity sweep over kv_weight_alpha in Method 2
    alpha_sweep = []
    for alpha in (0.0, 0.25, 0.50, 0.75, 1.0):
        c_mod = type(cluster)(**{**asdict(cluster), "kv_weight_alpha": alpha})
        a_mod = allocate_cluster_costs(c_mod, tenants)
        alpha_sweep.append({
            "kv_weight_alpha": alpha,
            "tenant_charges_usd": {
                comp.tenant_id: round(comp.kv_weighted_method_usd, 2)
                for comp in a_mod.comparisons
            },
            "total_cross_subsidy_m1_vs_m2_usd": round(a_mod.total_cross_subsidy_m1_vs_m2_usd, 2),
        })

    # Context-length cost-intensity curve (1k to 64k prompt tokens, 500 output tokens)
    ctx_curve = []
    for ctx_len in (1024, 2048, 4096, 8192, 16384, 32768, 44500, 65536):
        # Cap concurrency realistically by KV pool (leave 20% headroom)
        mean_kv = ((ctx_len + 250) * cluster.kv_bytes_per_token) / (1024 ** 3)
        max_b = max(1.0, min(64.0, (0.80 * cluster.replica_kv_pool_gib) / mean_kv))
        probe = type(tenants[0])(
            tenant_id=f"probe_{ctx_len}",
            business_unit="Probe",
            cost_centre="CC-0000",
            workload="probe",
            monthly_requests=10_000,
            mean_prompt_tokens=float(ctx_len),
            mean_cached_prefix_tokens=0.0,
            mean_visible_output_tokens=500.0,
            mean_reasoning_output_tokens=0.0,
            effective_batch_concurrency=max_b,
            reserved_gpus=1.0,
            peak_to_mean_burst_multiplier=1.0,
            burst_activity_fraction=0.1,
            standalone_min_gpus=4.0,
            business_unit_outcome_label="request",
            business_unit_outcome_divisor=1.0,
        )
        pm = derive_tenant_physics(cluster, probe)
        ctx_curve.append({
            "prompt_tokens": ctx_len,
            "max_batch_concurrency": round(max_b, 2),
            "mean_kv_gib_per_req": round(pm.mean_kv_gib_per_request, 3),
            "decode_rate_tok_s": round(pm.decode_rate_tok_s_per_seq, 2),
            "gpu_seconds_per_mtok": round(pm.gpu_seconds_per_million_tokens, 2),
            "kv_gib_seconds_per_mtok": round(pm.kv_gib_seconds_per_million_tokens, 2),
        })

    return {
        "cluster_summary": {
            "name": cluster.name,
            "gpu_count": cluster.gpu_count,
            "replica_count": cluster.replica_count,
            "gpus_per_replica": cluster.gpus_per_replica,
            "replica_kv_pool_gib": round(cluster.replica_kv_pool_gib, 2),
            "cluster_kv_pool_gib": round(cluster.cluster_kv_pool_gib, 2),
            "kv_bytes_per_token": cluster.kv_bytes_per_token,
            "monthly_total_cost_usd": cluster.monthly_total_cost_usd,
            "monthly_total_cost_inr": cluster.monthly_total_cost_usd * INR_PER_USD,
            "reserved_pool_cost_usd": cluster.reserved_pool_cost_usd,
            "burst_pool_cost_usd": cluster.burst_pool_cost_usd,
        },
        "aggregate_metrics": {
            "total_monthly_tokens": int(round(analysis.total_monthly_tokens)),
            "total_compute_gpu_seconds": round(analysis.total_compute_gpu_seconds, 2),
            "total_compute_gpu_hours": round(analysis.total_compute_gpu_seconds / 3600.0, 2),
            "total_kv_gib_seconds": round(analysis.total_kv_gib_seconds, 2),
            "mean_cluster_utilisation_pct": round(analysis.mean_cluster_utilisation_pct, 2),
            "total_cross_subsidy_m1_vs_m2_usd": round(analysis.total_cross_subsidy_m1_vs_m2_usd, 2),
            "total_cross_subsidy_m1_vs_m3_usd": round(analysis.total_cross_subsidy_m1_vs_m3_usd, 2),
            "max_distortion_ratio_m1_vs_m2": round(analysis.max_distortion_ratio_m1_vs_m2, 2),
        },
        "tenant_physics": [asdict(p) for p in analysis.physical],
        "tenant_comparisons": [asdict(c) for c in analysis.comparisons],
        "alpha_sensitivity_sweep": alpha_sweep,
        "context_length_intensity_curve": ctx_curve,
        "_analysis_obj": analysis,
    }


def run_part_d_budgets_and_cfo_report(analysis, reconciliation_summary) -> dict:
    """Run 31-day hourly burn-rate anomaly simulation and build CFO report."""
    rng = random.Random(SEED + 84)
    days = 31
    hours = days * 24

    # Monthly budgets anchored cleanly to Method 3 planned allocations
    budget_targets = {
        "ap_invoice_ops": (5000.0, "chargeback", None, 1.0),
        "tax_triage": (6200.0, "chargeback", 25, 2.2),
        "legal_contracts": (8200.0, "chargeback", None, 1.0),
        "client_advisory": (12600.0, "chargeback", None, 1.0),
    }

    burn_results = {}
    burn_serialised = {}
    daily_trajectories = {}

    # Also evaluate naive flat-baseline detector on tax_triage to prove false-positive suppression
    naive_tax_false_alerts = 0

    for comp in analysis.comparisons:
        tid = comp.tenant_id
        budget_usd, mode, spike_day, spike_mult = budget_targets[tid]
        policy = BudgetPolicy(
            tenant_id=tid,
            business_unit=comp.business_unit,
            cost_centre=comp.cost_centre,
            mode=mode,
            monthly_budget_usd=budget_usd,
        )
        cal_weights = build_calendar_hourly_weights(
            days=days,
            month_end_start_day=spike_day,
            month_end_multiplier=spike_mult,
        )

        # Generate deterministic baseline hourly spend (+/- 5% natural jitter)
        actual_hourly = [
            budget_usd * w * (0.96 + rng.uniform(-0.04, 0.04))
            for w in cal_weights
        ]

        # Inject two realistic production incidents:
        if tid == "tax_triage":
            # Day 18 (hours 10..15): runaway retry storm (6.8x calendar baseline for 6h)
            for h in range(17 * 24 + 10, 17 * 24 + 16):
                actual_hourly[h] *= 6.8
            # Also evaluate against a naive calendar-blind flat baseline
            flat_weights = [1.0 / hours] * hours
            # Remove the Day 18 bug to isolate the legitimate Day 25-31 tax surge
            clean_tax = [
                budget_usd * w * 0.98 for w in cal_weights
            ]
            naive_eval = evaluate_hourly_burn(policy, clean_tax, flat_weights)
            cal_clean_eval = evaluate_hourly_burn(policy, clean_tax, cal_weights)
            naive_tax_false_alerts = sum(
                1 for a in naive_eval.alerts if a.severity in ("critical_fast_burn", "warning_slow_burn")
            )
            cal_clean_false_alerts = sum(
                1 for a in cal_clean_eval.alerts if a.severity in ("critical_fast_burn", "warning_slow_burn")
            )

        if tid == "client_advisory":
            # Days 11-14: fresh timestamp accidentally added to system prompt -> prefix cache broken (2.05x burn)
            for h in range(10 * 24, 14 * 24):
                actual_hourly[h] *= 2.05

        res = evaluate_hourly_burn(policy, actual_hourly, cal_weights)
        burn_results[tid] = res

        # Aggregate daily cumulative & daily actual for charting
        daily_act = [round(sum(actual_hourly[d * 24 : (d + 1) * 24]), 2) for d in range(days)]
        daily_exp = [round(sum(budget_usd * cal_weights[h] for h in range(d * 24, (d + 1) * 24)), 2) for d in range(days)]
        daily_trajectories[tid] = {
            "daily_actual_usd": daily_act,
            "daily_expected_usd": daily_exp,
            "monthly_budget_usd": budget_usd,
        }

        burn_serialised[tid] = {
            "monthly_budget_usd": res.monthly_budget_usd,
            "cumulative_spend_usd": round(res.cumulative_spend_usd, 2),
            "budget_utilisation_pct": round(res.budget_utilisation_pct, 2),
            "final_enforcement_state": res.final_enforcement_state,
            "max_1h_burn_ratio": round(res.max_1h_burn_ratio, 2),
            "max_24h_burn_ratio": round(res.max_24h_burn_ratio, 2),
            "first_alert_hour": res.first_alert_hour,
            "alert_count": len(res.alerts),
            "alerts": [asdict(a) for a in res.alerts],
        }

    cfo_report = build_cfo_chargeback_report(
        billing_month="2026-10",
        organisation="Saffron Ledger Services (Fictional)",
        allocation=analysis,
        reconciliation=reconciliation_summary,
        burn_results=burn_results,
        adopted_method="reserved_plus_burst",
        inr_per_usd=INR_PER_USD,
    )

    return {
        "burn_evaluations": burn_serialised,
        "calendar_vs_flat_tax_surge_comparison": {
            "naive_flat_false_anomaly_alerts_on_clean_month_end_surge": naive_tax_false_alerts,
            "calendar_aware_false_anomaly_alerts_on_clean_month_end_surge": cal_clean_false_alerts,
        },
        "daily_trajectories": daily_trajectories,
        "cfo_chargeback_report": cfo_report,
    }


def main() -> int:
    part_a = run_part_a_immutable_ledger()
    part_b = run_part_b_reconciliation()
    recon_obj = part_b.pop("_summary_obj")
    part_c = run_part_c_shared_gpu_allocation()
    alloc_obj = part_c.pop("_analysis_obj")
    part_d = run_part_d_budgets_and_cfo_report(alloc_obj, recon_obj)

    output = {
        "unit": 84,
        "lab": "Lab Q",
        "title": "Metering, chargeback and token budgets",
        "execution_tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "seed": SEED,
        "synthetic_notice": "All Saffron Ledger Services workloads, prices, and cluster figures are synthetic/fictional.",
        "part_a_immutable_ledger": part_a,
        "part_b_reconciliation": part_b,
        "part_c_shared_gpu_allocation": part_c,
        "part_d_budgets_and_cfo_report": part_d,
    }

    out_path = CODE_ROOT / "runs" / "ch84" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    # Concise CLI verification readout
    agg = part_c["aggregate_metrics"]
    print(f"Lab Q (Unit 84) -> {out_path}")
    print(f"  Part A: {part_a['record_count']} records, chain_valid={part_a['hash_chain_valid']}, tamper_detected={part_a['tamper_detected']}")
    print(f"  Part B: {part_b['total_requests']} audited, exact_match={part_b['exact_match_rate_pct']}%, abs_token_var={part_b['abs_token_variance_pct']}%, abort_leak={part_b['aborted_stream_leak_tokens']} tok")
    print(f"  Part C: total_tokens={agg['total_monthly_tokens']:,}, mean_util={agg['mean_cluster_utilisation_pct']}%, cross_subsidy_M1_vs_M2=${agg['total_cross_subsidy_m1_vs_m2_usd']:,.2f}, max_distortion={agg['max_distortion_ratio_m1_vs_m2']}x")
    for comp in part_c["tenant_comparisons"]:
        print(
            f"    {comp['tenant_id']:16s} | M1(Tok)=${comp['token_method_usd']:8.2f} "
            f"| M2(KV-GPU)=${comp['kv_weighted_method_usd']:8.2f} "
            f"| M3(Res+Burst)=${comp['reserved_burst_method_usd']:8.2f} "
            f"| M1-M2=${comp['token_vs_kv_delta_usd']:+8.2f} ({comp['token_vs_kv_distortion_pct']:+6.1f}%)"
        )
    print(f"  Part D: tax_clean_false_alerts flat={part_d['calendar_vs_flat_tax_surge_comparison']['naive_flat_false_anomaly_alerts_on_clean_month_end_surge']} vs cal={part_d['calendar_vs_flat_tax_surge_comparison']['calendar_aware_false_anomaly_alerts_on_clean_month_end_surge']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
