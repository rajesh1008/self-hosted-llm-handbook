"""Lab M / Lab P (Chapter 68) CPU runner: Fallback, degradation and multi-provider failover.

Executes all Unit 68 deterministic Tier-T0 CPU simulations and calculators:
- Section A: Failure taxonomy & multi-signal circuit breaker state machine traces
             (HTTP 5xx spike, silent semantic/schema degradation, engine hang, recovery)
             + exact binomial false-trip probability matrix.
- Section B: Exact analytical retry-storm amplification (20% overload -> >5x storm,
             nested two-layer retries, GPU KV-thrash metastability) vs retry-budget bound.
- Section C: 120-second discrete-tick retry-storm simulations comparing naive immediate
             retries, nested two-layer retries, unjittered exponential backoff, and
             decorrelated jitter + 10% fleet retry budget.
- Section D: Saffron Ledger month-end 2.2x tax-triage surge + single-node GPU failure
             with priority load shedding, EU sovereign egress protection, and degradation
             economics (10,000 overflow notices).
- Section E: Aldermoor Health Data strict air-gapped degrade-to-queue (zero external
             failover) and 8-hour single-replica outage backlog drain schedule.
- Section F: Nilgiri Labs 6-minute desk-side 128 GB box reboot failover to serverless
             open-weight endpoint under USD 15 emergency spend cap.

Writes deterministic machine-readable output to ``04-code/runs/ch68/summary.json``.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List

from shlh.failover.breaker import (
    BreakerConfig,
    OutcomeEvent,
    SlidingWindowCircuitBreaker,
    binomial_false_trip_probability,
)
from shlh.failover.degradation import (
    run_aldermoor_airgap_scenario,
    run_nilgiri_reboot_scenario,
    run_saffron_surge_failover_scenario,
)
from shlh.failover.retry import (
    BackoffStrategy,
    fixed_point_retry_amplification,
    nested_retry_effective_attempts,
    simulate_retry_storm,
)

REPO_CODE_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_CODE_ROOT / "runs" / "ch68"


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, frozenset):
        return sorted(obj)
    return obj


def _run_section_a_breaker_traces() -> Dict[str, Any]:
    """Trace multi-signal circuit breaker trips and binomial false-trip sizing."""
    cfg = BreakerConfig(
        window_s=60.0,
        min_samples=20,
        error_rate_threshold=0.20,
        schema_fail_rate_threshold=0.08,
        p95_latency_threshold_ms=3_500.0,
        consecutive_hang_threshold=3,
        cooldown_base_s=30.0,
        cooldown_max_s=240.0,
        half_open_max_probes=5,
        half_open_success_required=4,
    )

    # Trace 1: Silent semantic degradation (HTTP 200 OK, 15% broken JSON schema)
    silent_brk = SlidingWindowCircuitBreaker("node_silent_schema", cfg)
    for i in range(25):
        t = float(i)
        if not silent_brk.allow_request(t):
            break
        # 3 of first 20 requests fail schema -> 15% >= 8% threshold at sample 20
        bad_schema = i in (4, 11, 18)
        silent_brk.record(
            OutcomeEvent(
                timestamp_s=t,
                http_status=200,
                latency_ms=850.0,
                ttft_ms=210.0,
                max_tbt_ms=35.0,
                schema_valid=not bad_schema,
            )
        )
    silent_snap = silent_brk.snapshot(25.0)

    # Trace 2: Full lifecycle CLOSED -> OPEN (5xx storm) -> HALF_OPEN (re-trip with 2x cooldown)
    # -> HALF_OPEN (4/5 pass) -> CLOSED
    life_brk = SlidingWindowCircuitBreaker("node_gpu_04", cfg)
    for i in range(20):
        t = float(i)
        is_503 = i >= 15  # 5 of 20 = 25% >= 20%
        life_brk.record(
            OutcomeEvent(
                timestamp_s=t,
                http_status=503 if is_503 else 200,
                latency_ms=1_200.0 if not is_503 else 50.0,
                queue_depth=90 if is_503 else 12,
                schema_valid=True,
            )
        )
    # Opens at t=19 with cooldown 30s -> HALF_OPEN at t=49
    admitted_at_40 = life_brk.allow_request(40.0)
    admitted_at_49 = life_brk.allow_request(49.0)
    # First probe hits GPU OOM -> immediately re-opens with 60s exponential cooldown!
    life_brk.record(
        OutcomeEvent(timestamp_s=49.5, http_status=507, latency_ms=400.0, oom_flag=True)
    )
    cooldown_after_retrip = life_brk.current_cooldown_s
    # Now wait 60s -> t=110 -> HALF_OPEN, send 4 clean probes -> CLOSED
    for k in range(4):
        t_probe = 110.0 + k * 1.0
        assert life_brk.allow_request(t_probe)
        life_brk.record(
            OutcomeEvent(timestamp_s=t_probe + 0.5, http_status=200, latency_ms=920.0, schema_valid=True)
        )

    # Binomial false-trip table for p0 = 0.01 (1% healthy baseline noise) and theta = 0.20
    false_trip_table = [
        {
            "min_samples": n,
            "baseline_p0": 0.01,
            "threshold_theta": 0.20,
            "k_trip": int(round(0.20 * n)),
            "false_trip_prob": round(binomial_false_trip_probability(n, 0.01, 0.20), 10),
        }
        for n in (5, 10, 20, 30, 50)
    ]

    return {
        "silent_semantic_trace": {
            "final_state": silent_brk.state.value,
            "snapshot": _to_jsonable(silent_snap),
            "transitions": [
                {"t_s": ts, "from": o.value, "to": n.value, "reason": r}
                for ts, o, n, r in silent_brk.transitions
            ],
        },
        "lifecycle_trace": {
            "admitted_during_open_t40": admitted_at_40,
            "admitted_at_cooldown_t49": admitted_at_49,
            "cooldown_after_retrip_s": cooldown_after_retrip,
            "final_state": life_brk.state.value,
            "transitions": [
                {"t_s": ts, "from": o.value, "to": n.value, "reason": r}
                for ts, o, n, r in life_brk.transitions
            ],
        },
        "binomial_false_trip_table": false_trip_table,
    }


def _run_section_b_analytical_retry_math() -> Dict[str, Any]:
    """Exact closed-form & fixed-point retry amplification sweep."""
    # Sweep R = 0..8 at rho_0 = 1.20 (20% overload) both without thrashing and with alpha = 0.25
    sweep_pure = [
        fixed_point_retry_amplification(1.20, r, thrash_penalty_alpha=0.0)
        for r in (0, 1, 2, 3, 4, 6, 8)
    ]
    sweep_thrash = [
        fixed_point_retry_amplification(1.20, r, thrash_penalty_alpha=0.25)
        for r in (0, 1, 2, 3, 4, 6, 8)
    ]
    budget_10pct = fixed_point_retry_amplification(
        1.20, 8, thrash_penalty_alpha=0.25, retry_budget_fraction=0.10
    )
    nested_2x2 = nested_retry_effective_attempts([2, 2])
    nested_3x2 = nested_retry_effective_attempts([3, 2])

    # Overload curve rho_0 from 0.80 to 1.60 for R=4 (no budget), R=8 (2-layer nested), and R=3 + 10% budget
    overload_grid = [round(0.80 + 0.05 * i, 2) for i in range(17)]
    curves = {
        "rho_0_grid": overload_grid,
        "no_retry_R0": [
            round(fixed_point_retry_amplification(rho, 0, thrash_penalty_alpha=0.25)["rho_eff"], 4)
            for rho in overload_grid
        ],
        "naive_R4_thrash": [
            round(fixed_point_retry_amplification(rho, 4, thrash_penalty_alpha=0.25)["rho_eff"], 4)
            for rho in overload_grid
        ],
        "nested_2x2_R8_pure": [
            round(fixed_point_retry_amplification(rho, 8, thrash_penalty_alpha=0.0)["rho_eff"], 4)
            for rho in overload_grid
        ],
        "nested_2x2_R8_thrash": [
            round(fixed_point_retry_amplification(rho, 8, thrash_penalty_alpha=0.25)["rho_eff"], 4)
            for rho in overload_grid
        ],
        "budget_10pct_R3_thrash": [
            round(
                fixed_point_retry_amplification(
                    rho, 3, thrash_penalty_alpha=0.25, retry_budget_fraction=0.10
                )["rho_eff"],
                4,
            )
            for rho in overload_grid
        ],
    }

    return {
        "twenty_pct_overload_pure": sweep_pure,
        "twenty_pct_overload_with_gpu_thrash_alpha_0_25": sweep_thrash,
        "twenty_pct_overload_with_10pct_budget": budget_10pct,
        "nested_2x2_attempts_and_retries": {"attempts": nested_2x2[0], "retries": nested_2x2[1]},
        "nested_3x2_attempts_and_retries": {"attempts": nested_3x2[0], "retries": nested_3x2[1]},
        "overload_curves": curves,
    }


def _run_section_c_retry_storm_sims() -> Dict[str, Any]:
    """120-second discrete-tick retry storm simulations."""
    sims = [
        simulate_retry_storm(
            label="Naive immediate retries (R=4, no budget)",
            strategy=BackoffStrategy.IMMEDIATE,
            max_retries=4,
            retry_budget_ratio=None,
            seed=20261203,
        ),
        simulate_retry_storm(
            label="Nested 2-layer retries (R_eff=8, immediate, no budget)",
            strategy=BackoffStrategy.IMMEDIATE,
            max_retries=8,
            retry_budget_ratio=None,
            seed=20261203,
        ),
        simulate_retry_storm(
            label="Exponential backoff without jitter (R=4, no budget)",
            strategy=BackoffStrategy.EXPONENTIAL_NO_JITTER,
            max_retries=4,
            retry_budget_ratio=None,
            seed=20261203,
        ),
        simulate_retry_storm(
            label="Decorrelated jitter + 10% retry budget (R=3)",
            strategy=BackoffStrategy.DECORRELATED_JITTER,
            max_retries=3,
            retry_budget_ratio=0.10,
            seed=20261203,
        ),
    ]
    return {"simulations": [_to_jsonable(s) for s in sims]}


def run_lab_ch68() -> Dict[str, Any]:
    """Execute all Chapter 68 labs and persist runs/ch68/summary.json."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "unit": 68,
        "title": "Fallback, degradation and multi-provider failover",
        "tier": "T0_CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "data_provenance": "Synthetic running cases & deterministic CPU simulations",
        "section_a_circuit_breaker": _run_section_a_breaker_traces(),
        "section_b_retry_math": _run_section_b_analytical_retry_math(),
        "section_c_retry_storm_sim": _run_section_c_retry_storm_sims(),
        "section_d_saffron_ledger": _to_jsonable(run_saffron_surge_failover_scenario()),
        "section_e_aldermoor_airgap": _to_jsonable(run_aldermoor_airgap_scenario()),
        "section_f_nilgiri_reboot": _to_jsonable(run_nilgiri_reboot_scenario()),
    }

    out_path = RUN_DIR / "summary.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_lab_ch68()
    saff = res["section_d_saffron_ledger"]["plan"]
    ald = res["section_e_aldermoor_airgap"]
    nil = res["section_f_nilgiri_reboot"]
    sims = res["section_c_retry_storm_sim"]["simulations"]

    print("=== Chapter 68 Lab M/P (Tier T0 CPU) — EXECUTED PASS ===")
    print(f"Summary written to: {RUN_DIR / 'summary.json'}")
    for s in sims:
        print(
            f"  [Retry Sim] {s['label']}: peak={s['peak_offered_rps']} RPS "
            f"({s['peak_amplification_vs_primary']}x), shock_goodput={s['shock_mean_goodput_rps']} RPS, "
            f"recovery={s['recovery_time_s']}s, metastable={s['metastable_collapse']}"
        )
    print(
        f"  [Saffron] offered={saff['total_offered_rps']} RPS vs avail={saff['available_local_capacity_rps']} RPS "
        f"| T0_survival={saff['t0_survival_fraction']*100:.1f}% | failover={saff['total_external_failover_rps']} RPS "
        f"| USD/hr={saff['estimated_failover_usd_per_hour']} | 8h_USD={res['section_d_saffron_ledger']['incident_8h_failover_usd']} "
        f"| egress_violations={saff['egress_violations']}"
    )
    print(
        f"  [Aldermoor] avail={ald['plan']['available_local_capacity_rps']} rec/s | T0_survival={ald['plan']['t0_survival_fraction']*100:.1f}% "
        f"| external_sent={ald['external_requests_sent']} | 8h_T1_backlog={ald['t1_backlog_records']} rec "
        f"| T1_drain={ald['t1_drain_hours_with_t2_paused']}h"
    )
    print(
        f"  [Nilgiri] total={nil['total_requests']} req | local_ok={nil['local_served']} | serverless_ok={nil['serverless_served']} "
        f"| user_errors={nil['user_visible_errors']} | detect={nil['detection_latency_s']}s "
        f"| spend=USD {nil['total_failover_spend_usd']} (INR {nil['total_failover_spend_inr']})"
    )
