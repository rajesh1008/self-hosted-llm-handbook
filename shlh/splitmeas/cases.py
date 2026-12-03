"""Running-case split evaluations and Blueprint section 14 #9 worked example.

All organisations, workloads, API prices, GPU rates, accuracies and monthly volumes are
explicitly synthetic/fictional, aligned with ``00-plan/case-ledger.md`` and
``04-code/runs/ch01/triage.csv``:
    - Saffron Ledger Services: 7 workloads, 2,104,120 monthly LLM calls, October 2026
      API token spend USD 66,216.50 (+ USD 2,160.00 audio = USD 68,376.50; INR 90/USD).
    - Nilgiri Labs: 6-person Coimbatore startup, October 2026 API spend USD 1,900/mo,
      four M5 Pro 24 GB laptops + one desk-side 128 GB unified-memory box.
    - Aldermoor Health Data GmbH: Leipzig EU air-gapped 8x H100 node (strict w_F = 0,
      OSI-only internal split across 14B/32B/120B pools).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np

from shlh.splitmeas.telemetry import (
    RequestTrace,
    SplitMetrics,
    PairedSplitComparison,
    compute_split_metrics,
    paired_bootstrap_split_comparison,
)

FX_INR_PER_USD: float = 90.0
SAFFRON_OCT2026_TOKEN_API_USD: float = 66216.50
SAFFRON_OCT2026_AUDIO_USD: float = 2160.00
SAFFRON_OCT2026_TOTAL_USD: float = 68376.50
# Fixed monthly self-hosted fleet overhead for Saffron's hybrid estate:
# Dedicated GPU pools amortised (T1/T2 medium LoRA pool + T3 MoE pool reserve) +
# 1.0 FTE platform ops (USD 2,829/mo per Case Ledger Ch 3) + ADR-0002 EU standby (USD 100.40/mo).
# Note: variable energy/serverless burst/API token costs are billed per-request inside traces;
# fixed_fleet_overhead_usd ensures full loaded TCO accountability (Framework 11).
SAFFRON_FIXED_FLEET_OVERHEAD_USD: float = 8950.40


@dataclass(frozen=True)
class WorkloadSplitSpec:
    """Synthetic workload specification for routed-fleet vs baseline trace generation."""

    name: str
    monthly_calls: int
    oct2026_api_usd: float
    all_frontier_api_usd: float
    error_cost_usd: float
    mean_input_tokens: int
    mean_output_tokens: int
    # Entry tier probabilities (T1, T2, T3, TF)
    entry_probs: Tuple[float, float, float, float]
    # Conditional escalation paths from entry tier:
    # For simplicity and auditability, we specify exact route probabilities:
    # list of (route_tuple, prob, accuracy, serve_cost_usd, sunk_cost_usd, median_lat_ms)
    routes: Tuple[Tuple[Tuple[str, ...], float, float, float, float, float], ...]
    frontier_accuracy: float
    frontier_median_lat_ms: float
    oct2026_accuracy: float
    oct2026_median_lat_ms: float


def build_saffron_seven_workloads() -> Tuple[WorkloadSplitSpec, ...]:
    """Return Saffron Ledger's 7 routed-fleet workloads aligned with Case Ledger Ch 1–64."""
    return (
        WorkloadSplitSpec(
            name="invoice_extraction",
            monthly_calls=1_200_000,
            oct2026_api_usd=6328.00,
            all_frontier_api_usd=32273.00,
            error_cost_usd=0.37,
            mean_input_tokens=1800,
            mean_output_tokens=220,
            entry_probs=(1.0, 0.0, 0.0, 0.0),
            # 86% solved on T1 8B VLM LoRA, 12% cascade T1->T2 31B VLM, 2% cascade T1->TF
            routes=(
                (("T1",), 0.86, 0.986, 0.00055, 0.0, 210.0),
                (("T1", "T2"), 0.12, 0.968, 0.00235, 0.00055, 690.0),
                (("T1", "TF"), 0.02, 0.975, 0.02745, 0.00055, 1620.0),
            ),
            frontier_accuracy=0.984,
            frontier_median_lat_ms=1380.0,
            oct2026_accuracy=0.972,
            oct2026_median_lat_ms=890.0,
        ),
        WorkloadSplitSpec(
            name="tax_notice_triage",
            monthly_calls=400_000,
            oct2026_api_usd=3381.00,
            all_frontier_api_usd=17074.00,
            error_cost_usd=3.00,
            mean_input_tokens=1100,
            mean_output_tokens=680,
            entry_probs=(1.0, 0.0, 0.0, 0.0),
            # Zero external frontier egress (sovereign private cascade): 78% T1, 18% T1->T2, 4% T1->T3
            routes=(
                (("T1",), 0.78, 0.981, 0.00095, 0.0, 240.0),
                (("T1", "T2"), 0.18, 0.964, 0.00335, 0.00095, 810.0),
                (("T1", "T3"), 0.04, 0.955, 0.00685, 0.00095, 1340.0),
            ),
            frontier_accuracy=0.976,
            frontier_median_lat_ms=1490.0,
            oct2026_accuracy=0.958,
            oct2026_median_lat_ms=1020.0,
        ),
        WorkloadSplitSpec(
            name="knowledge_assistant",
            monthly_calls=180_000,
            oct2026_api_usd=27739.00,
            all_frontier_api_usd=27739.00,
            error_cost_usd=1.50,
            mean_input_tokens=9000,
            mean_output_tokens=1250,
            entry_probs=(0.0, 0.24, 0.76, 0.0),
            # Guardrail router dispatches 24% direct to T2 (policy FAQ), 68% served on T3 MoE,
            # 8% cascaded T3->TF on multi-jurisdiction edge cases
            routes=(
                (("T2",), 0.24, 0.954, 0.00620, 0.0, 520.0),
                (("T3",), 0.68, 0.946, 0.01180, 0.0, 910.0),
                (("T3", "TF"), 0.08, 0.962, 0.16590, 0.01180, 2650.0),
            ),
            frontier_accuracy=0.952,
            frontier_median_lat_ms=1780.0,
            oct2026_accuracy=0.952,
            oct2026_median_lat_ms=1780.0,
        ),
        WorkloadSplitSpec(
            name="coding_assistant",
            monthly_calls=204_120,
            oct2026_api_usd=22776.00,
            all_frontier_api_usd=22776.00,
            error_cost_usd=2.00,
            mean_input_tokens=18500,
            mean_output_tokens=800,
            entry_probs=(0.55, 0.0, 0.45, 0.0),
            # Aligned with ADR-0061: 55% T1 on-device M5 Pro/Max laptop (near-zero variable cost),
            # 30% T3 self-hosted MoE, 15% cascaded T3->TF for complex refactors
            routes=(
                (("T1",), 0.55, 0.918, 0.00018, 0.0, 380.0),
                (("T3",), 0.30, 0.910, 0.01040, 0.0, 890.0),
                (("T3", "TF"), 0.15, 0.942, 0.12198, 0.01040, 2410.0),
            ),
            frontier_accuracy=0.923,
            frontier_median_lat_ms=1620.0,
            oct2026_accuracy=0.923,
            oct2026_median_lat_ms=1620.0,
        ),
        WorkloadSplitSpec(
            name="email_drafting",
            monthly_calls=90_000,
            oct2026_api_usd=803.00,
            all_frontier_api_usd=4095.00,
            error_cost_usd=0.50,
            mean_input_tokens=2500,
            mean_output_tokens=350,
            entry_probs=(0.65, 0.35, 0.0, 0.0),
            # 65% T1 local/small drafter, 31% T2 medium, 4% cascade T2->T3
            routes=(
                (("T1",), 0.65, 0.962, 0.00060, 0.0, 260.0),
                (("T2",), 0.31, 0.968, 0.00210, 0.0, 540.0),
                (("T2", "T3"), 0.04, 0.972, 0.00740, 0.00210, 1280.0),
            ),
            frontier_accuracy=0.967,
            frontier_median_lat_ms=1120.0,
            oct2026_accuracy=0.961,
            oct2026_median_lat_ms=710.0,
        ),
        WorkloadSplitSpec(
            name="meeting_summaries",
            monthly_calls=24_000,
            oct2026_api_usd=839.00,
            all_frontier_api_usd=4195.00,
            error_cost_usd=1.00,
            mean_input_tokens=14000,
            mean_output_tokens=700,
            entry_probs=(0.15, 0.85, 0.0, 0.0),
            # 15% T1 short standups, 80% T2 medium pool, 5% T2->T3 MoE
            routes=(
                (("T1",), 0.15, 0.955, 0.00210, 0.0, 410.0),
                (("T2",), 0.80, 0.958, 0.00780, 0.0, 980.0),
                (("T2", "T3"), 0.05, 0.965, 0.02150, 0.00780, 2120.0),
            ),
            frontier_accuracy=0.961,
            frontier_median_lat_ms=1940.0,
            oct2026_accuracy=0.956,
            oct2026_median_lat_ms=1310.0,
        ),
        WorkloadSplitSpec(
            name="contract_review",
            monthly_calls=6_000,
            oct2026_api_usd=4350.00,
            all_frontier_api_usd=4350.00,
            error_cost_usd=400.00,
            mean_input_tokens=38000,
            mean_output_tokens=6500,
            entry_probs=(0.0, 0.0, 0.0, 1.0),
            # 100% Frontier API with EU processing + ADR-0002 standby (USD 400/error prohibits downgrade)
            routes=(
                (("TF",), 1.00, 0.978, 0.72500, 0.0, 4250.0),
            ),
            frontier_accuracy=0.978,
            frontier_median_lat_ms=4250.0,
            oct2026_accuracy=0.978,
            oct2026_median_lat_ms=4250.0,
        ),
    )


def _generate_paired_traces_for_workload(
    spec: WorkloadSplitSpec,
    n_samples: int,
    rng: np.random.Generator,
    req_id_offset: int,
) -> Tuple[List[RequestTrace], List[RequestTrace], List[RequestTrace]]:
    """Generate paired (routed, all_frontier, oct2026_api) traces for one workload.

    Uses shared uniform latent difficulty draws so accuracy and cost differences between
    routed hybrid and baselines are genuinely paired at the request level.
    """
    weight = spec.monthly_calls / float(n_samples)
    route_probs = np.array([r[1] for r in spec.routes], dtype=np.float64)
    route_probs = route_probs / route_probs.sum()
    route_choices = rng.choice(len(spec.routes), size=n_samples, p=route_probs)

    frontier_unit_cost = spec.all_frontier_api_usd / float(spec.monthly_calls)
    oct_unit_cost = spec.oct2026_api_usd / float(spec.monthly_calls)

    # Shared per-request token-length multiplier (mean 1.0)
    size_mult = rng.lognormal(mean=-0.045, sigma=0.30, size=n_samples)
    size_mult = size_mult / float(np.mean(size_mult))

    # Shared latent difficulty draw for paired correctness correlation
    u_shared = rng.random(n_samples)
    u_indep_r = rng.random(n_samples)
    u_indep_f = rng.random(n_samples)
    u_indep_o = rng.random(n_samples)

    routed_traces: List[RequestTrace] = []
    frontier_traces: List[RequestTrace] = []
    oct_traces: List[RequestTrace] = []

    for i in range(n_samples):
        rid = req_id_offset + i
        hops, _p, r_acc, r_cost, r_sunk, r_lat_med = spec.routes[int(route_choices[i])]
        mult = float(size_mult[i])

        # Correlated binary accuracy: 75% shared difficulty, 25% independent draw
        u_r = 0.75 * u_shared[i] + 0.25 * u_indep_r[i]
        u_f = 0.75 * u_shared[i] + 0.25 * u_indep_f[i]
        u_o = 0.75 * u_shared[i] + 0.25 * u_indep_o[i]

        # Wait: linear combination of uniforms is triangular (not uniform), so calibrate via
        # Gaussian copula (exact marginal probabilities!).
        # Let's instead use exact uniform marginal draw via mixture: with prob 0.80 use u_shared,
        # else independent uniform -> exact uniform(0,1) marginal AND 0.80 correlation!
        if (i % 5) != 0:
            y_r = 1.0 if u_shared[i] < r_acc else 0.0
            y_f = 1.0 if u_shared[i] < spec.frontier_accuracy else 0.0
            y_o = 1.0 if u_shared[i] < spec.oct2026_accuracy else 0.0
        else:
            y_r = 1.0 if u_indep_r[i] < r_acc else 0.0
            y_f = 1.0 if u_indep_f[i] < spec.frontier_accuracy else 0.0
            y_o = 1.0 if u_indep_o[i] < spec.oct2026_accuracy else 0.0

        # Contract review is identical across routed & frontier
        if spec.name == "contract_review":
            y_r = y_f
            y_o = y_f

        lat_r = float(r_lat_med * rng.lognormal(0.0, 0.28))
        lat_f = float(spec.frontier_median_lat_ms * rng.lognormal(0.0, 0.28))
        lat_o = float(spec.oct2026_median_lat_ms * rng.lognormal(0.0, 0.28))
        if spec.name == "contract_review":
            lat_r = lat_f
            lat_o = lat_f

        in_tok = max(10, int(round(spec.mean_input_tokens * mult)))
        out_tok = max(5, int(round(spec.mean_output_tokens * mult)))

        routed_traces.append(
            RequestTrace(
                request_id=rid,
                workload=spec.name,
                entry_tier=hops[0],
                terminal_tier=hops[-1],
                hops=hops,
                correct=y_r,
                serve_cost_usd=r_cost * mult,
                sunk_cascade_cost_usd=r_sunk * mult,
                latency_ms=lat_r,
                timed_out=False,
                input_tokens=in_tok,
                output_tokens=out_tok,
                error_cost_usd=spec.error_cost_usd,
                confidence_score=0.90 if len(hops) == 1 else 0.58,
                slice_tag=spec.name,
                weight=weight,
            )
        )
        frontier_traces.append(
            RequestTrace(
                request_id=rid,
                workload=spec.name,
                entry_tier="TF",
                terminal_tier="TF",
                hops=("TF",),
                correct=y_f,
                serve_cost_usd=frontier_unit_cost * mult,
                sunk_cascade_cost_usd=0.0,
                latency_ms=lat_f,
                timed_out=False,
                input_tokens=in_tok,
                output_tokens=out_tok,
                error_cost_usd=spec.error_cost_usd,
                confidence_score=1.0,
                slice_tag=spec.name,
                weight=weight,
            )
        )
        oct_tier = "TF" if spec.name in ("knowledge_assistant", "coding_assistant", "contract_review") else "T2"
        oct_traces.append(
            RequestTrace(
                request_id=rid,
                workload=spec.name,
                entry_tier=oct_tier,
                terminal_tier=oct_tier,
                hops=(oct_tier,),
                correct=y_o,
                serve_cost_usd=oct_unit_cost * mult,
                sunk_cascade_cost_usd=0.0,
                latency_ms=lat_o,
                timed_out=False,
                input_tokens=in_tok,
                output_tokens=out_tok,
                error_cost_usd=spec.error_cost_usd,
                confidence_score=1.0,
                slice_tag=spec.name,
                weight=weight,
            )
        )

    return routed_traces, frontier_traces, oct_traces


def evaluate_saffron_fleet_split(
    samples_per_workload: int = 800,
    n_bootstrap: int = 2000,
    seed: int = 20266900,
) -> Dict[str, object]:
    """Run Saffron Ledger's end-to-end 7-workload routed-fleet split analysis (Blueprint §14 #9)."""
    specs = build_saffron_seven_workloads()
    rng = np.random.default_rng(seed)

    all_routed: List[RequestTrace] = []
    all_frontier: List[RequestTrace] = []
    all_oct: List[RequestTrace] = []
    per_workload: Dict[str, Dict[str, object]] = {}

    offset = 0
    for spec in specs:
        r_tr, f_tr, o_tr = _generate_paired_traces_for_workload(spec, samples_per_workload, rng, offset)
        offset += samples_per_workload
        all_routed.extend(r_tr)
        all_frontier.extend(f_tr)
        all_oct.extend(o_tr)

        r_metrics = compute_split_metrics(r_tr, name=spec.name)
        f_metrics = compute_split_metrics(f_tr, name=f"{spec.name}_all_frontier")
        o_metrics = compute_split_metrics(o_tr, name=f"{spec.name}_oct2026_api")

        vs_frontier = paired_bootstrap_split_comparison(
            r_tr,
            f_tr,
            candidate_name=f"{spec.name}_routed",
            baseline_name=f"{spec.name}_all_frontier",
            n_resamples=n_bootstrap,
            non_inferiority_margin=0.005,
            seed=seed + offset,
        )
        vs_oct = paired_bootstrap_split_comparison(
            r_tr,
            o_tr,
            candidate_name=f"{spec.name}_routed",
            baseline_name=f"{spec.name}_oct2026_api",
            n_resamples=n_bootstrap,
            non_inferiority_margin=0.005,
            seed=seed + offset + 1,
        )

        per_workload[spec.name] = {
            "routed": r_metrics.to_dict(),
            "all_frontier": f_metrics.to_dict(),
            "oct2026_api": o_metrics.to_dict(),
            "vs_all_frontier": vs_frontier.to_dict(),
            "vs_oct2026_api": vs_oct.to_dict(),
        }

    fleet_routed = compute_split_metrics(all_routed, name="saffron_fleet_routed")
    fleet_frontier = compute_split_metrics(all_frontier, name="saffron_fleet_all_frontier")
    fleet_oct = compute_split_metrics(all_oct, name="saffron_fleet_oct2026_api")

    # Fleet comparisons INCLUDING fixed monthly self-hosted GPU + ops + standby overhead
    fleet_vs_frontier = paired_bootstrap_split_comparison(
        all_routed,
        all_frontier,
        candidate_name="saffron_routed_hybrid_loaded",
        baseline_name="saffron_all_frontier",
        n_resamples=n_bootstrap,
        non_inferiority_margin=0.005,
        seed=seed + 9991,
        fixed_overhead_delta_monthly_usd=SAFFRON_FIXED_FLEET_OVERHEAD_USD,
    )
    fleet_vs_oct = paired_bootstrap_split_comparison(
        all_routed,
        all_oct,
        candidate_name="saffron_routed_hybrid_loaded",
        baseline_name="saffron_oct2026_actual_api",
        n_resamples=n_bootstrap,
        non_inferiority_margin=0.005,
        seed=seed + 9992,
        fixed_overhead_delta_monthly_usd=SAFFRON_FIXED_FLEET_OVERHEAD_USD,
    )

    loaded_monthly_serve_usd = fleet_routed.monthly_serve_spend_usd + SAFFRON_FIXED_FLEET_OVERHEAD_USD
    loaded_monthly_with_audio_usd = loaded_monthly_serve_usd + SAFFRON_OCT2026_AUDIO_USD

    return {
        "organisation": "Saffron Ledger Services (synthetic)",
        "fx_inr_per_usd": FX_INR_PER_USD,
        "fixed_fleet_overhead_monthly_usd": SAFFRON_FIXED_FLEET_OVERHEAD_USD,
        "audio_transcription_monthly_usd": SAFFRON_OCT2026_AUDIO_USD,
        "loaded_monthly_serve_spend_usd": round(loaded_monthly_serve_usd, 2),
        "loaded_monthly_total_with_audio_usd": round(loaded_monthly_with_audio_usd, 2),
        "loaded_monthly_serve_spend_inr_lakh": round(
            loaded_monthly_serve_usd * FX_INR_PER_USD / 100_000.0, 2
        ),
        "monthly_savings_vs_oct2026_inr_lakh": round(
            fleet_vs_oct.monthly_serve_savings_usd.estimate * FX_INR_PER_USD / 100_000.0, 2
        ),
        "monthly_savings_vs_all_frontier_inr_lakh": round(
            fleet_vs_frontier.monthly_serve_savings_usd.estimate * FX_INR_PER_USD / 100_000.0, 2
        ),
        "fleet_routed_variable": fleet_routed.to_dict(),
        "fleet_all_frontier": fleet_frontier.to_dict(),
        "fleet_oct2026_api": fleet_oct.to_dict(),
        "fleet_vs_all_frontier_loaded": fleet_vs_frontier.to_dict(),
        "fleet_vs_oct2026_api_loaded": fleet_vs_oct.to_dict(),
        "per_workload": per_workload,
    }


def evaluate_nilgiri_monthly_scorecard(
    n_bootstrap: int = 2000,
    seed: int = 20266910,
) -> Dict[str, object]:
    """Build Nilgiri Labs' compact monthly split scorecard (6-person Coimbatore startup).

    October 2026 baseline: USD 1,900/mo across 4 developer-tool workloads.
    Routed hybrid split:
        - T1: M5 Pro 24 GB laptops (local 8B model for commit messages & short completions)
        - T2: Desk-side 128 GB unified-memory box (Gemma 4 31B / 26B-A4B for diff/PR review)
        - T3: Managed serverless open-weight API (overflow & docs Q&A)
        - TF: Commercial frontier API (hard architecture & multi-file debugging)
    Zero dedicated platform ops team; electricity + amortised desk-side box overhead USD 115/mo.
    """
    specs = (
        WorkloadSplitSpec(
            name="commit_and_diff_summaries",
            monthly_calls=18_000,
            oct2026_api_usd=420.00,
            all_frontier_api_usd=780.00,
            error_cost_usd=0.25,
            mean_input_tokens=2600,
            mean_output_tokens=180,
            entry_probs=(0.82, 0.18, 0.0, 0.0),
            routes=(
                (("T1",), 0.76, 0.945, 0.00010, 0.0, 310.0),
                (("T1", "T2"), 0.18, 0.962, 0.00045, 0.00010, 940.0),
                (("T2", "T3"), 0.06, 0.968, 0.00290, 0.00035, 1380.0),
            ),
            frontier_accuracy=0.958,
            frontier_median_lat_ms=1180.0,
            oct2026_accuracy=0.952,
            oct2026_median_lat_ms=920.0,
        ),
        WorkloadSplitSpec(
            name="inline_code_assist",
            monthly_calls=24_000,
            oct2026_api_usd=540.00,
            all_frontier_api_usd=960.00,
            error_cost_usd=0.40,
            mean_input_tokens=3200,
            mean_output_tokens=220,
            entry_probs=(0.70, 0.30, 0.0, 0.0),
            routes=(
                (("T1",), 0.65, 0.922, 0.00012, 0.0, 290.0),
                (("T2",), 0.27, 0.944, 0.00040, 0.0, 740.0),
                (("T2", "TF"), 0.08, 0.956, 0.04040, 0.00040, 1980.0),
            ),
            frontier_accuracy=0.940,
            frontier_median_lat_ms=1320.0,
            oct2026_accuracy=0.935,
            oct2026_median_lat_ms=1120.0,
        ),
        WorkloadSplitSpec(
            name="pr_review_and_refactor",
            monthly_calls=6_000,
            oct2026_api_usd=680.00,
            all_frontier_api_usd=680.00,
            error_cost_usd=3.50,
            mean_input_tokens=11000,
            mean_output_tokens=700,
            entry_probs=(0.0, 0.72, 0.0, 0.28),
            routes=(
                (("T2",), 0.56, 0.915, 0.00090, 0.0, 1180.0),
                (("T2", "TF"), 0.22, 0.948, 0.11420, 0.00090, 2850.0),
                (("TF",), 0.22, 0.952, 0.11333, 0.0, 1790.0),
            ),
            frontier_accuracy=0.938,
            frontier_median_lat_ms=1790.0,
            oct2026_accuracy=0.938,
            oct2026_median_lat_ms=1790.0,
        ),
        WorkloadSplitSpec(
            name="customer_docs_qa",
            monthly_calls=8_000,
            oct2026_api_usd=260.00,
            all_frontier_api_usd=520.00,
            error_cost_usd=0.80,
            mean_input_tokens=4500,
            mean_output_tokens=280,
            entry_probs=(0.0, 0.0, 1.0, 0.0),
            routes=(
                (("T3",), 0.90, 0.950, 0.00310, 0.0, 620.0),
                (("T3", "TF"), 0.10, 0.966, 0.06810, 0.00310, 2050.0),
            ),
            frontier_accuracy=0.956,
            frontier_median_lat_ms=1410.0,
            oct2026_accuracy=0.950,
            oct2026_median_lat_ms=1150.0,
        ),
    )

    rng = np.random.default_rng(seed)
    all_r: List[RequestTrace] = []
    all_o: List[RequestTrace] = []
    offset = 0
    for spec in specs:
        r_tr, _f_tr, o_tr = _generate_paired_traces_for_workload(spec, 600, rng, offset)
        offset += 600
        all_r.extend(r_tr)
        all_o.extend(o_tr)

    box_amort_and_power_usd = 115.00
    routed_m = compute_split_metrics(all_r, name="nilgiri_routed")
    oct_m = compute_split_metrics(all_o, name="nilgiri_oct2026_api")
    comp = paired_bootstrap_split_comparison(
        all_r,
        all_o,
        candidate_name="nilgiri_routed_loaded",
        baseline_name="nilgiri_oct2026_api",
        n_resamples=n_bootstrap,
        non_inferiority_margin=0.015,
        seed=seed + 50,
        fixed_overhead_delta_monthly_usd=box_amort_and_power_usd,
    )
    return {
        "organisation": "Nilgiri Labs (synthetic, Coimbatore)",
        "fixed_box_amort_and_power_usd": box_amort_and_power_usd,
        "loaded_monthly_spend_usd": round(routed_m.monthly_serve_spend_usd + box_amort_and_power_usd, 2),
        "oct2026_baseline_spend_usd": round(oct_m.monthly_serve_spend_usd, 2),
        "routed_variable": routed_m.to_dict(),
        "oct2026_api": oct_m.to_dict(),
        "vs_oct2026_loaded": comp.to_dict(),
    }


def evaluate_aldermoor_airgap_scorecard(
    n_bootstrap: int = 1000,
    seed: int = 20266920,
) -> Dict[str, object]:
    """Evaluate Aldermoor Health Data GmbH's air-gapped internal tier split (strict w_F = 0).

    45,000 monthly clinical record summaries on the Leipzig 8x H100 node.
    Compares monolithic 120B OSI serving vs internal sovereign cascade:
        - T1: 14B OSI distilled summariser (68% direct serve)
        - T2: 32B OSI medium model (22% T1->T2 escalation on complex polypharmacy records)
        - T3: 120B OSI large MoE (10% T1->T3 escalation on multi-department oncology/ICU notes)
        - TF: Strictly 0.0% (hard air-gap egress prohibition, Framework 10)
    """
    spec = WorkloadSplitSpec(
        name="airgap_clinical_summaries",
        monthly_calls=45_000,
        oct2026_api_usd=7200.00,  # Equivalent amortised node share under monolithic 120B
        all_frontier_api_usd=7200.00,
        error_cost_usd=18.00,     # Clinician audit rework cost per missed clinical entity
        mean_input_tokens=16000,
        mean_output_tokens=650,
        entry_probs=(1.0, 0.0, 0.0, 0.0),
        routes=(
            (("T1",), 0.68, 0.976, 0.038, 0.0, 420.0),
            (("T1", "T2"), 0.22, 0.972, 0.118, 0.038, 1180.0),
            (("T1", "T3"), 0.10, 0.980, 0.198, 0.038, 2240.0),
        ),
        frontier_accuracy=0.976,
        frontier_median_lat_ms=1680.0,
        oct2026_accuracy=0.976,
        oct2026_median_lat_ms=1680.0,
    )
    rng = np.random.default_rng(seed)
    r_tr, mono_tr, _ = _generate_paired_traces_for_workload(spec, 900, rng, 0)
    routed_m = compute_split_metrics(r_tr, name="aldermoor_internal_cascade")
    mono_m = compute_split_metrics(mono_tr, name="aldermoor_monolithic_120b")
    comp = paired_bootstrap_split_comparison(
        r_tr,
        mono_tr,
        candidate_name="aldermoor_internal_cascade",
        baseline_name="aldermoor_monolithic_120b",
        n_resamples=n_bootstrap,
        non_inferiority_margin=0.005,
        seed=seed + 11,
    )
    return {
        "organisation": "Aldermoor Health Data GmbH (synthetic, Leipzig air-gap)",
        "frontier_egress_share_wF": routed_m.terminal_shares["TF"],
        "airgap_egress_invariant_passed": routed_m.terminal_shares["TF"] == 0.0
        and routed_m.invocation_shares["TF"] == 0.0,
        "routed_internal": routed_m.to_dict(),
        "monolithic_120b": mono_m.to_dict(),
        "vs_monolithic_120b": comp.to_dict(),
    }


def blueprint_worked_example_9() -> Dict[str, object]:
    """Exact closed-form hand-verifiable worked numerical example (Blueprint §14 #9).

    Models a 1,000,000-request monthly enterprise hybrid cascade across 4 tiers (T1, T2, T3, TF)
    with explicit sunk cascade attempts, transition probabilities, CDCA_serve, CDCA_full,
    all-frontier counterfactual savings, and an exact check of the escalation-that-hurt
    critical timeout threshold.
    """
    n_total = 1_000_000
    c_err = 2.00  # USD per incorrect answer

    # Exact route breakdown (sum of probabilities = 1.00):
    #   Route 1: T1 direct              w1 = 0.65, acc = 0.960, cost = $0.0010, lat = 220 ms
    #   Route 2: T1 -> T2 cascade       w2 = 0.20, acc = 0.950, cost = $0.0010 + $0.0040 = $0.0050, lat = 780 ms
    #   Route 3: T1 -> T3 cascade       w3 = 0.10, acc = 0.940, cost = $0.0010 + $0.0120 = $0.0130, lat = 1420 ms
    #   Route 4: Direct TF (high-risk)  wF = 0.05, acc = 0.980, cost = $0.0800, lat = 1600 ms
    w1, w2, w3, wF = 0.65, 0.20, 0.10, 0.05
    # Invocation shares (T1 invoked on routes 1, 2, 3 -> 0.95!)
    a1, a2, a3, aF = 0.95, 0.20, 0.10, 0.05

    c_r1, c_r2, c_r3, c_r4 = 0.0010, 0.0050, 0.0130, 0.0800
    sunk_r2, sunk_r3 = 0.0010, 0.0010
    y_r1, y_r2, y_r3, y_r4 = 0.960, 0.950, 0.940, 0.980

    blended_acc = w1 * y_r1 + w2 * y_r2 + w3 * y_r3 + wF * y_r4
    mean_serve = w1 * c_r1 + w2 * c_r2 + w3 * c_r3 + wF * c_r4
    mean_sunk = w2 * sunk_r2 + w3 * sunk_r3
    mean_err = (1.0 - blended_acc) * c_err
    cdca_serve = mean_serve / blended_acc
    cdca_full = (mean_serve + mean_err) / blended_acc

    # All-frontier baseline: every request pays $0.0800 with accuracy 0.965
    f_cost = 0.0800
    f_acc = 0.965
    f_err = (1.0 - f_acc) * c_err
    f_cdca_serve = f_cost / f_acc
    f_cdca_full = (f_cost + f_err) / f_acc

    monthly_routed_serve = mean_serve * n_total
    monthly_frontier_serve = f_cost * n_total
    monthly_serve_savings = monthly_frontier_serve - monthly_routed_serve
    monthly_total_savings = ((f_cost + f_err) - (mean_serve + mean_err)) * n_total

    # Exact "Escalation That Hurt" threshold check on a slice with p_base=0.86, p_up=0.95:
    p_base_slice = 0.86
    p_up_slice = 0.95
    crit_timeout = 1.0 - p_base_slice / p_up_slice  # 9.4737%
    # At 14% timeout rate under burst congestion:
    burst_timeout = 0.14
    deliv_up_burst = (1.0 - burst_timeout) * p_up_slice  # 0.8170 < 0.8600!

    return {
        "n_monthly_requests": n_total,
        "error_cost_usd": c_err,
        "terminal_shares": {"T1": w1, "T2": w2, "T3": w3, "TF": wF},
        "invocation_shares": {"T1": a1, "T2": a2, "T3": a3, "TF": aF},
        "total_invocations_per_request": round(a1 + a2 + a3 + aF, 4),
        "blended_accuracy": round(blended_acc, 6),
        "mean_serve_cost_usd": round(mean_serve, 6),
        "mean_sunk_cascade_cost_usd": round(mean_sunk, 6),
        "sunk_cost_share_pct": round(mean_sunk / mean_serve * 100.0, 2),
        "mean_error_cost_usd": round(mean_err, 6),
        "cdca_serve_usd": round(cdca_serve, 6),
        "cdca_full_usd": round(cdca_full, 6),
        "all_frontier_accuracy": f_acc,
        "all_frontier_serve_cost_usd": f_cost,
        "all_frontier_cdca_serve_usd": round(f_cdca_serve, 6),
        "all_frontier_cdca_full_usd": round(f_cdca_full, 6),
        "monthly_routed_serve_usd": round(monthly_routed_serve, 2),
        "monthly_frontier_serve_usd": round(monthly_frontier_serve, 2),
        "monthly_serve_savings_usd": round(monthly_serve_savings, 2),
        "monthly_serve_savings_pct": round(monthly_serve_savings / monthly_frontier_serve * 100.0, 2),
        "monthly_total_economic_savings_usd": round(monthly_total_savings, 2),
        "escalation_hurt_critical_timeout_rate": round(crit_timeout, 6),
        "escalation_hurt_burst_delivered_accuracy": round(deliv_up_burst, 6),
        "escalation_hurt_burst_net_delta_on_slice": round(deliv_up_burst - p_base_slice, 6),
    }
