"""Synthetic running-case portfolios for Unit 64 (The economics of specialisation).

Every number here is explicitly synthetic/fictional, anchored strictly to the
Case Ledger (00-plan/case-ledger.md) and Chapter 1 baseline spend
(04-code/runs/ch01/triage.csv & summary.json):
- Saffron Ledger Services (Pune & Bengaluru, 900 staff, 45 engineers, INR 90/USD,
  USD 2,829/FTE-month, USD 300/hr counsel, Oct 2026 API spend USD 68,376.50).
- Nilgiri Labs (Coimbatore, 6-person startup, USD 1,900/mo API spend, cash ceiling).
- Aldermoor Health Data GmbH (Leipzig, air-gapped 8x H100 node, OSI-only rule).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from shlh.spececon.lifecycle import (
    FX_INR_PER_USD,
    LifecycleCostSpec,
    SAFFRON_COUNSEL_HOURLY_USD,
    SAFFRON_ENG_HOURLY_USD,
    SAFFRON_FTE_MONTHLY_USD,
    ServingOptionSpec,
    compare_three_archetypes,
    compute_upfront_lifecycle_cost,
)
from shlh.spececon.payback import (
    PaybackResult,
    evaluate_specialisation_economics,
    run_tornado_sensitivity,
)


@dataclass(frozen=True)
class WorkloadSpecCase:
    """Complete synthetic specification for one Saffron Ledger workload."""

    workload: str
    oct2026_api_usd: float
    monthly_volume: int
    incumbent_tier: str
    incumbent_var_usd_per_call: float
    incumbent_retry_rate: float
    incumbent_accuracy: float
    specialised_label: str
    specialised_var_usd_per_call: float
    specialised_retry_rate: float
    specialised_accuracy: float
    error_cost_usd: float
    lifecycle_spec: LifecycleCostSpec
    unadapted_mid_var_usd_per_call: float
    unadapted_mid_retry_rate: float
    unadapted_mid_accuracy: float
    unadapted_mid_fixed_monthly_usd: float
    notes: str


def build_saffron_seven_workloads() -> List[WorkloadSpecCase]:
    """Return all 7 Saffron Ledger workloads anchored to Case Ledger Oct 2026 facts.

    Exact Oct 2026 API spend from 04-code/runs/ch01/triage.csv:
    - invoice_extraction:   USD 6,328  (1,200,000 calls/mo, 6% retries)
    - tax_notice_triage:    USD 3,381  (400,000 calls/mo)
    - knowledge_assistant:  USD 27,739 (180,000 calls/mo)
    - coding_assistant:     USD 22,776 (204,120 agent steps/mo)
    - contract_review:      USD 4,350  (6,000 calls/mo, 4% retries)
    - meeting_summaries:    USD 839 text LLM (+ USD 2,160 ASR untouched by LLM FT)
    - email_drafting:       USD 803    (90,000 calls/mo, 15% regen)
    """
    return [
        # 1. invoice_extraction: STRONG GO — target ~1.4-month payback
        # API USD 6,328 / (1,200,000 * 1.06) = USD 0.00497484/raw call
        # Error cost USD 0.37 (Case Ledger Ch 3); accuracy 97.2% -> 99.0% (+1.8 pp)
        WorkloadSpecCase(
            workload="invoice_extraction",
            oct2026_api_usd=6328.0,
            monthly_volume=1_200_000,
            incumbent_tier="mid (vision API)",
            incumbent_var_usd_per_call=6328.0 / (1_200_000 * 1.06),
            incumbent_retry_rate=0.06,
            incumbent_accuracy=0.972,
            specialised_label="Specialised 8B VLM LoRA + Distillation",
            specialised_var_usd_per_call=0.00068,
            specialised_retry_rate=0.008,
            specialised_accuracy=0.990,
            error_cost_usd=0.37,
            lifecycle_spec=LifecycleCostSpec(
                data_eng_hours=72.0,
                legal_counsel_hours=9.0,  # 2027 renewal clause & synthetic calibration check
                data_tooling_usd=260.0,
                human_adjudication_usd=2650.0,  # 2,000-invoice golden set + edge-case QA
                teacher_distillation_api_usd=1950.0,
                single_run_gpu_hours=44.0,
                gpu_hourly_rate_usd=3.50,
                experiment_multiplier=10.0,  # 440 GPU-hr sweep = USD 1,540
                experiment_eng_hours=100.0,
                eval_eng_hours=52.0,
                eval_compute_and_audit_usd=850.0,
                red_team_usd=700.0,
                rollout_eng_hours=84.0,
                rollout_infra_usd=520.0,
                ongoing_ops_fte_fraction=0.18,
                fixed_serving_delta_monthly_usd=680.0,  # share of multi-LoRA GPU pool
                refresh_cadence_months=9,
                refresh_cost_fraction_of_upfront=0.35,
            ),
            unadapted_mid_var_usd_per_call=0.00145,
            unadapted_mid_retry_rate=0.035,
            unadapted_mid_accuracy=0.974,
            unadapted_mid_fixed_monthly_usd=450.0,
            notes="High-volume, narrow schema-bound extraction; quality delta (+1.8 pp at USD 0.37/field) and compute compression both drive ~1.4-month payback.",
        ),
        # 2. tax_notice_triage: STRONG GO — target ~2.1-month payback
        # API USD 3,381 / 400,000 = USD 0.0084525/call (reasoning left on by default)
        # Error cost USD 3.00 (Case Ledger Ch 3); accuracy 97.6% -> 98.3% (+0.70 pp)
        WorkloadSpecCase(
            workload="tax_notice_triage",
            oct2026_api_usd=3381.0,
            monthly_volume=400_000,
            incumbent_tier="mid API (default reasoning)",
            incumbent_var_usd_per_call=3381.0 / 400_000,
            incumbent_retry_rate=0.0,
            incumbent_accuracy=0.976,
            specialised_label="Specialised 8B LoRA + RLVR Verifier",
            specialised_var_usd_per_call=0.00055,
            specialised_retry_rate=0.005,
            specialised_accuracy=0.983,
            error_cost_usd=3.00,
            lifecycle_spec=LifecycleCostSpec(
                data_eng_hours=76.0,
                legal_counsel_hours=11.0,
                data_tooling_usd=320.0,
                human_adjudication_usd=4550.0,  # Senior tax-officer adjudication + verifier rules
                teacher_distillation_api_usd=1050.0,
                single_run_gpu_hours=56.0,
                gpu_hourly_rate_usd=3.50,
                experiment_multiplier=12.0,  # RLVR rollout & beta sweep = 672 GPU-hr
                experiment_eng_hours=132.0,
                eval_eng_hours=64.0,
                eval_compute_and_audit_usd=1150.0,
                red_team_usd=900.0,
                rollout_eng_hours=96.0,
                rollout_infra_usd=600.0,
                ongoing_ops_fte_fraction=0.20,
                fixed_serving_delta_monthly_usd=520.0,
                refresh_cadence_months=12,  # Annual Finance Act / GST Council update cycle
                refresh_cost_fraction_of_upfront=0.38,
            ),
            unadapted_mid_var_usd_per_call=0.00120,
            unadapted_mid_retry_rate=0.015,
            unadapted_mid_accuracy=0.975,
            unadapted_mid_fixed_monthly_usd=350.0,
            notes="Deterministic statutory routing rules; eliminating 650 default reasoning tokens plus +0.70 pp accuracy lift at USD 3.00/notice yields ~2.1-month payback.",
        ),
        # 3. knowledge_assistant: CONDITIONAL GO (Phase 2 — RAG first, then 14B citation LoRA)
        # Oct 2026 frontier API spend USD 27,739/mo; AFTER Rung 1-3 RAG + prefix caching
        # trims context & routes 60% to mid-tier, effective baseline is ~USD 16,200/mo,
        # OR against full Oct 2026 baseline with heavier 14B serving + 6-month policy refresh:
        # we model the honest post-RAG-baseline incremental specialisation decision so
        # Framework 8 credit goes to RAG first and LoRA pays for itself on its own merit!
        WorkloadSpecCase(
            workload="knowledge_assistant",
            oct2026_api_usd=27739.0,
            monthly_volume=180_000,
            incumbent_tier="frontier/mid RAG baseline (post-Rung-2)",
            incumbent_var_usd_per_call=16200.0 / (180_000 * 1.12),
            incumbent_retry_rate=0.12,  # staging eval replay captured as effective call overhead
            incumbent_accuracy=0.945,
            specialised_label="RAG + Specialised 14B Citation/Compression LoRA",
            specialised_var_usd_per_call=0.0165,
            specialised_retry_rate=0.05,
            specialised_accuracy=0.938,  # slight 0.7 pp gap vs frontier on open-ended synthesis
            error_cost_usd=1.50,
            lifecycle_spec=LifecycleCostSpec(
                data_eng_hours=140.0,
                legal_counsel_hours=12.0,
                data_tooling_usd=900.0,
                human_adjudication_usd=9500.0,
                teacher_distillation_api_usd=6400.0,
                single_run_gpu_hours=90.0,
                gpu_hourly_rate_usd=3.50,
                experiment_multiplier=10.0,
                experiment_eng_hours=180.0,
                eval_eng_hours=110.0,
                eval_compute_and_audit_usd=2800.0,
                red_team_usd=2200.0,
                rollout_eng_hours=140.0,
                rollout_infra_usd=1400.0,
                ongoing_ops_fte_fraction=0.45,
                fixed_serving_delta_monthly_usd=2800.0,
                refresh_cadence_months=6,  # Fast-moving policy & regulatory corpus
                refresh_cost_fraction_of_upfront=0.42,
            ),
            unadapted_mid_var_usd_per_call=0.0290,
            unadapted_mid_retry_rate=0.08,
            unadapted_mid_accuracy=0.932,
            unadapted_mid_fixed_monthly_usd=1200.0,
            notes="Evaluated incrementally against a post-RAG hybrid baseline (USD 16,200/mo, down from USD 27,739/mo raw Oct 2026 spend) so fine-tuning never takes credit for gains RAG delivers cheaply.",
        ),
        # 4. coding_assistant: NO-GO / DEFER (Negative NPV — quality deficit + rapid drift)
        # API USD 22,776 / 204,120 steps = USD 0.111581/step
        WorkloadSpecCase(
            workload="coding_assistant",
            oct2026_api_usd=22776.0,
            monthly_volume=204_120,
            incumbent_tier="frontier API",
            incumbent_var_usd_per_call=22776.0 / 204_120,
            incumbent_retry_rate=0.0,
            incumbent_accuracy=0.910,
            specialised_label="Specialised 8B Code LoRA (hypothetical)",
            specialised_var_usd_per_call=0.0110,
            specialised_retry_rate=0.04,
            specialised_accuracy=0.770,  # -14 pp multi-file reasoning gap vs frontier
            error_cost_usd=0.80,  # wasted engineer debugging time per bad agent step
            lifecycle_spec=LifecycleCostSpec(
                data_eng_hours=120.0,
                legal_counsel_hours=8.0,
                data_tooling_usd=600.0,
                human_adjudication_usd=6200.0,
                teacher_distillation_api_usd=4800.0,
                single_run_gpu_hours=110.0,
                gpu_hourly_rate_usd=3.50,
                experiment_multiplier=10.0,
                experiment_eng_hours=160.0,
                eval_eng_hours=90.0,
                eval_compute_and_audit_usd=2100.0,
                red_team_usd=1500.0,
                rollout_eng_hours=120.0,
                rollout_infra_usd=1000.0,
                ongoing_ops_fte_fraction=0.40,
                fixed_serving_delta_monthly_usd=2400.0,
                refresh_cadence_months=4,  # Fast codebase & framework churn
                refresh_cost_fraction_of_upfront=0.45,
            ),
            unadapted_mid_var_usd_per_call=0.0220,
            unadapted_mid_retry_rate=0.02,
            unadapted_mid_accuracy=0.885,  # Unadapted 35B MoE coder (Ch 13) much stronger than 8B LoRA
            unadapted_mid_fixed_monthly_usd=900.0,
            notes="An 8B specialised code LoRA loses 14 pp on multi-file agent steps (USD 0.112/step debugging drag), wiping out compute savings; keep unadapted frontier + local 35B MoE.",
        ),
        # 5. email_drafting: NO-GO (Negative NPV — low API baseline USD 803/mo)
        WorkloadSpecCase(
            workload="email_drafting",
            oct2026_api_usd=803.0,
            monthly_volume=90_000,
            incumbent_tier="mid API",
            incumbent_var_usd_per_call=803.0 / (90_000 * 1.15),
            incumbent_retry_rate=0.15,
            incumbent_accuracy=0.950,
            specialised_label="Specialised 8B Tone/Style LoRA",
            specialised_var_usd_per_call=0.00075,
            specialised_retry_rate=0.06,
            specialised_accuracy=0.962,
            error_cost_usd=0.45,
            lifecycle_spec=LifecycleCostSpec(
                data_eng_hours=50.0,
                legal_counsel_hours=6.0,
                data_tooling_usd=200.0,
                human_adjudication_usd=3000.0,
                teacher_distillation_api_usd=600.0,
                single_run_gpu_hours=28.0,
                gpu_hourly_rate_usd=3.50,
                experiment_multiplier=8.0,
                experiment_eng_hours=72.0,
                eval_eng_hours=40.0,
                eval_compute_and_audit_usd=700.0,
                red_team_usd=600.0,
                rollout_eng_hours=60.0,
                rollout_infra_usd=350.0,
                ongoing_ops_fte_fraction=0.15,
                fixed_serving_delta_monthly_usd=420.0,
                refresh_cadence_months=9,
                refresh_cost_fraction_of_upfront=0.35,
            ),
            unadapted_mid_var_usd_per_call=0.00110,
            unadapted_mid_retry_rate=0.10,
            unadapted_mid_accuracy=0.952,
            unadapted_mid_fixed_monthly_usd=150.0,
            notes="Total API spend is only USD 803/mo; even with modest tone lift, steady ops + refresh tax eats almost the entire gross margin, yielding negative 24-month NPV.",
        ),
        # 6. meeting_summaries: NO-GO (Negative NPV — low volume 24k, ASR untouched)
        WorkloadSpecCase(
            workload="meeting_summaries",
            oct2026_api_usd=839.0,  # text LLM share; USD 2,160 ASR is unaffected by LLM FT
            monthly_volume=24_000,
            incumbent_tier="mid API (text portion only)",
            incumbent_var_usd_per_call=839.0 / 24_000,
            incumbent_retry_rate=0.0,
            incumbent_accuracy=0.940,
            specialised_label="Specialised 8B Summary LoRA",
            specialised_var_usd_per_call=0.0042,
            specialised_retry_rate=0.01,
            specialised_accuracy=0.946,
            error_cost_usd=0.90,
            lifecycle_spec=LifecycleCostSpec(
                data_eng_hours=55.0,
                legal_counsel_hours=8.0,
                data_tooling_usd=250.0,
                human_adjudication_usd=3200.0,
                teacher_distillation_api_usd=900.0,
                single_run_gpu_hours=36.0,
                gpu_hourly_rate_usd=3.50,
                experiment_multiplier=8.0,
                experiment_eng_hours=80.0,
                eval_eng_hours=45.0,
                eval_compute_and_audit_usd=850.0,
                red_team_usd=550.0,
                rollout_eng_hours=64.0,
                rollout_infra_usd=400.0,
                ongoing_ops_fte_fraction=0.15,
                fixed_serving_delta_monthly_usd=450.0,
                refresh_cadence_months=9,
                refresh_cost_fraction_of_upfront=0.35,
            ),
            unadapted_mid_var_usd_per_call=0.0068,
            unadapted_mid_retry_rate=0.0,
            unadapted_mid_accuracy=0.940,
            unadapted_mid_fixed_monthly_usd=180.0,
            notes="Classic FinOps mirage: USD 2,160/mo of the USD 2,999 bill is audio transcription untouched by LLM fine-tuning. On 24k text calls (USD 839/mo), maintenance alone exceeds savings.",
        ),
        # 7. contract_review: HARD NO-GO (Negative unit margin + low volume 6,000/mo)
        # API USD 4,350 / (6,000 * 1.04) = USD 0.697115/raw call; error = USD 400/clause!
        WorkloadSpecCase(
            workload="contract_review",
            oct2026_api_usd=4350.0,
            monthly_volume=6_000,
            incumbent_tier="frontier API (EU region)",
            incumbent_var_usd_per_call=4350.0 / (6_000 * 1.04),
            incumbent_retry_rate=0.04,
            incumbent_accuracy=0.988,
            specialised_label="Specialised 8B/14B Legal LoRA (hypothetical)",
            specialised_var_usd_per_call=0.0750,
            specialised_retry_rate=0.04,
            specialised_accuracy=0.980,  # even a -0.8 pp miss rate x USD 400 = -USD 3.20/contract!
            error_cost_usd=400.00,
            lifecycle_spec=LifecycleCostSpec(
                data_eng_hours=90.0,
                legal_counsel_hours=40.0,  # High-liability EU contract training review (USD 12,000)
                data_tooling_usd=500.0,
                human_adjudication_usd=18000.0,  # Qualified lawyers annotating clauses
                teacher_distillation_api_usd=2400.0,
                single_run_gpu_hours=64.0,
                gpu_hourly_rate_usd=3.50,
                experiment_multiplier=8.0,
                experiment_eng_hours=110.0,
                eval_eng_hours=70.0,
                eval_compute_and_audit_usd=3600.0,  # 300-contract legal golden-set audit
                red_team_usd=2000.0,
                rollout_eng_hours=85.0,
                rollout_infra_usd=950.0,
                ongoing_ops_fte_fraction=0.25,
                fixed_serving_delta_monthly_usd=1200.0,  # EU dedicated standby/serve floor
                refresh_cadence_months=6,
                refresh_cost_fraction_of_upfront=0.40,
            ),
            unadapted_mid_var_usd_per_call=0.1800,
            unadapted_mid_retry_rate=0.04,
            unadapted_mid_accuracy=0.981,
            unadapted_mid_fixed_monthly_usd=100.4,  # ADR-0002 EU standby (Case Ledger Ch 4)
            notes="6,000 calls/mo with USD 400 missed-clause liability. A 0.8 pp accuracy deficit adds USD 3.20/contract in expected error cost against USD 0.647/contract compute saving: negative unit margin (V* = infinity). Even at equal accuracy, V* exceeds 41k/mo.",
        ),
    ]


def evaluate_saffron_portfolio(
    annual_discount_rate: float = 0.12,
    annual_api_deflation_rate: float = 0.0,
) -> Dict[str, object]:
    """Evaluate all 7 Saffron Ledger workloads and aggregate CFO decision metrics."""
    cases = build_saffron_seven_workloads()
    results: List[PaybackResult] = []
    three_way: Dict[str, List[Dict[str, object]]] = {}

    for c in cases:
        res = evaluate_specialisation_economics(
            workload=c.workload,
            monthly_volume=c.monthly_volume,
            incumbent_var_usd_per_call=c.incumbent_var_usd_per_call,
            incumbent_retry_rate=c.incumbent_retry_rate,
            incumbent_accuracy=c.incumbent_accuracy,
            specialised_var_usd_per_call=c.specialised_var_usd_per_call,
            specialised_retry_rate=c.specialised_retry_rate,
            specialised_accuracy=c.specialised_accuracy,
            error_cost_usd=c.error_cost_usd,
            lifecycle_spec=c.lifecycle_spec,
            incumbent_label=c.incumbent_tier,
            specialised_label=c.specialised_label,
            horizon_months=24,
            annual_discount_rate=annual_discount_rate,
            annual_api_deflation_rate=annual_api_deflation_rate,
        )
        results.append(res)

        up = res.upfront_breakdown
        opts = [
            ServingOptionSpec(
                name=c.incumbent_tier,
                archetype="frontier_api",
                variable_inference_usd_per_call=c.incumbent_var_usd_per_call,
                retry_rate=c.incumbent_retry_rate,
                first_pass_accuracy=c.incumbent_accuracy,
            ),
            ServingOptionSpec(
                name="Unadapted Medium + Prompt/RAG",
                archetype="unadapted_medium",
                variable_inference_usd_per_call=c.unadapted_mid_var_usd_per_call,
                retry_rate=c.unadapted_mid_retry_rate,
                first_pass_accuracy=c.unadapted_mid_accuracy,
                fixed_monthly_usd=c.unadapted_mid_fixed_monthly_usd,
                upfront_c0_usd=2800.0,  # prompt & golden-set verification only
                ongoing_ops_monthly_usd=0.05 * SAFFRON_FTE_MONTHLY_USD,
            ),
            ServingOptionSpec(
                name=c.specialised_label,
                archetype="specialised_8b",
                variable_inference_usd_per_call=c.specialised_var_usd_per_call,
                retry_rate=c.specialised_retry_rate,
                first_pass_accuracy=c.specialised_accuracy,
                fixed_monthly_usd=up.fixed_serving_delta_monthly_usd,
                upfront_c0_usd=up.total_upfront_c0_usd,
                refresh_event_usd=up.single_refresh_event_usd,
                refresh_cadence_months=c.lifecycle_spec.refresh_cadence_months,
                ongoing_ops_monthly_usd=up.ongoing_ops_monthly_usd,
            ),
        ]
        three_way[c.workload] = [
            row.to_dict()
            for row in compare_three_archetypes(
                opts,
                monthly_volume=c.monthly_volume,
                error_cost_usd=c.error_cost_usd,
                horizon_months=24,
                annual_discount_rate=annual_discount_rate,
            )
        ]

    # Also compute contract_review optimistic equal-accuracy counterfactual
    cr_case = next(c for c in cases if c.workload == "contract_review")
    cr_equal_acc = evaluate_specialisation_economics(
        workload="contract_review_equal_accuracy_counterfactual",
        monthly_volume=cr_case.monthly_volume,
        incumbent_var_usd_per_call=cr_case.incumbent_var_usd_per_call,
        incumbent_retry_rate=cr_case.incumbent_retry_rate,
        incumbent_accuracy=cr_case.incumbent_accuracy,
        specialised_var_usd_per_call=cr_case.specialised_var_usd_per_call,
        specialised_retry_rate=cr_case.specialised_retry_rate,
        specialised_accuracy=cr_case.incumbent_accuracy,  # assume zero quality loss!
        error_cost_usd=cr_case.error_cost_usd,
        lifecycle_spec=cr_case.lifecycle_spec,
        incumbent_label="frontier API (EU region)",
        specialised_label="Specialised Legal LoRA (equal-accuracy counterfactual)",
        horizon_months=24,
        annual_discount_rate=annual_discount_rate,
    )

    go_results = [r for r in results if r.verdict in ("STRONG_GO", "CONDITIONAL_GO")]
    nogo_results = [r for r in results if r.verdict not in ("STRONG_GO", "CONDITIONAL_GO")]

    return {
        "workloads": results,
        "three_way_comparisons": three_way,
        "contract_review_equal_acc_counterfactual": cr_equal_acc,
        "portfolio_totals": {
            "all_seven_oct2026_token_api_usd": round(sum(c.oct2026_api_usd for c in cases), 2),
            "approved_workloads": [r.workload for r in go_results],
            "rejected_workloads": [r.workload for r in nogo_results],
            "approved_upfront_capex_usd": round(
                sum(r.upfront_breakdown.total_upfront_c0_usd for r in go_results), 2
            ),
            "approved_npv_24m_usd": round(sum(r.npv_24m_usd for r in go_results), 2),
            "approved_npv_24m_inr_lakh": round(
                sum(r.npv_24m_usd for r in go_results) * FX_INR_PER_USD / 100_000.0, 2
            ),
            "phase1_fast_payback_workloads": ["invoice_extraction", "tax_notice_triage"],
            "phase1_upfront_capex_usd": round(
                sum(
                    r.upfront_breakdown.total_upfront_c0_usd
                    for r in results
                    if r.workload in ("invoice_extraction", "tax_notice_triage")
                ),
                2,
            ),
            "phase1_npv_24m_usd": round(
                sum(
                    r.npv_24m_usd
                    for r in results
                    if r.workload in ("invoice_extraction", "tax_notice_triage")
                ),
                2,
            ),
            "avoided_negative_npv_loss_usd": round(
                abs(sum(r.npv_24m_usd for r in nogo_results)), 2
            ),
        },
    }


@dataclass(frozen=True)
class NilgiriCaseResult:
    """Cash-burn ceiling and payback evaluation for Nilgiri Labs (startup)."""

    candidate: str
    upfront_cash_cap_usd: float
    payback_ceiling_months: float
    result: PaybackResult
    passes_cash_cap: bool
    passes_payback_ceiling: bool
    passes_no_double_dip: bool
    startup_decision: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "candidate": self.candidate,
            "upfront_cash_cap_usd": self.upfront_cash_cap_usd,
            "payback_ceiling_months": self.payback_ceiling_months,
            "passes_cash_cap": self.passes_cash_cap,
            "passes_payback_ceiling": self.passes_payback_ceiling,
            "passes_no_double_dip": self.passes_no_double_dip,
            "startup_decision": self.startup_decision,
            "economics": self.result.to_summary_dict(include_schedule=False),
        }


def evaluate_nilgiri_cases() -> List[NilgiriCaseResult]:
    """Evaluate Nilgiri Labs' two candidates against startup cash-burn limits.

    Nilgiri Labs (Coimbatore, 6 engineers, Oct 2026 API spend USD 1,900/mo,
    owns one 128 GB unified-memory desk-side box):
    - Hard founder cash-burn cap: upfront C_0 <= USD 6,000
    - Hard payback ceiling: simple payback <= 6.0 months, no post-refresh double-dip.
    """
    cash_cap = 6000.0
    payback_cap = 6.0
    nilgiri_eng_hr = 20.0  # lean startup opportunity cost (synthetic)

    # Candidate 1: Narrow diff-summary & commit-message 8B LoRA trained on owned 128 GB box
    diff_spec = LifecycleCostSpec(
        data_eng_hours=24.0,
        legal_counsel_hours=0.0,  # public & own-repo diffs only
        data_tooling_usd=50.0,
        human_adjudication_usd=600.0,
        teacher_distillation_api_usd=420.0,
        single_run_gpu_hours=0.0,  # trained on already-owned desk-side 128 GB box (electricity negligible)
        gpu_hourly_rate_usd=0.0,
        experiment_multiplier=6.0,
        experiment_eng_hours=40.0,
        eval_eng_hours=20.0,
        eval_compute_and_audit_usd=180.0,
        red_team_usd=120.0,
        rollout_eng_hours=32.0,
        rollout_infra_usd=100.0,
        ongoing_ops_fte_fraction=0.04,
        fixed_serving_delta_monthly_usd=80.0,  # power + local packaging overhead
        refresh_cadence_months=12,
        refresh_cost_fraction_of_upfront=0.30,
        eng_hourly_rate_usd=nilgiri_eng_hr,
        fte_monthly_rate_usd=nilgiri_eng_hr * 160.0,
    )
    diff_res = evaluate_specialisation_economics(
        workload="nilgiri_diff_summary_lora",
        monthly_volume=140_000,
        incumbent_var_usd_per_call=0.0085,  # USD 1,190/mo hosted API slice
        incumbent_retry_rate=0.03,
        incumbent_accuracy=0.915,
        specialised_var_usd_per_call=0.0004,  # shipped desktop / desk-side inference
        specialised_retry_rate=0.01,
        specialised_accuracy=0.940,
        error_cost_usd=0.12,
        lifecycle_spec=diff_spec,
        incumbent_label="Serverless Mid API",
        specialised_label="8B Diff-Summary LoRA (Desk-Side Trained)",
        horizon_months=24,
        annual_discount_rate=0.18,  # higher startup cost of capital
    )

    # Candidate 2: Full coding-agent fine-tune on rented cloud GPUs
    agent_spec = LifecycleCostSpec(
        data_eng_hours=80.0,
        legal_counsel_hours=4.0,
        data_tooling_usd=350.0,
        human_adjudication_usd=2800.0,
        teacher_distillation_api_usd=2600.0,
        single_run_gpu_hours=95.0,
        gpu_hourly_rate_usd=3.50,
        experiment_multiplier=10.0,
        experiment_eng_hours=110.0,
        eval_eng_hours=50.0,
        eval_compute_and_audit_usd=950.0,
        red_team_usd=500.0,
        rollout_eng_hours=60.0,
        rollout_infra_usd=400.0,
        ongoing_ops_fte_fraction=0.25,
        fixed_serving_delta_monthly_usd=1600.0,  # rented GPU serving
        refresh_cadence_months=6,
        refresh_cost_fraction_of_upfront=0.45,
        eng_hourly_rate_usd=nilgiri_eng_hr,
        fte_monthly_rate_usd=nilgiri_eng_hr * 160.0,
    )
    agent_res = evaluate_specialisation_economics(
        workload="nilgiri_full_coding_agent_ft",
        monthly_volume=35_000,
        incumbent_var_usd_per_call=0.0200,  # USD 700/mo frontier slice
        incumbent_retry_rate=0.02,
        incumbent_accuracy=0.920,
        specialised_var_usd_per_call=0.0060,
        specialised_retry_rate=0.04,
        specialised_accuracy=0.875,
        error_cost_usd=0.60,
        lifecycle_spec=agent_spec,
        incumbent_label="Frontier API",
        specialised_label="Cloud-Trained Coding Agent LoRA",
        horizon_months=24,
        annual_discount_rate=0.18,
    )

    out: List[NilgiriCaseResult] = []
    for name, res in [
        ("Narrow Diff-Summary 8B LoRA (desk-side box)", diff_res),
        ("Full Coding-Agent Fine-Tune (cloud GPUs)", agent_res),
    ]:
        ok_cash = res.upfront_breakdown.total_upfront_c0_usd <= cash_cap
        ok_pb = (
            res.simple_payback_months is not None
            and res.simple_payback_months <= payback_cap
        )
        ok_dip = not res.double_dip_after_refresh
        decision = (
            "APPROVE_WITHIN_RUNWAY_CEILING"
            if (ok_cash and ok_pb and ok_dip and res.npv_24m_usd > 0)
            else "REJECT_BREACHES_CASH_OR_PAYBACK_CEILING"
        )
        out.append(
            NilgiriCaseResult(
                candidate=name,
                upfront_cash_cap_usd=cash_cap,
                payback_ceiling_months=payback_cap,
                result=res,
                passes_cash_cap=ok_cash,
                passes_payback_ceiling=ok_pb,
                passes_no_double_dip=ok_dip,
                startup_decision=decision,
            )
        )
    return out


@dataclass(frozen=True)
class AldermoorCaseResult:
    """Compliance-value and air-gapped CapEx-deferral accounting for Aldermoor."""

    scenario: str
    refresh_cadence_months: int
    upfront_c0_usd: float
    change_board_cert_per_release_usd: float
    single_refresh_event_usd: float
    gpu_slots_freed_fraction: float
    deferred_node_capex_usd: float
    capex_deferral_pv_usd: float
    clinician_review_saving_24m_pv_usd: float
    total_lifecycle_cost_24m_pv_usd: float
    compliance_adjusted_npv_24m_usd: float
    decision: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def evaluate_aldermoor_cases(
    annual_discount_rate: float = 0.08,
) -> List[AldermoorCaseResult]:
    """Compare 6-month rapid refresh vs 12-month LTS refresh in Aldermoor's air gap.

    Aldermoor Health Data GmbH (Leipzig, air-gapped 8x H100 node, strict OSI-only):
    - Commercial APIs are legally inadmissible; baseline is unadapted 70B/120B OSI
      model occupying 4 GPUs/replica (2 replicas total on the 8-GPU node).
    - Distilling & LoRA-specialising clinical-coding hints onto an OSI 14B model
      running on 1 GPU/replica frees 50% of node GPU capacity, deferring a second
      air-gapped 8x H100 node CapEx (USD 320,000 synthetic) by 24 months, AND
      improves ICD-10/OPS coding precision, saving 1.2 minutes/record of clinician
      verification across 45,000 EU records/month (USD 0.90/record synthetic).
    - Every air-gap model release requires signed manifest + outside-twin rebuild +
      clinical QA change-board certification: USD 14,500 per release/refresh.
    """
    node_capex = 320_000.0
    # Present value of deferring USD 320k purchase from t=0 to t=24 months at r=8%
    capex_deferral_pv = node_capex - (node_capex / ((1.0 + annual_discount_rate) ** 2.0))

    r_m = (1.0 + annual_discount_rate) ** (1.0 / 12.0) - 1.0
    monthly_records = 45_000
    # Specialised OSI 14B cuts clinician verification time by USD 0.14/record net
    monthly_clinician_saving = monthly_records * 0.14  # USD 6,300/month
    pv_clinician_24m = sum(
        monthly_clinician_saving / ((1.0 + r_m) ** m) for m in range(1, 25)
    )

    change_board_fee = 14_500.0
    out: List[AldermoorCaseResult] = []
    for label, cadence in [
        ("Air-Gap OSI 14B Distillation — 12-Month LTS Cadence", 12),
        ("Air-Gap OSI 14B Distillation — 6-Month Rapid Cadence", 6),
    ]:
        spec = LifecycleCostSpec(
            data_eng_hours=110.0,
            legal_counsel_hours=16.0,  # GDPR / MDR DPIA review
            data_tooling_usd=800.0,
            human_adjudication_usd=12000.0,  # Clinical coders golden set
            teacher_distillation_api_usd=0.0,  # In-air-gap OSI teacher only!
            single_run_gpu_hours=72.0,
            gpu_hourly_rate_usd=2.20,  # Internal amortised owned-node rate
            experiment_multiplier=8.0,
            experiment_eng_hours=140.0,
            eval_eng_hours=90.0,
            eval_compute_and_audit_usd=change_board_fee,  # Initial board cert
            red_team_usd=3500.0,
            rollout_eng_hours=100.0,
            rollout_infra_usd=1800.0,
            ongoing_ops_fte_fraction=0.25,
            fixed_serving_delta_monthly_usd=0.0,  # Same owned 8x H100 node
            refresh_cadence_months=cadence,
            refresh_cost_fraction_of_upfront=0.25,
            refresh_fixed_overhead_usd=change_board_fee,
            eng_hourly_rate_usd=55.0,  # EU loaded engineer rate (synthetic)
            fte_monthly_rate_usd=8800.0,
            counsel_hourly_rate_usd=300.0,
        )
        up = compute_upfront_lifecycle_cost(spec)
        pv_cost = up.total_upfront_c0_usd
        for m in range(1, 25):
            is_ref = m < 24 and (m % cadence == 0)
            mc = up.ongoing_ops_monthly_usd + (up.single_refresh_event_usd if is_ref else 0.0)
            pv_cost += mc / ((1.0 + r_m) ** m)

        npv_comp = capex_deferral_pv + pv_clinician_24m - pv_cost
        decision = (
            "APPROVE_LTS_CADENCE"
            if (cadence >= 12 and npv_comp > 0)
            else "REJECT_EXCESSIVE_BOARD_CHURN"
        )
        out.append(
            AldermoorCaseResult(
                scenario=label,
                refresh_cadence_months=cadence,
                upfront_c0_usd=up.total_upfront_c0_usd,
                change_board_cert_per_release_usd=change_board_fee,
                single_refresh_event_usd=up.single_refresh_event_usd,
                gpu_slots_freed_fraction=0.50,
                deferred_node_capex_usd=node_capex,
                capex_deferral_pv_usd=round(capex_deferral_pv, 2),
                clinician_review_saving_24m_pv_usd=round(pv_clinician_24m, 2),
                total_lifecycle_cost_24m_pv_usd=round(pv_cost, 2),
                compliance_adjusted_npv_24m_usd=round(npv_comp, 2),
                decision=decision,
            )
        )
    return out


def blueprint_worked_example_8() -> Dict[str, object]:
    """Blueprint §14 #8 Mandatory Worked Numerical Example:
    Exact side-by-side economics of Saffron's invoice_extraction (1.2M/mo) vs
    tax_notice_triage (400k/mo) vs contract_review (6k/mo) under loaded lifecycle
    costs, refresh tax, break-even volume V*, and 24-month NPV.
    """
    portfolio = evaluate_saffron_portfolio()
    by_name = {r.workload: r for r in portfolio["workloads"]}
    inv = by_name["invoice_extraction"]
    tax = by_name["tax_notice_triage"]
    cr = by_name["contract_review"]
    cr_eq = portfolio["contract_review_equal_acc_counterfactual"]

    inv_case = next(
        c for c in build_saffron_seven_workloads() if c.workload == "invoice_extraction"
    )
    inv_tornado = run_tornado_sensitivity(
        workload=inv_case.workload,
        monthly_volume=inv_case.monthly_volume,
        incumbent_var_usd_per_call=inv_case.incumbent_var_usd_per_call,
        incumbent_retry_rate=inv_case.incumbent_retry_rate,
        incumbent_accuracy=inv_case.incumbent_accuracy,
        specialised_var_usd_per_call=inv_case.specialised_var_usd_per_call,
        specialised_retry_rate=inv_case.specialised_retry_rate,
        specialised_accuracy=inv_case.specialised_accuracy,
        error_cost_usd=inv_case.error_cost_usd,
        lifecycle_spec=inv_case.lifecycle_spec,
    )

    return {
        "invoice_extraction": inv.to_summary_dict(include_schedule=False),
        "tax_notice_triage": tax.to_summary_dict(include_schedule=False),
        "contract_review": cr.to_summary_dict(include_schedule=False),
        "contract_review_equal_accuracy": cr_eq.to_summary_dict(include_schedule=False),
        "invoice_tornado": [d.to_dict() for d in inv_tornado],
    }
