"""Framework 8 — The Specialisation Ladder decision engine with hard gates.

Encodes all seven rungs from Prompting (Rung 1) to Continued Pretraining
(Rung 7), derives exact escalation gates, and enforces capability boundaries
(volatile facts, per-user ACLs, verifiable citations), data-rights/licence
compliance, error-decomposition dominance, ROI/re-training-tax hurdles, and
catastrophic-forgetting ceilings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
import math
from typing import Dict, List, Optional, Tuple

from shlh.specladder.diagnostics import (
    ErrorDecompositionReport,
    ForgettingEstimate,
)
from shlh.specladder.economics import LoRAROIResult


class Rung(IntEnum):
    """The seven ordered rungs of Framework 8 (The Specialisation Ladder)."""

    PROMPTING = 1
    CONTEXT_ENGINEERING = 2
    RAG = 3
    SFT_LORA = 4
    PREFERENCE_RL = 5
    DISTILLATION = 6
    CONTINUED_PRETRAINING = 7


@dataclass(frozen=True)
class RungSpec:
    """First-principles engineering properties of a specialisation rung."""

    rung: int
    name: str
    mutates_weights: bool
    typical_data_examples: str
    typical_upfront_cost_band_usd: str
    handles_volatile_facts: bool
    enforces_per_user_acl: bool
    supports_verifiable_citations: bool
    retraining_tax_coupled: bool
    forgetting_risk: str
    primary_use_case: str


RUNG_SPECS: Dict[Rung, RungSpec] = {
    Rung.PROMPTING: RungSpec(
        rung=1,
        name="Prompting & Decoding Control",
        mutates_weights=False,
        typical_data_examples="0–20 few-shot examples",
        typical_upfront_cost_band_usd="$200–$1,500",
        handles_volatile_facts=True,
        enforces_per_user_acl=True,
        supports_verifiable_citations=False,
        retraining_tax_coupled=False,
        forgetting_risk="none",
        primary_use_case="Task specification, role framing, deterministic generation profile, grammar/JSON decoding",
    ),
    Rung.CONTEXT_ENGINEERING: RungSpec(
        rung=2,
        name="Context Engineering",
        mutates_weights=False,
        typical_data_examples="20–200 curated few-shot & tool traces",
        typical_upfront_cost_band_usd="$1,500–$6,000",
        handles_volatile_facts=True,
        enforces_per_user_acl=True,
        supports_verifiable_citations=True,
        retraining_tax_coupled=False,
        forgetting_risk="none",
        primary_use_case="Stable prefix-cache layout, structured history trimming, dynamic example routing, tool-output hygiene",
    ),
    Rung.RAG: RungSpec(
        rung=3,
        name="Retrieval-Augmented Generation (RAG)",
        mutates_weights=False,
        typical_data_examples="200–2,000 golden Q&A pairs for retrieval eval",
        typical_upfront_cost_band_usd="$5,000–$20,000",
        handles_volatile_facts=True,
        enforces_per_user_acl=True,
        supports_verifiable_citations=True,
        retraining_tax_coupled=False,
        forgetting_risk="none",
        primary_use_case="Volatile facts, per-user/per-tenant ACLs, verifiable audit citations, large living corpora",
    ),
    Rung.SFT_LORA: RungSpec(
        rung=4,
        name="Supervised Fine-Tuning (LoRA / QLoRA)",
        mutates_weights=True,
        typical_data_examples="1,000–50,000 verified input-output pairs",
        typical_upfront_cost_band_usd="$8,000–$35,000",
        handles_volatile_facts=False,
        enforces_per_user_acl=False,
        supports_verifiable_citations=False,
        retraining_tax_coupled=True,
        forgetting_risk="low-to-moderate",
        primary_use_case="Strict schema adherence, domain jargon/style, reasoning shortcuts, compressing long prompts into weights",
    ),
    Rung.PREFERENCE_RL: RungSpec(
        rung=5,
        name="Preference & Reinforcement Fine-Tuning (DPO / GRPO)",
        mutates_weights=True,
        typical_data_examples="5,000–100,000 preference pairs or verifiable reward tasks",
        typical_upfront_cost_band_usd="$20,000–$80,000",
        handles_volatile_facts=False,
        enforces_per_user_acl=False,
        supports_verifiable_citations=False,
        retraining_tax_coupled=True,
        forgetting_risk="moderate",
        primary_use_case="Refusal boundaries, nuanced style trade-offs, verifiable multi-step reasoning and tool-use rewards",
    ),
    Rung.DISTILLATION: RungSpec(
        rung=6,
        name="Knowledge Distillation",
        mutates_weights=True,
        typical_data_examples="20,000–500,000 teacher trajectories / logits",
        typical_upfront_cost_band_usd="$25,000–$120,000",
        handles_volatile_facts=False,
        enforces_per_user_acl=False,
        supports_verifiable_citations=False,
        retraining_tax_coupled=True,
        forgetting_risk="moderate-to-high",
        primary_use_case="Transferring frontier/mid-tier task skill into a compact 3B–14B student for high-volume low-latency serving",
    ),
    Rung.CONTINUED_PRETRAINING: RungSpec(
        rung=7,
        name="Continued Pretraining (CPT)",
        mutates_weights=True,
        typical_data_examples="1B–100B+ tokens of domain text",
        typical_upfront_cost_band_usd="$100,000–$2,000,000+",
        handles_volatile_facts=False,
        enforces_per_user_acl=False,
        supports_verifiable_citations=False,
        retraining_tax_coupled=True,
        forgetting_risk="high",
        primary_use_case="Genuinely out-of-distribution languages, scripts, proprietary codebases, or scientific notation absent from pretraining",
    ),
}


@dataclass(frozen=True)
class CapabilityProfile:
    """Operational, compliance, and architectural profile of a workload."""

    proposed_rung: Rung
    fact_half_life_days: float
    requires_per_user_acl: bool
    requires_verifiable_citations: bool
    golden_set_size: int
    lower_rungs_exhausted: bool
    data_rights_cleared: bool
    training_data_pii_clean: bool = True
    osi_licence_required: bool = False
    base_model_is_osi: bool = True
    air_gapped_change_board: bool = False
    deterministic_manifest_ready: bool = True
    needs_reasoning_reward: bool = False
    high_volume_distillation_target: bool = False


@dataclass(frozen=True)
class GateCheck:
    """Single pass/fail escalation gate evaluation record."""

    gate_id: str
    name: str
    passed: bool
    severity: str  # "hard" or "advisory"
    detail: str


@dataclass(frozen=True)
class LadderDecision:
    """Complete auditable decision returned by Framework 8."""

    workload: str
    proposed_rung: int
    recommended_rung: int
    recommended_rung_name: str
    proposal_approved: bool
    verdict: str
    gates: Tuple[GateCheck, ...]
    blocking_reasons: Tuple[str, ...]
    action_plan: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def evaluate_escalation(
    workload: str,
    report: ErrorDecompositionReport,
    profile: CapabilityProfile,
    roi: Optional[LoRAROIResult] = None,
    forgetting: Optional[ForgettingEstimate] = None,
    max_payback_months: float = 6.0,
    min_golden_set_for_weights: int = 200,
    rag_block_threshold: float = 0.40,
    volatile_fact_days_threshold: float = 90.0,
    use_quality_adjusted_payback: bool = False,
) -> LadderDecision:
    """Evaluate a proposed rung climb against Framework 8's hard escalation gates.

    Returns an auditable ``LadderDecision`` specifying whether the proposal is
    approved or rejected, which exact gates failed, and the highest justified
    rung on the specialisation ladder.
    """
    gates: List[GateCheck] = []
    blockers: List[str] = []
    actions: List[str] = []

    wants_weights = profile.proposed_rung >= Rung.SFT_LORA

    # Gate 1: Evaluation discipline & lower-rung exhaustion.
    g1_ok = (not wants_weights) or (
        profile.golden_set_size >= min_golden_set_for_weights
        and profile.lower_rungs_exhausted
    )
    g1_detail = (
        f"Golden set n={profile.golden_set_size} (min {min_golden_set_for_weights}), "
        f"lower_rungs_exhausted={profile.lower_rungs_exhausted}."
    )
    gates.append(GateCheck("G1", "Golden set & lower-rung baseline", g1_ok, "hard", g1_detail))
    if not g1_ok:
        blockers.append(
            "Exhaust Rungs 1–3 with a golden set of at least "
            f"{min_golden_set_for_weights} examples before mutating weights."
        )

    # Gate 2: Error-decomposition dominance (do not fine-tune away a RAG bug).
    rag_dominant = report.rag_context_share >= rag_block_threshold
    g2_ok = (not wants_weights) or (not rag_dominant)
    g2_detail = (
        f"Retrieval + context failures = {report.rag_context_share * 100:.1f}% "
        f"(block threshold {rag_block_threshold * 100:.0f}%); "
        f"SFT/DPO-addressable share = {report.sft_dpo_share * 100:.1f}%."
    )
    gates.append(GateCheck("G2", "Error-decomposition gate", g2_ok, "hard", g2_detail))
    if not g2_ok:
        blockers.append(
            f"Retrieval/context misses account for {report.rag_context_share * 100:.1f}% "
            "of failures; weight updates cannot fix missing or poorly chunked context."
        )
        actions.append(
            "Stay at Rung 3 (RAG): repair document chunking, add BM25+dense hybrid retrieval, and add a cross-encoder reranker."
        )

    # Gate 3: Capability boundary (facts, ACLs, citations).
    boundary_issues: List[str] = []
    if wants_weights:
        if profile.fact_half_life_days <= volatile_fact_days_threshold:
            boundary_issues.append(
                f"fact half-life {profile.fact_half_life_days:.0f}d <= {volatile_fact_days_threshold:.0f}d (volatile facts belong in RAG)"
            )
        if profile.requires_per_user_acl:
            boundary_issues.append(
                "per-user/per-tenant ACL required (weights cannot enforce row-level security)"
            )
        if profile.requires_verifiable_citations:
            boundary_issues.append(
                "verifiable audit citations required (parametric memory hallucinates provenance)"
            )
    g3_ok = len(boundary_issues) == 0
    g3_detail = (
        "No parametric capability-boundary violations."
        if g3_ok
        else "; ".join(boundary_issues) + "."
    )
    gates.append(GateCheck("G3", "Capability boundary (weights vs RAG)", g3_ok, "hard", g3_detail))
    if not g3_ok:
        blockers.append("Capability boundary violated: " + "; ".join(boundary_issues) + ".")
        actions.append(
            "Keep volatile facts, ACL filtering, and auditable clause citations strictly in Rung 3 retrieval."
        )

    # Gate 4: Data rights, PII hygiene, licensing, and air-gap change control.
    gov_issues: List[str] = []
    if wants_weights:
        if not profile.data_rights_cleared:
            gov_issues.append("training data rights not cleared under client contracts")
        if not profile.training_data_pii_clean:
            gov_issues.append("training corpus not verified PII-clean / pseudonymised")
        if profile.osi_licence_required and not profile.base_model_is_osi:
            gov_issues.append("base model lacks OSI-approved licence")
        if profile.air_gapped_change_board and not profile.deterministic_manifest_ready:
            gov_issues.append("deterministic air-gap training manifest incomplete")
    g4_ok = len(gov_issues) == 0
    g4_detail = (
        "Data rights, PII hygiene, licence, and change-board manifest verified."
        if g4_ok
        else "; ".join(gov_issues) + "."
    )
    gates.append(GateCheck("G4", "Data rights, licence & change board", g4_ok, "hard", g4_detail))
    if not g4_ok:
        blockers.append("Governance gate failed: " + "; ".join(gov_issues) + ".")
        actions.append(
            "Resolve contractual training rights, PII scrubbing, OSI base licence, or air-gap manifest before training."
        )

    # Gate 5: Economic & re-training tax gate (when ROI is supplied for Rung 4+).
    if wants_weights and roi is not None:
        payback = (
            roi.payback_months_with_quality
            if use_quality_adjusted_payback
            else roi.payback_months_inference_only
        )
        npv = (
            roi.npv_with_quality_usd
            if use_quality_adjusted_payback
            else roi.npv_inference_only_usd
        )
        g5_ok = (payback <= max_payback_months) and (npv > 0.0)
        pb_str = f"{payback:.2f} mo" if math.isfinite(payback) else "never (net negative)"
        g5_detail = (
            f"Payback={pb_str} (limit <= {max_payback_months:.1f} mo), "
            f"{roi.horizon_months}m NPV=${npv:,.2f}, "
            f"re-training tax=${roi.monthly_retrain_tax_usd:,.2f}/mo."
        )
        gates.append(GateCheck("G5", "ROI & base-rotation re-training tax", g5_ok, "hard", g5_detail))
        if not g5_ok:
            blockers.append(
                f"Economic gate failed: payback {pb_str} exceeds {max_payback_months:.1f} mo "
                f"or {roi.horizon_months}-month NPV (${npv:,.2f}) is non-positive."
            )
            actions.append(
                "Remain on Rung 2–3 until request volume crosses prompt-compression break-even or hosting unit cost falls."
            )

    # Gate 6: Catastrophic-forgetting & non-regression gate (when supplied).
    if wants_weights and forgetting is not None:
        g6_ok = forgetting.passes_regression_gate
        g6_detail = (
            f"Predicted general-anchor drop={forgetting.predicted_anchor_drop_pp:.2f} pp "
            f"(risk={forgetting.risk_band}, trainable={forgetting.trainable_fraction * 100:.3f}%)."
        )
        gates.append(GateCheck("G6", "Catastrophic-forgetting bound", g6_ok, "hard", g6_detail))
        if not g6_ok:
            blockers.append(
                f"Forgetting bound exceeded ({forgetting.predicted_anchor_drop_pp:.2f} pp drop); "
                "lower LoRA rank/LR or mix >= 10–20% general replay data."
            )

    all_passed = all(g.passed for g in gates)

    if all_passed:
        recommended = profile.proposed_rung
        verdict = f"APPROVED — climb to Rung {int(recommended)} ({RUNG_SPECS[recommended].name})"
        if not actions:
            actions.append(
                f"Proceed to Rung {int(recommended)} with pinned golden set, replay mix, and base-model rotation schedule."
            )
    else:
        # Determine safest justified fallback rung from diagnostic profile.
        if report.rag_context_share >= rag_block_threshold or not g3_ok:
            if (
                report.shares["retrieval_miss"].share >= 0.25
                or profile.requires_verifiable_citations
                or profile.requires_per_user_acl
                or profile.fact_half_life_days <= volatile_fact_days_threshold
            ):
                recommended = Rung.RAG
            else:
                recommended = Rung.CONTEXT_ENGINEERING
        elif not g1_ok:
            recommended = Rung.CONTEXT_ENGINEERING
        else:
            # Governance, ROI, or forgetting blocked Rung 4+; stay at Rung 2 or 3.
            recommended = (
                Rung.RAG if report.shares["retrieval_miss"].count > 0 else Rung.CONTEXT_ENGINEERING
            )
        verdict = (
            f"REJECTED Rung {int(profile.proposed_rung)} — hold at Rung {int(recommended)} "
            f"({RUNG_SPECS[recommended].name})"
        )

    return LadderDecision(
        workload=workload,
        proposed_rung=int(profile.proposed_rung),
        recommended_rung=int(recommended),
        recommended_rung_name=RUNG_SPECS[recommended].name,
        proposal_approved=all_passed,
        verdict=verdict,
        gates=tuple(gates),
        blocking_reasons=tuple(blockers),
        action_plan=tuple(actions),
    )
