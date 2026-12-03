"""Structured Portability Checklist artefact and readiness evaluator (Chapter 52).

Extends Frameworks 2, 3, and 4 across heterogeneous accelerators by auditing 16 concrete
engineering, numerical, verification, and commercial exit controls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ChecklistItem:
    """Single auditable control in the Chapter 52 Portability Checklist."""

    item_id: str
    domain: str
    title: str
    weight: int
    blocking: bool
    verification_evidence: str


CHECKLIST_ITEMS: Tuple[ChecklistItem, ...] = (
    # Domain 1: API & Serving Abstraction (24 points)
    ChecklistItem(
        item_id="PORT-01",
        domain="API & Serving Abstraction",
        title="OpenAI-compatible gateway boundary isolates application code",
        weight=8,
        blocking=True,
        verification_evidence="Static grep confirms zero vendor SDK imports (cuda/rocm/neuron/tpu) in app repos.",
    ),
    ChecklistItem(
        item_id="PORT-02",
        domain="API & Serving Abstraction",
        title="Engine-agnostic structured-output schemas with client-side validation",
        weight=6,
        blocking=False,
        verification_evidence="JSON Schema lint suite passes across vLLM, SGLang, and llama.cpp grammar backends.",
    ),
    ChecklistItem(
        item_id="PORT-03",
        domain="API & Serving Abstraction",
        title="Stateless request routing and explicit generation profiles",
        weight=5,
        blocking=False,
        verification_evidence="Every request logs profile fingerprint; no vendor-managed server-side thread state.",
    ),
    ChecklistItem(
        item_id="PORT-04",
        domain="API & Serving Abstraction",
        title="Prefix-stable prompt layout decoupled from engine-specific cache flags",
        weight=5,
        blocking=False,
        verification_evidence="Prompt templates place static instructions first without vendor-only cache APIs.",
    ),
    # Domain 2: Weights & Numeric Formats (26 points)
    ChecklistItem(
        item_id="PORT-05",
        domain="Weights & Numeric Formats",
        title="Canonical BF16 or OCP safetensors master weights pinned by SHA-256",
        weight=8,
        blocking=True,
        verification_evidence="Signed manifest stores safetensors file hashes; no proprietary engine blob is sole master.",
    ),
    ChecklistItem(
        item_id="PORT-06",
        domain="Weights & Numeric Formats",
        title="Explicit FP8/FP4 dialect tagging (E4M3FN vs E4M3FNUZ vs MXFP4)",
        weight=7,
        blocking=True,
        verification_evidence="Quantisation config records exact dialect and rescale transform for CDNA3 vs OCP silicon.",
    ),
    ChecklistItem(
        item_id="PORT-07",
        domain="Weights & Numeric Formats",
        title="Pinned tokeniser, chat template, and generation config hashes",
        weight=6,
        blocking=True,
        verification_evidence="Cross-vendor tokenisation test confirms bit-identical token IDs on golden-set prompts.",
    ),
    ChecklistItem(
        item_id="PORT-08",
        domain="Weights & Numeric Formats",
        title="In-house reproducible quantisation recipe from master weights",
        weight=5,
        blocking=False,
        verification_evidence="Scripted PTQ pipeline regenerates target-silicon checkpoints from pinned calibration text.",
    ),
    # Domain 3: Kernels & Runtime Independence (20 points)
    ChecklistItem(
        item_id="PORT-09",
        domain="Kernels & Runtime Independence",
        title="Zero unguarded custom CUDA kernels (Triton/PyTorch/HIP fallback required)",
        weight=7,
        blocking=True,
        verification_evidence="Custom op registry passes CPU/ROCm/XLA fallback unit tests without .cu compile.",
    ),
    ChecklistItem(
        item_id="PORT-10",
        domain="Kernels & Runtime Independence",
        title="Immutable container digests pinned per accelerator stack (CUDA/ROCm/XLA)",
        weight=5,
        blocking=False,
        verification_evidence="OCI image digests + driver/ROCm/libtpu versions logged per deployment environment.",
    ),
    ChecklistItem(
        item_id="PORT-11",
        domain="Kernels & Runtime Independence",
        title="Static-shape bucket table documented for compiler-driven ASICs/TPUs",
        weight=4,
        blocking=False,
        verification_evidence="Prompt/decode bucket list and measured padding overhead committed in repo.",
    ),
    ChecklistItem(
        item_id="PORT-12",
        domain="Kernels & Runtime Independence",
        title="Cross-vendor memory-fit & TP sizing verified per target HBM/SRAM capacity",
        weight=4,
        blocking=False,
        verification_evidence="Automated sizing script verifies weight + KV cache + overhead at target concurrency.",
    ),
    # Domain 4: Verification & Parity Governance (16 points)
    ChecklistItem(
        item_id="PORT-13",
        domain="Verification & Parity Governance",
        title="Automated golden-set parity gate (accuracy, JSON schema, tail KL)",
        weight=8,
        blocking=True,
        verification_evidence="Secondary silicon passes Framework 9 / golden-set acceptance thresholds automatically.",
    ),
    ChecklistItem(
        item_id="PORT-14",
        domain="Verification & Parity Governance",
        title="SLO parity envelope (TTFT p95, ITL p95, throughput) verified on target",
        weight=4,
        blocking=False,
        verification_evidence="Load-generator profile confirms latency budgets under realistic burst concurrency.",
    ),
    ChecklistItem(
        item_id="PORT-15",
        domain="Verification & Parity Governance",
        title="Deterministic replay & cross-vendor numerical drift tolerance policy",
        weight=4,
        blocking=False,
        verification_evidence="Audit replay classifier tolerates benign floating-point drift while flagging decision flips.",
    ),
    # Domain 5: Commercial, Sovereignty & Exit Readiness (14 points)
    ChecklistItem(
        item_id="PORT-16",
        domain="Commercial & Exit Readiness",
        title="Quarterly cold-start rehearsal on secondary silicon within continuity SLA",
        weight=14,
        blocking=True,
        verification_evidence="Timed quarterly drill boots secondary vendor endpoint, passes golden set, and logs exit days.",
    ),
)

TOTAL_CHECKLIST_WEIGHT = sum(item.weight for item in CHECKLIST_ITEMS)


@dataclass(frozen=True)
class PortabilityProfile:
    """Observed status of a deployment across the 16 portability controls."""

    name: str
    organisation: str
    primary_silicon: str
    secondary_silicon: str
    passed_items: Tuple[str, ...]
    contractual_exit_sla_days: int = 30


@dataclass(frozen=True)
class PortabilityAssessment:
    """Scored portability readiness verdict with blocking gaps and estimated exit time."""

    name: str
    organisation: str
    primary_silicon: str
    secondary_silicon: str
    score: int
    max_score: int
    readiness_tier: str  # "LOCKED_IN" | "PORTABLE_ON_PAPER" | "CREDIBLE_LEVERAGE" | "PRODUCTION_MULTI_VENDOR"
    passed_count: int
    total_items: int
    blocking_gaps: Tuple[str, ...]
    non_blocking_gaps: Tuple[str, ...]
    estimated_exit_working_days: int
    meets_exit_sla: bool
    domain_scores: Dict[str, Tuple[int, int]]


def evaluate_portability_checklist(profile: PortabilityProfile) -> PortabilityAssessment:
    """Evaluate a deployment against the 16-item Chapter 52 Portability Checklist."""
    valid_ids = {item.item_id for item in CHECKLIST_ITEMS}
    unknown = set(profile.passed_items) - valid_ids
    if unknown:
        raise ValueError(f"Unknown checklist item IDs: {sorted(unknown)}")

    passed_set = set(profile.passed_items)
    score = 0
    blocking_gaps: List[str] = []
    non_blocking_gaps: List[str] = []
    domain_earned: Dict[str, int] = {}
    domain_max: Dict[str, int] = {}

    for item in CHECKLIST_ITEMS:
        domain_max[item.domain] = domain_max.get(item.domain, 0) + item.weight
        domain_earned[item.domain] = domain_earned.get(item.domain, 0)
        if item.item_id in passed_set:
            score += item.weight
            domain_earned[item.domain] += item.weight
        else:
            if item.blocking:
                blocking_gaps.append(item.item_id)
            else:
                non_blocking_gaps.append(item.item_id)

    # Estimate working days to exit incumbent silicon based on completed gates
    # Base cold migration = 42 working days; each completed blocking/non-blocking gate removes friction
    est_days = 42
    if "PORT-01" in passed_set:
        est_days -= 7
    if "PORT-05" in passed_set and "PORT-07" in passed_set:
        est_days -= 6
    if "PORT-06" in passed_set:
        est_days -= 4
    if "PORT-09" in passed_set:
        est_days -= 8
    if "PORT-13" in passed_set:
        est_days -= 6
    if "PORT-16" in passed_set:
        est_days -= 7
    # Minor additional savings from non-blocking operational hygiene
    non_blocking_passed = sum(1 for i in CHECKLIST_ITEMS if (not i.blocking and i.item_id in passed_set))
    est_days = max(3, est_days - int(non_blocking_passed // 3))

    if score >= 88 and len(blocking_gaps) == 0:
        tier = "PRODUCTION_MULTI_VENDOR"
    elif score >= 70 and len(blocking_gaps) <= 1:
        tier = "CREDIBLE_LEVERAGE"
    elif score >= 45:
        tier = "PORTABLE_ON_PAPER"
    else:
        tier = "LOCKED_IN"

    domain_scores = {d: (domain_earned[d], domain_max[d]) for d in domain_max}

    return PortabilityAssessment(
        name=profile.name,
        organisation=profile.organisation,
        primary_silicon=profile.primary_silicon,
        secondary_silicon=profile.secondary_silicon,
        score=score,
        max_score=TOTAL_CHECKLIST_WEIGHT,
        readiness_tier=tier,
        passed_count=len(passed_set),
        total_items=len(CHECKLIST_ITEMS),
        blocking_gaps=tuple(blocking_gaps),
        non_blocking_gaps=tuple(non_blocking_gaps),
        estimated_exit_working_days=est_days,
        meets_exit_sla=(est_days <= profile.contractual_exit_sla_days),
        domain_scores=domain_scores,
    )


def render_checklist_markdown(assessment: PortabilityAssessment) -> str:
    """Render a compact Markdown audit table for inclusion in ADRs or CI artefacts."""
    lines = [
        f"# Portability Assessment: {assessment.name} ({assessment.organisation})",
        f"- **Silicon pair:** {assessment.primary_silicon} -> {assessment.secondary_silicon}",
        f"- **Score:** {assessment.score}/{assessment.max_score} ({assessment.readiness_tier})",
        f"- **Estimated exit:** {assessment.estimated_exit_working_days} working days "
        f"({'PASS' if assessment.meets_exit_sla else 'FAIL'} SLA)",
        f"- **Blocking gaps:** {', '.join(assessment.blocking_gaps) if assessment.blocking_gaps else 'None'}",
        "",
        "| Domain | Score |",
        "|---|---|",
    ]
    for dom, (earned, maximum) in assessment.domain_scores.items():
        lines.append(f"| {dom} | {earned}/{maximum} |")
    return "\n".join(lines)
