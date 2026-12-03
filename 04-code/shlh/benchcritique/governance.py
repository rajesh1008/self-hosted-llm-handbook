"""Rank-correlation vs enterprise task-utility comparator, running-case datasets,
and structured model-card / technical-report audit scorer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class CandidateProfile:
    """Synthetic evaluation profile comparing public leaderboard metrics against
    Saffron Ledger and Nilgiri Labs enterprise workloads.

    All scores are synthetic T0 planning figures designed to illustrate rank
    inversion, modality/schema constraints, and multilingual token economics.
    """

    model: str
    licence_class: str  # "OSI" or "Custom"
    weights_gb_4bit: float
    public_composite_score: float  # 0..100 public composite index
    arena_elo_raw: float
    arena_elo_style_controlled: float
    invoice_json_valid_pct: float  # Saffron invoice_extraction schema pass (%)
    invoice_field_acc_pct: float  # Saffron invoice_extraction exact field accuracy (%)
    invoice_utility_score: float  # Combined strict-JSON x field accuracy (%)
    triage_multilingual_acc_pct: float  # Saffron 70% EN / 20% HI / 10% MR triage (%)
    triage_token_multiplier: float  # Relative tokenizer fertility vs incumbent (k)
    nilgiri_json_diff_pass_pct: float  # Nilgiri Labs strict JSON-diff compliance (%)
    fits_nilgiri_box: bool  # <= 96 GB usable on 128 GB desk-side box


@dataclass(frozen=True)
class CorrelationReport:
    """Rank-correlation and selection-regret metrics between public and task rankings."""

    task_name: str
    spearman_rho: float
    kendall_tau_b: float
    public_top1_model: str
    task_top1_model: str
    public_top1_task_score: float
    task_top1_task_score: float
    top1_regret_pp: float
    monthly_error_cost_regret_usd: float


@dataclass(frozen=True)
class ModelCardRecord:
    """Structured metadata extracted from a vendor model card or technical report."""

    model_name: str
    vendor: str
    harness_version_pinned: bool
    prompt_template_disclosed: bool
    decoding_params_disclosed: bool
    quantisation_precision_disclosed: bool
    hardware_engine_disclosed: bool
    context_kv_dtype_disclosed: bool
    contamination_audit_reported: bool
    uncertainty_or_seeds_reported: bool
    noise_floor_acknowledged: bool
    matched_baseline_harness: bool
    failure_slices_reported: bool
    licence_and_sha256_pinned: bool


@dataclass(frozen=True)
class ModelCardAuditResult:
    """Scored audit verdict for a model card or technical report."""

    model_name: str
    vendor: str
    score_0_to_100: float
    pillar_scores: Dict[str, float]
    missing_items: Tuple[str, ...]
    blocking_defects: Tuple[str, ...]
    verdict_saffron: str
    verdict_aldermoor: str


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Compute 1-based average ranks (higher value => rank 1) handling ties."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: -kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact tie-aware Spearman rank correlation coefficient."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must have identical length >= 2.")
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact tie-aware Kendall's tau-b rank correlation coefficient."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must have identical length >= 2.")
    n = len(x)
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0.0 and dy == 0.0:
                continue
            elif dx == 0.0:
                ties_x += 1
            elif dy == 0.0:
                ties_y += 1
            elif dx * dy > 0.0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom == 0.0:
        return 0.0
    return (concordant - discordant) / denom


def compare_leaderboard_vs_task(
    candidates: Sequence[CandidateProfile],
    task_name: str,
    *,
    public_metric: str = "public_composite_score",
    task_metric: str = "invoice_utility_score",
    monthly_volume: int = 1_200_000,
    error_unit_cost_usd: float = 0.37,
    units_per_call: float = 1.0,
) -> CorrelationReport:
    """Measure rank correlation and USD/month selection regret for one workload."""
    if len(candidates) < 2:
        raise ValueError("At least two candidates are required.")
    pub_vals = [float(getattr(c, public_metric)) for c in candidates]
    task_vals = [float(getattr(c, task_metric)) for c in candidates]

    rho = spearman_rho(pub_vals, task_vals)
    tau = kendall_tau_b(pub_vals, task_vals)

    pub_top_idx = max(range(len(candidates)), key=lambda i: pub_vals[i])
    task_top_idx = max(range(len(candidates)), key=lambda i: task_vals[i])

    regret_pp = task_vals[task_top_idx] - task_vals[pub_top_idx]
    monthly_regret_usd = (
        (regret_pp / 100.0) * monthly_volume * units_per_call * error_unit_cost_usd
    )

    return CorrelationReport(
        task_name=task_name,
        spearman_rho=rho,
        kendall_tau_b=tau,
        public_top1_model=candidates[pub_top_idx].model,
        task_top1_model=candidates[task_top_idx].model,
        public_top1_task_score=task_vals[pub_top_idx],
        task_top1_task_score=task_vals[task_top_idx],
        top1_regret_pp=regret_pp,
        monthly_error_cost_regret_usd=monthly_regret_usd,
    )


AUDIT_WEIGHTS: Dict[str, Tuple[str, float]] = {
    "harness_version_pinned": ("Reproducibility", 10.0),
    "prompt_template_disclosed": ("Reproducibility", 10.0),
    "decoding_params_disclosed": ("Reproducibility", 8.0),
    "quantisation_precision_disclosed": ("Compute & Quantisation", 10.0),
    "hardware_engine_disclosed": ("Compute & Quantisation", 7.0),
    "context_kv_dtype_disclosed": ("Compute & Quantisation", 5.0),
    "contamination_audit_reported": ("Statistical Rigour", 12.0),
    "uncertainty_or_seeds_reported": ("Statistical Rigour", 8.0),
    "noise_floor_acknowledged": ("Statistical Rigour", 5.0),
    "matched_baseline_harness": ("Comparative Integrity", 10.0),
    "failure_slices_reported": ("Comparative Integrity", 7.0),
    "licence_and_sha256_pinned": ("Comparative Integrity", 8.0),
}

ALDERMOOR_MANDATORY_FIELDS = (
    "harness_version_pinned",
    "prompt_template_disclosed",
    "quantisation_precision_disclosed",
    "contamination_audit_reported",
    "matched_baseline_harness",
    "licence_and_sha256_pinned",
)

SAFFRON_MANDATORY_FIELDS = (
    "harness_version_pinned",
    "quantisation_precision_disclosed",
    "licence_and_sha256_pinned",
)


def audit_model_card(record: ModelCardRecord) -> ModelCardAuditResult:
    """Score a model card or technical report on 12 reproducibility & integrity checks."""
    pillar_max: Dict[str, float] = {}
    pillar_got: Dict[str, float] = {}
    missing: List[str] = []
    total_got = 0.0

    for field_name, (pillar, weight) in AUDIT_WEIGHTS.items():
        pillar_max[pillar] = pillar_max.get(pillar, 0.0) + weight
        passed = bool(getattr(record, field_name))
        if passed:
            pillar_got[pillar] = pillar_got.get(pillar, 0.0) + weight
            total_got += weight
        else:
            pillar_got.setdefault(pillar, 0.0)
            missing.append(field_name)

    pillar_pct = {
        p: (100.0 * pillar_got[p] / pillar_max[p]) for p in pillar_max
    }

    aldermoor_blocks = [f for f in ALDERMOOR_MANDATORY_FIELDS if not getattr(record, f)]
    saffron_blocks = [f for f in SAFFRON_MANDATORY_FIELDS if not getattr(record, f)]

    if not saffron_blocks and total_got >= 75.0:
        verdict_saffron = "ADMIT_TO_GOLDEN_SET"
    elif len(saffron_blocks) <= 1 and total_got >= 50.0:
        verdict_saffron = "CONDITIONAL_REQUIRES_RETEST"
    else:
        verdict_saffron = "REJECT_UNVERIFIED_CLAIM"

    if not aldermoor_blocks and total_got >= 85.0:
        verdict_aldermoor = "ADMIT_TO_AIRGAP_DOSSIER"
    else:
        verdict_aldermoor = "REJECT_CHANGE_BOARD_BAN"

    return ModelCardAuditResult(
        model_name=record.model_name,
        vendor=record.vendor,
        score_0_to_100=total_got,
        pillar_scores=pillar_pct,
        missing_items=tuple(missing),
        blocking_defects=tuple(aldermoor_blocks),
        verdict_saffron=verdict_saffron,
        verdict_aldermoor=verdict_aldermoor,
    )


def default_saffron_candidates() -> Tuple[CandidateProfile, ...]:
    """Synthetic 8-model candidate matrix grounded in the Case Ledger."""
    return (
        CandidateProfile(
            model="ChatterMax-72B-Arena",
            licence_class="Custom",
            weights_gb_4bit=41.5,
            public_composite_score=89.4,
            arena_elo_raw=1342.0,
            arena_elo_style_controlled=1266.0,
            invoice_json_valid_pct=81.2,
            invoice_field_acc_pct=85.4,
            invoice_utility_score=69.34,
            triage_multilingual_acc_pct=79.8,
            triage_token_multiplier=1.42,
            nilgiri_json_diff_pass_pct=71.5,
            fits_nilgiri_box=True,
        ),
        CandidateProfile(
            model="Qwen3.5-397B-A17B",
            licence_class="OSI",
            weights_gb_4bit=211.0,
            public_composite_score=88.1,
            arena_elo_raw=1326.0,
            arena_elo_style_controlled=1318.0,
            invoice_json_valid_pct=93.8,
            invoice_field_acc_pct=90.2,
            invoice_utility_score=84.61,
            triage_multilingual_acc_pct=88.4,
            triage_token_multiplier=1.18,
            nilgiri_json_diff_pass_pct=92.0,
            fits_nilgiri_box=False,
        ),
        CandidateProfile(
            model="Mistral-Large-4",
            licence_class="Custom",
            weights_gb_4bit=206.0,
            public_composite_score=86.5,
            arena_elo_raw=1314.0,
            arena_elo_style_controlled=1309.0,
            invoice_json_valid_pct=94.5,
            invoice_field_acc_pct=89.0,
            invoice_utility_score=84.11,
            triage_multilingual_acc_pct=82.1,
            triage_token_multiplier=1.55,
            nilgiri_json_diff_pass_pct=91.2,
            fits_nilgiri_box=False,
        ),
        CandidateProfile(
            model="DeepSeek-V4-Flash",
            licence_class="OSI",
            weights_gb_4bit=88.0,
            public_composite_score=85.2,
            arena_elo_raw=1305.0,
            arena_elo_style_controlled=1292.0,
            invoice_json_valid_pct=90.0,
            invoice_field_acc_pct=86.5,
            invoice_utility_score=77.85,
            triage_multilingual_acc_pct=84.6,
            triage_token_multiplier=1.24,
            nilgiri_json_diff_pass_pct=88.5,
            fits_nilgiri_box=True,
        ),
        CandidateProfile(
            model="gpt-oss-120b",
            licence_class="OSI",
            weights_gb_4bit=69.6,
            public_composite_score=83.8,
            arena_elo_raw=1294.0,
            arena_elo_style_controlled=1304.0,
            invoice_json_valid_pct=96.4,
            invoice_field_acc_pct=91.5,
            invoice_utility_score=88.21,
            triage_multilingual_acc_pct=92.4,
            triage_token_multiplier=1.00,
            nilgiri_json_diff_pass_pct=94.8,
            fits_nilgiri_box=True,
        ),
        CandidateProfile(
            model="Gemma-4-31B",
            licence_class="OSI",
            weights_gb_4bit=19.8,
            public_composite_score=81.4,
            arena_elo_raw=1278.0,
            arena_elo_style_controlled=1296.0,
            invoice_json_valid_pct=98.2,
            invoice_field_acc_pct=94.6,
            invoice_utility_score=92.90,
            triage_multilingual_acc_pct=90.8,
            triage_token_multiplier=0.96,
            nilgiri_json_diff_pass_pct=95.6,
            fits_nilgiri_box=True,
        ),
        CandidateProfile(
            model="Qwen3.6-35B-A3B",
            licence_class="OSI",
            weights_gb_4bit=19.7,
            public_composite_score=80.2,
            arena_elo_raw=1269.0,
            arena_elo_style_controlled=1288.0,
            invoice_json_valid_pct=97.6,
            invoice_field_acc_pct=92.8,
            invoice_utility_score=90.57,
            triage_multilingual_acc_pct=89.5,
            triage_token_multiplier=1.08,
            nilgiri_json_diff_pass_pct=96.4,
            fits_nilgiri_box=True,
        ),
        CandidateProfile(
            model="Gemma-4-26B-A4B",
            licence_class="OSI",
            weights_gb_4bit=15.9,
            public_composite_score=78.6,
            arena_elo_raw=1254.0,
            arena_elo_style_controlled=1275.0,
            invoice_json_valid_pct=97.8,
            invoice_field_acc_pct=93.4,
            invoice_utility_score=91.35,
            triage_multilingual_acc_pct=91.6,
            triage_token_multiplier=0.96,
            nilgiri_json_diff_pass_pct=95.9,
            fits_nilgiri_box=True,
        ),
    )


def default_model_card_samples() -> Tuple[ModelCardRecord, ...]:
    """Three representative model cards audited by Meera Iyer & Aldermoor's board."""
    return (
        ModelCardRecord(
            model_name="ChatterMax-72B-Arena (blog release)",
            vendor="ApexChat AI (fictional)",
            harness_version_pinned=False,
            prompt_template_disclosed=False,
            decoding_params_disclosed=False,
            quantisation_precision_disclosed=False,
            hardware_engine_disclosed=True,
            context_kv_dtype_disclosed=False,
            contamination_audit_reported=False,
            uncertainty_or_seeds_reported=False,
            noise_floor_acknowledged=False,
            matched_baseline_harness=False,
            failure_slices_reported=False,
            licence_and_sha256_pinned=False,
        ),
        ModelCardRecord(
            model_name="DeepSeek-V4-Flash (standard hub card)",
            vendor="Open Weights Lab (fictional summary)",
            harness_version_pinned=True,
            prompt_template_disclosed=True,
            decoding_params_disclosed=True,
            quantisation_precision_disclosed=True,
            hardware_engine_disclosed=True,
            context_kv_dtype_disclosed=False,
            contamination_audit_reported=False,
            uncertainty_or_seeds_reported=False,
            noise_floor_acknowledged=False,
            matched_baseline_harness=True,
            failure_slices_reported=False,
            licence_and_sha256_pinned=True,
        ),
        ModelCardRecord(
            model_name="Gemma-4-31B (Aldermoor audited dossier)",
            vendor="Mirrored OSI Release (fictional dossier)",
            harness_version_pinned=True,
            prompt_template_disclosed=True,
            decoding_params_disclosed=True,
            quantisation_precision_disclosed=True,
            hardware_engine_disclosed=True,
            context_kv_dtype_disclosed=True,
            contamination_audit_reported=True,
            uncertainty_or_seeds_reported=True,
            noise_floor_acknowledged=True,
            matched_baseline_harness=True,
            failure_slices_reported=True,
            licence_and_sha256_pinned=True,
        ),
    )
