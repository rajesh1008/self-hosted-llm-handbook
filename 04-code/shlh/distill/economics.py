"""Distillation economics: logit storage sizing (decimal GB vs binary GiB),
cost-per-correct-answer (CPCA) with error penalties, payback analysis,
breakeven volume, and Aldermoor's air-gapped batch pipeline sizing.

All case numbers for Saffron Ledger, Nilgiri Labs, and Aldermoor Health Data
are synthetic planning figures aligned with workspace/00-plan/case-ledger.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

BYTES_PER_GB = 1_000_000_000
BYTES_PER_GIB = 1024 ** 3
INR_PER_USD = 90.0  # Case ledger planning exchange rate


@dataclass(frozen=True)
class LogitStorageEstimate:
    """Storage and I/O footprint for offline full-vocab vs top-k sparse logits."""

    n_sequences: int
    tokens_per_seq: int
    vocab_size: int
    top_k: int
    total_tokens: int
    full_fp16_bytes: int
    full_fp16_gb: float
    full_fp16_gib: float
    sparse_topk_bytes: int
    sparse_topk_gb: float
    sparse_topk_gib: float
    compression_factor: float
    nvme_read_gbps: float
    full_epoch_read_seconds: float
    sparse_epoch_read_seconds: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_logit_storage(
    n_sequences: int = 50_000,
    tokens_per_seq: int = 512,
    vocab_size: int = 128_256,
    top_k: int = 64,
    nvme_read_gbps: float = 5.0,
) -> LogitStorageEstimate:
    """Compute exact offline logit storage in decimal GB and binary GiB.

    Full FP16 logits: 2 bytes per vocabulary entry per token.
    Sparse top-k logits: per entry stores FP16 logit (2 B) + uint32 token ID (4 B) = 6 B,
    plus 2 B per token for the residual tail mass (log-sum-exp of excluded tokens).
    """
    if n_sequences <= 0 or tokens_per_seq <= 0 or vocab_size <= 0 or top_k <= 0:
        raise ValueError("All sequence, vocab, and top_k counts must be positive")
    if top_k > vocab_size:
        raise ValueError("top_k cannot exceed vocab_size")
    if nvme_read_gbps <= 0.0:
        raise ValueError("nvme_read_gbps must be positive")

    total_tokens = n_sequences * tokens_per_seq
    full_bytes = total_tokens * vocab_size * 2
    sparse_bytes = total_tokens * (top_k * 6 + 2)

    full_gb = full_bytes / BYTES_PER_GB
    full_gib = full_bytes / BYTES_PER_GIB
    sparse_gb = sparse_bytes / BYTES_PER_GB
    sparse_gib = sparse_bytes / BYTES_PER_GIB

    return LogitStorageEstimate(
        n_sequences=n_sequences,
        tokens_per_seq=tokens_per_seq,
        vocab_size=vocab_size,
        top_k=top_k,
        total_tokens=total_tokens,
        full_fp16_bytes=full_bytes,
        full_fp16_gb=round(full_gb, 2),
        full_fp16_gib=round(full_gib, 2),
        sparse_topk_bytes=sparse_bytes,
        sparse_topk_gb=round(sparse_gb, 2),
        sparse_topk_gib=round(sparse_gib, 2),
        compression_factor=round(full_bytes / sparse_bytes, 1),
        nvme_read_gbps=nvme_read_gbps,
        full_epoch_read_seconds=round(full_gb / nvme_read_gbps, 1),
        sparse_epoch_read_seconds=round(sparse_gb / nvme_read_gbps, 2),
    )


@dataclass(frozen=True)
class DistillationCapex:
    """Upfront one-time programme cost for building a distilled or fine-tuned student."""

    teacher_generation_usd: float
    student_training_usd: float
    engineering_setup_usd: float
    legal_confirmation_usd: float
    golden_set_and_verifier_usd: float

    @property
    def total_usd(self) -> float:
        return (
            self.teacher_generation_usd
            + self.student_training_usd
            + self.engineering_setup_usd
            + self.legal_confirmation_usd
            + self.golden_set_and_verifier_usd
        )

    def to_dict(self) -> Dict[str, float]:
        d = asdict(self)
        d["total_usd"] = round(self.total_usd, 2)
        return d


@dataclass(frozen=True)
class PathwaySpec:
    """Workload deployment pathway for cost-per-correct-answer comparison."""

    pathway_id: str
    label: str
    monthly_calls: int
    mean_input_tokens: int
    cached_prefix_tokens: int
    cache_hit_rate: float
    mean_visible_output_tokens: int
    mean_reasoning_tokens: int
    pricing_mode: str  # "api_tokens" | "dedicated_self_hosted"
    input_usd_per_mtok: float
    cached_input_usd_per_mtok: float
    output_usd_per_mtok: float
    fixed_infra_usd_per_month: float
    ops_fte_fraction: float
    fte_loaded_usd_per_month: float
    quarterly_refresh_usd: float
    accuracy: float
    error_cost_usd: float
    capex: DistillationCapex


@dataclass(frozen=True)
class PathwayResult:
    """Evaluated economics for a single pathway."""

    pathway_id: str
    label: str
    monthly_calls: int
    accuracy: float
    monthly_inference_usd: float
    monthly_ops_usd: float
    monthly_refresh_amort_usd: float
    monthly_error_usd: float
    monthly_total_opex_usd: float
    upfront_capex_usd: float
    twelve_month_tco_usd: float
    cost_per_correct_answer_usd: float
    cost_per_correct_answer_inr: float
    effective_cost_per_notice_usd: float
    monthly_savings_vs_baseline_usd: float
    payback_months_vs_baseline: Optional[float]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_monthly_token_bill(spec: PathwaySpec) -> float:
    """Compute monthly variable token charges for API or serverless pathways."""
    if spec.pricing_mode != "api_tokens":
        return 0.0
    cached_tokens = spec.cached_prefix_tokens * spec.cache_hit_rate
    uncached_input = max(0.0, spec.mean_input_tokens - cached_tokens)
    total_output = spec.mean_visible_output_tokens + spec.mean_reasoning_tokens

    per_call_usd = (
        (uncached_input * spec.input_usd_per_mtok)
        + (cached_tokens * spec.cached_input_usd_per_mtok)
        + (total_output * spec.output_usd_per_mtok)
    ) / 1_000_000.0
    return per_call_usd * spec.monthly_calls


def evaluate_pathway(
    spec: PathwaySpec,
    baseline_monthly_opex_usd: Optional[float] = None,
) -> PathwayResult:
    """Calculate monthly OPEX, error penalty, CPCA, 12-month TCO, and payback."""
    if spec.monthly_calls <= 0:
        raise ValueError("monthly_calls must be positive")
    if not (0.0 < spec.accuracy <= 1.0):
        raise ValueError("accuracy must be in (0, 1]")

    var_inf = compute_monthly_token_bill(spec)
    monthly_inference = var_inf + spec.fixed_infra_usd_per_month
    monthly_ops = spec.ops_fte_fraction * spec.fte_loaded_usd_per_month
    monthly_refresh = spec.quarterly_refresh_usd / 3.0
    monthly_errors = spec.monthly_calls * (1.0 - spec.accuracy) * spec.error_cost_usd

    monthly_total = monthly_inference + monthly_ops + monthly_refresh + monthly_errors
    capex_usd = spec.capex.total_usd
    twelve_month_tco = capex_usd + 12.0 * monthly_total

    correct_answers = spec.monthly_calls * spec.accuracy
    # CPCA includes operational + inference + error cost + 12-month CAPEX amortisation
    amortised_monthly_all_in = monthly_total + (capex_usd / 12.0)
    cpca_usd = amortised_monthly_all_in / correct_answers
    eff_per_notice = amortised_monthly_all_in / spec.monthly_calls

    if baseline_monthly_opex_usd is None:
        monthly_savings = 0.0
        payback: Optional[float] = None
    else:
        monthly_savings = baseline_monthly_opex_usd - monthly_total
        if capex_usd <= 0.0:
            payback = 0.0 if monthly_savings >= 0.0 else None
        elif monthly_savings > 0.0:
            payback = round(capex_usd / monthly_savings, 2)
        else:
            payback = None

    return PathwayResult(
        pathway_id=spec.pathway_id,
        label=spec.label,
        monthly_calls=spec.monthly_calls,
        accuracy=round(spec.accuracy, 4),
        monthly_inference_usd=round(monthly_inference, 2),
        monthly_ops_usd=round(monthly_ops, 2),
        monthly_refresh_amort_usd=round(monthly_refresh, 2),
        monthly_error_usd=round(monthly_errors, 2),
        monthly_total_opex_usd=round(monthly_total, 2),
        upfront_capex_usd=round(capex_usd, 2),
        twelve_month_tco_usd=round(twelve_month_tco, 2),
        cost_per_correct_answer_usd=round(cpca_usd, 6),
        cost_per_correct_answer_inr=round(cpca_usd * INR_PER_USD, 4),
        effective_cost_per_notice_usd=round(eff_per_notice, 6),
        monthly_savings_vs_baseline_usd=round(monthly_savings, 2),
        payback_months_vs_baseline=payback,
    )


def compare_pathways(
    specs: List[PathwaySpec],
    baseline_id: str,
) -> List[PathwayResult]:
    """Evaluate all pathways relative to a named baseline pathway."""
    by_id = {s.pathway_id: s for s in specs}
    if baseline_id not in by_id:
        raise ValueError(f"baseline_id '{baseline_id}' not found in specs")
    base_res = evaluate_pathway(by_id[baseline_id], baseline_monthly_opex_usd=None)
    return [
        evaluate_pathway(s, baseline_monthly_opex_usd=base_res.monthly_total_opex_usd)
        for s in specs
    ]


def compute_breakeven_volume(
    student_spec: PathwaySpec,
    teacher_api_spec: PathwaySpec,
    amortisation_months: int = 12,
) -> Optional[int]:
    """Minimum monthly calls where a dedicated distilled student beats a serverless teacher.

    Solves:
      F_s + C_s / M + N * err_s = F_t + C_t / M + N * (var_t + err_t)
    for monthly call volume N. Returns None if per-call student cost >= teacher cost.
    """
    if amortisation_months <= 0:
        raise ValueError("amortisation_months must be positive")

    def fixed_monthly(s: PathwaySpec) -> float:
        return (
            s.fixed_infra_usd_per_month
            + s.ops_fte_fraction * s.fte_loaded_usd_per_month
            + s.quarterly_refresh_usd / 3.0
            + s.capex.total_usd / amortisation_months
        )

    def per_call_var(s: PathwaySpec) -> float:
        token_var = compute_monthly_token_bill(s) / s.monthly_calls
        err_var = (1.0 - s.accuracy) * s.error_cost_usd
        return token_var + err_var

    delta_fixed = fixed_monthly(student_spec) - fixed_monthly(teacher_api_spec)
    delta_var = per_call_var(teacher_api_spec) - per_call_var(student_spec)
    if delta_var <= 0.0:
        return None
    if delta_fixed <= 0.0:
        return 1
    return int(round(delta_fixed / delta_var))


def build_saffron_triage_scenarios() -> List[PathwaySpec]:
    """Construct the six synthetic Saffron Ledger tax_notice_triage pathways.

    Anchored strictly to workspace/00-plan/case-ledger.md:
      - 400,000 primary notices/month; 1,100 input tokens; 500 cached prefix (60% hit);
        30 visible output tokens; 650 reasoning tokens on incumbent mid-tier API.
      - Illustrative price tiers: mid USD 2 / 0.10 / 10; frontier USD 10 / 1.00 / 50;
        serverless open-weight USD 0.15 / 0.15 / 0.60 per Mtok.
      - Misrouted notice error cost: USD 3.00.
      - Loaded engineer FTE: USD 2,829/month (mid band S-0021, 1.3x loading).
      - Counsel confirmation: USD 300/hr (1 h OSI confirmation).
    """
    fte_usd = 2829.0
    zero_capex = DistillationCapex(0.0, 0.0, 0.0, 0.0, 0.0)

    # 1. Incumbent Mid-tier Commercial API (reasoning left on by default: 650 tok)
    mid_api = PathwaySpec(
        pathway_id="incumbent_mid_api",
        label="Incumbent Mid-Tier API (650 reasoning tok on)",
        monthly_calls=400_000,
        mean_input_tokens=1100,
        cached_prefix_tokens=500,
        cache_hit_rate=0.60,
        mean_visible_output_tokens=30,
        mean_reasoning_tokens=650,
        pricing_mode="api_tokens",
        input_usd_per_mtok=2.0,
        cached_input_usd_per_mtok=0.10,
        output_usd_per_mtok=10.0,
        fixed_infra_usd_per_month=0.0,
        ops_fte_fraction=0.05,
        fte_loaded_usd_per_month=fte_usd,
        quarterly_refresh_usd=0.0,
        accuracy=0.955,
        error_cost_usd=3.0,
        capex=zero_capex,
    )

    # 2. Frontier Commercial API (highest accuracy, prohibitive token bill)
    frontier_api = PathwaySpec(
        pathway_id="frontier_api",
        label="Frontier Commercial API (650 reasoning tok)",
        monthly_calls=400_000,
        mean_input_tokens=1100,
        cached_prefix_tokens=500,
        cache_hit_rate=0.60,
        mean_visible_output_tokens=30,
        mean_reasoning_tokens=650,
        pricing_mode="api_tokens",
        input_usd_per_mtok=10.0,
        cached_input_usd_per_mtok=1.0,
        output_usd_per_mtok=50.0,
        fixed_infra_usd_per_month=0.0,
        ops_fte_fraction=0.05,
        fte_loaded_usd_per_month=fte_usd,
        quarterly_refresh_usd=0.0,
        accuracy=0.972,
        error_cost_usd=3.0,
        capex=zero_capex,
    )

    # 3. Managed Serverless OSI Teacher (gpt-oss-120b, Chapter 3 ADR-0001 baseline)
    serverless_teacher = PathwaySpec(
        pathway_id="serverless_osi_120b",
        label="Managed Serverless OSI 120B Teacher (gpt-oss-120b)",
        monthly_calls=400_000,
        mean_input_tokens=1100,
        cached_prefix_tokens=500,
        cache_hit_rate=0.60,
        mean_visible_output_tokens=30,
        mean_reasoning_tokens=650,
        pricing_mode="api_tokens",
        input_usd_per_mtok=0.15,
        cached_input_usd_per_mtok=0.15,
        output_usd_per_mtok=0.60,
        fixed_infra_usd_per_month=0.0,
        ops_fte_fraction=0.10,
        fte_loaded_usd_per_month=fte_usd,
        quarterly_refresh_usd=0.0,
        accuracy=0.964,
        error_cost_usd=3.0,
        capex=DistillationCapex(
            teacher_generation_usd=0.0,
            student_training_usd=0.0,
            engineering_setup_usd=850.0,
            legal_confirmation_usd=300.0,
            golden_set_and_verifier_usd=1800.0,
        ),
    )

    # 4. Compact 8B Student — Direct SFT on 2,000 human notices (error-dominated!)
    sft_student = PathwaySpec(
        pathway_id="student_8b_direct_sft",
        label="Owned 8B Student — Direct SFT (2k human labels)",
        monthly_calls=400_000,
        mean_input_tokens=1100,
        cached_prefix_tokens=500,
        cache_hit_rate=0.60,
        mean_visible_output_tokens=30,
        mean_reasoning_tokens=0,
        pricing_mode="dedicated_self_hosted",
        input_usd_per_mtok=0.0,
        cached_input_usd_per_mtok=0.0,
        output_usd_per_mtok=0.0,
        fixed_infra_usd_per_month=620.0,  # 1x L40S / mid-tier GPU dedicated lease (synthetic)
        ops_fte_fraction=0.20,
        fte_loaded_usd_per_month=fte_usd,
        quarterly_refresh_usd=450.0,
        accuracy=0.878,
        error_cost_usd=3.0,
        capex=DistillationCapex(
            teacher_generation_usd=0.0,
            student_training_usd=120.0,
            engineering_setup_usd=2100.0,
            legal_confirmation_usd=300.0,
            golden_set_and_verifier_usd=1800.0,
        ),
    )

    # 5. Compact 8B Student — Distilled (Rejection-Sampled <think> + On-Policy GKD)
    # 50k synthetic prompts x K=4 = 200k teacher calls (~220M in + 136M out tokens on OSI serverless = ~$115)
    # Student training (LoRA + GKD on 4x H100 for 22 GPU-hours @ $3.50/GPU-h = $77 * 4 ~ $308; rounded $380 with eval)
    distilled_student = PathwaySpec(
        pathway_id="student_8b_distilled_gkd",
        label="Owned 8B Student — Distilled (<think> + On-Policy GKD)",
        monthly_calls=400_000,
        mean_input_tokens=1100,
        cached_prefix_tokens=500,
        cache_hit_rate=0.60,
        mean_visible_output_tokens=30,
        mean_reasoning_tokens=160,
        pricing_mode="dedicated_self_hosted",
        input_usd_per_mtok=0.0,
        cached_input_usd_per_mtok=0.0,
        output_usd_per_mtok=0.0,
        fixed_infra_usd_per_month=620.0,
        ops_fte_fraction=0.20,
        fte_loaded_usd_per_month=fte_usd,
        quarterly_refresh_usd=750.0,
        accuracy=0.958,
        error_cost_usd=3.0,
        capex=DistillationCapex(
            teacher_generation_usd=145.0,
            student_training_usd=380.0,
            engineering_setup_usd=3400.0,
            legal_confirmation_usd=600.0,  # 2x 1h OSI confirmation (teacher + student)
            golden_set_and_verifier_usd=2400.0,
        ),
    )

    # 6. Compact 8B Student — Distilled + GRPO Polish (Rung 6 -> Rung 5 hybrid)
    distilled_grpo = PathwaySpec(
        pathway_id="student_8b_distill_plus_grpo",
        label="Owned 8B Student — Distilled + Verifier GRPO Polish",
        monthly_calls=400_000,
        mean_input_tokens=1100,
        cached_prefix_tokens=500,
        cache_hit_rate=0.60,
        mean_visible_output_tokens=30,
        mean_reasoning_tokens=175,
        pricing_mode="dedicated_self_hosted",
        input_usd_per_mtok=0.0,
        cached_input_usd_per_mtok=0.0,
        output_usd_per_mtok=0.0,
        fixed_infra_usd_per_month=620.0,
        ops_fte_fraction=0.25,
        fte_loaded_usd_per_month=fte_usd,
        quarterly_refresh_usd=1100.0,
        accuracy=0.967,
        error_cost_usd=3.0,
        capex=DistillationCapex(
            teacher_generation_usd=145.0,
            student_training_usd=1120.0,
            engineering_setup_usd=5100.0,
            legal_confirmation_usd=600.0,
            golden_set_and_verifier_usd=2900.0,
        ),
    )

    return [
        mid_api,
        frontier_api,
        serverless_teacher,
        sft_student,
        distilled_student,
        distilled_grpo,
    ]


@dataclass(frozen=True)
class AirGapPipelineEstimate:
    """Sizing of Aldermoor Health Data GmbH's air-gapped 8x H100 distillation run."""

    n_synthetic_prompts: int
    candidates_per_prompt: int
    mean_prompt_tokens: int
    mean_teacher_output_tokens: int
    total_teacher_output_tokens: int
    teacher_throughput_tok_per_s: float
    teacher_generation_hours: float
    accepted_examples: int
    student_train_epochs: int
    student_train_tok_per_s: float
    student_train_hours: float
    total_weekend_hours: float
    fits_48h_weekend_window: bool
    teacher_gpus_weekday: int
    student_gpus_weekday: int
    freed_h100_gpus: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def estimate_aldermoor_airgap_pipeline(
    n_synthetic_prompts: int = 30_000,
    candidates_per_prompt: int = 4,
    mean_prompt_tokens: int = 1200,
    mean_teacher_output_tokens: int = 450,
    acceptance_rate: float = 0.62,
    teacher_throughput_tok_per_s: float = 1_850.0,
    student_train_epochs: int = 3,
    student_train_tok_per_s: float = 28_000.0,
) -> AirGapPipelineEstimate:
    """Size Aldermoor's off-peak weekend air-gapped distillation on its 8x H100 node.

    All throughput figures are synthetic planning assumptions (not measured GPU
    benchmarks). Models teacher generation on 2x 4-GPU replicas of gpt-oss-120b
    (Apache-2.0) followed by 8-GPU DDP training of an 8B OSI student, moving
    routine clinical-coding hint triage from 4 GPUs down to 1 GPU on weekdays.
    """
    total_candidates = n_synthetic_prompts * candidates_per_prompt
    total_out_toks = total_candidates * mean_teacher_output_tokens
    gen_hours = (total_out_toks / teacher_throughput_tok_per_s) / 3600.0

    accepted = int(round(total_candidates * acceptance_rate))
    train_tokens_per_epoch = accepted * (mean_prompt_tokens + mean_teacher_output_tokens)
    total_train_tokens = train_tokens_per_epoch * student_train_epochs
    train_hours = (total_train_tokens / student_train_tok_per_s) / 3600.0

    # Add 2.0 hours for deterministic verifier pass, manifest hashing, and golden-set check
    total_hours = gen_hours + train_hours + 2.0

    return AirGapPipelineEstimate(
        n_synthetic_prompts=n_synthetic_prompts,
        candidates_per_prompt=candidates_per_prompt,
        mean_prompt_tokens=mean_prompt_tokens,
        mean_teacher_output_tokens=mean_teacher_output_tokens,
        total_teacher_output_tokens=total_out_toks,
        teacher_throughput_tok_per_s=teacher_throughput_tok_per_s,
        teacher_generation_hours=round(gen_hours, 2),
        accepted_examples=accepted,
        student_train_epochs=student_train_epochs,
        student_train_tok_per_s=student_train_tok_per_s,
        student_train_hours=round(train_hours, 2),
        total_weekend_hours=round(total_hours, 2),
        fits_48h_weekend_window=total_hours <= 48.0,
        teacher_gpus_weekday=4,
        student_gpus_weekday=1,
        freed_h100_gpus=3,
    )
