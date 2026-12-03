"""Serving engine capability scorecard, workload-fit ranking, and fleet economics.

Implements Frameworks 2, 5 & 6 for selecting among production LLM inference
engines (vLLM, SGLang, TensorRT-LLM, llama.cpp server, MLX server, and
NVIDIA Triton/NIM), computing hard governance/hardware eligibility gates,
weighted workload-fit scores, sensitivity margins, second-engine fleet tax
payback, and ahead-of-time (AOT) compilation amortisation thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


DIMENSIONS: tuple[str, ...] = (
    "model_day0_support",
    "prefix_and_agentic",
    "structured_decoding",
    "multi_lora",
    "pd_disaggregation",
    "peak_fixed_efficiency",
    "observability_k8s",
    "hw_portability_and_ops",
)


@dataclass(frozen=True)
class EngineProfile:
    """Architectural and operational profile of a serving engine (late 2026)."""

    engine_id: str
    display_name: str
    licence: str
    is_osi_approved: bool
    supported_hardware: tuple[str, ...]
    supports_pd_disaggregation: bool
    supports_multi_lora: bool
    requires_aot_engine_build: bool
    min_ops_fte_fraction: float
    kv_architecture: str
    structured_backend: str
    scores: dict[str, float]
    notes: str = ""


@dataclass(frozen=True)
class WorkloadProfile:
    """Workload requirements, hard gates, and dimension weights (sum to 1.0)."""

    workload_id: str
    name: str
    target_hardware: str
    osi_only_required: bool
    max_ops_fte_budget: float
    require_pd_disaggregation: bool
    require_multi_lora: bool
    weights: dict[str, float]


@dataclass(frozen=True)
class EngineEvaluation:
    """Result of scoring one engine against a workload profile."""

    engine_id: str
    display_name: str
    eligible: bool
    failed_gates: tuple[str, ...]
    weighted_score: float
    dimension_contributions: dict[str, float]


@dataclass(frozen=True)
class WorkloadRanking:
    """Complete ranked comparison of all engines for a workload."""

    workload_id: str
    workload_name: str
    winner_id: str | None
    runner_up_id: str | None
    margin_over_runner_up: float
    evaluations: tuple[EngineEvaluation, ...]
    perturbation_stable: bool
    sensitivity_flips: tuple[str, ...]


@dataclass(frozen=True)
class DualEnginePaybackResult:
    """Economics of adding a specialised second serving engine alongside a primary fleet."""

    primary_gpus: int
    specialised_gpus_after: float
    gpu_hour_usd: float
    monthly_hours: float
    gross_monthly_gpu_saving_usd: float
    second_engine_ops_tax_usd: float
    net_monthly_saving_usd: float
    one_time_migration_cost_usd: float
    payback_months: float | None
    worth_splitting: bool
    min_gpus_for_breakeven: float


@dataclass(frozen=True)
class AotAmortisationResult:
    """Steady-state break-even analysis for AOT-compiled engines (TensorRT-LLM)."""

    n_gpus: int
    efficiency_gain_pct: float
    monthly_rebuild_gpu_hours: float
    monthly_rebuild_eng_hours: float
    monthly_aot_overhead_usd: float
    monthly_throughput_saving_usd: float
    net_monthly_benefit_usd: float
    breakeven_gpus: float


def engine_catalogue() -> dict[str, EngineProfile]:
    """Return the curated late-2026 serving engine capability catalogue.

    Scores sit on a calibrated 0.0-10.0 engineering rubric grounded in primary
    architecture properties (PagedAttention/V1, RadixAttention/xgrammar,
    AOT TensorRT plans, GGUF portability, Metal unified memory, enterprise NIM).
    """
    profiles = (
        EngineProfile(
            engine_id="vllm",
            display_name="vLLM (V1 Engine)",
            licence="Apache-2.0",
            is_osi_approved=True,
            supported_hardware=("nvidia_hopper_blackwell", "amd_rocm", "tpu_xpu", "cpu_mixed"),
            supports_pd_disaggregation=True,
            supports_multi_lora=True,
            requires_aot_engine_build=False,
            min_ops_fte_fraction=0.25,
            kv_architecture="PagedAttention + Automatic Prefix Caching (block hash table)",
            structured_backend="xgrammar / outlines / guidance pluggable backends",
            scores={
                "model_day0_support": 9.6,
                "prefix_and_agentic": 8.4,
                "structured_decoding": 8.6,
                "multi_lora": 9.3,
                "pd_disaggregation": 8.7,
                "peak_fixed_efficiency": 8.6,
                "observability_k8s": 9.6,
                "hw_portability_and_ops": 8.8,
            },
            notes=(
                "Broadest day-0 model coverage, V1 multiprocess zero-overhead scheduler, "
                "mature Kubernetes/llm-d routing, and strong Prometheus telemetry."
            ),
        ),
        EngineProfile(
            engine_id="sglang",
            display_name="SGLang",
            licence="Apache-2.0",
            is_osi_approved=True,
            supported_hardware=("nvidia_hopper_blackwell", "amd_rocm"),
            supports_pd_disaggregation=True,
            supports_multi_lora=True,
            requires_aot_engine_build=False,
            min_ops_fte_fraction=0.30,
            kv_architecture="RadixAttention (LRU radix prefix tree + cache-aware LPM scheduler)",
            structured_backend="Compressed FSM jump-forward + xgrammar native integration",
            scores={
                "model_day0_support": 8.8,
                "prefix_and_agentic": 9.7,
                "structured_decoding": 9.6,
                "multi_lora": 7.6,
                "pd_disaggregation": 9.3,
                "peak_fixed_efficiency": 9.2,
                "observability_k8s": 8.3,
                "hw_portability_and_ops": 7.8,
            },
            notes=(
                "Best-in-class multi-turn/agentic prefix sharing via RadixAttention, "
                "compressed-FSM structured decoding, DeepSeek MLA/MoE kernels, and PD disaggregation."
            ),
        ),
        EngineProfile(
            engine_id="trtllm",
            display_name="TensorRT-LLM",
            licence="Apache-2.0 (with proprietary CUDA/TensorRT runtime libs)",
            is_osi_approved=False,
            supported_hardware=("nvidia_hopper_blackwell",),
            supports_pd_disaggregation=True,
            supports_multi_lora=True,
            requires_aot_engine_build=True,
            min_ops_fte_fraction=0.60,
            kv_architecture="Paged KV cache + TensorRT fused attention/FP4-FP8 kernels",
            structured_backend="xgrammar / guided decoding (PyTorch & TRT backends)",
            scores={
                "model_day0_support": 7.2,
                "prefix_and_agentic": 8.0,
                "structured_decoding": 7.8,
                "multi_lora": 7.4,
                "pd_disaggregation": 8.5,
                "peak_fixed_efficiency": 9.8,
                "observability_k8s": 8.1,
                "hw_portability_and_ops": 5.2,
            },
            notes=(
                "Highest peak steady-state efficiency on homogeneous NVIDIA Hopper/Blackwell "
                "fleets (FP8/FP4), traded against AOT engine-build friction and NVIDIA-only lock-in."
            ),
        ),
        EngineProfile(
            engine_id="llamacpp",
            display_name="llama.cpp (llama-server)",
            licence="MIT",
            is_osi_approved=True,
            supported_hardware=("nvidia_hopper_blackwell", "amd_rocm", "apple_silicon", "cpu_mixed"),
            supports_pd_disaggregation=False,
            supports_multi_lora=True,
            requires_aot_engine_build=False,
            min_ops_fte_fraction=0.10,
            kv_architecture="Slot-based KV cache with prompt prefix matching (GGUF)",
            structured_backend="Native GBNF grammar + JSON Schema compiler",
            scores={
                "model_day0_support": 8.5,
                "prefix_and_agentic": 6.4,
                "structured_decoding": 8.1,
                "multi_lora": 6.0,
                "pd_disaggregation": 2.0,
                "peak_fixed_efficiency": 6.2,
                "observability_k8s": 6.3,
                "hw_portability_and_ops": 9.5,
            },
            notes=(
                "Unmatched hardware portability and single-binary simplicity across CPUs, "
                "Apple Silicon, and GPUs; lower high-concurrency datacentre throughput ceiling."
            ),
        ),
        EngineProfile(
            engine_id="mlx",
            display_name="MLX (mlx_lm.server)",
            licence="MIT",
            is_osi_approved=True,
            supported_hardware=("apple_silicon",),
            supports_pd_disaggregation=False,
            supports_multi_lora=True,
            requires_aot_engine_build=False,
            min_ops_fte_fraction=0.08,
            kv_architecture="Unified-memory prompt cache (zero-copy Metal arrays)",
            structured_backend="External/lightweight logits processors (limited native FSM)",
            scores={
                "model_day0_support": 7.6,
                "prefix_and_agentic": 6.8,
                "structured_decoding": 5.8,
                "multi_lora": 6.5,
                "pd_disaggregation": 1.0,
                "peak_fixed_efficiency": 7.9,
                "observability_k8s": 4.2,
                "hw_portability_and_ops": 6.5,
            },
            notes=(
                "Optimal on Apple Silicon unified memory for single-analyst and small-team "
                "workstations; Apple-only with minimal multi-tenant observability."
            ),
        ),
        EngineProfile(
            engine_id="triton_nim",
            display_name="NVIDIA Triton / NIM Microservices",
            licence="NVIDIA AI Enterprise (commercial NIM) / BSD-3 (Triton core)",
            is_osi_approved=False,
            supported_hardware=("nvidia_hopper_blackwell",),
            supports_pd_disaggregation=True,
            supports_multi_lora=True,
            requires_aot_engine_build=False,
            min_ops_fte_fraction=0.35,
            kv_architecture="Delegates to pre-tuned TensorRT-LLM or vLLM backend engines",
            structured_backend="Backend-inherited guided decoding behind OpenAI API facade",
            scores={
                "model_day0_support": 6.8,
                "prefix_and_agentic": 7.8,
                "structured_decoding": 7.7,
                "multi_lora": 7.5,
                "pd_disaggregation": 8.0,
                "peak_fixed_efficiency": 9.3,
                "observability_k8s": 9.1,
                "hw_portability_and_ops": 5.8,
            },
            notes=(
                "Packaged enterprise microservices with vendor SLA, pre-built profiles, and "
                "Triton dynamic model management; proprietary NIM licensing and NVIDIA lock-in."
            ),
        ),
    )
    return {p.engine_id: p for p in profiles}


def validate_weights(weights: dict[str, float]) -> None:
    """Validate that a workload weight vector covers all 8 dimensions and sums to 1.0."""
    missing = set(DIMENSIONS) - set(weights.keys())
    extra = set(weights.keys()) - set(DIMENSIONS)
    if missing:
        raise ValueError(f"Missing workload weight dimensions: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unknown workload weight dimensions: {sorted(extra)}")
    for dim, val in weights.items():
        if val < 0.0:
            raise ValueError(f"Negative weight for dimension {dim}: {val}")
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Workload weights must sum to 1.0, got {total:.6f}")


def evaluate_engine(engine: EngineProfile, workload: WorkloadProfile) -> EngineEvaluation:
    """Evaluate hard gates and weighted workload-fit score for one engine."""
    validate_weights(workload.weights)
    failed: list[str] = []

    if workload.target_hardware not in engine.supported_hardware:
        failed.append(f"hardware_unsupported:{workload.target_hardware}")
    if workload.osi_only_required and not engine.is_osi_approved:
        failed.append(f"non_osi_licence:{engine.licence}")
    if engine.min_ops_fte_fraction > workload.max_ops_fte_budget:
        failed.append(
            f"ops_fte_exceeded:{engine.min_ops_fte_fraction:.2f}>{workload.max_ops_fte_budget:.2f}"
        )
    if workload.require_pd_disaggregation and not engine.supports_pd_disaggregation:
        failed.append("no_pd_disaggregation")
    if workload.require_multi_lora and not engine.supports_multi_lora:
        failed.append("no_multi_lora")

    contributions = {
        dim: round(workload.weights[dim] * engine.scores[dim], 4)
        for dim in DIMENSIONS
    }
    weighted = round(sum(workload.weights[dim] * engine.scores[dim] for dim in DIMENSIONS), 4)

    return EngineEvaluation(
        engine_id=engine.engine_id,
        display_name=engine.display_name,
        eligible=len(failed) == 0,
        failed_gates=tuple(failed),
        weighted_score=weighted,
        dimension_contributions=contributions,
    )


def rank_engines_for_workload(
    workload: WorkloadProfile,
    catalogue: dict[str, EngineProfile] | None = None,
    perturbation_pct: float = 0.20,
) -> WorkloadRanking:
    """Rank all engines for a workload and run +/- perturbation sensitivity checks."""
    validate_weights(workload.weights)
    if not (0.0 <= perturbation_pct < 1.0):
        raise ValueError(f"perturbation_pct must be in [0, 1), got {perturbation_pct}")

    cat = catalogue if catalogue is not None else engine_catalogue()
    evals = [evaluate_engine(eng, workload) for eng in cat.values()]
    # Sort: eligible first, then highest weighted score, then deterministic engine_id
    evals.sort(key=lambda e: (not e.eligible, -e.weighted_score, e.engine_id))

    eligible_evals = [e for e in evals if e.eligible]
    winner_id = eligible_evals[0].engine_id if eligible_evals else None
    runner_up_id = eligible_evals[1].engine_id if len(eligible_evals) > 1 else None
    margin = (
        round(eligible_evals[0].weighted_score - eligible_evals[1].weighted_score, 4)
        if len(eligible_evals) > 1
        else 0.0
    )

    flips: list[str] = []
    if winner_id is not None and len(eligible_evals) > 1 and perturbation_pct > 0.0:
        for dim in DIMENSIONS:
            for sign, tag in ((1.0, "+"), (-1.0, "-")):
                perturbed = dict(workload.weights)
                perturbed[dim] = max(0.0, perturbed[dim] * (1.0 + sign * perturbation_pct))
                norm = sum(perturbed.values())
                if norm <= 0.0:
                    continue
                perturbed = {k: v / norm for k, v in perturbed.items()}
                best_id = max(
                    eligible_evals,
                    key=lambda e: (
                        sum(perturbed[d] * cat[e.engine_id].scores[d] for d in DIMENSIONS),
                        -ord(e.engine_id[0]),
                    ),
                ).engine_id
                if best_id != winner_id:
                    flips.append(f"{dim}({tag}{int(perturbation_pct * 100)}%->{best_id})")

    return WorkloadRanking(
        workload_id=workload.workload_id,
        workload_name=workload.name,
        winner_id=winner_id,
        runner_up_id=runner_up_id,
        margin_over_runner_up=margin,
        evaluations=tuple(evals),
        perturbation_stable=len(flips) == 0,
        sensitivity_flips=tuple(flips),
    )


def compute_dual_engine_payback(
    primary_gpus: int,
    effective_throughput_uplift: float,
    gpu_hour_usd: float,
    monthly_hours: float = 730.0,
    second_engine_fte_fraction: float = 0.25,
    fte_monthly_usd: float = 2829.0,
    migration_eng_hours: float = 120.0,
    eng_hour_usd: float = 22.0,
    shadow_gpu_hours: float = 160.0,
    revalidation_cost_usd: float = 500.0,
) -> DualEnginePaybackResult:
    """Model whether introducing a second specialised serving engine pays back.

    Let N_base be GPUs needed on the primary engine and U > 1.0 be the verified
    effective throughput uplift of the specialised engine (from higher prefix
    cache reuse + compressed-FSM structured decoding). GPUs saved per month are
    N_base * (1 - 1 / U). Net monthly saving subtracts the ongoing operational
    tax of running a second serving stack (CVE patching, telemetry dashboards,
    on-call runbooks, upgrade qualification).
    """
    if primary_gpus <= 0:
        raise ValueError("primary_gpus must be positive")
    if effective_throughput_uplift <= 0.0:
        raise ValueError("effective_throughput_uplift must be positive")
    if gpu_hour_usd <= 0.0 or monthly_hours <= 0.0:
        raise ValueError("gpu_hour_usd and monthly_hours must be positive")

    specialised_gpus = primary_gpus / effective_throughput_uplift
    gpus_saved = primary_gpus - specialised_gpus
    gross_monthly_saving = gpus_saved * gpu_hour_usd * monthly_hours
    ops_tax = second_engine_fte_fraction * fte_monthly_usd
    net_monthly = gross_monthly_saving - ops_tax

    one_time_cost = (
        migration_eng_hours * eng_hour_usd
        + shadow_gpu_hours * gpu_hour_usd
        + revalidation_cost_usd
    )

    if net_monthly > 0.0:
        payback_months: float | None = round(one_time_cost / net_monthly, 2)
    else:
        payback_months = None

    # Minimum primary GPUs where gross monthly GPU saving equals ops_tax
    if effective_throughput_uplift > 1.0:
        saving_per_gpu_mo = (1.0 - 1.0 / effective_throughput_uplift) * gpu_hour_usd * monthly_hours
        min_gpus_breakeven = round(ops_tax / saving_per_gpu_mo, 2)
    else:
        min_gpus_breakeven = float("inf")

    worth_splitting = payback_months is not None and payback_months <= 12.0

    return DualEnginePaybackResult(
        primary_gpus=primary_gpus,
        specialised_gpus_after=round(specialised_gpus, 3),
        gpu_hour_usd=gpu_hour_usd,
        monthly_hours=monthly_hours,
        gross_monthly_gpu_saving_usd=round(gross_monthly_saving, 2),
        second_engine_ops_tax_usd=round(ops_tax, 2),
        net_monthly_saving_usd=round(net_monthly, 2),
        one_time_migration_cost_usd=round(one_time_cost, 2),
        payback_months=payback_months,
        worth_splitting=worth_splitting,
        min_gpus_for_breakeven=min_gpus_breakeven,
    )


def compute_aot_amortisation(
    n_gpus: int,
    efficiency_gain_pct: float,
    gpu_hour_usd: float,
    n_model_variants: int = 3,
    n_gpu_skus: int = 1,
    rebuilds_per_month: float = 2.0,
    build_gpu_hours_per_plan: float = 1.5,
    eng_hours_per_plan: float = 6.0,
    eng_hour_usd: float = 22.0,
    monthly_hours: float = 730.0,
) -> AotAmortisationResult:
    """Compute steady-state monthly economics of AOT TensorRT-LLM plan builds.

    Efficiency gain (e.g., 12% higher fixed-shape throughput over JIT engine)
    scales linearly with fleet size N_gpus, whereas rebuild GPU-hours and
    engineering qualification hours scale with (n_model_variants * n_gpu_skus
    * rebuilds_per_month). Returns exact fleet size N* where AOT breaks even.
    """
    if n_gpus <= 0:
        raise ValueError("n_gpus must be positive")
    if efficiency_gain_pct <= 0.0:
        raise ValueError("efficiency_gain_pct must be positive")

    total_plans_mo = n_model_variants * n_gpu_skus * rebuilds_per_month
    rebuild_gpu_hrs = total_plans_mo * build_gpu_hours_per_plan
    rebuild_eng_hrs = total_plans_mo * eng_hours_per_plan
    monthly_overhead = rebuild_gpu_hrs * gpu_hour_usd + rebuild_eng_hrs * eng_hour_usd

    # Throughput gain g reduces required GPUs by fraction g / (1 + g)
    g = efficiency_gain_pct / 100.0
    saving_fraction = g / (1.0 + g)
    saving_per_gpu_mo = saving_fraction * gpu_hour_usd * monthly_hours
    monthly_saving = n_gpus * saving_per_gpu_mo
    net_benefit = monthly_saving - monthly_overhead
    breakeven = monthly_overhead / saving_per_gpu_mo

    return AotAmortisationResult(
        n_gpus=n_gpus,
        efficiency_gain_pct=efficiency_gain_pct,
        monthly_rebuild_gpu_hours=round(rebuild_gpu_hrs, 2),
        monthly_rebuild_eng_hours=round(rebuild_eng_hrs, 2),
        monthly_aot_overhead_usd=round(monthly_overhead, 2),
        monthly_throughput_saving_usd=round(monthly_saving, 2),
        net_monthly_benefit_usd=round(net_benefit, 2),
        breakeven_gpus=round(breakeven, 2),
    )


def handbook_workloads() -> dict[str, WorkloadProfile]:
    """Return canonical synthetic workload profiles for Saffron, Nilgiri, and Aldermoor."""
    workloads = (
        WorkloadProfile(
            workload_id="saffron_primary_fleet",
            name="Saffron Ledger — Primary Multi-Workload Fleet (triage + email + standby)",
            target_hardware="nvidia_hopper_blackwell",
            osi_only_required=False,
            max_ops_fte_budget=0.40,
            require_pd_disaggregation=False,
            require_multi_lora=True,
            weights={
                "model_day0_support": 0.18,
                "prefix_and_agentic": 0.12,
                "structured_decoding": 0.12,
                "multi_lora": 0.15,
                "pd_disaggregation": 0.06,
                "peak_fixed_efficiency": 0.09,
                "observability_k8s": 0.16,
                "hw_portability_and_ops": 0.12,
            },
        ),
        WorkloadProfile(
            workload_id="saffron_high_prefix_structured",
            name="Saffron Ledger — High-Prefix RAG & Structured Extraction Tier",
            target_hardware="nvidia_hopper_blackwell",
            osi_only_required=False,
            max_ops_fte_budget=0.40,
            require_pd_disaggregation=True,
            require_multi_lora=False,
            weights={
                "model_day0_support": 0.08,
                "prefix_and_agentic": 0.28,
                "structured_decoding": 0.25,
                "multi_lora": 0.03,
                "pd_disaggregation": 0.14,
                "peak_fixed_efficiency": 0.10,
                "observability_k8s": 0.07,
                "hw_portability_and_ops": 0.05,
            },
        ),
        WorkloadProfile(
            workload_id="nilgiri_staging_gpu",
            name="Nilgiri Labs — Migrated Staging GPU Service (ex-TGI)",
            target_hardware="nvidia_hopper_blackwell",
            osi_only_required=True,
            max_ops_fte_budget=0.25,
            require_pd_disaggregation=False,
            require_multi_lora=False,
            weights={
                "model_day0_support": 0.20,
                "prefix_and_agentic": 0.10,
                "structured_decoding": 0.15,
                "multi_lora": 0.05,
                "pd_disaggregation": 0.00,
                "peak_fixed_efficiency": 0.10,
                "observability_k8s": 0.15,
                "hw_portability_and_ops": 0.25,
            },
        ),
        WorkloadProfile(
            workload_id="nilgiri_deskside_apple",
            name="Nilgiri Labs — Desk-Side 128 GB Unified-Memory Box",
            target_hardware="apple_silicon",
            osi_only_required=True,
            max_ops_fte_budget=0.15,
            require_pd_disaggregation=False,
            require_multi_lora=False,
            weights={
                "model_day0_support": 0.15,
                "prefix_and_agentic": 0.15,
                "structured_decoding": 0.15,
                "multi_lora": 0.05,
                "pd_disaggregation": 0.00,
                "peak_fixed_efficiency": 0.25,
                "observability_k8s": 0.05,
                "hw_portability_and_ops": 0.20,
            },
        ),
        WorkloadProfile(
            workload_id="aldermoor_airgap_node",
            name="Aldermoor Health Data — Air-Gapped 8x H100 Clinical Node",
            target_hardware="nvidia_hopper_blackwell",
            osi_only_required=True,
            max_ops_fte_budget=0.35,
            require_pd_disaggregation=False,
            require_multi_lora=False,
            weights={
                "model_day0_support": 0.14,
                "prefix_and_agentic": 0.12,
                "structured_decoding": 0.10,
                "multi_lora": 0.05,
                "pd_disaggregation": 0.07,
                "peak_fixed_efficiency": 0.12,
                "observability_k8s": 0.22,
                "hw_portability_and_ops": 0.18,
            },
        ),
        WorkloadProfile(
            workload_id="hyperscale_fixed_nvidia",
            name="High-Scale Fixed-Model NVIDIA Fleet (64+ GPUs, Dedicated Engine Team)",
            target_hardware="nvidia_hopper_blackwell",
            osi_only_required=False,
            max_ops_fte_budget=1.00,
            require_pd_disaggregation=True,
            require_multi_lora=False,
            weights={
                "model_day0_support": 0.00,
                "prefix_and_agentic": 0.05,
                "structured_decoding": 0.00,
                "multi_lora": 0.00,
                "pd_disaggregation": 0.15,
                "peak_fixed_efficiency": 0.70,
                "observability_k8s": 0.10,
                "hw_portability_and_ops": 0.00,
            },
        ),
    )
    return {w.workload_id: w for w in workloads}
