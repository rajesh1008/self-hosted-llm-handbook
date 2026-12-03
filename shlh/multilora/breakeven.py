"""Merge-vs-Dynamic Multi-LoRA break-even solver and fleet TCO planner.

Quantifies the architectural trade-off between:
  1. Dynamic Multi-LoRA serving on a shared base-model replica pool (incurring SGMV
     throughput tax delta_sgmv and cross-adapter KV-cache prefix fragmentation); and
  2. Statically merged dedicated replicas W_merged = W_0 + (alpha/r) B A (zero SGMV
     overhead, full CUDA-graph fusion, dedicated KV prefix cache, strict blast-radius
     isolation, but at least one integer GPU replica per merged workload).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

SECONDS_PER_MONTH = 30.0 * 24.0 * 3600.0  # 2,592,000 s (standard 30-day planning month)
WORKING_SECONDS_PER_MONTH = 22.0 * 10.0 * 3600.0  # 792,000 s (business-hour peak concentration)


@dataclass(frozen=True)
class AdapterWorkload:
    """Monthly demand and operational profile for one specialised task adapter."""

    name: str
    monthly_calls: int
    mean_input_tokens: int
    cached_prefix_tokens: int
    dedicated_prefix_hit_rate: float
    shared_prefix_hit_rate: float
    mean_output_tokens: int
    retry_multiplier: float = 1.0
    peak_to_mean_ratio: float = 2.0
    rank: int = 16
    strict_isolation_required: bool = False

    def __post_init__(self) -> None:
        if self.monthly_calls <= 0:
            raise ValueError("monthly_calls must be > 0")
        if self.mean_input_tokens <= 0 or self.mean_output_tokens <= 0:
            raise ValueError("token counts must be > 0")
        if not (0.0 <= self.dedicated_prefix_hit_rate <= 1.0):
            raise ValueError("dedicated_prefix_hit_rate must lie in [0, 1]")
        if not (0.0 <= self.shared_prefix_hit_rate <= 1.0):
            raise ValueError("shared_prefix_hit_rate must lie in [0, 1]")
        if self.peak_to_mean_ratio < 1.0:
            raise ValueError("peak_to_mean_ratio must be >= 1.0")

    def effective_monthly_calls(self) -> float:
        return self.monthly_calls * self.retry_multiplier

    def effective_tokens_per_call(self, shared_pool: bool, decode_cost_weight: float = 4.0) -> float:
        """Compute decode-equivalent token work per call.

        In typical 31B FP8 serving on H100, prefill runs ~4x faster per token than
        memory-bandwidth-bound decode; weighting output tokens by ``decode_cost_weight``
        and discounting cached prefix tokens converts heterogeneous workloads onto one
        comparable GPU-capacity currency (decode-equivalent tokens).
        """
        hit = self.shared_prefix_hit_rate if shared_pool else self.dedicated_prefix_hit_rate
        uncached_input = max(0.0, self.mean_input_tokens - self.cached_prefix_tokens * hit)
        return (uncached_input / decode_cost_weight) + self.mean_output_tokens

    def peak_decode_equiv_tok_s(
        self,
        shared_pool: bool,
        decode_cost_weight: float = 4.0,
    ) -> float:
        """Peak sustained demand in decode-equivalent tokens/s."""
        total_eq_tokens = self.effective_monthly_calls() * self.effective_tokens_per_call(
            shared_pool=shared_pool, decode_cost_weight=decode_cost_weight
        )
        mean_rate = total_eq_tokens / SECONDS_PER_MONTH
        return mean_rate * self.peak_to_mean_ratio


@dataclass(frozen=True)
class BreakEvenResult:
    """Analytical break-even threshold for graduating an adapter from dynamic to merged."""

    sgmv_overhead_frac: float
    prefix_dilution_frac: float
    effective_dynamic_penalty: float
    marginal_breakeven_utilisation: float
    breakeven_peak_tok_s: float
    breakeven_monthly_calls_for_sample: float
    merged_replica_capacity_tok_s: float
    dynamic_replica_capacity_tok_s: float


@dataclass(frozen=True)
class FleetPlanComparison:
    """Side-by-side GPU count and monthly cost comparison of three serving topologies."""

    replica_monthly_cost_usd: float
    merged_replica_capacity_tok_s: float
    sgmv_overhead_frac: float
    workload_utilisations_merged: Dict[str, float]
    workload_utilisations_dynamic: Dict[str, float]
    all_dedicated_gpus: int
    all_dedicated_monthly_usd: float
    pure_multilora_gpus: int
    pure_multilora_monthly_usd: float
    hybrid_graduated_adapters: Tuple[str, ...]
    hybrid_shared_adapters: Tuple[str, ...]
    hybrid_dedicated_gpus: int
    hybrid_shared_gpus: int
    hybrid_total_gpus: int
    hybrid_monthly_usd: float
    recommended_topology: str


def saffron_five_adapter_fleet() -> List[AdapterWorkload]:
    """Return Saffron Ledger's synthetic 5-adapter task fleet for Unit 39.

    Grounds invoice_extraction, tax_notice_triage, and email_drafting directly in
    the handbook case ledger (Oct 2026 monthly volumes), plus two synthetic Unit 39
    task adapters (clause_tagger, policy_qa) co-hosted on the same 31B base model.
    """
    return [
        AdapterWorkload(
            name="invoice_extraction",
            monthly_calls=1_200_000,
            mean_input_tokens=1_800,
            cached_prefix_tokens=600,
            dedicated_prefix_hit_rate=0.70,
            shared_prefix_hit_rate=0.45,
            mean_output_tokens=220,
            retry_multiplier=1.06,
            peak_to_mean_ratio=2.4,
            rank=16,
        ),
        AdapterWorkload(
            name="tax_notice_triage",
            monthly_calls=400_000,
            mean_input_tokens=1_100,
            cached_prefix_tokens=500,
            dedicated_prefix_hit_rate=0.60,
            shared_prefix_hit_rate=0.40,
            mean_output_tokens=180,  # Compact fine-tuned triage reasoning + JSON schema
            retry_multiplier=1.02,
            peak_to_mean_ratio=2.2,  # Month-end spike x2.2 from day 25 (case ledger)
            rank=16,
        ),
        AdapterWorkload(
            name="email_drafting",
            monthly_calls=90_000,
            mean_input_tokens=2_500,
            cached_prefix_tokens=800,
            dedicated_prefix_hit_rate=0.50,
            shared_prefix_hit_rate=0.30,
            mean_output_tokens=350,
            retry_multiplier=1.15,  # 15% regenerations (case ledger)
            peak_to_mean_ratio=2.0,
            rank=8,
        ),
        AdapterWorkload(
            name="clause_tagger",
            monthly_calls=60_000,
            mean_input_tokens=1_600,
            cached_prefix_tokens=400,
            dedicated_prefix_hit_rate=0.55,
            shared_prefix_hit_rate=0.35,
            mean_output_tokens=120,
            retry_multiplier=1.04,
            peak_to_mean_ratio=2.5,
            rank=8,
        ),
        AdapterWorkload(
            name="policy_qa",
            monthly_calls=45_000,
            mean_input_tokens=6_200,
            cached_prefix_tokens=6_000,
            dedicated_prefix_hit_rate=0.85,
            shared_prefix_hit_rate=0.50,
            mean_output_tokens=220,
            retry_multiplier=1.00,
            peak_to_mean_ratio=2.5,
            rank=32,
        ),
    ]


def solve_merge_breakeven(
    merged_replica_capacity_tok_s: float = 1200.0,
    sgmv_overhead_frac: float = 0.16,
    prefix_dilution_frac: float = 0.05,
    sample_tokens_per_call: float = 570.0,
    peak_to_mean_ratio: float = 2.4,
) -> BreakEvenResult:
    """Solve the analytical utilisation threshold u* where a merged replica beats dynamic Multi-LoRA.

    If dynamic serving suffers an effective throughput penalty
      delta_eff = 1 - (1 - sgmv_overhead_frac) * (1 - prefix_dilution_frac),
    then serving peak demand D = u * R_merged on the shared dynamic pool consumes
      u / (1 - delta_eff)
    replica-equivalents. Splitting onto one dedicated merged replica costs 1.0 replica
    (for u <= 1), so raw marginal compute breaks even at:
      u* = 1 - delta_eff.
    """
    if merged_replica_capacity_tok_s <= 0:
        raise ValueError("merged_replica_capacity_tok_s must be > 0")
    if not (0.0 <= sgmv_overhead_frac < 1.0):
        raise ValueError("sgmv_overhead_frac must lie in [0, 1)")
    if not (0.0 <= prefix_dilution_frac < 1.0):
        raise ValueError("prefix_dilution_frac must lie in [0, 1)")

    retained = (1.0 - sgmv_overhead_frac) * (1.0 - prefix_dilution_frac)
    delta_eff = 1.0 - retained
    u_star = retained  # u* = 1 - delta_eff
    breakeven_tok_s = u_star * merged_replica_capacity_tok_s
    breakeven_calls = (breakeven_tok_s / peak_to_mean_ratio) * SECONDS_PER_MONTH / sample_tokens_per_call

    return BreakEvenResult(
        sgmv_overhead_frac=sgmv_overhead_frac,
        prefix_dilution_frac=prefix_dilution_frac,
        effective_dynamic_penalty=delta_eff,
        marginal_breakeven_utilisation=u_star,
        breakeven_peak_tok_s=breakeven_tok_s,
        breakeven_monthly_calls_for_sample=breakeven_calls,
        merged_replica_capacity_tok_s=merged_replica_capacity_tok_s,
        dynamic_replica_capacity_tok_s=merged_replica_capacity_tok_s * retained,
    )


def plan_fleet_topology(
    workloads: Sequence[AdapterWorkload],
    merged_replica_capacity_tok_s: float = 1200.0,
    sgmv_overhead_frac: float = 0.16,
    replica_monthly_cost_usd: float = 4008.0,  # Chapter 2 H100 endpoint-month planning rate
    target_peak_headroom: float = 0.80,
    graduation_util_threshold: float = 0.65,
    decode_cost_weight: float = 4.0,
) -> FleetPlanComparison:
    """Compare all-dedicated merged, pure Multi-LoRA, and hybrid tiered serving fleets.

    ``target_peak_headroom`` caps allowable peak utilisation per GPU (e.g., 0.80 so
    queuing delay stays bounded under p99 SLOs).
    """
    if not workloads:
        raise ValueError("workloads must be non-empty")
    if not (0.1 <= target_peak_headroom <= 1.0):
        raise ValueError("target_peak_headroom must lie in [0.1, 1.0]")

    eff_merged_cap = merged_replica_capacity_tok_s * target_peak_headroom
    eff_dyn_cap = eff_merged_cap * (1.0 - sgmv_overhead_frac)

    util_merged: Dict[str, float] = {}
    util_dynamic: Dict[str, float] = {}

    for w in workloads:
        d_merged = w.peak_decode_equiv_tok_s(shared_pool=False, decode_cost_weight=decode_cost_weight)
        d_shared = w.peak_decode_equiv_tok_s(shared_pool=True, decode_cost_weight=decode_cost_weight)
        util_merged[w.name] = d_merged / eff_merged_cap
        util_dynamic[w.name] = d_shared / eff_dyn_cap

    # Topology 1: All-dedicated statically merged replicas (at least 1 GPU per adapter)
    all_ded_gpus = sum(max(1, math.ceil(u)) for u in util_merged.values())
    all_ded_usd = all_ded_gpus * replica_monthly_cost_usd

    # Topology 2: Pure dynamic Multi-LoRA shared pool
    pure_ml_gpus = max(1, math.ceil(sum(util_dynamic.values())))
    pure_ml_usd = pure_ml_gpus * replica_monthly_cost_usd

    # Topology 3: Hybrid tiered fleet — graduate high-utilisation or strict-isolation adapters
    graduated: List[str] = []
    shared: List[str] = []
    hybrid_ded_gpus = 0
    shared_util_sum = 0.0

    for w in workloads:
        if w.strict_isolation_required or util_merged[w.name] >= graduation_util_threshold:
            graduated.append(w.name)
            hybrid_ded_gpus += max(1, math.ceil(util_merged[w.name]))
        else:
            shared.append(w.name)
            shared_util_sum += util_dynamic[w.name]

    hybrid_shared_gpus = math.ceil(shared_util_sum) if shared else 0
    hybrid_total_gpus = hybrid_ded_gpus + hybrid_shared_gpus
    hybrid_usd = hybrid_total_gpus * replica_monthly_cost_usd

    # Recommendation rule
    if hybrid_total_gpus < pure_ml_gpus and hybrid_total_gpus < all_ded_gpus:
        rec = "hybrid_tiered"
    elif pure_ml_gpus <= hybrid_total_gpus and not any(w.strict_isolation_required for w in workloads):
        if hybrid_total_gpus == pure_ml_gpus and graduated:
            rec = "hybrid_tiered_same_cost_better_isolation"
        else:
            rec = "pure_multilora"
    else:
        rec = "hybrid_tiered"

    return FleetPlanComparison(
        replica_monthly_cost_usd=replica_monthly_cost_usd,
        merged_replica_capacity_tok_s=merged_replica_capacity_tok_s,
        sgmv_overhead_frac=sgmv_overhead_frac,
        workload_utilisations_merged=util_merged,
        workload_utilisations_dynamic=util_dynamic,
        all_dedicated_gpus=all_ded_gpus,
        all_dedicated_monthly_usd=all_ded_usd,
        pure_multilora_gpus=pure_ml_gpus,
        pure_multilora_monthly_usd=pure_ml_usd,
        hybrid_graduated_adapters=tuple(graduated),
        hybrid_shared_adapters=tuple(shared),
        hybrid_dedicated_gpus=hybrid_ded_gpus,
        hybrid_shared_gpus=hybrid_shared_gpus,
        hybrid_total_gpus=hybrid_total_gpus,
        hybrid_monthly_usd=hybrid_usd,
        recommended_topology=rec,
    )
