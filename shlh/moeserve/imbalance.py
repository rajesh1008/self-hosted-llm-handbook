"""Expert load imbalance, straggler amplification, and EPLB redundant-placement simulator.

Models skewed token-to-expert routing (Zipf structural skew + finite-batch stochasticity),
computes expert-level and rank-level straggler amplification factors, and implements
DeepSeek-style EPLB (Expert Parallelism Load Balancer) greedy redundant expert replication
and Longest-Processing-Time (LPT) rank packing.
"""

from __future__ import annotations

import bisect
import random
import statistics
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .activation import zipf_inclusion_probabilities


@dataclass(frozen=True)
class ImbalanceResult:
    """Summary of expert-level and rank-level load imbalance across an EP group."""

    num_experts: int
    top_k: int
    ep_size: int
    batch_size: int
    zipf_alpha: float
    redundant_slots: int
    mean_tokens_per_expert: float
    max_tokens_per_expert: float
    rho_expert: float  # max_e n_e / mean_n_e
    mean_tokens_per_rank: float
    max_tokens_per_rank: float
    min_tokens_per_rank: float
    rho_rank: float  # max_r N_r / mean_N_r (governs synchronous all-to-all barrier!)
    wasted_ffn_compute_fraction: float  # 1 - 1 / rho_rank
    straggler_rank_index: int
    rank_loads: Tuple[float, ...]


@dataclass(frozen=True)
class EPLBPlan:
    """Physical placement plan produced by greedy redundant replication + LPT packing."""

    num_logical_experts: int
    redundant_slots: int
    ep_size: int
    replica_counts: Tuple[int, ...]  # c_e >= 1 for each logical expert e
    rank_assignments: Tuple[Tuple[int, ...], ...]  # logical expert IDs placed on each rank
    expected_rank_loads: Tuple[float, ...]
    expected_rho_rank: float
    hbm_expert_overhead_fraction: float  # redundant_slots / num_logical_experts


def compute_rank_loads_static(
    expert_loads: Sequence[float],
    ep_size: int,
    placement: str = "uncorrelated",
    seed: int = 502026,
) -> Tuple[List[float], List[List[int]]]:
    """Static placement of E experts onto ep_size ranks (E / ep_size experts per rank).

    placement:
      - "uncorrelated": seeded random permutation of logical expert IDs across ranks
        (realistic static EP deployment without load-aware placement).
      - "clustered": contiguous order [0..m-1] on rank 0 (worst-case when hot experts
        co-locate on the same GPU).
    """
    num_experts = len(expert_loads)
    if ep_size <= 0 or num_experts % ep_size != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be cleanly divisible by ep_size ({ep_size})."
        )
    if placement not in ("uncorrelated", "clustered"):
        raise ValueError("placement must be 'uncorrelated' or 'clustered'.")
    per_rank = num_experts // ep_size
    order = list(range(num_experts))
    if placement == "uncorrelated":
        rng = random.Random(seed)
        rng.shuffle(order)

    rank_experts = [order[r * per_rank : (r + 1) * per_rank] for r in range(ep_size)]
    rank_loads = [sum(expert_loads[e] for e in re) for re in rank_experts]
    return rank_loads, rank_experts


def build_eplb_plan(
    expected_weights: Sequence[float],
    ep_size: int,
    redundant_slots: int,
) -> EPLBPlan:
    """Build an EPLB redundant-expert replication and LPT rank-packing plan.

    Stage 1 (Greedy Replication / D'Hondt allocation):
        Start with 1 physical replica per logical expert. For each of the
        `redundant_slots` additional physical slots, replicate the expert with the
        highest current per-replica load w_e / c_e.
    Stage 2 (Capacity-constrained LPT packing):
        Each physical GPU rank holds exactly (E + R) / ep_size physical experts
        (so memory footprint is uniform across all GPUs!). Sort all physical expert
        copies in descending order of per-replica load and greedily assign each to
        the rank with lowest current load that still has free capacity.
    """
    num_experts = len(expected_weights)
    if ep_size <= 0:
        raise ValueError("ep_size must be positive.")
    if redundant_slots < 0:
        raise ValueError("redundant_slots must be non-negative.")
    total_physical = num_experts + redundant_slots
    if total_physical % ep_size != 0:
        raise ValueError(
            f"Total physical experts ({total_physical}) must be divisible by ep_size ({ep_size})."
        )
    cap_per_rank = total_physical // ep_size

    # Stage 1: Greedy replication
    counts = [1] * num_experts
    for _ in range(redundant_slots):
        hottest = max(range(num_experts), key=lambda e: expected_weights[e] / counts[e])
        counts[hottest] += 1

    # Build list of physical expert instances: (per_replica_load, logical_expert_id)
    physical_copies: List[Tuple[float, int]] = []
    for e in range(num_experts):
        load_per_copy = expected_weights[e] / counts[e]
        for _ in range(counts[e]):
            physical_copies.append((load_per_copy, e))

    # Stage 2: Capacity-constrained LPT packing onto ep_size ranks
    physical_copies.sort(key=lambda x: x[0], reverse=True)
    rank_loads = [0.0] * ep_size
    rank_experts: List[List[int]] = [[] for _ in range(ep_size)]

    for load, logical_id in physical_copies:
        # Pick rank with smallest current load among those below capacity
        best_rank = min(
            (r for r in range(ep_size) if len(rank_experts[r]) < cap_per_rank),
            key=lambda r: (rank_loads[r], len(rank_experts[r]), r),
        )
        rank_experts[best_rank].append(logical_id)
        rank_loads[best_rank] += load

    mean_rank = sum(rank_loads) / ep_size if ep_size > 0 else 1.0
    rho_rank = max(rank_loads) / mean_rank if mean_rank > 0 else 1.0

    return EPLBPlan(
        num_logical_experts=num_experts,
        redundant_slots=redundant_slots,
        ep_size=ep_size,
        replica_counts=tuple(counts),
        rank_assignments=tuple(tuple(re) for re in rank_experts),
        expected_rank_loads=tuple(rank_loads),
        expected_rho_rank=rho_rank,
        hbm_expert_overhead_fraction=redundant_slots / num_experts if num_experts > 0 else 0.0,
    )


def evaluate_deterministic_imbalance(
    num_experts: int,
    top_k: int,
    ep_size: int,
    batch_size: int,
    zipf_alpha: float,
    eplb_plan: EPLBPlan | None = None,
    static_placement: str = "uncorrelated",
    seed: int = 502026,
) -> ImbalanceResult:
    """Analytical expected-value imbalance under Zipf routing, with or without EPLB."""
    probs = zipf_inclusion_probabilities(num_experts, top_k, zipf_alpha)
    expert_loads = [p * batch_size for p in probs]
    total_assignments = sum(expert_loads)
    mean_exp = total_assignments / num_experts
    max_exp = max(expert_loads)
    rho_exp = max_exp / mean_exp if mean_exp > 0 else 1.0

    if eplb_plan is None:
        rank_loads, _ = compute_rank_loads_static(
            expert_loads, ep_size, placement=static_placement, seed=seed
        )
        redundant_slots = 0
    else:
        # Traffic to logical expert e is split evenly across its replica_counts[e] physical copies
        rank_loads = []
        for r in range(ep_size):
            load_r = sum(
                expert_loads[e] / eplb_plan.replica_counts[e]
                for e in eplb_plan.rank_assignments[r]
            )
            rank_loads.append(load_r)
        redundant_slots = eplb_plan.redundant_slots

    mean_rank = total_assignments / ep_size
    max_rank = max(rank_loads)
    min_rank = min(rank_loads)
    rho_rank = max_rank / mean_rank if mean_rank > 0 else 1.0
    straggler_idx = max(range(ep_size), key=lambda r: rank_loads[r])

    return ImbalanceResult(
        num_experts=num_experts,
        top_k=top_k,
        ep_size=ep_size,
        batch_size=batch_size,
        zipf_alpha=zipf_alpha,
        redundant_slots=redundant_slots,
        mean_tokens_per_expert=mean_exp,
        max_tokens_per_expert=max_exp,
        rho_expert=rho_exp,
        mean_tokens_per_rank=mean_rank,
        max_tokens_per_rank=max_rank,
        min_tokens_per_rank=min_rank,
        rho_rank=rho_rank,
        wasted_ffn_compute_fraction=1.0 - (1.0 / rho_rank) if rho_rank > 0 else 0.0,
        straggler_rank_index=straggler_idx,
        rank_loads=tuple(rank_loads),
    )


def simulate_monte_carlo_imbalance(
    num_experts: int,
    top_k: int,
    ep_size: int,
    batch_size: int,
    zipf_alpha: float,
    trials: int = 200,
    seed: int = 502026,
    eplb_plan: EPLBPlan | None = None,
    static_placement: str = "uncorrelated",
) -> Dict[str, float]:
    """Seeded Monte Carlo routing simulation capturing both Zipf skew and finite-batch jitter.

    Samples B * top_k expert routing assignments per trial from the normalised Zipf
    probability vector (with round-robin/random tie-breaking across EPLB replicas),
    returning mean and p95 of expert-level rho_expert and rank-level rho_rank.
    """
    if trials <= 0:
        raise ValueError("trials must be positive.")
    rng = random.Random(seed)
    probs = zipf_inclusion_probabilities(num_experts, top_k, zipf_alpha)
    norm_sum = sum(probs)
    cdf: List[float] = []
    acc = 0.0
    for p in probs:
        acc += p / norm_sum
        cdf.append(acc)
    cdf[-1] = 1.0

    # Precompute rank lookup for static or EPLB placement
    if eplb_plan is None:
        _, rank_experts = compute_rank_loads_static(
            probs, ep_size, placement=static_placement, seed=seed
        )
        expert_to_ranks: List[List[int]] = [[] for _ in range(num_experts)]
        for r, assigned in enumerate(rank_experts):
            for e in assigned:
                expert_to_ranks[e].append(r)
    else:
        expert_to_ranks = [[] for _ in range(num_experts)]
        for r, assigned in enumerate(eplb_plan.rank_assignments):
            for e in assigned:
                expert_to_ranks[e].append(r)

    total_assignments = batch_size * top_k
    mean_exp = total_assignments / num_experts
    mean_rank = total_assignments / ep_size

    rho_exp_samples: List[float] = []
    rho_rank_samples: List[float] = []

    for _ in range(trials):
        exp_counts = [0] * num_experts
        rank_counts = [0] * ep_size
        # Round-robin cursor per logical expert for balanced replica dispatch
        rr_cursor = [0] * num_experts

        for _ in range(total_assignments):
            u = rng.random()
            e = bisect.bisect_left(cdf, u)
            if e >= num_experts:
                e = num_experts - 1
            exp_counts[e] += 1
            ranks_for_e = expert_to_ranks[e]
            if len(ranks_for_e) == 1:
                rank_counts[ranks_for_e[0]] += 1
            else:
                idx = rr_cursor[e] % len(ranks_for_e)
                rr_cursor[e] += 1
                rank_counts[ranks_for_e[idx]] += 1

        rho_exp_samples.append(max(exp_counts) / mean_exp)
        rho_rank_samples.append(max(rank_counts) / mean_rank)

    rho_exp_samples.sort()
    rho_rank_samples.sort()
    p95_idx = min(trials - 1, int(0.95 * trials))

    mean_rho_rank = statistics.fmean(rho_rank_samples)
    return {
        "trials": float(trials),
        "mean_rho_expert": statistics.fmean(rho_exp_samples),
        "p95_rho_expert": rho_exp_samples[p95_idx],
        "mean_rho_rank": mean_rho_rank,
        "p95_rho_rank": rho_rank_samples[p95_idx],
        "mean_wasted_ffn_fraction": 1.0 - (1.0 / mean_rho_rank),
    }
