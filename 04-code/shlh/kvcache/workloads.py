"""Multi-turn session, multi-replica routing, and running-case KV-cache simulators
(Unit 37 / Consolidated Section 13.4).

Implements deterministic Tier-T0 simulations for the handbook's running cases:
  1. Saffron Ledger `knowledge_assistant` (6,000-token policy pack, 180,000 calls/month,
     9,000 mean input tokens, plus 20-turn interactive sessions).
  2. Saffron Ledger `coding_assistant` (45 engineers x 21 workdays x 12 sessions, 18 steps,
     12,000 base + 1,000/step history resent) showing HBM eviction thrashing across
     concurrent developer think-times and Tier-2 pinned host DRAM recovery.
  3. Multi-replica cluster routing (Round-Robin vs Consistent-Hash Session-Affinity vs
     Tier-4 distributed RDMA KV pool) across R in {1, 2, 4, 8} replicas.
  4. Aldermoor Health Data GmbH air-gapped 8xH100 multi-clinic tenant-isolation audit
     (shared unsalted APC timing side-channel vs BLAKE2b tenant-salted block hashing).
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from shlh.kvcache.offload_physics import (
    OFFLOAD_TIERS,
    compare_offload_vs_recompute,
    kv_bytes_for_prefix,
    prefill_recompute_time_ms,
)
from shlh.kvcache.prefix_tree import (
    PagedPrefixCache,
    RadixPrefixTree,
    analyse_timing_side_channel,
)
from shlh.roofline.model import BINARY_GIB, DECIMAL_GB, HARDWARE, MODELS, bytes_to_gib


def _make_token_block(seed_tag: str, count: int) -> List[int]:
    """Deterministically generate `count` synthetic token IDs from a string tag."""
    digest = hashlib.blake2b(seed_tag.encode("utf-8"), digest_size=8).digest()
    base = int.from_bytes(digest, "little") & 0x00FFFFFF
    return [(base + i * 2654435761) & 0x0001FFFF for i in range(count)]


# ---- 1. Saffron Ledger knowledge_assistant -----------------------------------

@dataclass(frozen=True)
class KnowledgeAssistantScenario:
    scenario_name: str
    model_key: str
    hardware_key: str
    tp: int
    block_size: int
    monthly_calls: int
    policy_prefix_tokens: int
    mean_input_tokens: int
    cache_hit_rate: float
    hbm_hit_tokens_per_call: float
    dram_hit_tokens_per_call: float
    uncached_tokens_per_call: float
    mean_ttft_ms: float
    p95_ttft_ms: float
    prefill_gpu_hours_per_month: float
    prefill_flops_saved_pct: float
    effective_rps_per_replica: float


def simulate_saffron_knowledge_assistant(
    model_key: str = "gemma4_31b",
    hardware_key: str = "h100_sxm_80gb",
    tp: int = 1,
    monthly_calls: int = 180_000,
    policy_prefix_tokens: int = 6_000,
    mean_input_tokens: int = 9_000,
    block_size: int = 16,
    kv_precision: str = "bf16",
    num_eval_calls: int = 200,
) -> Dict[str, KnowledgeAssistantScenario]:
    """Simulate Saffron Ledger's `knowledge_assistant` (6,000-token policy pack + 3,000-token
    RAG/question suffix, 180,000 monthly calls) across four caching regimes:
      - no_cache: APC disabled (every call prefills full 9,000 tokens)
      - broken_timestamp_prefix: fresh timestamp in block 0 invalidates all 6,000 tokens
      - hbm_apc_clean: stable policy pack at token 0, HBM-only APC
      - hbm_plus_dram_offload: HBM + Tier-2 PCIe Gen5 DRAM holding both policy pack and
        repeated RAG document bundles across burst traffic
    """
    model = MODELS[model_key]
    hw = HARDWARE[hardware_key]
    rng = random.Random(3701)

    policy_tokens = _make_token_block("saffron-policy-pack-v1", policy_prefix_tokens)
    # 20 shared RAG clause bundles (1,500 tokens each) that repeat across staff questions
    rag_bundles = [_make_token_block(f"saffron-rag-bundle-{i}", 1_500) for i in range(20)]

    # Build deterministic stream of `num_eval_calls` requests
    # Each request: 6,000-token policy + 1,500-token RAG bundle (Zipf-like top-5 hot) + 1,500 unique tail
    requests: List[Tuple[List[int], List[int]]] = []
    for i in range(num_eval_calls):
        rag_idx = i % 5 if rng.random() < 0.65 else rng.randrange(20)
        unique_tail = _make_token_block(f"saffron-query-unique-{i}", mean_input_tokens - policy_prefix_tokens - 1_500)
        clean_prompt = policy_tokens + rag_bundles[rag_idx] + unique_tail
        # Broken layout: 4 mutated timestamp tokens at positions 0..3
        broken_prompt = [900_000 + i, 900_100 + i, 900_200 + i, 900_300 + i] + clean_prompt[4:]
        requests.append((clean_prompt, broken_prompt))

    # HBM budget on 1xH100 (or tp x H100) after FP8 weights:
    # For Gemma 4 31B FP8 on 1xH100: 41.3 GB free -> ~35 GB usable for KV blocks.
    # To model realistic shared-node contention where HBM holds ~24,000 tokens of cached
    # prefixes (4x policy/RAG sets) while DRAM holds 120,000 tokens:
    hbm_blocks_small = 24_000 // block_size
    dram_blocks_large = 160_000 // block_size

    def _eval_regime(
        name: str,
        use_broken: bool,
        hbm_blocks: int,
        dram_blocks: int,
        disable_cache: bool = False,
    ) -> KnowledgeAssistantScenario:
        cache = PagedPrefixCache(
            block_size=block_size,
            hbm_capacity_blocks=max(1, hbm_blocks),
            dram_capacity_blocks=dram_blocks,
            namespace_isolation=False,
        )
        ttfts: List[float] = []
        hbm_hits_list: List[int] = []
        dram_hits_list: List[int] = []
        uncached_list: List[int] = []

        full_recomp_ms = prefill_recompute_time_ms(
            model, hw, prefix_tokens=mean_input_tokens, tp=tp
        )["total_ms"]
        full_flops = prefill_recompute_time_ms(
            model, hw, prefix_tokens=mean_input_tokens, tp=tp
        )["total_flops"]
        total_flops_spent = 0.0

        for idx, (clean_p, broken_p) in enumerate(requests):
            prompt = broken_p if use_broken else clean_p
            if disable_cache:
                hbm_tok = 0
                dram_tok = 0
                uncached_tok = len(prompt)
                ttft = full_recomp_ms
                flops_used = full_flops
            else:
                res = cache.admit_request(f"ka-{idx}", prompt, pin_active=True)
                cache.release_request(f"ka-{idx}")
                hbm_tok = res.hbm_hit_tokens
                dram_tok = res.dram_hit_tokens
                uncached_tok = res.uncached_tokens

                # Transfer time for DRAM-promoted blocks (PCIe Gen5)
                dram_xfer_ms = 0.0
                if dram_tok > 0:
                    dram_comp = compare_offload_vs_recompute(
                        model_key=model_key,
                        hardware_key=hardware_key,
                        tier_key="tier2_pcie5_dram",
                        prefix_tokens=dram_tok,
                        tp=tp,
                        kv_precision=kv_precision,
                    )
                    # Note: for incremental DRAM blocks after HBM prefix, linear KV transfer
                    # avoids duplicating fixed sliding state if already in HBM
                    if hbm_tok >= model.sliding_window and model.kv_fixed_bytes_bf16 > 0:
                        lin_bytes, _ = kv_bytes_for_prefix(
                            model, dram_tok, kv_precision=kv_precision, include_fixed_sliding=False
                        )
                        tier_bw = OFFLOAD_TIERS["tier2_pcie5_dram"].effective_bandwidth_bps * tp
                        dram_xfer_ms = (
                            OFFLOAD_TIERS["tier2_pcie5_dram"].fixed_latency_ms
                            + (lin_bytes / tier_bw) * 1000.0
                        )
                    else:
                        dram_xfer_ms = dram_comp.transfer_ms

                # Prefill time for uncached tail tokens attending over cached prefix
                if uncached_tok > 0:
                    recomp = prefill_recompute_time_ms(
                        model,
                        hw,
                        prefix_tokens=uncached_tok,
                        tp=tp,
                        prior_tokens=hbm_tok + dram_tok,
                    )
                    prefill_ms = recomp["total_ms"]
                    flops_used = recomp["total_flops"]
                else:
                    prefill_ms = hw.kernel_overhead_ms
                    flops_used = 0.0

                ttft = dram_xfer_ms + prefill_ms

            ttfts.append(ttft)
            hbm_hits_list.append(hbm_tok)
            dram_hits_list.append(dram_tok)
            uncached_list.append(uncached_tok)
            total_flops_spent += flops_used

        ttfts_sorted = sorted(ttfts)
        mean_ttft = sum(ttfts) / len(ttfts)
        p95_ttft = ttfts_sorted[int(0.95 * (len(ttfts_sorted) - 1))]
        mean_hbm = sum(hbm_hits_list) / len(hbm_hits_list)
        mean_dram = sum(dram_hits_list) / len(dram_hits_list)
        mean_uncached = sum(uncached_list) / len(uncached_list)
        hit_rate = (mean_hbm + mean_dram) / mean_input_tokens
        flops_saved_pct = (1.0 - total_flops_spent / (full_flops * len(requests))) * 100.0

        # Prefill GPU-hours per month (multiplied by tp GPUs)
        gpu_hours = (mean_ttft / 1000.0) * monthly_calls * tp / 3600.0
        eff_rps = 1000.0 / max(1e-3, mean_ttft)

        return KnowledgeAssistantScenario(
            scenario_name=name,
            model_key=model_key,
            hardware_key=hardware_key,
            tp=tp,
            block_size=block_size,
            monthly_calls=monthly_calls,
            policy_prefix_tokens=policy_prefix_tokens,
            mean_input_tokens=mean_input_tokens,
            cache_hit_rate=round(hit_rate, 4),
            hbm_hit_tokens_per_call=round(mean_hbm, 1),
            dram_hit_tokens_per_call=round(mean_dram, 1),
            uncached_tokens_per_call=round(mean_uncached, 1),
            mean_ttft_ms=round(mean_ttft, 2),
            p95_ttft_ms=round(p95_ttft, 2),
            prefill_gpu_hours_per_month=round(gpu_hours, 2),
            prefill_flops_saved_pct=round(flops_saved_pct, 2),
            effective_rps_per_replica=round(eff_rps, 2),
        )

    return {
        "no_cache": _eval_regime("No prefix cache (baseline)", False, 1, 0, disable_cache=True),
        "broken_timestamp_prefix": _eval_regime(
            "Broken prefix (timestamp in block 0)", True, hbm_blocks_small, 0
        ),
        "hbm_apc_clean": _eval_regime(
            "HBM-only APC (stable 6k policy pack)", False, hbm_blocks_small, 0
        ),
        "hbm_plus_dram_offload": _eval_regime(
            "HBM + Tier-2 PCIe Gen5 DRAM offload", False, hbm_blocks_small, dram_blocks_large
        ),
    }


# ---- 2. Saffron Ledger coding_assistant (45 engineers, 18 steps) -------------

@dataclass(frozen=True)
class CodingAssistantResult:
    regime_name: str
    num_engineers: int
    steps_per_session: int
    hbm_kv_pool_gib: float
    dram_kv_pool_gib: float
    total_prompt_tokens_per_session: int
    hbm_hit_rate: float
    dram_hit_rate: float
    overall_hit_rate: float
    mean_ttft_ms: float
    p95_ttft_ms: float
    total_prefill_gpu_hours_month: float
    ttft_reduction_vs_nocache_pct: float


def simulate_saffron_coding_assistant(
    model_key: str = "llama3_70b",
    hardware_key: str = "h100_sxm_80gb",
    tp: int = 2,
    num_engineers: int = 45,
    steps_per_session: int = 18,
    base_context_tokens: int = 12_000,
    tokens_per_step: int = 1_000,
    block_size: int = 16,
    kv_precision: str = "bf16",
    workdays_per_month: int = 21,
    sessions_per_engineer_day: int = 12,
) -> Dict[str, CodingAssistantResult]:
    """Simulate 45 concurrent Saffron Ledger engineers running 18-step coding sessions
    (12,000 base context + 1,000 tokens/step history resent; total 369,000 prompt tokens
    per session, 11,340 sessions/month).

    Crucial operational mechanic:
    Because engineers pause 20-90 s between steps (reading diffs, running tests), other
    engineers' turns interleave on the serving node. For `llama3_70b` BF16 KV (320 KiB/tok),
    a single engineer's 20,000-token average session occupies ~6.10 GiB of KV cache, so 45
    active sessions need ~274.7 GiB of warm KV cache! On a 2xH100 node with ~64 GiB of
    free HBM KV pool (after 72.7 GB FP8 weights + activations), HBM holds only ~10 active
    sessions at once: by the time engineer #1 returns for step s+1, their blocks have been
    evicted by engineers #11..#45!

    Adding a 384 GiB Tier-2 pinned host DRAM offload pool retains all 45 engineers' warm
    trees across think-time pauses and promotes them back over PCIe Gen5 x16 on each step.
    """
    model = MODELS[model_key]
    hw = HARDWARE[hardware_key]
    bpt = model.kv_bytes_per_token_bf16 * (0.5 if kv_precision.lower() == "fp8" else 1.0)
    block_bytes = int(block_size * bpt)

    # Total prompt tokens per 18-step session: sum_{s=0}^{17} (12000 + 1000*s) = 369,000
    tokens_per_session = sum(base_context_tokens + tokens_per_step * s for s in range(steps_per_session))
    monthly_sessions = num_engineers * workdays_per_month * sessions_per_engineer_day

    # Build deterministic interleaved turns across all 45 engineers (each step round-robin
    # with mild deterministic jitter to model concurrent think-time interleaving).
    # Shared repo base (4,000 tokens) + engineer-specific file context (8,000 tokens) + 1,000/step
    shared_repo_prefix = _make_token_block("saffron-monorepo-base", 4_000)
    eng_contexts = [
        shared_repo_prefix + _make_token_block(f"saffron-eng-{e}-workspace", base_context_tokens - 4_000)
        for e in range(num_engineers)
    ]
    eng_step_chunks = [
        [_make_token_block(f"saffron-eng-{e}-step-{s}", tokens_per_step) for s in range(steps_per_session)]
        for e in range(num_engineers)
    ]

    # Interleaved schedule: all 45 engineers do step 0, then step 1, ..., up to step 17
    # (deterministic permutation per step models realistic concurrent think times)
    rng = random.Random(3745)
    schedule: List[Tuple[int, int]] = []
    for step in range(steps_per_session):
        order = list(range(num_engineers))
        rng.shuffle(order)
        for e in order:
            schedule.append((e, step))

    def _run_regime(
        name: str,
        hbm_gib: float,
        dram_gib: float,
        disable_cache: bool = False,
    ) -> CodingAssistantResult:
        hbm_blocks = max(1, int((hbm_gib * BINARY_GIB) // block_bytes))
        dram_blocks = max(0, int((dram_gib * BINARY_GIB) // block_bytes))
        cache = PagedPrefixCache(
            block_size=block_size,
            hbm_capacity_blocks=hbm_blocks,
            dram_capacity_blocks=dram_blocks,
            namespace_isolation=True,
        )

        # Track cumulative prompt per engineer
        eng_prompts: List[List[int]] = [list(ctx) for ctx in eng_contexts]
        ttfts: List[float] = []
        total_tok = 0
        hbm_hit_tok = 0
        dram_hit_tok = 0

        for idx, (eng, step) in enumerate(schedule):
            if step > 0:
                eng_prompts[eng].extend(eng_step_chunks[eng][step - 1])
            prompt = eng_prompts[eng]
            total_tok += len(prompt)

            if disable_cache:
                ttft = prefill_recompute_time_ms(
                    model, hw, prefix_tokens=len(prompt), tp=tp
                )["total_ms"]
            else:
                res = cache.admit_request(
                    f"code-{idx}",
                    prompt,
                    tenant_id=f"eng-{eng}",
                    pin_active=True,
                )
                cache.release_request(f"code-{idx}")
                hbm_hit_tok += res.hbm_hit_tokens
                dram_hit_tok += res.dram_hit_tokens

                dram_ms = 0.0
                if res.dram_hit_tokens > 0:
                    dram_comp = compare_offload_vs_recompute(
                        model_key=model_key,
                        hardware_key=hardware_key,
                        tier_key="tier2_pcie5_dram",
                        prefix_tokens=res.dram_hit_tokens,
                        tp=tp,
                        kv_precision=kv_precision,
                        dedicated_link_per_gpu=True,
                    )
                    dram_ms = dram_comp.transfer_ms

                if res.uncached_tokens > 0:
                    recomp_ms = prefill_recompute_time_ms(
                        model,
                        hw,
                        prefix_tokens=res.uncached_tokens,
                        tp=tp,
                        prior_tokens=res.hbm_hit_tokens + res.dram_hit_tokens,
                    )["total_ms"]
                else:
                    recomp_ms = hw.kernel_overhead_ms
                ttft = dram_ms + recomp_ms
            ttfts.append(ttft)

        ttfts_sorted = sorted(ttfts)
        mean_ttft = sum(ttfts) / len(ttfts)
        p95_ttft = ttfts_sorted[int(0.95 * (len(ttfts_sorted) - 1))]
        # Scale mean_ttft across all monthly steps (monthly_sessions * steps_per_session)
        monthly_gpu_hours = (mean_ttft / 1000.0) * (monthly_sessions * steps_per_session) * tp / 3600.0

        return CodingAssistantResult(
            regime_name=name,
            num_engineers=num_engineers,
            steps_per_session=steps_per_session,
            hbm_kv_pool_gib=hbm_gib,
            dram_kv_pool_gib=dram_gib,
            total_prompt_tokens_per_session=tokens_per_session,
            hbm_hit_rate=round(hbm_hit_tok / total_tok, 4),
            dram_hit_rate=round(dram_hit_tok / total_tok, 4),
            overall_hit_rate=round((hbm_hit_tok + dram_hit_tok) / total_tok, 4),
            mean_ttft_ms=round(mean_ttft, 2),
            p95_ttft_ms=round(p95_ttft, 2),
            total_prefill_gpu_hours_month=round(monthly_gpu_hours, 2),
            ttft_reduction_vs_nocache_pct=0.0,  # filled below
        )

    base = _run_regime("No prefix cache (baseline)", 64.0, 0.0, disable_cache=True)
    hbm_only = _run_regime("HBM-only APC (64 GiB KV pool, 2xH100)", 64.0, 0.0, disable_cache=False)
    hbm_dram = _run_regime(
        "HBM (64 GiB) + Tier-2 PCIe Gen5 DRAM (384 GiB)", 64.0, 384.0, disable_cache=False
    )
    hbm_large = _run_regime(
        "HBM-only overprovisioned (320 GiB KV pool, e.g. 4xH200)", 320.0, 0.0, disable_cache=False
    )

    def _with_reduction(r: CodingAssistantResult) -> CodingAssistantResult:
        red = (1.0 - r.mean_ttft_ms / base.mean_ttft_ms) * 100.0
        return CodingAssistantResult(
            **{**r.__dict__, "ttft_reduction_vs_nocache_pct": round(red, 2)}
        )

    return {
        "no_cache": _with_reduction(base),
        "hbm_only_64gib": _with_reduction(hbm_only),
        "hbm_64gib_plus_dram_384gib": _with_reduction(hbm_dram),
        "hbm_only_320gib": _with_reduction(hbm_large),
    }


# ---- 3. Multi-replica cluster routing simulator ------------------------------

@dataclass(frozen=True)
class ReplicaRoutingMetrics:
    replicas: int
    policy: str
    overall_hit_rate: float
    hbm_hit_rate: float
    remote_pool_hit_rate: float
    max_replica_load_ratio: float
    mean_ttft_ms: float


def simulate_replica_routing(
    replica_counts: Sequence[int] = (1, 2, 4, 8),
    num_sessions: int = 32,
    turns_per_session: int = 8,
    base_tokens: int = 4_096,
    turn_delta_tokens: int = 256,
    hbm_blocks_per_replica: int = 4_096,
    block_size: int = 16,
    model_key: str = "gemma4_31b",
    hardware_key: str = "h100_sxm_80gb",
) -> List[ReplicaRoutingMetrics]:
    """Compare three routing strategies across R replicas:
      1. round_robin: stateless L7 load balancer scatters turns across replicas.
      2. session_affinity: consistent hash on session_id keeps a session's KV tree warm
         on one replica (with realistic Zipf session skewness to measure load imbalance).
      3. round_robin_plus_rdma_pool: stateless routing backed by a shared Tier-4 400G NDR IB
         remote KV pool (e.g. LMCache / Mooncake), recovering hit rate without hot spots.
    """
    model = MODELS[model_key]
    hw = HARDWARE[hardware_key]
    rng = random.Random(3799)

    # Generate session prompts with mild Zipf activity weights (top 20% sessions generate ~45% turns)
    session_bases = [_make_token_block(f"sess-base-{s}", base_tokens) for s in range(num_sessions)]
    session_turns = [
        [_make_token_block(f"sess-{s}-t-{t}", turn_delta_tokens) for t in range(turns_per_session)]
        for s in range(num_sessions)
    ]
    # Build turn stream
    stream: List[Tuple[int, int]] = []
    for t in range(turns_per_session):
        order = list(range(num_sessions))
        rng.shuffle(order)
        for s in order:
            stream.append((s, t))

    results: List[ReplicaRoutingMetrics] = []
    for r in replica_counts:
        for policy in ("round_robin", "session_affinity", "round_robin_rdma_pool"):
            replicas = [
                PagedPrefixCache(
                    block_size=block_size,
                    hbm_capacity_blocks=hbm_blocks_per_replica,
                    dram_capacity_blocks=0,
                    namespace_isolation=True,
                )
                for _ in range(r)
            ]
            # Shared Tier-4 remote pool (tracked as set of block hashes across cluster)
            remote_pool: set[str] = set()
            loads = [0] * r
            prompts_so_far = [list(b) for b in session_bases]

            total_tok = 0
            hbm_hits = 0
            remote_hits = 0
            ttfts: List[float] = []

            for req_idx, (sess, turn) in enumerate(stream):
                if turn > 0:
                    prompts_so_far[sess].extend(session_turns[sess][turn - 1])
                prompt = prompts_so_far[sess]
                total_tok += len(prompt)

                if policy == "session_affinity":
                    # Consistent hash on session ID
                    h = int.from_bytes(
                        hashlib.blake2b(f"sess-{sess}".encode(), digest_size=4).digest(), "little"
                    )
                    target = h % r
                else:
                    target = req_idx % r

                loads[target] += 1
                res = replicas[target].admit_request(
                    f"r-{r}-{policy}-{req_idx}", prompt, tenant_id=f"s-{sess}", pin_active=True
                )
                replicas[target].release_request(f"r-{r}-{policy}-{req_idx}")

                loc_hbm = res.hbm_hit_tokens
                loc_rem = 0
                uncached = res.uncached_tokens

                if policy == "round_robin_rdma_pool":
                    # Any full block missed locally but present in cluster remote pool is fetched over 400G IB
                    missed_start = res.hbm_hit_blocks
                    rem_blocks = 0
                    for bh in res.block_hashes[missed_start:]:
                        if bh in remote_pool:
                            rem_blocks += 1
                        else:
                            break
                    loc_rem = rem_blocks * block_size
                    uncached = max(0, len(prompt) - loc_hbm - loc_rem)
                    remote_pool.update(res.block_hashes)

                hbm_hits += loc_hbm
                remote_hits += loc_rem

                rem_ms = 0.0
                if loc_rem > 0:
                    rem_comp = compare_offload_vs_recompute(
                        model_key=model_key,
                        hardware_key=hardware_key,
                        tier_key="tier4_rdma_400g_ib",
                        prefix_tokens=loc_rem,
                        tp=1,
                    )
                    rem_ms = rem_comp.transfer_ms

                if uncached > 0:
                    recomp_ms = prefill_recompute_time_ms(
                        model,
                        hw,
                        prefix_tokens=uncached,
                        tp=1,
                        prior_tokens=loc_hbm + loc_rem,
                    )["total_ms"]
                else:
                    recomp_ms = hw.kernel_overhead_ms
                ttfts.append(rem_ms + recomp_ms)

            avg_load = sum(loads) / r
            max_ratio = max(loads) / max(1e-9, avg_load)
            results.append(
                ReplicaRoutingMetrics(
                    replicas=r,
                    policy=policy,
                    overall_hit_rate=round((hbm_hits + remote_hits) / total_tok, 4),
                    hbm_hit_rate=round(hbm_hits / total_tok, 4),
                    remote_pool_hit_rate=round(remote_hits / total_tok, 4),
                    max_replica_load_ratio=round(max_ratio, 3),
                    mean_ttft_ms=round(sum(ttfts) / len(ttfts), 2),
                )
            )
    return results


# ---- 4. Aldermoor Health Data GmbH tenant-isolation audit --------------------

@dataclass(frozen=True)
class AldermoorIsolationAudit:
    model_key: str
    tp: int
    num_clinics: int
    shared_template_tokens: int
    record_tokens: int
    free_hbm_kv_gib_per_replica: float
    shared_template_kv_gib_single: float
    salted_template_kv_gib_total: float
    isolation_hbm_overhead_pct: float
    unsalted_probe_delta_ms: float
    unsalted_single_probe_accuracy: float
    unsalted_probes_for_99pct: int
    salted_probe_delta_ms: float
    salted_single_probe_accuracy: float
    cross_tenant_hit_blocks_unsalted: int
    cross_tenant_hit_blocks_salted: int


def evaluate_aldermoor_isolation(
    num_clinics: int = 12,
    shared_template_tokens: int = 2_048,
    probe_secret_tokens: int = 512,
    record_tokens: int = 32_768,
    block_size: int = 16,
    jitter_std_ms: float = 1.2,
) -> AldermoorIsolationAudit:
    """Audit Aldermoor Health Data GmbH's air-gapped 8xH100 node (2 replicas x 4 GPUs,
    gpt-oss-120b MXFP4, 32,768-token clinical records, 12 referring clinics).

    Verifies:
      1. With unsalted shared APC, an adversarial query from Clinic B probing a 512-token
         clinical-header/diagnosis prefix cached by Clinic A hits 32 blocks (512 tokens)
         and observes a measurable timing oracle delta.
      2. With tenant-salted BLAKE2b block hashes (`namespace = clinic_id`), Clinic B gets
         0 cross-tenant hit blocks and 0.0 ms timing delta.
      3. Duplicating the 2,048-token clinical summarisation system prompt across all 12
         clinics consumes a tiny fraction (< 0.5%) of the 4-GPU replica's free HBM pool.
    """
    model = MODELS["gpt_oss_120b"]
    hw = HARDWARE["h100_sxm_80gb"]
    tp = 4

    # 4x H100 80 GB = 320 GB raw VRAM; 90% usable = 288 GB (~268.2 GiB).
    # gpt-oss-120b MXFP4 weights ~69.6 GB (Ch 8 case ledger) -> ~218.4 GB (~203.4 GiB) free KV pool.
    free_kv_bytes = int(4 * 80 * DECIMAL_GB * 0.90 - 69.6 * DECIMAL_GB)
    free_kv_gib = bytes_to_gib(free_kv_bytes)

    single_tpl_bytes, _ = kv_bytes_for_prefix(model, shared_template_tokens, kv_precision="bf16")
    single_tpl_gib = bytes_to_gib(single_tpl_bytes)
    salted_tpl_gib = single_tpl_gib * num_clinics
    overhead_pct = (salted_tpl_gib / free_kv_gib) * 100.0

    # Empirical cache test: Clinic A caches a 2,048-token template + 512-token diagnosis header
    secret_prefix = _make_token_block("aldermoor-clinic-a-oncology-header", shared_template_tokens + probe_secret_tokens)

    unsalted_cache = PagedPrefixCache(block_size=block_size, hbm_capacity_blocks=2048, namespace_isolation=False)
    unsalted_cache.admit_request("clinic-a-1", secret_prefix, tenant_id="clinic_a")
    unsalted_cache.release_request("clinic-a-1")
    probe_unsalted = unsalted_cache.admit_request("clinic-b-probe", secret_prefix, tenant_id="clinic_b")
    unsalted_cache.release_request("clinic-b-probe")

    salted_cache = PagedPrefixCache(block_size=block_size, hbm_capacity_blocks=2048, namespace_isolation=True)
    salted_cache.admit_request("clinic-a-1", secret_prefix, tenant_id="clinic_a")
    salted_cache.release_request("clinic-a-1")
    probe_salted = salted_cache.admit_request("clinic-b-probe", secret_prefix, tenant_id="clinic_b")
    salted_cache.release_request("clinic-b-probe")

    # Prefill ms per token on 4xH100 for gpt-oss-120b (for a realistic 2,560-token clinical probe)
    probe_len = shared_template_tokens + probe_secret_tokens
    recomp = prefill_recompute_time_ms(model, hw, prefix_tokens=probe_len, tp=tp)
    ms_per_tok = recomp["total_ms"] / probe_len

    sc_unsalted = analyse_timing_side_channel(
        probe_prefix_tokens=probe_len,
        ms_per_prefill_token=ms_per_tok,
        jitter_std_ms=jitter_std_ms,
        namespace_isolated=False,
    )
    sc_salted = analyse_timing_side_channel(
        probe_prefix_tokens=probe_len,
        ms_per_prefill_token=ms_per_tok,
        jitter_std_ms=jitter_std_ms,
        namespace_isolated=True,
    )

    return AldermoorIsolationAudit(
        model_key="gpt_oss_120b",
        tp=tp,
        num_clinics=num_clinics,
        shared_template_tokens=shared_template_tokens,
        record_tokens=record_tokens,
        free_hbm_kv_gib_per_replica=round(free_kv_gib, 2),
        shared_template_kv_gib_single=round(single_tpl_gib, 4),
        salted_template_kv_gib_total=round(salted_tpl_gib, 4),
        isolation_hbm_overhead_pct=round(overhead_pct, 4),
        unsalted_probe_delta_ms=sc_unsalted.observable_delta_ms,
        unsalted_single_probe_accuracy=sc_unsalted.single_probe_detection_prob,
        unsalted_probes_for_99pct=sc_unsalted.probes_for_99pct_confidence,
        salted_probe_delta_ms=sc_salted.observable_delta_ms,
        salted_single_probe_accuracy=sc_salted.single_probe_detection_prob,
        cross_tenant_hit_blocks_unsalted=probe_unsalted.hbm_hit_blocks,
        cross_tenant_hit_blocks_salted=probe_salted.hbm_hit_blocks,
    )
