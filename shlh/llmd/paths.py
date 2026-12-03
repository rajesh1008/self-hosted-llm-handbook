"""Quantitative evaluator and adoption recommender for llm-d well-lit paths.

Integrates Frameworks 5 (workload/SLO sizing), 10 (disaggregation & parallelism
economics), and 12 (operational complexity & SRE capacity gate) for Kubernetes-native
distributed LLM serving with vLLM, Gateway API Inference Extension (EPP), NIXL,
and LeaderWorkerSet (LWS).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple


BYTES_PER_MIB = 1024 ** 2
BYTES_PER_GIB = 1024 ** 3
BYTES_PER_MB_DEC = 10 ** 6
BYTES_PER_GB_DEC = 10 ** 9


@dataclass(frozen=True)
class ModelArchitecture:
    """Model memory, KV-cache, and MoE topology parameters."""

    name: str
    total_params_b: float
    active_params_b: float
    weights_gb_dec: float
    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype_bytes: int = 2  # 2 = BF16/FP16, 1 = FP8
    is_moe: bool = False
    num_routed_experts: int = 1
    top_k_experts: int = 1
    hidden_size: int = 5120
    # Optional override for hybrid sliding-window or MLA compressed KV models
    kv_bytes_per_token_override: Optional[int] = None
    kv_fixed_overhead_bytes: int = 0
    prefill_tok_s_per_gpu: float = 12000.0
    decode_tok_s_per_gpu_at_batch1: float = 75.0
    max_decode_batch_tok_s_per_gpu: float = 2800.0
    min_gpus_per_replica: int = 1

    def kv_bytes_per_token(self) -> int:
        if self.kv_bytes_per_token_override is not None:
            return self.kv_bytes_per_token_override
        return compute_kv_bytes_per_token(
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            kv_dtype_bytes=self.kv_dtype_bytes,
        )


@dataclass(frozen=True)
class ClusterFabric:
    """Kubernetes GPU cluster topology, interconnect fabric, and ops capacity."""

    name: str
    total_gpus: int
    gpus_per_node: int
    gpu_hbm_gib: float = 74.5  # 80 GB decimal H100 = 74.506 GiB
    interconnect_gbps: float = 25.0  # Line rate in decimal Gbps (10^9 bits/s)
    rdma_enabled: bool = False
    nvlink_intra_node: bool = True
    fabric_efficiency: float = 0.70  # Effective payload fraction of line rate
    sidecar_coord_ms: float = 2.5
    nixl_meta_ms: float = 1.2
    node_availability: float = 0.995  # Monthly per-node availability for LWS blast-radius
    platform_fte_available: float = 1.0
    air_gapped: bool = False
    osi_only: bool = False

    @property
    def num_nodes(self) -> int:
        if self.gpus_per_node <= 0:
            raise ValueError("gpus_per_node must be positive")
        return math.ceil(self.total_gpus / self.gpus_per_node)

    @property
    def effective_bandwidth_gb_s(self) -> float:
        """Effective payload throughput in decimal GB/s (10^9 bytes/s)."""
        raw_gb_s = self.interconnect_gbps / 8.0
        return raw_gb_s * self.fabric_efficiency

    @property
    def effective_bandwidth_gib_s(self) -> float:
        """Effective payload throughput in binary GiB/s (2^30 bytes/s)."""
        return self.effective_bandwidth_gb_s * (BYTES_PER_GB_DEC / BYTES_PER_GIB)


@dataclass(frozen=True)
class WorkloadProfile:
    """Aggregated serving workload profile and SLO contract."""

    name: str
    mean_prompt_tokens: int
    p95_prompt_tokens: int
    mean_output_tokens: int
    shared_prefix_fraction: float  # 0.0..0.95 shareable prefix across requests
    num_active_loras: int = 0
    num_tenants: int = 1
    arrival_rps: float = 4.0
    ttft_slo_ms: float = 1000.0
    itl_slo_ms: float = 50.0
    interactive_strict_itl: bool = True
    burst_multiplier: float = 1.5
    requires_ha_redundancy: bool = True


@dataclass(frozen=True)
class PathEvaluation:
    """Quantitative metrics for a single deployment architecture option."""

    path_id: str
    label: str
    feasible: bool
    blockers: Tuple[str, ...]
    estimated_ttft_p95_ms: float
    estimated_itl_p99_ms: float
    nixl_handoff_p95_ms: float
    goodput_rps_per_gpu: float
    goodput_gain_vs_baseline_pct: float
    ops_fte_required: float
    prefill_gpus: int
    decode_gpus: int
    gang_availability: float
    notes: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class AdoptionDecision:
    """Final benchmark-driven recommendation across llm-d well-lit paths."""

    recommended_path: str
    rationale: Tuple[str, ...]
    evaluations: Dict[str, PathEvaluation]
    next_revisit_triggers: Tuple[str, ...]


# Canonical reference models aligned with the Handbook's Case Ledger & Chapter 19.5
WIDE_EP_DEFAULT_MODELS: Dict[str, ModelArchitecture] = {
    "saffron_32b_bf16kv": ModelArchitecture(
        name="32B-GQA-FP8 (BF16 KV)",
        total_params_b=32.0,
        active_params_b=32.0,
        weights_gb_dec=32.5,
        num_layers=64,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=2,
        is_moe=False,
        hidden_size=5120,
        prefill_tok_s_per_gpu=14000.0,
        decode_tok_s_per_gpu_at_batch1=82.0,
        max_decode_batch_tok_s_per_gpu=3200.0,
        min_gpus_per_replica=1,
    ),
    "saffron_32b_fp8kv": ModelArchitecture(
        name="32B-GQA-FP8 (FP8 KV)",
        total_params_b=32.0,
        active_params_b=32.0,
        weights_gb_dec=32.5,
        num_layers=64,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=1,
        is_moe=False,
        hidden_size=5120,
        prefill_tok_s_per_gpu=14000.0,
        decode_tok_s_per_gpu_at_batch1=85.0,
        max_decode_batch_tok_s_per_gpu=3600.0,
        min_gpus_per_replica=1,
    ),
    "gpt_oss_120b_mxfp4": ModelArchitecture(
        name="gpt-oss-120B (MXFP4, Aldermoor)",
        total_params_b=120.0,
        active_params_b=24.0,
        weights_gb_dec=69.6,
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=2,
        is_moe=True,
        num_routed_experts=32,
        top_k_experts=4,
        hidden_size=5120,
        # Chapter 8 exact case figure: 1.213 GB for 32,768 tokens => 37,018 B/token
        kv_bytes_per_token_override=37018,
        prefill_tok_s_per_gpu=18000.0,
        decode_tok_s_per_gpu_at_batch1=95.0,
        max_decode_batch_tok_s_per_gpu=3400.0,
        min_gpus_per_replica=4,  # Aldermoor change-board rule: 2 replicas x 4 GPUs
    ),
    "frontier_moe_671b_fp8": ModelArchitecture(
        name="671B-A37B Sparse MoE (FP8, MLA)",
        total_params_b=671.0,
        active_params_b=37.0,
        weights_gb_dec=671.0,
        num_layers=61,
        num_kv_heads=1,
        head_dim=576,
        kv_dtype_bytes=2,
        is_moe=True,
        num_routed_experts=256,
        top_k_experts=8,
        hidden_size=7168,
        # Compressed MLA KV cache: 61 layers * 576 * 2 bytes = 70,272 B/token
        kv_bytes_per_token_override=70272,
        prefill_tok_s_per_gpu=9500.0,
        decode_tok_s_per_gpu_at_batch1=55.0,
        max_decode_batch_tok_s_per_gpu=2100.0,
        min_gpus_per_replica=16,
    ),
}


def compute_kv_bytes_per_token(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
) -> int:
    """Exact per-token KV cache footprint in bytes: 2 * L * n_kv * d_head * s."""
    if min(num_layers, num_kv_heads, head_dim, kv_dtype_bytes) <= 0:
        raise ValueError("All KV dimension parameters must be positive integers")
    return 2 * num_layers * num_kv_heads * head_dim * kv_dtype_bytes


def compute_kv_payload(
    model: ModelArchitecture,
    prompt_tokens: int,
    cached_prefix_tokens: int = 0,
) -> Dict[str, float]:
    """Compute uncached KV transfer payload in bytes, MiB, GiB, and decimal GB."""
    if prompt_tokens < 0 or cached_prefix_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    tx_tokens = max(0, prompt_tokens - cached_prefix_tokens)
    b_per_tok = model.kv_bytes_per_token()
    total_bytes = tx_tokens * b_per_tok + (model.kv_fixed_overhead_bytes if tx_tokens > 0 else 0)
    return {
        "tx_tokens": float(tx_tokens),
        "bytes_per_token": float(b_per_tok),
        "total_bytes": float(total_bytes),
        "mib": total_bytes / BYTES_PER_MIB,
        "gib": total_bytes / BYTES_PER_GIB,
        "gb_dec": total_bytes / BYTES_PER_GB_DEC,
    }


def compute_nixl_handoff_ms(
    model: ModelArchitecture,
    fabric: ClusterFabric,
    prompt_tokens: int,
    cached_prefix_tokens: int = 0,
) -> Dict[str, float]:
    """Derive P->D NIXL handoff latency in milliseconds.

    T_handoff = t_coord + t_nixl_meta + (V_kv_bytes / B_eff_bytes_per_s) * 1000.
    """
    if fabric.interconnect_gbps <= 0 or fabric.fabric_efficiency <= 0:
        raise ValueError("Fabric interconnect bandwidth and efficiency must be positive")
    payload = compute_kv_payload(model, prompt_tokens, cached_prefix_tokens)
    b_eff_bytes_s = fabric.effective_bandwidth_gb_s * BYTES_PER_GB_DEC
    wire_ms = (payload["total_bytes"] / b_eff_bytes_s) * 1000.0
    # TCP without RDMA incurs extra kernel copy / socket serialisation overhead
    protocol_overhead_ms = 0.0 if fabric.rdma_enabled else 6.0 + 0.04 * wire_ms
    total_ms = fabric.sidecar_coord_ms + fabric.nixl_meta_ms + wire_ms + protocol_overhead_ms
    return {
        "tx_tokens": payload["tx_tokens"],
        "kv_gib": payload["gib"],
        "kv_gb_dec": payload["gb_dec"],
        "effective_gb_s": fabric.effective_bandwidth_gb_s,
        "effective_gib_s": fabric.effective_bandwidth_gib_s,
        "wire_ms": wire_ms,
        "protocol_overhead_ms": protocol_overhead_ms,
        "fixed_coord_ms": fabric.sidecar_coord_ms + fabric.nixl_meta_ms,
        "total_handoff_ms": total_ms,
    }


def compute_wide_ep_metrics(
    model: ModelArchitecture,
    fabric: ClusterFabric,
    ep_gpus: int,
    batch_tokens: int = 256,
    eplb_enabled: bool = True,
    raw_skew_alpha: float = 2.4,
    activation_bytes_dispatch: int = 1,
    activation_bytes_combine: int = 2,
) -> Dict[str, float]:
    """Compute Wide-EP MoE inter-node all-to-all volume, straggler skew, and gang availability."""
    if ep_gpus <= 0 or batch_tokens <= 0:
        raise ValueError("ep_gpus and batch_tokens must be positive")
    if not model.is_moe or model.num_routed_experts < 2:
        raise ValueError("Wide-EP metrics require a sparse MoE model with >= 2 routed experts")

    nodes_in_gang = max(1, math.ceil(ep_gpus / fabric.gpus_per_node))
    inter_node_frac = 0.0 if nodes_in_gang == 1 else (1.0 - 1.0 / nodes_in_gang)
    # Per-layer bytes per token leaving a node during dispatch (FP8) + combine (BF16)
    bytes_per_tok_layer = (
        model.top_k_experts
        * model.hidden_size
        * (activation_bytes_dispatch + activation_bytes_combine)
        * inter_node_frac
    )
    total_layer_bytes = batch_tokens * bytes_per_tok_layer
    all_layers_mb_dec = (total_layer_bytes * model.num_layers) / BYTES_PER_MB_DEC
    b_eff_bytes_s = fabric.effective_bandwidth_gb_s * BYTES_PER_GB_DEC
    # Effective skew reduced by Expert Parallel Load Balancing (EPLB) hot-expert replication
    effective_skew = 1.0 + (raw_skew_alpha - 1.0) * (0.22 if eplb_enabled else 1.0)
    # Per-step (across all layers) raw comm time, assuming 55% overlap via DeepEP dual-batch
    overlap_factor = 0.45 if fabric.rdma_enabled else 0.85
    exposed_comm_ms_per_step = (
        (total_layer_bytes * model.num_layers * effective_skew / b_eff_bytes_s)
        * 1000.0
        * overlap_factor
    )
    gang_availability = fabric.node_availability ** nodes_in_gang
    experts_per_gpu = model.num_routed_experts / ep_gpus
    return {
        "ep_gpus": float(ep_gpus),
        "nodes_in_gang": float(nodes_in_gang),
        "experts_per_gpu": experts_per_gpu,
        "inter_node_fraction": inter_node_frac,
        "bytes_per_tok_per_layer": bytes_per_tok_layer,
        "step_comm_mb_dec": all_layers_mb_dec,
        "effective_skew_alpha": effective_skew,
        "exposed_comm_ms_per_step": exposed_comm_ms_per_step,
        "gang_availability": gang_availability,
    }


def _optimal_pd_split(
    model: ModelArchitecture,
    workload: WorkloadProfile,
    total_gpus: int,
) -> Tuple[int, int]:
    """Choose integer (prefill_gpus, decode_gpus) maximising balanced token goodput."""
    unit = model.min_gpus_per_replica
    replicas = total_gpus // unit
    if replicas < 2:
        return (0, 0)
    # Effective uncached prefill tokens per request
    eff_prefill_toks = max(128.0, workload.mean_prompt_tokens * (1.0 - 0.55 * workload.shared_prefix_fraction))
    eff_decode_toks = max(32.0, float(workload.mean_output_tokens))

    prefill_gpu_s_per_req = eff_prefill_toks / (model.prefill_tok_s_per_gpu * unit)
    # Decode throughput per replica scaled realistically to ~65% of max batch ceiling at SLO
    decode_gpu_s_per_req = eff_decode_toks / (0.65 * model.max_decode_batch_tok_s_per_gpu * unit)

    best_split = (unit, (replicas - 1) * unit)
    best_rps = -1.0
    for p_rep in range(1, replicas):
        d_rep = replicas - p_rep
        p_cap = p_rep / prefill_gpu_s_per_req
        d_cap = d_rep / decode_gpu_s_per_req
        rps = min(p_cap, d_cap)
        if rps > best_rps:
            best_rps = rps
            best_split = (p_rep * unit, d_rep * unit)
    return best_split


def evaluate_all_paths(
    model: ModelArchitecture,
    fabric: ClusterFabric,
    workload: WorkloadProfile,
) -> Dict[str, PathEvaluation]:
    """Evaluate Single vLLM, Path 1 (IIS), Path 2 (P/D), and Path 3 (Wide-EP)."""
    if fabric.total_gpus <= 0:
        raise ValueError("Cluster must have at least 1 GPU")

    unit = model.min_gpus_per_replica
    num_replicas = fabric.total_gpus // unit

    # --- 0. Baseline: Plain vLLM Deployment + standard Kubernetes Service (round-robin) ---
    base_blockers: List[str] = []
    if num_replicas < 1:
        base_blockers.append(
            f"Model requires {unit} GPUs/replica; cluster has {fabric.total_gpus} GPUs."
        )
    if workload.requires_ha_redundancy and num_replicas < 2:
        base_blockers.append("Single replica provides no failover redundancy.")

    eff_replicas = max(1, num_replicas)
    # Round-robin scatters prefixes across N replicas: effective cache hit degrades ~ h / N
    rr_hit = workload.shared_prefix_fraction / eff_replicas
    rr_uncached_p95 = workload.p95_prompt_tokens * (1.0 - rr_hit)
    base_prefill_ms = (rr_uncached_p95 / (model.prefill_tok_s_per_gpu * unit)) * 1000.0
    # Queueing & chunked-prefill decode interference
    base_queue_ms = 35.0 + (25.0 * workload.num_active_loras / eff_replicas)
    base_ttft_p95 = base_prefill_ms + base_queue_ms
    # Under co-located chunked prefill, long prompts inject ITL jitter proportional to prompt length
    coloc_itl_base = 1000.0 / model.decode_tok_s_per_gpu_at_batch1
    coloc_prefill_interference_ms = (
        0.0042 * workload.p95_prompt_tokens * (1.0 - rr_hit) * (1.0 + 0.15 * workload.burst_multiplier)
    )
    base_itl_p99 = coloc_itl_base * 1.45 + coloc_prefill_interference_ms

    # Compute baseline RPS per GPU (penalised if SLO breached)
    req_gpu_s_base = (
        (workload.mean_prompt_tokens * (1.0 - rr_hit)) / (model.prefill_tok_s_per_gpu * unit)
        + workload.mean_output_tokens / (0.55 * model.max_decode_batch_tok_s_per_gpu * unit)
    )
    raw_rps_per_gpu_base = (1.0 / req_gpu_s_base) / unit
    slo_penalty_base = 1.0
    if base_ttft_p95 > workload.ttft_slo_ms:
        slo_penalty_base *= workload.ttft_slo_ms / base_ttft_p95
    if workload.interactive_strict_itl and base_itl_p99 > workload.itl_slo_ms:
        slo_penalty_base *= (workload.itl_slo_ms / base_itl_p99) ** 1.15
    base_goodput = raw_rps_per_gpu_base * min(1.0, slo_penalty_base)

    eval_single = PathEvaluation(
        path_id="SINGLE_VLLM",
        label="Baseline: Plain vLLM Deployment + Kubernetes Service",
        feasible=len(base_blockers) == 0,
        blockers=tuple(base_blockers),
        estimated_ttft_p95_ms=round(base_ttft_p95, 2),
        estimated_itl_p99_ms=round(base_itl_p99, 2),
        nixl_handoff_p95_ms=0.0,
        goodput_rps_per_gpu=round(base_goodput, 3),
        goodput_gain_vs_baseline_pct=0.0,
        ops_fte_required=0.25,
        prefill_gpus=fabric.total_gpus,
        decode_gpus=fabric.total_gpus,
        gang_availability=round(fabric.node_availability, 5),
        notes=(
            f"Round-robin scatters prefixes across {eff_replicas} replica(s); effective hit rate ~{rr_hit:.2%}.",
        ),
    )

    # --- 1. Path 1: Intelligent Inference Scheduling (EPP + KV-event cache-aware + LoRA + Flow Control) ---
    p1_blockers: List[str] = list(base_blockers)
    if num_replicas < 2:
        p1_blockers.append("Path 1 requires >= 2 serving replicas for EPP routing to add value.")
    if fabric.platform_fte_available < 0.40:
        p1_blockers.append(
            f"Insufficient platform capacity ({fabric.platform_fte_available:.2f} FTE < 0.40 FTE required)."
        )

    # EPP KV-event indexer preserves ~88% of shareable prefix across replicated pods without hot-spotting
    epp_hit = min(0.95, workload.shared_prefix_fraction * 0.88)
    epp_uncached_p95 = workload.p95_prompt_tokens * (1.0 - epp_hit)
    p1_prefill_ms = (epp_uncached_p95 / (model.prefill_tok_s_per_gpu * unit)) * 1000.0
    p1_queue_ms = 18.0 + 4.5  # EPP ext-proc (~2.5 ms) + balanced queue + LoRA affinity
    p1_ttft_p95 = p1_prefill_ms + p1_queue_ms
    # Reduced uncached prefill volume lowers chunked-prefill decode interference, though not to zero
    p1_interference_ms = 0.0036 * epp_uncached_p95 * (1.0 + 0.08 * workload.burst_multiplier)
    p1_itl_p99 = coloc_itl_base * 1.35 + p1_interference_ms

    req_gpu_s_p1 = (
        (workload.mean_prompt_tokens * (1.0 - epp_hit)) / (model.prefill_tok_s_per_gpu * unit)
        + workload.mean_output_tokens / (0.62 * model.max_decode_batch_tok_s_per_gpu * unit)
    )
    raw_rps_per_gpu_p1 = (1.0 / req_gpu_s_p1) / unit
    slo_penalty_p1 = 1.0
    if p1_ttft_p95 > workload.ttft_slo_ms:
        slo_penalty_p1 *= workload.ttft_slo_ms / p1_ttft_p95
    if workload.interactive_strict_itl and p1_itl_p99 > workload.itl_slo_ms:
        slo_penalty_p1 *= (workload.itl_slo_ms / p1_itl_p99) ** 1.15
    p1_goodput = raw_rps_per_gpu_p1 * min(1.0, slo_penalty_p1)
    p1_gain = ((p1_goodput - base_goodput) / max(base_goodput, 1e-6)) * 100.0

    eval_p1 = PathEvaluation(
        path_id="PATH_1_INTELLIGENT_SCHEDULING",
        label="Well-Lit Path 1: Intelligent Inference Scheduling (EPP + KV-Cache + LoRA)",
        feasible=len(p1_blockers) == 0,
        blockers=tuple(p1_blockers),
        estimated_ttft_p95_ms=round(p1_ttft_p95, 2),
        estimated_itl_p99_ms=round(p1_itl_p99, 2),
        nixl_handoff_p95_ms=0.0,
        goodput_rps_per_gpu=round(p1_goodput, 3),
        goodput_gain_vs_baseline_pct=round(p1_gain, 1),
        ops_fte_required=0.40,
        prefill_gpus=fabric.total_gpus,
        decode_gpus=fabric.total_gpus,
        gang_availability=round(fabric.node_availability, 5),
        notes=(
            f"EPP KV-event routing retains ~{epp_hit:.2%} prefix reuse across {eff_replicas} replicas.",
            "No RDMA fabric or P/D sidecar required; runs over standard Kubernetes Ethernet.",
        ),
    )

    # --- 2. Path 2: Prefill/Decode (P/D) Disaggregation on Kubernetes via NIXL ---
    p2_blockers: List[str] = []
    p_gpus, d_gpus = _optimal_pd_split(model, workload, fabric.total_gpus)
    p_reps = p_gpus // unit if unit > 0 else 0
    d_reps = d_gpus // unit if unit > 0 else 0

    if fabric.total_gpus < max(8, 2 * unit):
        p2_blockers.append(
            f"Cluster has {fabric.total_gpus} GPUs (< {max(8, 2 * unit)} GPU minimum for viable P/D pool sizing)."
        )
    if workload.requires_ha_redundancy and (p_reps < 2 or d_reps < 2):
        p2_blockers.append(
            f"P/D split ({p_reps}P + {d_reps}D replicas) lacks >= 2 replicas per pool for HA failover."
        )
    if fabric.platform_fte_available < 1.0:
        p2_blockers.append(
            f"Path 2 requires >= 1.0 platform FTE (available: {fabric.platform_fte_available:.2f} FTE)."
        )

    # NIXL transfers the KV blocks of the prompt not already resident on decode pod
    pd_decode_hit = min(0.75, workload.shared_prefix_fraction * 0.55)
    handoff = compute_nixl_handoff_ms(
        model=model,
        fabric=fabric,
        prompt_tokens=workload.p95_prompt_tokens,
        cached_prefix_tokens=int(workload.p95_prompt_tokens * pd_decode_hit),
    )
    nixl_p95_ms = handoff["total_handoff_ms"]
    if not fabric.rdma_enabled or fabric.interconnect_gbps < 100.0:
        if nixl_p95_ms > 0.25 * workload.ttft_slo_ms:
            p2_blockers.append(
                f"NIXL handoff ({nixl_p95_ms:.1f} ms) exceeds 25% of TTFT SLO ({workload.ttft_slo_ms:.0f} ms) on {fabric.interconnect_gbps:.0f} Gbps fabric."
            )

    pd_prefill_uncached_p95 = workload.p95_prompt_tokens * (1.0 - min(0.85, workload.shared_prefix_fraction * 0.78))
    p2_prefill_ms = (pd_prefill_uncached_p95 / (model.prefill_tok_s_per_gpu * unit)) * 1000.0
    p2_ttft_p95 = p2_prefill_ms + nixl_p95_ms + 14.0
    # Dedicated Decode pool eliminates prefill-induced ITL stalls!
    p2_itl_p99 = coloc_itl_base * 1.28 + 2.5

    if p_reps >= 1 and d_reps >= 1:
        eff_prefill_mean = workload.mean_prompt_tokens * (1.0 - min(0.85, workload.shared_prefix_fraction * 0.78))
        p_cap_rps = p_reps / (eff_prefill_mean / (model.prefill_tok_s_per_gpu * unit))
        # Decode pool runs at higher batch efficiency (~78%) without prefill interruption
        d_cap_rps = d_reps / (workload.mean_output_tokens / (0.78 * model.max_decode_batch_tok_s_per_gpu * unit))
        # Account for ~3% sidecar/NIXL memory+control overhead
        raw_rps_per_gpu_p2 = (min(p_cap_rps, d_cap_rps) * 0.97) / fabric.total_gpus
    else:
        raw_rps_per_gpu_p2 = 0.0

    slo_penalty_p2 = 1.0
    if p2_ttft_p95 > workload.ttft_slo_ms:
        slo_penalty_p2 *= workload.ttft_slo_ms / p2_ttft_p95
    if workload.interactive_strict_itl and p2_itl_p99 > workload.itl_slo_ms:
        slo_penalty_p2 *= (workload.itl_slo_ms / p2_itl_p99) ** 1.15
    p2_goodput = raw_rps_per_gpu_p2 * min(1.0, slo_penalty_p2)
    p2_gain = ((p2_goodput - base_goodput) / max(base_goodput, 1e-6)) * 100.0

    eval_p2 = PathEvaluation(
        path_id="PATH_2_PD_DISAGGREGATION",
        label="Well-Lit Path 2: Prefill/Decode (P/D) Disaggregation via NIXL",
        feasible=len(p2_blockers) == 0,
        blockers=tuple(p2_blockers),
        estimated_ttft_p95_ms=round(p2_ttft_p95, 2),
        estimated_itl_p99_ms=round(p2_itl_p99, 2),
        nixl_handoff_p95_ms=round(nixl_p95_ms, 2),
        goodput_rps_per_gpu=round(p2_goodput, 3),
        goodput_gain_vs_baseline_pct=round(p2_gain, 1),
        ops_fte_required=1.0,
        prefill_gpus=p_gpus,
        decode_gpus=d_gpus,
        gang_availability=round(fabric.node_availability, 5),
        notes=(
            f"Optimal pool split: {p_gpus}P + {d_gpus}D GPUs ({p_reps}P + {d_reps}D replicas).",
            f"NIXL p95 KV handoff: {nixl_p95_ms:.1f} ms for {handoff['kv_gib']:.2f} GiB ({handoff['kv_gb_dec']:.2f} GB).",
        ),
    )

    # --- 3. Path 3: Wide Expert-Parallelism (Wide-EP) MoE Serving via LWS + DeepEP ---
    p3_blockers: List[str] = []
    if not model.is_moe or model.num_routed_experts < 32:
        p3_blockers.append("Wide-EP applies only to large sparse MoE models (>= 32 routed experts).")
    if fabric.total_gpus < 16 or fabric.num_nodes < 2:
        p3_blockers.append(
            f"Wide-EP requires multi-node gang >= 16 GPUs across >= 2 nodes (cluster: {fabric.total_gpus} GPUs, {fabric.num_nodes} node(s))."
        )
    if not fabric.rdma_enabled or fabric.interconnect_gbps < 200.0:
        p3_blockers.append(
            f"Wide-EP DeepEP all-to-all requires >= 200 Gbps RDMA/IB fabric (found {fabric.interconnect_gbps:.0f} Gbps, rdma={fabric.rdma_enabled})."
        )
    if fabric.platform_fte_available < 2.0:
        p3_blockers.append(
            f"Wide-EP LWS multi-node operations require >= 2.0 platform FTE (available: {fabric.platform_fte_available:.2f} FTE)."
        )

    if model.is_moe and model.num_routed_experts >= 2:
        ep_gpus = max(16, min(fabric.total_gpus, 32))
        ep_m = compute_wide_ep_metrics(model, fabric, ep_gpus=ep_gpus, eplb_enabled=True)
        p3_itl_p99 = coloc_itl_base * 1.15 + ep_m["exposed_comm_ms_per_step"]
        p3_ttft_p95 = (
            (workload.p95_prompt_tokens * (1.0 - epp_hit) / (model.prefill_tok_s_per_gpu * max(1, ep_gpus / 4)))
            * 1000.0
            + 30.0
        )
        p3_gang_avail = ep_m["gang_availability"]
        # Wide-EP unlocks DP-attention batch scaling for frontier MoEs
        p3_goodput = (
            (1.0 / (workload.mean_output_tokens / (0.82 * model.max_decode_batch_tok_s_per_gpu)))
            * (1.0 if p3_itl_p99 <= workload.itl_slo_ms else workload.itl_slo_ms / p3_itl_p99)
        )
    else:
        p3_itl_p99 = 0.0
        p3_ttft_p95 = 0.0
        p3_gang_avail = fabric.node_availability ** max(2, fabric.num_nodes)
        p3_goodput = 0.0

    p3_gain = ((p3_goodput - base_goodput) / max(base_goodput, 1e-6)) * 100.0 if base_goodput > 0 else 0.0

    eval_p3 = PathEvaluation(
        path_id="PATH_3_WIDE_EP_MOE",
        label="Well-Lit Path 3: Wide Expert-Parallelism (Wide-EP) via LWS + DeepEP",
        feasible=len(p3_blockers) == 0,
        blockers=tuple(p3_blockers),
        estimated_ttft_p95_ms=round(p3_ttft_p95, 2),
        estimated_itl_p99_ms=round(p3_itl_p99, 2),
        nixl_handoff_p95_ms=0.0,
        goodput_rps_per_gpu=round(p3_goodput, 3),
        goodput_gain_vs_baseline_pct=round(p3_gain, 1),
        ops_fte_required=2.0,
        prefill_gpus=fabric.total_gpus,
        decode_gpus=fabric.total_gpus,
        gang_availability=round(p3_gang_avail, 5),
        notes=(
            "Uses LeaderWorkerSet (LWS) gang scheduling, DP-attention + EP-FFN, DeepEP, and EPLB.",
        ),
    )

    return {
        "SINGLE_VLLM": eval_single,
        "PATH_1_INTELLIGENT_SCHEDULING": eval_p1,
        "PATH_2_PD_DISAGGREGATION": eval_p2,
        "PATH_3_WIDE_EP_MOE": eval_p3,
    }


def recommend_well_lit_path(
    model: ModelArchitecture,
    fabric: ClusterFabric,
    workload: WorkloadProfile,
    min_pd_goodput_gain_pct: float = 15.0,
) -> AdoptionDecision:
    """Apply the benchmark-driven adoption gate across all llm-d well-lit paths.

    Operational complexity must be earned:
    - Path 3 (Wide-EP) is chosen only when the model requires multi-node MoE EP (>=16 GPUs)
      and the fabric + FTE gates pass.
    - Path 2 (P/D Disaggregation) is chosen over Path 1 only when Path 2 is feasible AND
      (either Path 1 breaches ITL SLO due to long-context prefill stalls, or Path 2 improves
      goodput/GPU over Path 1 by at least `min_pd_goodput_gain_pct`).
    - Path 1 (Intelligent Inference Scheduling) is chosen over Single vLLM when >= 2 replicas
      exist and shared prefixes, multi-LoRA, or multi-tenant flow control yield >= 10% gain
      or multi-tenant fairness protection.
    """
    evals = evaluate_all_paths(model, fabric, workload)
    e0 = evals["SINGLE_VLLM"]
    e1 = evals["PATH_1_INTELLIGENT_SCHEDULING"]
    e2 = evals["PATH_2_PD_DISAGGREGATION"]
    e3 = evals["PATH_3_WIDE_EP_MOE"]

    rationale: List[str] = []
    triggers: List[str] = []

    # Case A: Frontier sparse MoE exceeding single-node capacity -> Path 3
    if model.min_gpus_per_replica > fabric.gpus_per_node:
        if e3.feasible:
            rationale.append(
                f"Model {model.name} requires {model.min_gpus_per_replica} GPUs/replica (> {fabric.gpus_per_node} GPUs/node); Wide-EP via LWS + DeepEP passes fabric and FTE gates."
            )
            triggers.append("Revisit P/D + Wide-EP hybrid composition if prefill spikes breach interactive ITL.")
            return AdoptionDecision("PATH_3_WIDE_EP_MOE", tuple(rationale), evals, tuple(triggers))
        rationale.append(
            f"Model {model.name} exceeds single-node capacity, but Wide-EP is blocked: {'; '.join(e3.blockers)}"
        )
        triggers.append("Provision >= 2 nodes with >= 200 Gbps RDMA and >= 2.0 platform FTE before adopting Wide-EP.")
        return AdoptionDecision("BLOCKED_INSUFFICIENT_CLUSTER", tuple(rationale), evals, tuple(triggers))

    # Case B: Evaluate Path 2 (P/D Disaggregation) against Path 1
    p2_vs_p1_gain = (
        ((e2.goodput_rps_per_gpu - e1.goodput_rps_per_gpu) / max(e1.goodput_rps_per_gpu, 1e-6)) * 100.0
        if e1.goodput_rps_per_gpu > 0
        else 0.0
    )
    p1_breaches_itl = workload.interactive_strict_itl and (e1.estimated_itl_p99_ms > workload.itl_slo_ms)
    p2_fixes_itl = e2.estimated_itl_p99_ms <= workload.itl_slo_ms

    if e2.feasible and (
        (p1_breaches_itl and p2_fixes_itl) or (p2_vs_p1_gain >= min_pd_goodput_gain_pct)
    ):
        rationale.append(
            f"Path 2 (P/D Disaggregation) earns its operational complexity: ITL p99 drops from {e1.estimated_itl_p99_ms:.1f} ms (Path 1) to {e2.estimated_itl_p99_ms:.1f} ms (SLO {workload.itl_slo_ms:.0f} ms)."
        )
        rationale.append(
            f"Goodput/GPU rises by {p2_vs_p1_gain:.1f}% over Path 1 ({e1.goodput_rps_per_gpu:.3f} -> {e2.goodput_rps_per_gpu:.3f} req/s/GPU) with NIXL handoff {e2.nixl_handoff_p95_ms:.1f} ms."
        )
        triggers.append("Autoscale P and D pools independently if mean prompt/output token ratio shifts by > 30%.")
        triggers.append("Re-benchmark KV FP8 quantisation if prompt p95 exceeds 32,768 tokens.")
        return AdoptionDecision("PATH_2_PD_DISAGGREGATION", tuple(rationale), evals, tuple(triggers))

    # Case C: Evaluate Path 1 (Intelligent Inference Scheduling) against Baseline
    if e1.feasible:
        p1_meaningful = (
            e1.goodput_gain_vs_baseline_pct >= 10.0
            or workload.num_tenants >= 2
            or workload.num_active_loras >= 2
            or workload.shared_prefix_fraction >= 0.25
        )
        if p1_meaningful:
            rationale.append(
                f"Path 1 (Intelligent Inference Scheduling) delivers {e1.goodput_gain_vs_baseline_pct:+.1f}% goodput/GPU over plain round-robin and lowers TTFT p95 from {e0.estimated_ttft_p95_ms:.1f} ms to {e1.estimated_ttft_p95_ms:.1f} ms."
            )
            if not e2.feasible:
                rationale.append(f"Path 2 (P/D) is rejected by adoption gates: {'; '.join(e2.blockers)}")
            else:
                rationale.append(
                    f"Path 2 (P/D) does not clear the +{min_pd_goodput_gain_pct:.0f}% complexity gate over Path 1 (delta {p2_vs_p1_gain:+.1f}%)."
                )
            triggers.append(
                "Re-evaluate Path 2 (P/D) once fleet crosses >= 8 GPUs on >= 100 Gbps RDMA AND interactive ITL p99 breaches SLO under long prompts."
            )
            return AdoptionDecision("PATH_1_INTELLIGENT_SCHEDULING", tuple(rationale), evals, tuple(triggers))

    # Case D: Fallback to plain single/simple vLLM Deployment
    if e0.feasible:
        rationale.append(
            "Plain vLLM Deployment + Kubernetes Service suffices: low replica count, minimal prefix reuse, or insufficient SRE capacity to justify EPP/control-plane overhead."
        )
        triggers.append("Adopt Path 1 (EPP + GAIE) once scaling past 2 replicas or introducing multi-tenant SLAs.")
        return AdoptionDecision("SINGLE_VLLM", tuple(rationale), evals, tuple(triggers))

    rationale.append(f"Cluster cannot satisfy baseline deployment constraints: {'; '.join(e0.blockers)}")
    triggers.append("Expand GPU allocation or reduce model footprint via quantisation.")
    return AdoptionDecision("BLOCKED_INSUFFICIENT_CLUSTER", tuple(rationale), evals, tuple(triggers))
