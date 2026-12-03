"""Framework 10, Ref Arch 9 & Ref Arch 15 readiness, MIG/DRA, RDMA and weight-logistics calculators.

All figures for Saffron Ledger Services, Nilgiri Labs and Aldermoor Health Data GmbH
are synthetic/fictional reference cases executed deterministically on CPU (Tier T0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple
import math

BYTES_PER_GB: int = 10**9
BYTES_PER_GIB: int = 2**30
BITS_PER_BYTE: int = 8
HOURS_PER_MONTH: float = 730.0
INR_PER_USD: float = 90.0


def gb_to_gib(gb: float) -> float:
    """Convert decimal gigabytes (10^9 B) to binary gibibytes (2^30 B)."""
    if gb < 0:
        raise ValueError("gb must be non-negative")
    return (gb * BYTES_PER_GB) / BYTES_PER_GIB


def gib_to_gb(gib: float) -> float:
    """Convert binary gibibytes (2^30 B) to decimal gigabytes (10^9 B)."""
    if gib < 0:
        raise ValueError("gib must be non-negative")
    return (gib * BYTES_PER_GIB) / BYTES_PER_GB


@dataclass(frozen=True)
class MigProfileSpec:
    """NVIDIA H100-80GB SXM/PCIe MIG slice specification."""

    name: str
    compute_slices: int
    memory_slices: int
    memory_gb_decimal: float
    sm_fraction: float

    @property
    def memory_gib(self) -> float:
        return gb_to_gib(self.memory_gb_decimal)


H100_MIG_CATALOG: Dict[str, MigProfileSpec] = {
    "1g.10gb": MigProfileSpec("1g.10gb", 1, 1, 10.0, 1.0 / 7.0),
    "1g.20gb": MigProfileSpec("1g.20gb", 1, 2, 20.0, 1.0 / 7.0),
    "2g.20gb": MigProfileSpec("2g.20gb", 2, 2, 20.0, 2.0 / 7.0),
    "3g.40gb": MigProfileSpec("3g.40gb", 3, 4, 40.0, 3.0 / 7.0),
    "4g.40gb": MigProfileSpec("4g.40gb", 4, 4, 40.0, 4.0 / 7.0),
    "7g.80gb": MigProfileSpec("7g.80gb", 7, 8, 80.0, 1.0),
}


@dataclass(frozen=True)
class MigPlanResult:
    """Validation result for a proposed H100 MIG partitioning plan."""

    profiles: Tuple[str, ...]
    valid: bool
    used_compute_slices: int
    max_compute_slices: int
    used_memory_slices: int
    max_memory_slices: int
    allocated_gb_decimal: float
    allocated_gib_binary: float
    unallocated_gb_decimal: float
    reason: str


def validate_h100_mig_plan(profile_names: Sequence[str]) -> MigPlanResult:
    """Validate an H100-80GB MIG layout (max 7 compute slices, max 8 memory slices)."""
    if not profile_names:
        raise ValueError("profile_names must contain at least one MIG profile")
    used_c = 0
    used_m = 0
    alloc_gb = 0.0
    for name in profile_names:
        if name not in H100_MIG_CATALOG:
            raise ValueError(f"Unknown H100 MIG profile: {name}")
        spec = H100_MIG_CATALOG[name]
        used_c += spec.compute_slices
        used_m += spec.memory_slices
        alloc_gb += spec.memory_gb_decimal

    valid = used_c <= 7 and used_m <= 8
    reasons: List[str] = []
    if used_c > 7:
        reasons.append(f"compute slices {used_c} > 7")
    if used_m > 8:
        reasons.append(f"memory slices {used_m} > 8")
    reason = "OK: valid H100 MIG hardware geometry" if valid else "; ".join(reasons)

    return MigPlanResult(
        profiles=tuple(profile_names),
        valid=valid,
        used_compute_slices=used_c,
        max_compute_slices=7,
        used_memory_slices=used_m,
        max_memory_slices=8,
        allocated_gb_decimal=round(alloc_gb, 2),
        allocated_gib_binary=round(gb_to_gib(alloc_gb), 3),
        unallocated_gb_decimal=round(max(0.0, 80.0 - alloc_gb), 2),
        reason=reason,
    )


@dataclass(frozen=True)
class RdmaFabricSpec:
    """Inter-node networking fabric parameters for Ref Arch 15."""

    name: str
    link_bw_gbps: float
    protocol_efficiency: float
    one_way_latency_us: float
    supports_gpudirect_rdma: bool

    @property
    def effective_bw_gb_s(self) -> float:
        """Effective unidirectional throughput in decimal GB/s (bytes, not bits)."""
        return (self.link_bw_gbps * self.protocol_efficiency) / BITS_PER_BYTE


REF15_FABRICS: Dict[str, RdmaFabricSpec] = {
    "ib_ndr_400g": RdmaFabricSpec(
        name="InfiniBand NDR 400 Gbps (GPUDirect RDMA)",
        link_bw_gbps=400.0,
        protocol_efficiency=0.88,
        one_way_latency_us=2.2,
        supports_gpudirect_rdma=True,
    ),
    "rocev2_100g": RdmaFabricSpec(
        name="100 GbE RoCEv2 (PFC/ECN tuned)",
        link_bw_gbps=100.0,
        protocol_efficiency=0.78,
        one_way_latency_us=6.5,
        supports_gpudirect_rdma=True,
    ),
    "tcp_25g": RdmaFabricSpec(
        name="25 GbE Standard TCP (Host Bounce)",
        link_bw_gbps=25.0,
        protocol_efficiency=0.62,
        one_way_latency_us=38.0,
        supports_gpudirect_rdma=False,
    ),
}


@dataclass(frozen=True)
class CollectiveStepResult:
    """Ring All-Reduce collective latency and per-token decode overhead."""

    fabric_key: str
    fabric_name: str
    num_ranks: int
    payload_bytes: int
    collectives_per_token: int
    single_allreduce_ms: float
    total_comm_per_token_ms: float
    effective_bw_gb_s: float
    meets_itl_comm_budget: bool


def compute_rdma_allreduce_overhead(
    fabric: RdmaFabricSpec,
    payload_bytes: int,
    num_ranks: int,
    collectives_per_token: int,
    itl_comm_budget_ms: float = 8.0,
    fabric_key: str = "",
) -> CollectiveStepResult:
    """Compute Ring All-Reduce latency for tensor-parallel decode across nodes.

    Formula:
        T_AR = 2 * ((N - 1) / N) * (M / B_eff) + 2 * (N - 1) * alpha
    where M is payload_bytes, B_eff is effective bytes/sec, and alpha is one-way latency.
    """
    if num_ranks < 2:
        raise ValueError("num_ranks must be >= 2 for distributed collective")
    if payload_bytes <= 0:
        raise ValueError("payload_bytes must be > 0")
    if collectives_per_token < 1:
        raise ValueError("collectives_per_token must be >= 1")

    eff_bytes_per_s = fabric.effective_bw_gb_s * BYTES_PER_GB
    bw_term_s = 2.0 * ((num_ranks - 1) / num_ranks) * (payload_bytes / eff_bytes_per_s)
    lat_term_s = 2.0 * (num_ranks - 1) * (fabric.one_way_latency_us * 1e-6)
    single_ms = (bw_term_s + lat_term_s) * 1000.0
    total_ms = single_ms * collectives_per_token

    return CollectiveStepResult(
        fabric_key=fabric_key or fabric.name,
        fabric_name=fabric.name,
        num_ranks=num_ranks,
        payload_bytes=payload_bytes,
        collectives_per_token=collectives_per_token,
        single_allreduce_ms=round(single_ms, 4),
        total_comm_per_token_ms=round(total_ms, 3),
        effective_bw_gb_s=round(fabric.effective_bw_gb_s, 3),
        meets_itl_comm_budget=total_ms <= itl_comm_budget_ms,
    )


@dataclass(frozen=True)
class KvTransferResult:
    """Prefill-to-Decode (PD) KV-cache transfer timing across an inter-node fabric."""

    fabric_key: str
    fabric_name: str
    prompt_tokens: int
    kv_bytes_per_token: int
    total_kv_mib: float
    transfer_ms: float
    handshake_ms: float
    total_pd_handoff_ms: float
    within_handoff_budget: bool


def compute_pd_kv_transfer(
    fabric: RdmaFabricSpec,
    prompt_tokens: int,
    kv_bytes_per_token: int,
    handshake_ms: float = 0.8,
    handoff_budget_ms: float = 40.0,
    fabric_key: str = "",
) -> KvTransferResult:
    """Compute time to transfer a prefilled prompt's KV cache from prefill to decode node."""
    if prompt_tokens <= 0 or kv_bytes_per_token <= 0:
        raise ValueError("prompt_tokens and kv_bytes_per_token must be positive")
    total_bytes = prompt_tokens * kv_bytes_per_token
    total_mib = total_bytes / (1024.0 * 1024.0)
    eff_bytes_per_s = fabric.effective_bw_gb_s * BYTES_PER_GB
    # TCP host bounce adds extra copy handshake penalty
    effective_handshake = handshake_ms if fabric.supports_gpudirect_rdma else handshake_ms * 4.5
    transfer_ms = (total_bytes / eff_bytes_per_s) * 1000.0
    total_ms = transfer_ms + effective_handshake
    return KvTransferResult(
        fabric_key=fabric_key or fabric.name,
        fabric_name=fabric.name,
        prompt_tokens=prompt_tokens,
        kv_bytes_per_token=kv_bytes_per_token,
        total_kv_mib=round(total_mib, 2),
        transfer_ms=round(transfer_ms, 3),
        handshake_ms=round(effective_handshake, 3),
        total_pd_handoff_ms=round(total_ms, 3),
        within_handoff_budget=total_ms <= handoff_budget_ms,
    )


@dataclass(frozen=True)
class WeightLogisticsTier:
    """Storage and streaming parameters for pod weight cold-start modelling."""

    tier_id: str
    label: str
    network_or_storage_gbps: float
    protocol_efficiency: float
    deserialise_gb_s: float
    container_pull_s: float
    cuda_and_graph_init_s: float
    pipelined_streaming: bool


WEIGHT_TIERS: Tuple[WeightLogisticsTier, ...] = (
    WeightLogisticsTier(
        tier_id="s3_cold_10g",
        label="Cold Object Storage over 10 GbE (Download-then-Load)",
        network_or_storage_gbps=10.0,
        protocol_efficiency=0.80,
        deserialise_gb_s=2.2,
        container_pull_s=28.0,
        cuda_and_graph_init_s=14.0,
        pipelined_streaming=False,
    ),
    WeightLogisticsTier(
        tier_id="s3_streamer_100g",
        label="100 GbE Object Storage + Run:ai Model Streamer (Pipelined)",
        network_or_storage_gbps=100.0,
        protocol_efficiency=0.82,
        deserialise_gb_s=8.5,
        container_pull_s=8.0,
        cuda_and_graph_init_s=12.0,
        pipelined_streaming=True,
    ),
    WeightLogisticsTier(
        tier_id="nvme_local_cache",
        label="Node-Local NVMe Cache + Safetensors mmap + Pre-Pulled Image",
        network_or_storage_gbps=56.0,  # 7.0 GB/s PCIe Gen4 NVMe sustained read
        protocol_efficiency=0.90,
        deserialise_gb_s=9.5,
        container_pull_s=0.0,
        cuda_and_graph_init_s=11.0,
        pipelined_streaming=True,
    ),
    WeightLogisticsTier(
        tier_id="gds_ram_tier",
        label="GPUDirect Storage / Host-RAM Pre-Warmed Tensor Tier",
        network_or_storage_gbps=192.0,  # 24 GB/s PCIe Gen5 / host-RAM DMA
        protocol_efficiency=0.92,
        deserialise_gb_s=18.0,
        container_pull_s=0.0,
        cuda_and_graph_init_s=9.0,
        pipelined_streaming=True,
    ),
)


@dataclass(frozen=True)
class ColdStartAnalysis:
    """Pod cold-start breakdown and autoscale backlog impact."""

    tier_id: str
    label: str
    weights_gb_decimal: float
    weights_gib_binary: float
    transfer_s: float
    deserialise_s: float
    io_stage_s: float
    container_pull_s: float
    cuda_and_graph_init_s: float
    total_cold_start_s: float
    accrued_queue_requests: int
    meets_autoscale_slo: bool


def analyse_weight_cold_start(
    tier: WeightLogisticsTier,
    weights_gb_decimal: float,
    peak_arrival_rps: float,
    autoscale_cold_start_slo_s: float = 45.0,
) -> ColdStartAnalysis:
    """Model pod cold-start latency and request backlog during HPA/KEDA scale-out."""
    if weights_gb_decimal <= 0:
        raise ValueError("weights_gb_decimal must be positive")
    if peak_arrival_rps < 0:
        raise ValueError("peak_arrival_rps must be non-negative")

    eff_gb_s = (tier.network_or_storage_gbps * tier.protocol_efficiency) / BITS_PER_BYTE
    transfer_s = weights_gb_decimal / eff_gb_s
    deserialise_s = weights_gb_decimal / tier.deserialise_gb_s

    if tier.pipelined_streaming:
        # Pipelined streaming overlaps network/NVMe read with H2D deserialisation + 10% pipeline fill
        io_stage_s = max(transfer_s, deserialise_s) + 0.10 * min(transfer_s, deserialise_s)
    else:
        # Sequential download-to-disk followed by host read + H2D copy
        io_stage_s = transfer_s + deserialise_s

    total_s = tier.container_pull_s + io_stage_s + tier.cuda_and_graph_init_s
    accrued_queue = math.ceil(total_s * peak_arrival_rps)

    return ColdStartAnalysis(
        tier_id=tier.tier_id,
        label=tier.label,
        weights_gb_decimal=round(weights_gb_decimal, 2),
        weights_gib_binary=round(gb_to_gib(weights_gb_decimal), 2),
        transfer_s=round(transfer_s, 2),
        deserialise_s=round(deserialise_s, 2),
        io_stage_s=round(io_stage_s, 2),
        container_pull_s=round(tier.container_pull_s, 2),
        cuda_and_graph_init_s=round(tier.cuda_and_graph_init_s, 2),
        total_cold_start_s=round(total_s, 2),
        accrued_queue_requests=accrued_queue,
        meets_autoscale_slo=total_s <= autoscale_cold_start_slo_s,
    )


@dataclass(frozen=True)
class ReadinessDomainCheck:
    """Single Framework 10 empty-cluster-to-first-tenant readiness domain check."""

    domain_id: str
    title: str
    mandatory: bool
    passed: bool
    evidence: str


@dataclass(frozen=True)
class ClusterReadinessReport:
    """Framework 10 composite readiness gate report for an organisation/cluster."""

    organisation: str
    cluster_profile: str
    total_checks: int
    passed_checks: int
    mandatory_failed: Tuple[str, ...]
    readiness_score_pct: float
    verdict: str  # "GO_FIRST_TENANT" | "HOLD_REMEDIATE" | "NO_GO_PLATFORM_FIT"
    checks: Tuple[ReadinessDomainCheck, ...] = field(default_factory=tuple)


def evaluate_cluster_readiness(
    organisation: str,
    cluster_profile: str,
    domain_states: Dict[str, Tuple[bool, str]],
    monthly_ai_spend_usd: float,
    available_platform_ftes: float,
    min_platform_ftes: float = 1.5,
    min_monthly_spend_usd: float = 15000.0,
    sovereignty_mandate: bool = False,
) -> ClusterReadinessReport:
    """Evaluate Framework 10 10-domain empty-cluster readiness & organisational fit gate."""
    domain_catalog: List[Tuple[str, str, bool]] = [
        ("D01_IAC_GITOPS", "OpenTofu/Terraform remote state, drifted-checked GPU node pools & GitOps", True),
        ("D02_GPU_DRA_MIG", "NVIDIA GPU Operator, DCGM Exporter, MIG/DRA DeviceClass & verified GPU health", True),
        ("D03_WEIGHT_LOGISTICS", "Signed weight registry + NVMe/streaming cache meeting <=45s cold-start SLO", True),
        ("D04_AI_GATEWAY", "OpenAI-compatible AI Gateway with OIDC/virtual keys, TPM/RPM quotas & budgets", True),
        ("D05_GAIE_EPP", "Gateway API Inference Extension InferencePool/InferenceModel & KV-aware EPP", True),
        ("D06_TENANT_ISOLATION", "Salted prefix cache, Namespace RBAC, default-deny NetworkPolicy & PSS Restricted", True),
        ("D07_OBSERVABILITY", "OTel GenAI spans, Prometheus/DCGM golden signals & TTFT/ITL/KV burn alerts", True),
        ("D08_RDMA_NETWORK", "Fabric health (RDMA/RoCEv2 or verified single-node NVLink) & NCCL soak pass", True),
        ("D09_RESIDENCY_POLICY", "Enforced jurisdiction routing (IN/EU/Air-Gap) with zero-leak negative test", True),
        ("D10_CANARY_ONCALL", "Framework 12 canary rollback automation & staffed on-call rota", True),
    ]

    checks: List[ReadinessDomainCheck] = []
    mandatory_failed: List[str] = []
    for dom_id, title, mandatory in domain_catalog:
        passed, evidence = domain_states.get(dom_id, (False, "Not verified"))
        checks.append(
            ReadinessDomainCheck(
                domain_id=dom_id,
                title=title,
                mandatory=mandatory,
                passed=passed,
                evidence=evidence,
            )
        )
        if mandatory and not passed:
            mandatory_failed.append(dom_id)

    passed_count = sum(1 for c in checks if c.passed)
    score_pct = round(100.0 * passed_count / len(checks), 1)

    # Organisational / FTE platform-fit gate unless hard sovereignty mandate overrides cost floor
    org_fit = (available_platform_ftes >= min_platform_ftes) and (
        monthly_ai_spend_usd >= min_monthly_spend_usd or sovereignty_mandate
    )

    if not org_fit:
        verdict = "NO_GO_PLATFORM_FIT"
    elif mandatory_failed:
        verdict = "HOLD_REMEDIATE"
    else:
        verdict = "GO_FIRST_TENANT"

    return ClusterReadinessReport(
        organisation=organisation,
        cluster_profile=cluster_profile,
        total_checks=len(checks),
        passed_checks=passed_count,
        mandatory_failed=tuple(mandatory_failed),
        readiness_score_pct=score_pct,
        verdict=verdict,
        checks=tuple(checks),
    )
