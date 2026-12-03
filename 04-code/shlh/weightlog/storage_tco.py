"""Monthly storage, throughput-provisioning, and egress TCO comparator across six strategies.

Models explicit decimal-GB vs binary-GiB billing semantics, per-node NVMe duplication,
shared parallel filesystem throughput charges, regional object-storage GET/egress fees,
OCI registry pull charges, and operational FTE overhead.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from shlh.weightlog.coldstart import (
    MODEL_CATALOGUE,
    STRATEGY_CATALOGUE,
    gb_to_gib,
    simulate_cold_start,
)


INR_PER_USD_SAFFRON: float = 90.0  # Case Ledger planning exchange rate (synthetic)


@dataclass(frozen=True)
class ClusterStorageProfile:
    """Cluster sizing and workload churn parameters for weight-storage TCO modelling."""

    cluster_name: str
    num_gpu_nodes: int
    num_active_models: int
    avg_model_weight_gb: float
    monthly_cold_starts: int          # Total pod cold starts per month across cluster
    monthly_model_releases: int       # New weight versions / fine-tunes promoted per month
    concurrent_boot_peak: int         # Peak simultaneous booting pods (e.g. 8)
    cross_az_transfer_usd_per_gb: float = 0.01  # Intra-region cross-AZ transfer tariff (illustrative)
    ops_fte_cost_usd_month: float = 2829.0      # Saffron Case Ledger mid-band loaded FTE-month


@dataclass(frozen=True)
class StrategyCostModel:
    """Unit cost schedule (synthetic planning tariffs, November 2026) for one distribution strategy."""

    strategy_id: str
    label: str
    storage_usd_per_gb_month: float          # Capacity storage tariff
    replica_storage_multiplier: str          # 'per_node' or 'cluster_shared'
    provisioned_bw_usd_per_gb_s_month: float # Fixed throughput reservation fee (e.g. Lustre/EFS)
    provisioned_bw_gb_s: float               # Provisioned aggregate throughput (GB/s)
    pull_transfer_usd_per_gb: float          # Per-GB network/request egress/cross-AZ cost per cold boot
    extra_control_plane_usd_month: float     # Dedicated tracker/scheduler/MinIO gateway VMs
    ops_fte_fraction: float                  # Monthly engineering upkeep fraction


@dataclass(frozen=True)
class StrategyTCOResult:
    """Detailed monthly TCO and performance summary for one weight-distribution architecture."""

    strategy_id: str
    label: str
    total_stored_gb: float
    total_stored_gib: float
    monthly_transferred_gb: float
    storage_capacity_usd: float
    throughput_provision_usd: float
    transfer_egress_usd: float
    control_plane_usd: float
    ops_labour_usd: float
    total_monthly_usd: float
    total_monthly_inr: float
    cost_per_1k_cold_starts_usd: float
    cold_start_k1_s: float
    cold_start_kpeak_s: float
    is_pareto_optimal: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Illustrative planning tariff table (synthetic, grounded in public cloud list bands)
DEFAULT_COST_MODELS: dict[str, StrategyCostModel] = {
    "baked_oci": StrategyCostModel(
        strategy_id="baked_oci",
        label="1. Baked OCI Image",
        storage_usd_per_gb_month=0.10,           # Container registry + oversized node root EBS
        replica_storage_multiplier="per_node",    # Every node caches bloated image layers + registry copy
        provisioned_bw_usd_per_gb_s_month=0.0,
        provisioned_bw_gb_s=0.0,
        pull_transfer_usd_per_gb=0.012,          # Cross-AZ / NAT registry pulls on rebuilds
        extra_control_plane_usd_month=40.0,      # CI build runners for 84 GB image builds
        ops_fte_fraction=0.08,                   # Painful CI rebuilds and disk-pressure incidents
    ),
    "nvme_daemonset": StrategyCostModel(
        strategy_id="nvme_daemonset",
        label="2. Local NVMe DaemonSet",
        storage_usd_per_gb_month=0.023,          # Backing S3/R2 origin + local NVMe bundled on GPU host
        replica_storage_multiplier="cluster_shared",  # Object store holds single authoritative copy; host NVMe included
        provisioned_bw_usd_per_gb_s_month=0.0,
        provisioned_bw_gb_s=0.0,
        pull_transfer_usd_per_gb=0.0005,         # Same-region S3 gateway endpoint only on release/node replace
        extra_control_plane_usd_month=0.0,       # Lightweight DaemonSet on existing GPU nodes
        ops_fte_fraction=0.04,                   # Cache eviction & DaemonSet sync upkeep
    ),
    "shared_rwx_cloud": StrategyCostModel(
        strategy_id="shared_rwx_cloud",
        label="3a. Shared RWX (Cloud NFS)",
        storage_usd_per_gb_month=0.30,           # EFS / Filestore high-tier storage
        replica_storage_multiplier="cluster_shared",
        provisioned_bw_usd_per_gb_s_month=65.0,  # Elastic/provisioned throughput fees (8 GB/s)
        provisioned_bw_gb_s=8.0,
        pull_transfer_usd_per_gb=0.0,            # Same-region mount
        extra_control_plane_usd_month=0.0,
        ops_fte_fraction=0.02,                   # Managed mount, low ops
    ),
    "shared_rwx_parallel": StrategyCostModel(
        strategy_id="shared_rwx_parallel",
        label="3b. Shared RWX (Lustre/WEKA)",
        storage_usd_per_gb_month=0.145,          # Managed FSx for Lustre / WEKA storage pool
        replica_storage_multiplier="cluster_shared",
        provisioned_bw_usd_per_gb_s_month=95.0,  # High-throughput OST provisioning (24 GB/s)
        provisioned_bw_gb_s=24.0,
        pull_transfer_usd_per_gb=0.0,
        extra_control_plane_usd_month=220.0,     # Metadata servers / client kernel module management
        ops_fte_fraction=0.07,                   # Parallel FS tuning and kernel driver upgrades
    ),
    "object_stream": StrategyCostModel(
        strategy_id="object_stream",
        label="4. Object Direct Stream (S3/MinIO)",
        storage_usd_per_gb_month=0.023,          # Standard regional object storage
        replica_storage_multiplier="cluster_shared",
        provisioned_bw_usd_per_gb_s_month=0.0,
        provisioned_bw_gb_s=0.0,
        pull_transfer_usd_per_gb=0.0004,         # Same-region gateway VPC endpoint GET requests only
        extra_control_plane_usd_month=0.0,       # Sidecar/library inside serving pod
        ops_fte_fraction=0.03,                   # Tensorizer/Model Streamer manifest conversion in CI
    ),
    "oci_model_artefact": StrategyCostModel(
        strategy_id="oci_model_artefact",
        label="5. OCI Model Artefact (ORAS)",
        storage_usd_per_gb_month=0.10,           # Regional Artifact Registry storage
        replica_storage_multiplier="cluster_shared",
        provisioned_bw_usd_per_gb_s_month=0.0,
        provisioned_bw_gb_s=0.0,
        pull_transfer_usd_per_gb=0.004,          # Same-region registry transfer / pull overhead
        extra_control_plane_usd_month=25.0,      # Signing + ORAS mirror job
        ops_fte_fraction=0.035,
    ),
    "p2p_cluster_cache": StrategyCostModel(
        strategy_id="p2p_cluster_cache",
        label="6. P2P Cluster Cache (Dragonfly)",
        storage_usd_per_gb_month=0.023,          # Object origin + host peer disk cache
        replica_storage_multiplier="cluster_shared",
        provisioned_bw_usd_per_gb_s_month=0.0,
        provisioned_bw_gb_s=0.0,
        pull_transfer_usd_per_gb=0.0015,         # Minimal origin seed + occasional cross-AZ peer piece hops
        extra_control_plane_usd_month=180.0,     # Dragonfly manager + scheduler + seed-peer pods
        ops_fte_fraction=0.08,                   # P2P control plane, mTLS certs, and peer eviction tuning
    ),
}


def compute_strategy_tco(
    profile: ClusterStorageProfile,
    cost_model: StrategyCostModel,
    model_id: str = "llama3_70b_fp8",
    inr_per_usd: float = INR_PER_USD_SAFFRON,
) -> StrategyTCOResult:
    """Compute exact monthly storage, transfer, control-plane, and ops TCO for a strategy."""
    if profile.num_gpu_nodes < 1 or profile.num_active_models < 1:
        raise ValueError("num_gpu_nodes and num_active_models must be >= 1")
    if profile.avg_model_weight_gb <= 0:
        raise ValueError("avg_model_weight_gb must be positive")
    if profile.monthly_cold_starts < 0:
        raise ValueError("monthly_cold_starts must be non-negative")

    base_corpus_gb = profile.num_active_models * profile.avg_model_weight_gb
    if cost_model.replica_storage_multiplier == "per_node":
        # Registry holds 2 recent versions per model + each node holds active models on attached volume
        stored_gb = base_corpus_gb * (profile.num_gpu_nodes + 2)
    else:
        # Authoritative cluster-shared store holds 2 versions (active + rollback)
        stored_gb = base_corpus_gb * 2.0

    # Monthly transferred GB depends on architecture:
    # - Local NVMe DaemonSet pulls from origin only on new model releases (x nodes) + ~10% node churn
    # - P2P pulls from origin once per release + ~15% cross-AZ peer hops during bursts
    # - Object stream / OCI artefact / Baked OCI fetch per cold start (with Baked OCI fetching on cache miss ~60%)
    if cost_model.strategy_id == "nvme_daemonset":
        transferred_gb = (
            profile.monthly_model_releases * profile.avg_model_weight_gb * profile.num_gpu_nodes
            + 0.10 * profile.monthly_cold_starts * profile.avg_model_weight_gb
        )
    elif cost_model.strategy_id == "p2p_cluster_cache":
        transferred_gb = (
            profile.monthly_model_releases * profile.avg_model_weight_gb
            + 0.25 * profile.monthly_cold_starts * profile.avg_model_weight_gb
        )
    elif cost_model.strategy_id == "baked_oci":
        transferred_gb = 0.60 * profile.monthly_cold_starts * (profile.avg_model_weight_gb + 12.0)
    else:
        transferred_gb = profile.monthly_cold_starts * profile.avg_model_weight_gb

    storage_cap_usd = stored_gb * cost_model.storage_usd_per_gb_month
    throughput_usd = cost_model.provisioned_bw_gb_s * cost_model.provisioned_bw_usd_per_gb_s_month
    transfer_usd = transferred_gb * cost_model.pull_transfer_usd_per_gb
    control_usd = cost_model.extra_control_plane_usd_month
    ops_usd = cost_model.ops_fte_fraction * profile.ops_fte_cost_usd_month

    total_usd = storage_cap_usd + throughput_usd + transfer_usd + control_usd + ops_usd
    total_inr = total_usd * inr_per_usd
    cost_per_1k = (total_usd / profile.monthly_cold_starts) * 1000.0 if profile.monthly_cold_starts > 0 else 0.0

    model = MODEL_CATALOGUE[model_id]
    strat = STRATEGY_CATALOGUE[cost_model.strategy_id]
    cs_k1 = simulate_cold_start(model, strat, concurrent_pods=1)
    cs_kpeak = simulate_cold_start(model, strat, concurrent_pods=profile.concurrent_boot_peak)

    return StrategyTCOResult(
        strategy_id=cost_model.strategy_id,
        label=cost_model.label,
        total_stored_gb=round(stored_gb, 2),
        total_stored_gib=round(gb_to_gib(stored_gb), 2),
        monthly_transferred_gb=round(transferred_gb, 2),
        storage_capacity_usd=round(storage_cap_usd, 2),
        throughput_provision_usd=round(throughput_usd, 2),
        transfer_egress_usd=round(transfer_usd, 2),
        control_plane_usd=round(control_usd, 2),
        ops_labour_usd=round(ops_usd, 2),
        total_monthly_usd=round(total_usd, 2),
        total_monthly_inr=round(total_inr, 2),
        cost_per_1k_cold_starts_usd=round(cost_per_1k, 2),
        cold_start_k1_s=cs_k1.t_cold_s,
        cold_start_kpeak_s=cs_kpeak.t_cold_s,
        is_pareto_optimal=False,
    )


def compare_all_strategies_tco(
    profile: ClusterStorageProfile,
    model_id: str = "llama3_70b_fp8",
    inr_per_usd: float = INR_PER_USD_SAFFRON,
) -> list[StrategyTCOResult]:
    """Compare all strategies on monthly TCO and peak cold-start latency, tagging Pareto frontier."""
    raw = [
        compute_strategy_tco(profile, cm, model_id=model_id, inr_per_usd=inr_per_usd)
        for cm in DEFAULT_COST_MODELS.values()
    ]
    # A strategy is Pareto-optimal on (total_monthly_usd, cold_start_kpeak_s) iff no other
    # strategy is simultaneously <= in both cost and peak latency and strictly < in at least one.
    results: list[StrategyTCOResult] = []
    for candidate in raw:
        dominated = any(
            (other.total_monthly_usd <= candidate.total_monthly_usd and other.cold_start_kpeak_s <= candidate.cold_start_kpeak_s)
            and (other.total_monthly_usd < candidate.total_monthly_usd or other.cold_start_kpeak_s < candidate.cold_start_kpeak_s)
            for other in raw
            if other.strategy_id != candidate.strategy_id
        )
        results.append(
            StrategyTCOResult(
                **{**asdict(candidate), "is_pareto_optimal": not dominated}
            )
        )
    return results
