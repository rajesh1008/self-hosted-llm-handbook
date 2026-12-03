"""Provider portability, GPU quota mechanics, and TCO matrix calculator.

Covers late-2026 hyperscaler managed Kubernetes (AWS EKS, Google GKE, Azure AKS),
neocloud Kubernetes (CoreWeave CKS, Lambda K8s, Nebius MK8s, Crusoe CMK), and
on-premises bare-metal Kubernetes (Talos Linux, kubeadm, RKE2, OpenShift).

All rates and lead times are illustrative late-2026 planning assumptions for
reproducible T0 modelling; never substitute them for a signed vendor quote.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Dict, List, Optional


HOURS_PER_MONTH = 730.0
MONTHS_PER_YEAR = 12


class HostingTier(str, Enum):
    HYPERSCALER = "hyperscaler"
    NEOCLOUD = "neocloud"
    BARE_METAL = "bare_metal"


@dataclass(frozen=True)
class ProviderProfile:
    """Late-2026 planning profile for a GPU Kubernetes hosting platform."""

    provider_id: str
    display_name: str
    tier: HostingTier
    gpu_hourly_ondemand_usd: float          # per H100/H200-class GPU hour (planning band)
    gpu_hourly_1yr_reserved_usd: float      # per GPU hour under 1-yr commitment or amortised capex
    control_plane_monthly_usd: float        # managed K8s API control plane fee
    shared_storage_per_tb_month_usd: float  # high-throughput shared POSIX/parallel FS
    egress_per_gb_usd: float                # external internet egress per decimal GB
    inter_az_per_gb_usd: float              # cross-AZ transfer cost (both directions combined)
    ops_fte_required: float                 # ongoing platform-engineering FTE to operate safely
    fabric_type: str                        # EFAv3, GPUDirect-RDMA, InfiniBand NDR, RoCEv2
    max_fabric_gbps_per_node: float         # aggregate inter-node fabric per 8-GPU node
    quota_lead_days_8gpu: int               # typical working days to secure 8x H100-class quota
    quota_lead_days_64gpu: int              # typical working days to secure 64x H100-class quota
    eu_sovereign_no_us_reach: bool          # passes strict no-US-compulsion check (e.g. ADR-0002)
    air_gap_capable: bool                   # deployable inside a zero-egress air-gapped segment
    osi_only_control_plane: bool            # control-plane/OS stack uses strictly OSI-approved licences
    immutable_os_native: bool               # first-class immutable node OS (Talos, Bottlerocket, COS)
    # Manifest portability weights across 8 layers (1.0 = fully portable standard K8s, 0.0 = bespoke)
    layer_portability: Dict[str, float]
    # Estimated engineer-days to migrate workloads OFF this provider to another K8s target
    exit_migration_eng_days: float
    # Capex/hardware parameters (non-zero only for bare metal)
    node_capex_usd: float = 0.0             # 8-GPU server + switching share
    amortisation_months: int = 36
    colo_power_cooling_monthly_per_node_usd: float = 0.0
    enterprise_licence_monthly_per_node_usd: float = 0.0


# Layer weights summing to 1.00 across an inference cluster's IaC + Kubernetes stack
PORTABILITY_LAYER_WEIGHTS: Dict[str, float] = {
    "workload_manifests": 0.25,     # Deployment/StatefulSet/LWS, probes, PDBs, container specs
    "gpu_scheduling_dra": 0.15,     # device plugin / DRA ResourceClaim, topology spread
    "network_cni_rdma": 0.12,       # VPC CNI, Multus, SR-IOV, EFA/IB annotations
    "storage_csi": 0.12,            # StorageClass, PVC, NVMe local volume provisioner
    "ingress_gateway": 0.10,        # Gateway API / Ingress annotations, LB controller
    "autoscaling_nodepool": 0.10,   # Karpenter / Cluster Autoscaler / NodePool CRDs
    "iam_secrets_identity": 0.08,   # IRSA / Pod Identity / Workload Identity / SPIFFE
    "bootstrap_iac_layer": 0.08,    # Terraform/OpenTofu network+cluster module code
}


PROVIDERS: Dict[str, ProviderProfile] = {
    "aws_eks": ProviderProfile(
        provider_id="aws_eks",
        display_name="AWS EKS (p5/p5e + EFAv3)",
        tier=HostingTier.HYPERSCALER,
        gpu_hourly_ondemand_usd=6.88,
        gpu_hourly_1yr_reserved_usd=4.65,
        control_plane_monthly_usd=73.0,
        shared_storage_per_tb_month_usd=145.0,  # FSx for Lustre persistent SSD planning band
        egress_per_gb_usd=0.09,
        inter_az_per_gb_usd=0.02,               # $0.01 out + $0.01 in across AZs
        ops_fte_required=0.45,
        fabric_type="EFAv3 (SRD)",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=12,
        quota_lead_days_64gpu=35,
        eu_sovereign_no_us_reach=False,
        air_gap_capable=False,
        osi_only_control_plane=False,
        immutable_os_native=True,               # Bottlerocket / immutable AMI
        layer_portability={
            "workload_manifests": 0.96,
            "gpu_scheduling_dra": 0.80,
            "network_cni_rdma": 0.35,
            "storage_csi": 0.55,
            "ingress_gateway": 0.65,
            "autoscaling_nodepool": 0.40,
            "iam_secrets_identity": 0.30,
            "bootstrap_iac_layer": 0.15,
        },
        exit_migration_eng_days=14.0,
    ),
    "gcp_gke": ProviderProfile(
        provider_id="gcp_gke",
        display_name="Google GKE (A3 Mega/Ultra + GPUDirect-RDMA)",
        tier=HostingTier.HYPERSCALER,
        gpu_hourly_ondemand_usd=6.60,
        gpu_hourly_1yr_reserved_usd=4.45,
        control_plane_monthly_usd=74.4,
        shared_storage_per_tb_month_usd=130.0,  # Managed Lustre / Parallelstore planning band
        egress_per_gb_usd=0.085,
        inter_az_per_gb_usd=0.01,
        ops_fte_required=0.40,
        fabric_type="GPUDirect-RDMA (RoCEv2)",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=10,
        quota_lead_days_64gpu=30,
        eu_sovereign_no_us_reach=False,
        air_gap_capable=False,
        osi_only_control_plane=False,
        immutable_os_native=True,               # Container-Optimized OS (COS)
        layer_portability={
            "workload_manifests": 0.96,
            "gpu_scheduling_dra": 0.82,
            "network_cni_rdma": 0.40,
            "storage_csi": 0.60,
            "ingress_gateway": 0.72,
            "autoscaling_nodepool": 0.45,
            "iam_secrets_identity": 0.35,
            "bootstrap_iac_layer": 0.18,
        },
        exit_migration_eng_days=12.5,
    ),
    "azure_aks": ProviderProfile(
        provider_id="azure_aks",
        display_name="Azure AKS (ND H100/H200 v5 + InfiniBand NDR)",
        tier=HostingTier.HYPERSCALER,
        gpu_hourly_ondemand_usd=6.95,
        gpu_hourly_1yr_reserved_usd=4.75,
        control_plane_monthly_usd=73.0,
        shared_storage_per_tb_month_usd=150.0,  # Azure Managed Lustre planning band
        egress_per_gb_usd=0.087,
        inter_az_per_gb_usd=0.02,
        ops_fte_required=0.50,
        fabric_type="InfiniBand NDR",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=14,
        quota_lead_days_64gpu=40,
        eu_sovereign_no_us_reach=False,
        air_gap_capable=False,
        osi_only_control_plane=False,
        immutable_os_native=True,               # Azure Linux immutable preview/images
        layer_portability={
            "workload_manifests": 0.95,
            "gpu_scheduling_dra": 0.78,
            "network_cni_rdma": 0.38,
            "storage_csi": 0.55,
            "ingress_gateway": 0.65,
            "autoscaling_nodepool": 0.42,
            "iam_secrets_identity": 0.32,
            "bootstrap_iac_layer": 0.16,
        },
        exit_migration_eng_days=14.5,
    ),
    "coreweave_cks": ProviderProfile(
        provider_id="coreweave_cks",
        display_name="CoreWeave CKS (Bare-Metal K8s + InfiniBand NDR)",
        tier=HostingTier.NEOCLOUD,
        gpu_hourly_ondemand_usd=3.85,
        gpu_hourly_1yr_reserved_usd=2.65,
        control_plane_monthly_usd=0.0,
        shared_storage_per_tb_month_usd=80.0,   # Shared NVMe/Weka tier planning band
        egress_per_gb_usd=0.0,                  # Zero standard egress in planning profile
        inter_az_per_gb_usd=0.0,
        ops_fte_required=0.35,
        fabric_type="InfiniBand NDR",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=3,
        quota_lead_days_64gpu=10,
        eu_sovereign_no_us_reach=False,         # US-headquartered parent entity
        air_gap_capable=False,
        osi_only_control_plane=False,
        immutable_os_native=True,
        layer_portability={
            "workload_manifests": 0.97,
            "gpu_scheduling_dra": 0.88,
            "network_cni_rdma": 0.68,
            "storage_csi": 0.70,
            "ingress_gateway": 0.78,
            "autoscaling_nodepool": 0.58,
            "iam_secrets_identity": 0.60,
            "bootstrap_iac_layer": 0.35,
        },
        exit_migration_eng_days=7.5,
    ),
    "lambda_k8s": ProviderProfile(
        provider_id="lambda_k8s",
        display_name="Lambda Managed K8s (1-Click / Private Cloud)",
        tier=HostingTier.NEOCLOUD,
        gpu_hourly_ondemand_usd=3.29,
        gpu_hourly_1yr_reserved_usd=2.45,
        control_plane_monthly_usd=0.0,
        shared_storage_per_tb_month_usd=70.0,
        egress_per_gb_usd=0.0,
        inter_az_per_gb_usd=0.0,
        ops_fte_required=0.55,                  # Leaner managed add-on ecosystem
        fabric_type="InfiniBand NDR",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=2,
        quota_lead_days_64gpu=14,
        eu_sovereign_no_us_reach=False,
        air_gap_capable=False,
        osi_only_control_plane=True,
        immutable_os_native=False,
        layer_portability={
            "workload_manifests": 0.97,
            "gpu_scheduling_dra": 0.85,
            "network_cni_rdma": 0.72,
            "storage_csi": 0.74,
            "ingress_gateway": 0.80,
            "autoscaling_nodepool": 0.60,
            "iam_secrets_identity": 0.72,
            "bootstrap_iac_layer": 0.45,
        },
        exit_migration_eng_days=6.5,
    ),
    "nebius_mk8s": ProviderProfile(
        provider_id="nebius_mk8s",
        display_name="Nebius Managed Kubernetes (EU Sovereign + IB NDR)",
        tier=HostingTier.NEOCLOUD,
        gpu_hourly_ondemand_usd=3.40,
        gpu_hourly_1yr_reserved_usd=2.55,
        control_plane_monthly_usd=0.0,
        shared_storage_per_tb_month_usd=75.0,
        egress_per_gb_usd=0.01,
        inter_az_per_gb_usd=0.0,
        ops_fte_required=0.40,
        fabric_type="InfiniBand NDR",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=3,
        quota_lead_days_64gpu=12,
        eu_sovereign_no_us_reach=True,          # Netherlands-headquartered EU entity (case assumption)
        air_gap_capable=False,
        osi_only_control_plane=False,
        immutable_os_native=True,
        layer_portability={
            "workload_manifests": 0.97,
            "gpu_scheduling_dra": 0.86,
            "network_cni_rdma": 0.70,
            "storage_csi": 0.72,
            "ingress_gateway": 0.78,
            "autoscaling_nodepool": 0.55,
            "iam_secrets_identity": 0.55,
            "bootstrap_iac_layer": 0.32,
        },
        exit_migration_eng_days=7.0,
    ),
    "crusoe_cmk": ProviderProfile(
        provider_id="crusoe_cmk",
        display_name="Crusoe Managed Kubernetes (Clean-Energy IB NDR)",
        tier=HostingTier.NEOCLOUD,
        gpu_hourly_ondemand_usd=3.50,
        gpu_hourly_1yr_reserved_usd=2.60,
        control_plane_monthly_usd=0.0,
        shared_storage_per_tb_month_usd=75.0,
        egress_per_gb_usd=0.0,
        inter_az_per_gb_usd=0.0,
        ops_fte_required=0.45,
        fabric_type="InfiniBand NDR",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=4,
        quota_lead_days_64gpu=14,
        eu_sovereign_no_us_reach=False,
        air_gap_capable=False,
        osi_only_control_plane=False,
        immutable_os_native=True,
        layer_portability={
            "workload_manifests": 0.97,
            "gpu_scheduling_dra": 0.86,
            "network_cni_rdma": 0.70,
            "storage_csi": 0.72,
            "ingress_gateway": 0.78,
            "autoscaling_nodepool": 0.55,
            "iam_secrets_identity": 0.58,
            "bootstrap_iac_layer": 0.34,
        },
        exit_migration_eng_days=7.5,
    ),
    "bare_talos": ProviderProfile(
        provider_id="bare_talos",
        display_name="Bare Metal: Talos Linux (Immutable API-Driven K8s)",
        tier=HostingTier.BARE_METAL,
        gpu_hourly_ondemand_usd=0.0,
        gpu_hourly_1yr_reserved_usd=0.0,
        control_plane_monthly_usd=0.0,
        shared_storage_per_tb_month_usd=22.0,   # Amortised local Ceph/NVMe-oF pool
        egress_per_gb_usd=0.004,                # Colocation 95th-percentile transit share
        inter_az_per_gb_usd=0.0,
        ops_fte_required=0.85,                  # Leanest bare-metal ops due to immutable API OS
        fabric_type="RoCEv2 / InfiniBand NDR",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=45,                # Hardware procurement + racking + burn-in
        quota_lead_days_64gpu=90,
        eu_sovereign_no_us_reach=True,
        air_gap_capable=True,
        osi_only_control_plane=True,            # MPL-2.0 / Apache-2.0
        immutable_os_native=True,               # Zero SSH, squashfs root, gRPC MachineConfig
        layer_portability={
            "workload_manifests": 0.98,
            "gpu_scheduling_dra": 0.92,
            "network_cni_rdma": 0.84,
            "storage_csi": 0.85,
            "ingress_gateway": 0.90,
            "autoscaling_nodepool": 0.75,
            "iam_secrets_identity": 0.92,       # SPIFFE/SPIRE + OIDC
            "bootstrap_iac_layer": 0.78,
        },
        exit_migration_eng_days=5.0,
        node_capex_usd=310_000.0,               # 8x H100-class server + NICs + ToR share
        amortisation_months=36,
        colo_power_cooling_monthly_per_node_usd=2_450.0,  # ~10.2 kW x PUE 1.35 + rack space
        enterprise_licence_monthly_per_node_usd=0.0,
    ),
    "bare_kubeadm": ProviderProfile(
        provider_id="bare_kubeadm",
        display_name="Bare Metal: Ubuntu/RHEL + kubeadm",
        tier=HostingTier.BARE_METAL,
        gpu_hourly_ondemand_usd=0.0,
        gpu_hourly_1yr_reserved_usd=0.0,
        control_plane_monthly_usd=0.0,
        shared_storage_per_tb_month_usd=22.0,
        egress_per_gb_usd=0.004,
        inter_az_per_gb_usd=0.0,
        ops_fte_required=1.35,                  # Higher ops due to mutable OS patching & drift
        fabric_type="RoCEv2 / InfiniBand NDR",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=45,
        quota_lead_days_64gpu=90,
        eu_sovereign_no_us_reach=True,
        air_gap_capable=True,
        osi_only_control_plane=True,
        immutable_os_native=False,
        layer_portability={
            "workload_manifests": 0.98,
            "gpu_scheduling_dra": 0.92,
            "network_cni_rdma": 0.84,
            "storage_csi": 0.85,
            "ingress_gateway": 0.90,
            "autoscaling_nodepool": 0.75,
            "iam_secrets_identity": 0.92,
            "bootstrap_iac_layer": 0.70,
        },
        exit_migration_eng_days=5.5,
        node_capex_usd=310_000.0,
        amortisation_months=36,
        colo_power_cooling_monthly_per_node_usd=2_450.0,
        enterprise_licence_monthly_per_node_usd=0.0,
    ),
    "bare_rke2": ProviderProfile(
        provider_id="bare_rke2",
        display_name="Bare Metal: SUSE RKE2 (FIPS-140-3 Hardened)",
        tier=HostingTier.BARE_METAL,
        gpu_hourly_ondemand_usd=0.0,
        gpu_hourly_1yr_reserved_usd=0.0,
        control_plane_monthly_usd=0.0,
        shared_storage_per_tb_month_usd=22.0,
        egress_per_gb_usd=0.004,
        inter_az_per_gb_usd=0.0,
        ops_fte_required=1.05,
        fabric_type="RoCEv2 / InfiniBand NDR",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=45,
        quota_lead_days_64gpu=90,
        eu_sovereign_no_us_reach=True,
        air_gap_capable=True,
        osi_only_control_plane=True,            # Apache-2.0 upstream RKE2
        immutable_os_native=False,
        layer_portability={
            "workload_manifests": 0.98,
            "gpu_scheduling_dra": 0.90,
            "network_cni_rdma": 0.82,
            "storage_csi": 0.85,
            "ingress_gateway": 0.88,
            "autoscaling_nodepool": 0.74,
            "iam_secrets_identity": 0.90,
            "bootstrap_iac_layer": 0.72,
        },
        exit_migration_eng_days=5.5,
        node_capex_usd=310_000.0,
        amortisation_months=36,
        colo_power_cooling_monthly_per_node_usd=2_450.0,
        enterprise_licence_monthly_per_node_usd=180.0,  # Optional Rancher Prime support band
    ),
    "bare_openshift": ProviderProfile(
        provider_id="bare_openshift",
        display_name="Bare Metal: Red Hat OpenShift Platform Plus",
        tier=HostingTier.BARE_METAL,
        gpu_hourly_ondemand_usd=0.0,
        gpu_hourly_1yr_reserved_usd=0.0,
        control_plane_monthly_usd=0.0,
        shared_storage_per_tb_month_usd=22.0,
        egress_per_gb_usd=0.004,
        inter_az_per_gb_usd=0.0,
        ops_fte_required=0.95,
        fabric_type="RoCEv2 / InfiniBand NDR",
        max_fabric_gbps_per_node=3200.0,
        quota_lead_days_8gpu=45,
        quota_lead_days_64gpu=90,
        eu_sovereign_no_us_reach=True,
        air_gap_capable=True,
        osi_only_control_plane=True,            # CoreOS/OKD OSI stack with commercial sub
        immutable_os_native=True,               # Red Hat Enterprise Linux CoreOS (ostree)
        layer_portability={
            "workload_manifests": 0.88,         # SCCs / Route API nuances
            "gpu_scheduling_dra": 0.82,
            "network_cni_rdma": 0.76,
            "storage_csi": 0.82,
            "ingress_gateway": 0.65,            # OpenShift Routes vs Gateway API
            "autoscaling_nodepool": 0.65,
            "iam_secrets_identity": 0.72,
            "bootstrap_iac_layer": 0.55,
        },
        exit_migration_eng_days=9.5,
        node_capex_usd=310_000.0,
        amortisation_months=36,
        colo_power_cooling_monthly_per_node_usd=2_450.0,
        enterprise_licence_monthly_per_node_usd=650.0,  # Commercial subscription per dual-socket node
    ),
}


@dataclass(frozen=True)
class ClusterDemand:
    """Workload demand specification for TCO and portability evaluation."""

    num_gpus: int                           # total GPUs (e.g., 8 for one 8x H100 node, 16, 64)
    utilisation_hours_per_month: float = HOURS_PER_MONTH
    use_reserved_pricing: bool = True
    shared_storage_tb: float = 20.0         # decimal TB of shared model/checkpoint storage
    monthly_egress_gb: float = 5_000.0      # decimal GB external internet egress
    monthly_inter_az_gb: float = 15_000.0   # decimal GB cross-AZ traffic (multi-AZ K8s clusters)
    fte_monthly_cost_usd: float = 2_829.0   # Saffron Ledger mid-band loaded FTE (case-ledger.md)
    require_eu_no_us_reach: bool = False
    require_air_gap: bool = False
    require_osi_only: bool = False
    max_exit_working_days: Optional[int] = None


@dataclass(frozen=True)
class TCOBreakdown:
    provider_id: str
    display_name: str
    tier: str
    compute_monthly_usd: float
    control_plane_monthly_usd: float
    storage_monthly_usd: float
    network_egress_monthly_usd: float
    inter_az_monthly_usd: float
    ops_labour_monthly_usd: float
    licence_monthly_usd: float
    total_monthly_usd: float
    total_36m_usd: float
    effective_usd_per_gpu_hour: float
    passes_policy_gates: bool
    failed_gates: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PortabilityAssessment:
    provider_id: str
    display_name: str
    manifest_portability_index: float       # 0.0 to 1.0 (higher = more portable)
    provider_coupled_fraction: float        # 1.0 - MPI
    exit_migration_eng_days: float
    quota_lead_days: int
    total_exit_working_days: float          # migration eng days (parallelisable ~0.6x) + quota lead
    portable_layers: List[str]
    coupled_layers: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def calculate_provider_tco(
    profile: ProviderProfile,
    demand: ClusterDemand,
) -> TCOBreakdown:
    """Compute monthly and 36-month TCO for a provider given cluster demand."""
    if demand.num_gpus <= 0:
        raise ValueError("num_gpus must be positive")
    if demand.utilisation_hours_per_month <= 0 or demand.utilisation_hours_per_month > HOURS_PER_MONTH:
        raise ValueError(f"utilisation_hours_per_month must be in (0, {HOURS_PER_MONTH}]")

    nodes_8gpu = (demand.num_gpus + 7) // 8

    if profile.tier == HostingTier.BARE_METAL:
        # Bare metal commits whole 8-GPU servers; amortised capex + colo power/cooling
        amortised_capex = (profile.node_capex_usd / profile.amortisation_months) * nodes_8gpu
        colo = profile.colo_power_cooling_monthly_per_node_usd * nodes_8gpu
        compute_monthly = amortised_capex + colo
        licence_monthly = profile.enterprise_licence_monthly_per_node_usd * nodes_8gpu
    else:
        hourly = (
            profile.gpu_hourly_1yr_reserved_usd
            if demand.use_reserved_pricing
            else profile.gpu_hourly_ondemand_usd
        )
        # Reserved pricing bills full 730h/month regardless of utilisation; on-demand bills active hours
        billed_hours = HOURS_PER_MONTH if demand.use_reserved_pricing else demand.utilisation_hours_per_month
        compute_monthly = demand.num_gpus * hourly * billed_hours
        licence_monthly = 0.0

    control_plane_monthly = profile.control_plane_monthly_usd
    storage_monthly = demand.shared_storage_tb * profile.shared_storage_per_tb_month_usd
    network_egress_monthly = demand.monthly_egress_gb * profile.egress_per_gb_usd
    inter_az_monthly = demand.monthly_inter_az_gb * profile.inter_az_per_gb_usd
    ops_labour_monthly = profile.ops_fte_required * demand.fte_monthly_cost_usd

    total_monthly = (
        compute_monthly
        + control_plane_monthly
        + storage_monthly
        + network_egress_monthly
        + inter_az_monthly
        + ops_labour_monthly
        + licence_monthly
    )
    total_36m = total_monthly * 36.0
    effective_per_gpu_hr = total_monthly / (demand.num_gpus * demand.utilisation_hours_per_month)

    failed_gates: List[str] = []
    if demand.require_eu_no_us_reach and not profile.eu_sovereign_no_us_reach:
        failed_gates.append("eu_sovereign_no_us_reach")
    if demand.require_air_gap and not profile.air_gap_capable:
        failed_gates.append("air_gap_capable")
    if demand.require_osi_only and not profile.osi_only_control_plane:
        failed_gates.append("osi_only_control_plane")

    port = assess_portability(profile, demand.num_gpus)
    if demand.max_exit_working_days is not None and port.total_exit_working_days > demand.max_exit_working_days:
        failed_gates.append(f"exit_days>{demand.max_exit_working_days}")

    return TCOBreakdown(
        provider_id=profile.provider_id,
        display_name=profile.display_name,
        tier=profile.tier.value,
        compute_monthly_usd=round(compute_monthly, 2),
        control_plane_monthly_usd=round(control_plane_monthly, 2),
        storage_monthly_usd=round(storage_monthly, 2),
        network_egress_monthly_usd=round(network_egress_monthly, 2),
        inter_az_monthly_usd=round(inter_az_monthly, 2),
        ops_labour_monthly_usd=round(ops_labour_monthly, 2),
        licence_monthly_usd=round(licence_monthly, 2),
        total_monthly_usd=round(total_monthly, 2),
        total_36m_usd=round(total_36m, 2),
        effective_usd_per_gpu_hour=round(effective_per_gpu_hr, 4),
        passes_policy_gates=len(failed_gates) == 0,
        failed_gates=failed_gates,
    )


def assess_portability(profile: ProviderProfile, num_gpus: int = 8) -> PortabilityAssessment:
    """Compute weighted Manifest Portability Index (MPI) and exit timeline."""
    if num_gpus <= 0:
        raise ValueError("num_gpus must be positive")

    mpi = 0.0
    portable_layers: List[str] = []
    coupled_layers: List[str] = []
    for layer, weight in PORTABILITY_LAYER_WEIGHTS.items():
        score = profile.layer_portability[layer]
        mpi += weight * score
        if score >= 0.75:
            portable_layers.append(layer)
        else:
            coupled_layers.append(layer)

    quota_days = profile.quota_lead_days_8gpu if num_gpus <= 8 else profile.quota_lead_days_64gpu
    # Assume 2 platform engineers execute IaC + workload cutover in parallel (0.6x serial calendar time)
    calendar_cutover_days = profile.exit_migration_eng_days * 0.6
    # Quota procurement runs partly in parallel with manifest adaptation; bound by max + 3 validation days
    total_exit_days = round(max(quota_days, calendar_cutover_days) + 3.0, 1)

    return PortabilityAssessment(
        provider_id=profile.provider_id,
        display_name=profile.display_name,
        manifest_portability_index=round(mpi, 4),
        provider_coupled_fraction=round(1.0 - mpi, 4),
        exit_migration_eng_days=profile.exit_migration_eng_days,
        quota_lead_days=quota_days,
        total_exit_working_days=total_exit_days,
        portable_layers=portable_layers,
        coupled_layers=coupled_layers,
    )


def compare_providers(
    demand: ClusterDemand,
    provider_ids: Optional[List[str]] = None,
) -> List[Dict[str, object]]:
    """Return sorted comparison rows combining TCO and portability across selected providers."""
    ids = provider_ids if provider_ids is not None else list(PROVIDERS.keys())
    rows: List[Dict[str, object]] = []
    for pid in ids:
        if pid not in PROVIDERS:
            raise KeyError(f"Unknown provider_id: {pid}")
        prof = PROVIDERS[pid]
        tco = calculate_provider_tco(prof, demand)
        port = assess_portability(prof, demand.num_gpus)
        rows.append({
            "provider_id": pid,
            "display_name": prof.display_name,
            "tier": prof.tier.value,
            "tco": tco.to_dict(),
            "portability": port.to_dict(),
        })
    rows.sort(key=lambda r: (not r["tco"]["passes_policy_gates"], r["tco"]["total_monthly_usd"]))
    return rows
