"""Kubernetes LLM inference control-plane capability matrix and structural models.

All operational constants, component footprints, and capability scores in this
module are curated synthetic/reference engineering baselines (2026-2027) used for
Tier T0 CPU architectural modelling in Unit 77 (Consolidated Chapter 19.6) of
*The Self-Hosted LLM Handbook*.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Tuple


# Conversion constants: decimal GB (10^9 B) vs binary GiB (2^30 B)
BYTES_PER_GB_DEC: int = 1_000_000_000
BYTES_PER_GIB_BIN: int = 1_073_741_824
GIB_TO_GB: float = BYTES_PER_GIB_BIN / BYTES_PER_GB_DEC  # 1.073741824

# Cognitive-load model coefficients (FTE-months per calendar month)
# FTE_ops(p, K) = f_base + f_crd * N_crd + f_comp * N_comp
#                 + f_skew * kappa_skew + f_gpu * log2(max(2, K))
COGNITIVE_LOAD_COEFFS: Dict[str, float] = {
    "f_base": 0.14,   # Baseline K8s cluster, GPU driver, image & TLS hygiene
    "f_crd": 0.022,   # Schema lifecycle, RBAC & controller debugging per CRD
    "f_comp": 0.018,  # Always-on control-plane pod / broker / webhook surface
    "f_skew": 0.090,  # API-skew coupling across 3x/year K8s minor upgrades
    "f_gpu": 0.025,   # Fleet-scale operational slope per doubling of GPUs
}

# Canonical nine evaluation criteria (all scored 0.0 to 10.0, higher is better)
CRITERIA_KEYS: Tuple[str, ...] = (
    "prefix_kv_routing",
    "lora_multiplexing",
    "disaggregated_pd",
    "multinode_orchestration",
    "scale_to_zero",
    "hardware_portability",
    "vendor_independence",
    "operational_simplicity",
    "airgap_sovereignty",
)

CRITERIA_LABELS: Dict[str, str] = {
    "prefix_kv_routing": "Prefix-cache & KV-aware routing",
    "lora_multiplexing": "Multi-LoRA adapter multiplexing",
    "disaggregated_pd": "Disaggregated P/D support",
    "multinode_orchestration": "Multi-node TP/PP/EP orchestration",
    "scale_to_zero": "Scale-to-zero & burst elasticity",
    "hardware_portability": "Accelerator portability (NVIDIA/AMD/Gaudi)",
    "vendor_independence": "Open governance & low lock-in",
    "operational_simplicity": "Low CRD footprint & cognitive load",
    "airgap_sovereignty": "Air-gap & OSI-only sovereignty",
}


@dataclass(frozen=True)
class ControlPlaneSpec:
    """Engineering and capability specification for an inference control plane."""

    key: str
    name: str
    short_name: str
    licence_class: str  # "osi_pure" | "osi_control_cuda_coupled" | "proprietary_vendor"
    osi_only_compliant: bool
    airgap_clean: bool
    crd_count: int
    control_plane_components: int
    control_plane_ram_gib: float
    control_plane_vcpu: float
    upgrade_skew_coupling: float  # 0.0 (decoupled) to 1.0 (tightly coupled)
    # Cold-start control-plane wake-up overhead (seconds, excluding weight hydration)
    scale_to_zero_cp_overhead_s: float
    supports_nvidia_cuda: bool
    supports_amd_rocm: bool
    supports_intel_gaudi: bool
    # Fraction [0.0, 1.0] of multi-silicon price-performance arbitrage capturable
    # without rewriting the control plane
    silicon_arbitrage_capture: float
    # Direct software licence fee per GPU-year (USD, synthetic planning figure)
    licence_usd_per_gpu_year: float
    # Migration / exit structural parameters
    exit_manifest_eng_days: float
    exit_adapter_eng_days: float
    exit_qualification_eng_days: float
    exit_dual_run_weeks: float
    exit_contract_notice_days: int
    exit_contract_penalty_usd: float
    # Capability scores in [0.0, 10.0]
    scores: Dict[str, float]
    summary_strengths: str
    summary_risks: str

    def control_plane_ram_gb(self) -> float:
        """Convert binary GiB control-plane memory footprint to decimal GB."""
        return self.control_plane_ram_gib * GIB_TO_GB

    def cognitive_load_fte(self, gpu_count: int) -> float:
        """Compute steady-state platform operations FTE for a fleet of `gpu_count` GPUs.

        Formula (derived in Section 77.2):
            FTE_ops = f_base + f_crd * N_crd + f_comp * N_comp
                      + f_skew * kappa_skew + f_gpu * log2(max(2, K))

        For vendor managed/NIM profiles, `f_base` still reflects cluster/integration
        governance, while lower CRD/component count or higher coupling shifts the sum.
        """
        if gpu_count < 1:
            raise ValueError("gpu_count must be >= 1")
        c = COGNITIVE_LOAD_COEFFS
        return (
            c["f_base"]
            + c["f_crd"] * self.crd_count
            + c["f_comp"] * self.control_plane_components
            + c["f_skew"] * self.upgrade_skew_coupling
            + c["f_gpu"] * math.log2(max(2, gpu_count))
        )

    def scale_to_zero_total_s(
        self,
        model_weights_gb_dec: float = 30.7,
        nvme_read_gb_per_s: float = 4.5,
        cuda_graph_s: float = 12.2,
    ) -> float:
        """Estimate 0-to-1 cold wake-up time (seconds) from node-local NVMe.

        Combines control-plane wake-up overhead (`scale_to_zero_cp_overhead_s`)
        with local NVMe weight hydration (`model_weights_gb_dec / nvme_read_gb_per_s`)
        and engine graph/KV initialisation (`cuda_graph_s`).
        """
        if model_weights_gb_dec <= 0 or nvme_read_gb_per_s <= 0 or cuda_graph_s < 0:
            raise ValueError("Physical cold-start parameters must be positive.")
        hydrate_s = model_weights_gb_dec / nvme_read_gb_per_s
        return self.scale_to_zero_cp_overhead_s + hydrate_s + cuda_graph_s

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def build_control_plane_catalogue() -> Dict[str, ControlPlaneSpec]:
    """Return the six reference Kubernetes inference control planes for Unit 77."""
    specs: List[ControlPlaneSpec] = [
        ControlPlaneSpec(
            key="raw_k8s_lws",
            name="Raw Kubernetes Deployments / LeaderWorkerSet",
            short_name="Raw K8s + LWS",
            licence_class="osi_pure",
            osi_only_compliant=True,
            airgap_clean=True,
            crd_count=1,  # LeaderWorkerSet only
            control_plane_components=2,  # lws-controller-manager + standard ingress/gateway
            control_plane_ram_gib=0.45,
            control_plane_vcpu=0.50,
            upgrade_skew_coupling=0.15,
            scale_to_zero_cp_overhead_s=5.5,  # KEDA HTTP add-on or HPA external metric poll
            supports_nvidia_cuda=True,
            supports_amd_rocm=True,
            supports_intel_gaudi=True,
            silicon_arbitrage_capture=0.95,
            licence_usd_per_gpu_year=0.0,
            exit_manifest_eng_days=3.0,
            exit_adapter_eng_days=2.0,
            exit_qualification_eng_days=4.0,
            exit_dual_run_weeks=1.0,
            exit_contract_notice_days=0,
            exit_contract_penalty_usd=0.0,
            scores={
                "prefix_kv_routing": 1.5,
                "lora_multiplexing": 3.5,
                "disaggregated_pd": 2.0,
                "multinode_orchestration": 7.5,
                "scale_to_zero": 4.0,
                "hardware_portability": 9.6,
                "vendor_independence": 9.8,
                "operational_simplicity": 9.4,
                "airgap_sovereignty": 9.8,
            },
            summary_strengths=(
                "Minimal 1-CRD surface (LWS), zero third-party brokers, trivial air-gap "
                "auditability, and near-zero exit cost."
            ),
            summary_risks=(
                "Blind L4/L7 load balancing destroys prefix-cache locality across >=4 replicas, "
                "lacks adapter-aware routing, and provides no P/D disaggregation planner."
            ),
        ),
        ControlPlaneSpec(
            key="llmd_gaie",
            name="llm-d (Kubernetes GAIE + vLLM P/D + NIXL + LWS)",
            short_name="llm-d + GAIE",
            licence_class="osi_pure",
            osi_only_compliant=True,
            airgap_clean=True,
            crd_count=4,  # InferencePool, InferenceObjective, LeaderWorkerSet, RoutingConfig
            control_plane_components=5,  # Envoy GW, EPP, LWS ctrl, GAIE ctrl, routing sidecar mgr
            control_plane_ram_gib=1.85,
            control_plane_vcpu=2.00,
            upgrade_skew_coupling=0.40,
            scale_to_zero_cp_overhead_s=4.0,  # KEDA + EPP pool readiness discovery
            supports_nvidia_cuda=True,
            supports_amd_rocm=True,
            supports_intel_gaudi=True,
            silicon_arbitrage_capture=0.88,
            licence_usd_per_gpu_year=0.0,
            exit_manifest_eng_days=6.0,
            exit_adapter_eng_days=4.0,
            exit_qualification_eng_days=6.0,
            exit_dual_run_weeks=1.5,
            exit_contract_notice_days=0,
            exit_contract_penalty_usd=0.0,
            scores={
                "prefix_kv_routing": 9.2,
                "lora_multiplexing": 9.0,
                "disaggregated_pd": 9.0,
                "multinode_orchestration": 9.2,
                "scale_to_zero": 5.8,
                "hardware_portability": 8.8,
                "vendor_independence": 9.1,
                "operational_simplicity": 7.1,
                "airgap_sovereignty": 8.9,
            },
            summary_strengths=(
                "Built directly on standard Kubernetes Gateway API Inference Extension, "
                "progressive well-lit paths (Path 1->2->3), strong prefix/LoRA routing, "
                "Apache-2.0 governance, and multi-accelerator vLLM portability."
            ),
            summary_risks=(
                "Rapidly evolving Gateway API / EPP schemas require disciplined minor-version "
                "pinning; P/D Path 2 still relies on RDMA/NIXL transport tuning."
            ),
        ),
        ControlPlaneSpec(
            key="kserve",
            name="KServe (RawDeployment / Knative / ModelMesh / InferenceGraph)",
            short_name="KServe",
            licence_class="osi_pure",
            osi_only_compliant=True,
            airgap_clean=True,
            crd_count=7,  # InferenceService, ServingRuntime, ClusterServingRuntime, InferenceGraph, TrainedModel, LocalModelCache, LLMInferenceService
            control_plane_components=8,  # KServe ctrl, webhook, Knative serving/activator/autoscaler, Istio/GW, ModelMesh, storage-initializer
            control_plane_ram_gib=3.40,
            control_plane_vcpu=3.50,
            upgrade_skew_coupling=0.70,
            scale_to_zero_cp_overhead_s=2.2,  # Native Knative Activator buffer + fast scale-from-zero
            supports_nvidia_cuda=True,
            supports_amd_rocm=True,
            supports_intel_gaudi=True,
            silicon_arbitrage_capture=0.85,
            licence_usd_per_gpu_year=0.0,
            exit_manifest_eng_days=12.0,
            exit_adapter_eng_days=8.0,
            exit_qualification_eng_days=7.0,
            exit_dual_run_weeks=2.0,
            exit_contract_notice_days=0,
            exit_contract_penalty_usd=0.0,
            scores={
                "prefix_kv_routing": 6.0,
                "lora_multiplexing": 7.4,
                "disaggregated_pd": 5.5,
                "multinode_orchestration": 6.8,
                "scale_to_zero": 9.2,
                "hardware_portability": 8.6,
                "vendor_independence": 8.8,
                "operational_simplicity": 5.4,
                "airgap_sovereignty": 8.2,
            },
            summary_strengths=(
                "Best-in-class scale-to-zero via Knative, mature CNCF/LF AI governance, "
                "and unified serving across classical ML (XGBoost/ONNX/Triton) plus LLMs."
            ),
            summary_risks=(
                "Heavy 7-CRD footprint and four overlapping deployment modes (RawDeployment, "
                "Serverless/Knative, ModelMesh, LLMInferenceService) create high cognitive load."
            ),
        ),
        ControlPlaneSpec(
            key="ray_serve_llm",
            name="Ray Serve LLM (KubeRay + Actor Scheduling & Autoscaling)",
            short_name="Ray Serve LLM",
            licence_class="osi_pure",
            osi_only_compliant=True,
            airgap_clean=True,
            crd_count=3,  # RayCluster, RayJob, RayService
            control_plane_components=6,  # KubeRay operator, Ray Head, GCS, Ray Dashboard, Serve Controller, HTTP Proxy actors
            control_plane_ram_gib=4.20,
            control_plane_vcpu=4.00,
            upgrade_skew_coupling=0.60,
            scale_to_zero_cp_overhead_s=7.8,  # KubeRay worker autoscaler + GCS registration + actor placement
            supports_nvidia_cuda=True,
            supports_amd_rocm=True,
            supports_intel_gaudi=True,
            silicon_arbitrage_capture=0.82,
            licence_usd_per_gpu_year=0.0,
            exit_manifest_eng_days=11.0,
            exit_adapter_eng_days=12.0,  # Python @serve.deployment & actor DAG rewrite
            exit_qualification_eng_days=8.0,
            exit_dual_run_weeks=2.5,
            exit_contract_notice_days=0,
            exit_contract_penalty_usd=0.0,
            scores={
                "prefix_kv_routing": 7.6,
                "lora_multiplexing": 8.5,
                "disaggregated_pd": 7.5,
                "multinode_orchestration": 8.8,
                "scale_to_zero": 6.8,
                "hardware_portability": 8.2,
                "vendor_independence": 8.0,
                "operational_simplicity": 5.8,
                "airgap_sovereignty": 7.8,
            },
            summary_strengths=(
                "Programmable Python actor graphs, native multi-node placement groups, "
                "strong @serve.multiplexed LoRA routing, and seamless fusion with RL/batch jobs."
            ),
            summary_risks=(
                "Dual-scheduler mental model (Kubernetes scheduler + Ray GCS) complicates "
                "debugging, adds a stateful Ray Head HA surface, and couples app code to Ray APIs."
            ),
        ),
        ControlPlaneSpec(
            key="nvidia_dynamo",
            name="NVIDIA Dynamo (Disaggregated Planner, KV Router & NIXL)",
            short_name="NVIDIA Dynamo",
            licence_class="osi_control_cuda_coupled",
            osi_only_compliant=True,  # Core control plane is Apache-2.0, though runtime leans heavily on CUDA/TRT-LLM
            airgap_clean=True,
            crd_count=5,  # DynamoGraphDeployment, DynamoComponentDeployment, DynamoGraphDeploymentRequest, DynamoModel, Grove/LWS
            control_plane_components=9,  # Operator, Frontend/Router, Planner, KV Indexer, NATS JetStream, etcd, Grove/LWS, NIXL daemon, metrics
            control_plane_ram_gib=3.90,
            control_plane_vcpu=4.00,
            upgrade_skew_coupling=0.75,
            scale_to_zero_cp_overhead_s=6.0,  # Planner trigger + NATS/etcd discovery + NIXL registration
            supports_nvidia_cuda=True,
            supports_amd_rocm=False,
            supports_intel_gaudi=False,
            silicon_arbitrage_capture=0.15,  # Tight NVIDIA CUDA / NVLink / TRT-LLM / NIXL gravity
            licence_usd_per_gpu_year=0.0,  # Apache-2.0 open source control plane (NIM/NVAIE optional)
            exit_manifest_eng_days=14.0,
            exit_adapter_eng_days=11.0,
            exit_qualification_eng_days=9.0,
            exit_dual_run_weeks=3.0,
            exit_contract_notice_days=0,
            exit_contract_penalty_usd=0.0,
            scores={
                "prefix_kv_routing": 9.6,
                "lora_multiplexing": 7.0,
                "disaggregated_pd": 9.7,
                "multinode_orchestration": 9.5,
                "scale_to_zero": 5.2,
                "hardware_portability": 2.2,
                "vendor_independence": 4.8,
                "operational_simplicity": 4.7,
                "airgap_sovereignty": 6.8,
            },
            summary_strengths=(
                "Highest disaggregated P/D planner sophistication, exact KV-event routing, "
                "hierarchical KVBM offloading, and peak throughput on large NVIDIA Hopper/Blackwell fleets."
            ),
            summary_risks=(
                "High operational footprint (NATS + etcd + planner + router), weak non-NVIDIA "
                "portability (effectively locks silicon strategy to CUDA/NVLink), and fast-moving APIs."
            ),
        ),
        ControlPlaneSpec(
            key="vendor_managed",
            name="Vendor Microservices & Managed Endpoints (NVIDIA NIM / Cloud Managed)",
            short_name="Vendor NIM / Managed",
            licence_class="proprietary_vendor",
            osi_only_compliant=False,
            airgap_clean=False,  # NGC entitlement / cloud control-plane telemetry & proprietary licence
            crd_count=4,  # NIMCache, NIMService, NIMPipeline, NGC/IAM secret operator
            control_plane_components=4,  # Operator, cache controller, licence/telemetry proxy, gateway
            control_plane_ram_gib=2.10,
            control_plane_vcpu=2.00,
            upgrade_skew_coupling=0.55,
            scale_to_zero_cp_overhead_s=3.2,
            supports_nvidia_cuda=True,
            supports_amd_rocm=False,
            supports_intel_gaudi=False,
            silicon_arbitrage_capture=0.05,
            licence_usd_per_gpu_year=4500.0,  # Synthetic illustrative NVIDIA AI Enterprise list band
            exit_manifest_eng_days=16.0,
            exit_adapter_eng_days=14.0,
            exit_qualification_eng_days=10.0,
            exit_dual_run_weeks=4.0,
            exit_contract_notice_days=30,
            exit_contract_penalty_usd=18000.0,  # Synthetic early-exit / true-up friction
            scores={
                "prefix_kv_routing": 6.5,
                "lora_multiplexing": 6.5,
                "disaggregated_pd": 5.0,
                "multinode_orchestration": 7.0,
                "scale_to_zero": 7.8,
                "hardware_portability": 1.2,
                "vendor_independence": 1.5,
                "operational_simplicity": 8.0,
                "airgap_sovereignty": 1.5,
            },
            summary_strengths=(
                "Fastest initial time-to-first-deployment with vendor-tuned TensorRT profiles, "
                "commercial SLA support, and lower day-1 cluster engineering effort."
            ),
            summary_risks=(
                "Recurring per-GPU software licence tax (USD 4,500/GPU-yr planning band), "
                "strict vendor/silicon lock-in, fails OSI-only air-gap rules, and longest exit timeline."
            ),
        ),
    ]
    catalogue: Dict[str, ControlPlaneSpec] = {}
    for spec in specs:
        for crit in CRITERIA_KEYS:
            val = spec.scores.get(crit)
            if val is None or not (0.0 <= val <= 10.0):
                raise ValueError(f"Invalid score for {spec.key}.{crit}: {val}")
        catalogue[spec.key] = spec
    return catalogue
