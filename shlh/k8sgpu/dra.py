"""Dynamic Resource Allocation (DRA) manifest generator/validator, topology evaluator,
and NVIDIA host-driver to container-CUDA compatibility checker.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import yaml


@dataclass(frozen=True)
class LabelExplosionMetrics:
    """Combinatorial comparison of legacy NFD node-label pools vs DRA DeviceClasses."""

    gpu_architectures: int
    vram_tiers: int
    topology_domains: int
    mig_configurations: int
    driver_branches: int
    legacy_node_pool_combinations: int
    dra_device_classes_needed: int
    reduction_factor: float


def calculate_label_explosion(
    gpu_architectures: int,
    vram_tiers: int,
    topology_domains: int,
    mig_configurations: int,
    driver_branches: int,
    workload_classes: int = 4,
) -> LabelExplosionMetrics:
    """Quantify static node-pool / label-matrix explosion under legacy Device Plugin."""
    for name, val in (
        ("gpu_architectures", gpu_architectures),
        ("vram_tiers", vram_tiers),
        ("topology_domains", topology_domains),
        ("mig_configurations", mig_configurations),
        ("driver_branches", driver_branches),
        ("workload_classes", workload_classes),
    ):
        if val < 1:
            raise ValueError(f"{name} must be >= 1, got {val}")

    legacy = (
        gpu_architectures
        * vram_tiers
        * topology_domains
        * mig_configurations
        * driver_branches
    )
    return LabelExplosionMetrics(
        gpu_architectures=gpu_architectures,
        vram_tiers=vram_tiers,
        topology_domains=topology_domains,
        mig_configurations=mig_configurations,
        driver_branches=driver_branches,
        legacy_node_pool_combinations=legacy,
        dra_device_classes_needed=workload_classes,
        reduction_factor=round(legacy / workload_classes, 2),
    )


@dataclass(frozen=True)
class DRAClassRequest:
    """Declarative request for generating Kubernetes resource.k8s.io/v1 DRA manifests."""

    class_name: str
    claim_template_name: str
    namespace: str
    workload_name: str
    container_image: str
    product_name: str
    min_memory_gib: int
    gpu_count: int = 1
    mig_profile: Optional[str] = None
    require_nvlink: bool = False
    min_cuda_driver: str = "550.54.15"
    cpu_cores: int = 8
    memory_gib: int = 32
    require_guaranteed_qos: bool = True
    api_version: str = "resource.k8s.io/v1"


def generate_dra_manifests(req: DRAClassRequest) -> Dict[str, Any]:
    """Generate DeviceClass, ResourceClaimTemplate, and Pod YAML manifests for NVIDIA DRA."""
    if req.gpu_count < 1:
        raise ValueError("gpu_count must be >= 1")
    if req.min_memory_gib < 1:
        raise ValueError("min_memory_gib must be >= 1")

    cel_clauses = [
        'device.driver == "gpu.nvidia.com"',
        f'device.attributes["gpu.nvidia.com"].productName == "{req.product_name}"',
        f'device.capacity["gpu.nvidia.com"].memory.compareTo(quantity("{req.min_memory_gib}Gi")) >= 0',
    ]
    if req.mig_profile:
        cel_clauses.append(
            f'device.attributes["gpu.nvidia.com"].migProfile == "{req.mig_profile}"'
        )
    else:
        cel_clauses.append('device.attributes["gpu.nvidia.com"].type == "gpu"')

    if req.require_nvlink:
        cel_clauses.append(
            'device.attributes["gpu.nvidia.com"].nvlinkDomain != ""'
        )

    cel_expr = " && ".join(cel_clauses)

    device_class: Dict[str, Any] = {
        "apiVersion": req.api_version,
        "kind": "DeviceClass",
        "metadata": {
            "name": req.class_name,
            "labels": {
                "shlh.io/managed-by": "k8sgpu",
                "shlh.io/min-driver": req.min_cuda_driver,
            },
        },
        "spec": {
            "selectors": [
                {
                    "cel": {
                        "expression": cel_expr,
                    }
                }
            ]
        },
    }

    device_request: Dict[str, Any] = {
        "name": "gpu",
        "deviceClassName": req.class_name,
        "allocationMode": "ExactCount",
        "count": req.gpu_count,
    }

    claim_spec: Dict[str, Any] = {
        "devices": {
            "requests": [device_request],
        }
    }
    if req.require_nvlink and req.gpu_count > 1:
        claim_spec["devices"]["constraints"] = [
            {
                "requests": ["gpu"],
                "matchAttribute": "gpu.nvidia.com/nvlinkDomain",
            }
        ]

    if req.mig_profile:
        claim_spec["devices"]["config"] = [
            {
                "requests": ["gpu"],
                "opaque": {
                    "driver": "gpu.nvidia.com",
                    "parameters": {
                        "apiVersion": "resource.nvidia.com/v1beta1",
                        "kind": "MigDeviceConfig",
                        "sharing": {"strategy": "None"},
                    },
                },
            }
        ]
    else:
        claim_spec["devices"]["config"] = [
            {
                "requests": ["gpu"],
                "opaque": {
                    "driver": "gpu.nvidia.com",
                    "parameters": {
                        "apiVersion": "resource.nvidia.com/v1beta1",
                        "kind": "GpuConfig",
                        "sharing": {"strategy": "None"},
                    },
                },
            }
        ]

    claim_template: Dict[str, Any] = {
        "apiVersion": req.api_version,
        "kind": "ResourceClaimTemplate",
        "metadata": {
            "name": req.claim_template_name,
            "namespace": req.namespace,
        },
        "spec": {
            "spec": claim_spec,
        },
    }

    container_resources: Dict[str, Any] = {
        "claims": [{"name": "gpu-claim"}],
        "requests": {
            "cpu": str(req.cpu_cores),
            "memory": f"{req.memory_gib}Gi",
        },
    }
    if req.require_guaranteed_qos:
        container_resources["limits"] = {
            "cpu": str(req.cpu_cores),
            "memory": f"{req.memory_gib}Gi",
        }

    pod_spec: Dict[str, Any] = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": req.workload_name,
            "namespace": req.namespace,
            "annotations": {
                "shlh.io/topology-policy": "single-numa-node",
            },
        },
        "spec": {
            "restartPolicy": "Always",
            "hostIPC": False,
            "containers": [
                {
                    "name": "inference-engine",
                    "image": req.container_image,
                    "resources": container_resources,
                }
            ],
            "resourceClaims": [
                {
                    "name": "gpu-claim",
                    "resourceClaimTemplateName": req.claim_template_name,
                }
            ],
        },
    }

    docs = [device_class, claim_template, pod_spec]
    yaml_text = yaml.safe_dump_all(docs, sort_keys=False)
    return {
        "device_class": device_class,
        "resource_claim_template": claim_template,
        "pod": pod_spec,
        "yaml": yaml_text,
    }


@dataclass(frozen=True)
class DRAValidationResult:
    """Result of linting a multi-document Kubernetes DRA YAML bundle."""

    valid: bool
    errors: Tuple[str, ...]
    warnings: Tuple[str, ...]
    document_kinds: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_dra_manifests(
    yaml_text: str,
    require_guaranteed_qos: bool = True,
) -> DRAValidationResult:
    """Validate DRA DeviceClass, ResourceClaim/Template, and Pod manifests."""
    errors: List[str] = []
    warnings: List[str] = []
    kinds: List[str] = []

    try:
        docs = [d for d in yaml.safe_load_all(yaml_text) if d is not None]
    except yaml.YAMLError as exc:
        return DRAValidationResult(
            valid=False,
            errors=(f"YAML parse error: {exc}",),
            warnings=(),
            document_kinds=(),
        )

    if not docs:
        return DRAValidationResult(
            valid=False,
            errors=("Manifest bundle is empty.",),
            warnings=(),
            document_kinds=(),
        )

    valid_dra_versions = {"resource.k8s.io/v1", "resource.k8s.io/v1beta1"}
    declared_classes: set[str] = set()
    declared_templates: set[str] = set()

    for doc in docs:
        if not isinstance(doc, dict):
            errors.append("Each YAML document must be a mapping.")
            continue
        kind = str(doc.get("kind", ""))
        api_version = str(doc.get("apiVersion", ""))
        kinds.append(kind)

        if kind == "DeviceClass":
            if api_version not in valid_dra_versions:
                errors.append(
                    f"DeviceClass uses unsupported/deprecated apiVersion '{api_version}'; "
                    f"expected 'resource.k8s.io/v1' (GA) or 'resource.k8s.io/v1beta1'."
                )
            meta = doc.get("metadata", {}) or {}
            name = meta.get("name")
            if not name:
                errors.append("DeviceClass missing metadata.name.")
            else:
                declared_classes.add(str(name))
            selectors = (doc.get("spec", {}) or {}).get("selectors", [])
            if not selectors:
                errors.append(f"DeviceClass '{name}' has no CEL selectors.")
            for sel in selectors:
                expr = ((sel or {}).get("cel", {}) or {}).get("expression", "")
                if "device.driver" not in expr:
                    errors.append(
                        f"DeviceClass '{name}' CEL expression must constrain device.driver."
                    )
                if 'quantity("' in expr and 'G")' in expr and 'Gi")' not in expr:
                    warnings.append(
                        f"DeviceClass '{name}' uses decimal 'G' quantity instead of binary 'Gi'."
                    )

        elif kind in ("ResourceClaimTemplate", "ResourceClaim"):
            if api_version not in valid_dra_versions:
                errors.append(
                    f"{kind} uses unsupported/deprecated apiVersion '{api_version}'."
                )
            meta = doc.get("metadata", {}) or {}
            if kind == "ResourceClaimTemplate" and meta.get("name"):
                declared_templates.add(str(meta["name"]))
            inner_spec = (
                (doc.get("spec", {}) or {}).get("spec", {})
                if kind == "ResourceClaimTemplate"
                else (doc.get("spec", {}) or {})
            )
            requests = ((inner_spec or {}).get("devices", {}) or {}).get("requests", [])
            if not requests:
                errors.append(f"{kind} missing spec.devices.requests.")
            for r in requests:
                dc_name = r.get("deviceClassName")
                if not dc_name:
                    errors.append(f"{kind} request missing deviceClassName.")
                elif declared_classes and dc_name not in declared_classes:
                    warnings.append(
                        f"{kind} references DeviceClass '{dc_name}' not defined in this bundle."
                    )

        elif kind == "Pod":
            spec = doc.get("spec", {}) or {}
            pod_claims = {
                c.get("name"): c for c in (spec.get("resourceClaims", []) or [])
            }
            if spec.get("hostIPC") is True:
                warnings.append(
                    "Pod enables hostIPC=true; verify this is not exposing an MPS daemon across untrusted tenants."
                )
            for c in spec.get("containers", []) or []:
                res = c.get("resources", {}) or {}
                limits = res.get("limits", {}) or {}
                reqs = res.get("requests", {}) or {}
                c_claims = res.get("claims", []) or []

                # Classic dual-allocation bug: both legacy nvidia.com/gpu and DRA claim
                has_legacy_gpu = any(
                    k.startswith("nvidia.com/") for k in list(limits.keys()) + list(reqs.keys())
                )
                if has_legacy_gpu and c_claims:
                    errors.append(
                        f"Container '{c.get('name')}' mixes legacy extended resource "
                        f"nvidia.com/* with DRA resourceClaims (double-allocation bug)."
                    )

                for cl in c_claims:
                    if cl.get("name") not in pod_claims:
                        errors.append(
                            f"Container '{c.get('name')}' references undeclared pod claim '{cl.get('name')}'."
                        )

                if require_guaranteed_qos:
                    cpu_req, cpu_lim = reqs.get("cpu"), limits.get("cpu")
                    mem_req, mem_lim = reqs.get("memory"), limits.get("memory")
                    if not (cpu_req and cpu_lim and mem_req and mem_lim):
                        errors.append(
                            f"Container '{c.get('name')}' is not Guaranteed QoS "
                            f"(requests and limits must both specify cpu and memory for TopologyManager single-numa-node)."
                        )
                    elif str(cpu_req) != str(cpu_lim) or str(mem_req) != str(mem_lim):
                        errors.append(
                            f"Container '{c.get('name')}' requests != limits; Guaranteed QoS violated."
                        )

            for claim_obj in pod_claims.values():
                tmpl = claim_obj.get("resourceClaimTemplateName")
                if tmpl and declared_templates and tmpl not in declared_templates:
                    errors.append(
                        f"Pod references ResourceClaimTemplate '{tmpl}' missing from bundle."
                    )

    return DRAValidationResult(
        valid=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        document_kinds=tuple(kinds),
    )


@dataclass(frozen=True)
class TopologyEvaluation:
    """Analytical host-to-device and inter-GPU topology model (SIMULATED Tier T0)."""

    interconnect: str
    topology_policy: str
    pod_qos: str
    tp_degree: int
    numa_aligned: bool
    effective_h2d_gbps: float
    effective_allreduce_busbw_gbps: float
    allreduce_step_ms: float  # Analytical ring AllReduce step for 64 MiB activation tensor
    relative_decode_slowdown: float
    notes: str


def evaluate_topology_placement(
    interconnect: str,
    topology_policy: str,
    pod_qos: str,
    tp_degree: int = 4,
    tensor_mib: float = 64.0,
) -> TopologyEvaluation:
    """Evaluate NUMA + PCIe/NVSwitch topology alignment for multi-GPU serving pods.

    Interconnects:
    - 'hgx_nvswitch': 8x H100/H200 HGX with 900 GB/s bidirectional NVLink (450 GB/s unidir)
    - 'pcie_gen5_dual_socket': 8x PCIe Gen5 x16 GPUs across 2 CPU NUMA sockets (no NVSwitch)

    Crucial Kubernetes invariant: kubelet TopologyManager 'single-numa-node' only enforces
    CPU+device NUMA alignment for Guaranteed QoS pods with integer CPU requests == limits!
    """
    if interconnect not in {"hgx_nvswitch", "pcie_gen5_dual_socket"}:
        raise ValueError(f"Unknown interconnect: {interconnect}")
    if topology_policy not in {"none", "best-effort", "restricted", "single-numa-node"}:
        raise ValueError(f"Unknown topology_policy: {topology_policy}")
    if pod_qos not in {"Guaranteed", "Burstable", "BestEffort"}:
        raise ValueError(f"Unknown pod_qos: {pod_qos}")
    if tp_degree not in {1, 2, 4, 8}:
        raise ValueError(f"tp_degree must be one of 1, 2, 4, 8; got {tp_degree}")

    # Single-NUMA alignment is enforced only when policy is restricted/single-numa-node AND QoS == Guaranteed
    numa_aligned = (
        topology_policy in {"restricted", "single-numa-node"}
        and pod_qos == "Guaranteed"
        and tp_degree <= 4
    )

    if interconnect == "hgx_nvswitch":
        # PCIe Gen5 x16 host-to-device ~52 GB/s local NUMA vs ~31 GB/s cross-NUMA UPI/xGMI hop
        h2d_gbps = 52.0 if numa_aligned or tp_degree == 8 else 31.0
        # NVSwitch gives flat ~380 GB/s effective unidirectional collective busbw across all 8 GPUs
        busbw_gbps = 380.0 if tp_degree > 1 else 0.0
        note = (
            "NVSwitch keeps inter-GPU collectives flat across sockets; NUMA alignment still protects "
            "CPU tokenisation, KV-cache offload, and PCIe H2D transfers."
        )
    else:
        # PCIe Gen5 without NVSwitch: same-socket PCIe switch ~48 GB/s; cross-NUMA QPI/UPI ~19 GB/s
        h2d_gbps = 48.0 if numa_aligned else 26.0
        if tp_degree == 1:
            busbw_gbps = 0.0
        elif numa_aligned:
            busbw_gbps = 46.0
        else:
            busbw_gbps = 19.0
        note = (
            "Without NVSwitch, unaligned scheduling (or Burstable/BestEffort QoS bypassing "
            "TopologyManager) forces TP AllReduce across CPU UPI/xGMI, cutting busbw from 46 to 19 GB/s."
        )

    if tp_degree == 1:
        allreduce_ms = 0.0
        slowdown = 1.00 if numa_aligned else 1.04
    else:
        # Ring AllReduce algorithmic bytes = 2 * (tp - 1) / tp * tensor_bytes
        tensor_gb = (tensor_mib * 1_048_576) / 1_000_000_000.0
        algo_bytes_gb = 2.0 * ((tp_degree - 1) / tp_degree) * tensor_gb
        allreduce_ms = round((algo_bytes_gb / busbw_gbps) * 1000.0 + 0.035, 4)
        # Baseline reference: HGX NVSwitch aligned step (~0.29 ms for 64 MiB TP=4)
        ref_ms = round((2.0 * (3 / 4) * tensor_gb / 380.0) * 1000.0 + 0.035, 4)
        # Modelled fraction of decode step spent in comms (~18% on baseline NVSwitch)
        slowdown = round(0.82 + 0.18 * (allreduce_ms / ref_ms) + (0.0 if numa_aligned else 0.03), 4)

    return TopologyEvaluation(
        interconnect=interconnect,
        topology_policy=topology_policy,
        pod_qos=pod_qos,
        tp_degree=tp_degree,
        numa_aligned=numa_aligned,
        effective_h2d_gbps=h2d_gbps,
        effective_allreduce_busbw_gbps=busbw_gbps,
        allreduce_step_ms=allreduce_ms,
        relative_decode_slowdown=slowdown,
        notes=note,
    )


# Mapping of NVIDIA Data Center driver branch major -> max native CUDA (major, minor)
DRIVER_MAX_CUDA: Dict[int, Tuple[int, int]] = {
    525: (12, 0),
    535: (12, 2),
    550: (12, 4),
    560: (12, 6),
    570: (12, 8),
    575: (12, 9),
    580: (13, 0),
}

ARCH_MIN_DRIVER: Dict[str, int] = {
    "A100": 450,
    "H100": 525,
    "H200": 550,
    "B200": 570,
}


@dataclass(frozen=True)
class CUDACompatibilityResult:
    """Verdict from checking host NVIDIA driver against container CUDA toolkit."""

    host_driver_branch: int
    host_max_native_cuda: str
    container_cuda: str
    gpu_arch: str
    datacenter_driver: bool
    cuda_compat_installed: bool
    status: str  # NATIVE_COMPATIBLE | FORWARD_COMPAT_OK | FORWARD_COMPAT_REQUIRED | INCOMPATIBLE_ARCH | INCOMPATIBLE_DRIVER
    admitted: bool
    remediation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _parse_cuda_version(version_str: str) -> Tuple[int, int]:
    parts = version_str.strip().split(".")
    if len(parts) < 2:
        raise ValueError(f"Invalid CUDA version string '{version_str}'; expected 'major.minor'")
    return int(parts[0]), int(parts[1])


def check_cuda_driver_compatibility(
    host_driver_branch: int,
    container_cuda: str,
    gpu_arch: str = "H100",
    datacenter_driver: bool = True,
    cuda_compat_installed: bool = False,
) -> CUDACompatibilityResult:
    """Evaluate NVIDIA CUDA backward (minor-version) and forward (`cuda-compat`) rules."""
    if host_driver_branch not in DRIVER_MAX_CUDA:
        raise ValueError(
            f"Unknown driver branch {host_driver_branch}; supported: {sorted(DRIVER_MAX_CUDA)}"
        )
    if gpu_arch not in ARCH_MIN_DRIVER:
        raise ValueError(
            f"Unknown GPU arch '{gpu_arch}'; supported: {sorted(ARCH_MIN_DRIVER)}"
        )

    c_major, c_minor = _parse_cuda_version(container_cuda)
    h_major, h_minor = DRIVER_MAX_CUDA[host_driver_branch]
    host_max_str = f"{h_major}.{h_minor}"
    min_arch_drv = ARCH_MIN_DRIVER[gpu_arch]

    # 1. Hardware architecture floor check
    if host_driver_branch < min_arch_drv:
        return CUDACompatibilityResult(
            host_driver_branch=host_driver_branch,
            host_max_native_cuda=host_max_str,
            container_cuda=container_cuda,
            gpu_arch=gpu_arch,
            datacenter_driver=datacenter_driver,
            cuda_compat_installed=cuda_compat_installed,
            status="INCOMPATIBLE_ARCH",
            admitted=False,
            remediation=(
                f"{gpu_arch} requires host driver branch >= R{min_arch_drv}; "
                f"upgrade GPU Operator driver DaemonSet before scheduling."
            ),
        )

    # 2. Native backward compatibility: host supports container's CUDA version directly
    if (c_major, c_minor) <= (h_major, h_minor):
        return CUDACompatibilityResult(
            host_driver_branch=host_driver_branch,
            host_max_native_cuda=host_max_str,
            container_cuda=container_cuda,
            gpu_arch=gpu_arch,
            datacenter_driver=datacenter_driver,
            cuda_compat_installed=cuda_compat_installed,
            status="NATIVE_COMPATIBLE",
            admitted=True,
            remediation="None; native CUDA backward minor-version compatibility applies.",
        )

    # 3. Same major version, container minor > host native minor -> Forward Compatibility path
    if c_major == h_major and c_minor > h_minor:
        if not datacenter_driver:
            return CUDACompatibilityResult(
                host_driver_branch=host_driver_branch,
                host_max_native_cuda=host_max_str,
                container_cuda=container_cuda,
                gpu_arch=gpu_arch,
                datacenter_driver=datacenter_driver,
                cuda_compat_installed=cuda_compat_installed,
                status="INCOMPATIBLE_DRIVER",
                admitted=False,
                remediation=(
                    "CUDA Forward Compatibility is only supported on NVIDIA Data Center / Tesla "
                    "LTS driver branches, not consumer GeForce drivers. Upgrade host driver."
                ),
            )
        if cuda_compat_installed:
            return CUDACompatibilityResult(
                host_driver_branch=host_driver_branch,
                host_max_native_cuda=host_max_str,
                container_cuda=container_cuda,
                gpu_arch=gpu_arch,
                datacenter_driver=datacenter_driver,
                cuda_compat_installed=cuda_compat_installed,
                status="FORWARD_COMPAT_OK",
                admitted=True,
                remediation=(
                    f"Container runs CUDA {container_cuda} on R{host_driver_branch} via "
                    f"cuda-compat user-mode libcuda.so; verify no new kernel-driver-only APIs are invoked."
                ),
            )
        return CUDACompatibilityResult(
            host_driver_branch=host_driver_branch,
            host_max_native_cuda=host_max_str,
            container_cuda=container_cuda,
            gpu_arch=gpu_arch,
            datacenter_driver=datacenter_driver,
            cuda_compat_installed=cuda_compat_installed,
            status="FORWARD_COMPAT_REQUIRED",
            admitted=False,
            remediation=(
                f"Container requires CUDA {container_cuda} > host R{host_driver_branch} native "
                f"{host_max_str}; install matching cuda-compat-{c_major}-{c_minor} package in image "
                f"and set LD_LIBRARY_PATH, or upgrade host driver."
            ),
        )

    # 4. Container CUDA major exceeds host CUDA major (e.g., CUDA 13.x on R550 CUDA 12.4)
    return CUDACompatibilityResult(
        host_driver_branch=host_driver_branch,
        host_max_native_cuda=host_max_str,
        container_cuda=container_cuda,
        gpu_arch=gpu_arch,
        datacenter_driver=datacenter_driver,
        cuda_compat_installed=cuda_compat_installed,
        status="INCOMPATIBLE_DRIVER",
        admitted=False,
        remediation=(
            f"Major CUDA mismatch (container {container_cuda} vs host native {host_max_str}); "
            f"cross-major execution requires upgrading the host driver DaemonSet."
        ),
    )
