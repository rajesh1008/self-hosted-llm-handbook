"""Hardening linter and compliance scorer for GPU Kubernetes inference pods and nodes.

Implements Pod Security Standards (Restricted profile), CIS Kubernetes Benchmark,
NSA-CISA Kubernetes Hardening Guide, and minimal NVIDIA CDI / GPU device-plugin
exposure checks for self-hosted LLM deployments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Tuple


SEVERITY_WEIGHTS: Dict[str, int] = {
    "CRITICAL": 25,
    "HIGH": 15,
    "MEDIUM": 8,
    "LOW": 4,
}

SHA256_DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")

DANGEROUS_NVIDIA_CAPS = {"all", "compat32", "display", "graphics", "video", "ngx"}
ALLOWED_NVIDIA_CAPS = {"compute", "utility"}


@dataclass(frozen=True)
class VolumeMountSpec:
    """Volume mount declared on an inference container."""

    name: str
    mount_path: str
    volume_type: str  # "emptyDir", "tmpfs", "csi", "configMap", "secret", "pvc", "hostPath"
    read_only: bool = True
    size_limit_mib: Optional[int] = None
    host_path: Optional[str] = None


@dataclass(frozen=True)
class PodSecuritySpec:
    """Security-relevant subset of a Kubernetes GPU inference Pod specification."""

    name: str
    namespace: str
    image: str
    run_as_non_root: bool = False
    run_as_user: int = 0
    fs_group: int = 0
    allow_privilege_escalation: bool = True
    privileged: bool = False
    read_only_root_filesystem: bool = False
    capabilities_drop: Tuple[str, ...] = ()
    capabilities_add: Tuple[str, ...] = ()
    seccomp_profile: str = "Unconfined"  # "RuntimeDefault", "Localhost", "Unconfined"
    proc_mount: str = "Default"
    host_network: bool = False
    host_pid: bool = False
    host_ipc: bool = False
    automount_service_account_token: bool = True
    gpu_count: int = 1
    gpu_exposure_mode: str = "device-plugin"  # "cdi", "device-plugin", "host-dev-mount"
    nvidia_driver_capabilities: Tuple[str, ...] = ("all",)
    volumes: Tuple[VolumeMountSpec, ...] = ()


@dataclass(frozen=True)
class GpuNodeSpec:
    """Security-relevant configuration of a Kubernetes GPU worker node."""

    node_name: str
    kubelet_anonymous_auth: bool = False
    kubelet_read_only_port: int = 0
    kubelet_protect_kernel_defaults: bool = True
    kernel_core_pattern_disabled: bool = True
    nvidia_cdi_enabled: bool = True
    nvidia_driver_pinned: bool = True
    imds_hop_limit: int = 1  # 1 blocks container SSRF; 0 means air-gapped / no IMDS
    etcd_encryption_kms_v2: bool = True
    audit_policy_enabled: bool = True
    network_policy_enforced: bool = True


@dataclass(frozen=True)
class HardeningFinding:
    """Single rule evaluation finding from the pod or node hardening linter."""

    rule_id: str
    control_framework: str  # e.g., "PSS-Restricted", "CIS-5.2.6", "NSA-CISA", "NVIDIA-CDI"
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "LOW"
    passed: bool
    weight: int
    message: str
    remediation: str


@dataclass(frozen=True)
class HardeningReport:
    """Aggregated security posture report for a Pod or GPU Node."""

    target_name: str
    target_kind: str  # "Pod" or "GpuNode"
    compliance_pct: float
    risk_score: int  # 0 to 100 (100 = fully hardened, floor 0)
    pss_restricted_pass: bool
    cis_pass: bool
    nsa_cisa_pass: bool
    passed_count: int
    failed_count: int
    critical_failures: int
    high_failures: int
    findings: Tuple[HardeningFinding, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "target_name": self.target_name,
            "target_kind": self.target_kind,
            "compliance_pct": round(self.compliance_pct, 2),
            "risk_score": self.risk_score,
            "pss_restricted_pass": self.pss_restricted_pass,
            "cis_pass": self.cis_pass,
            "nsa_cisa_pass": self.nsa_cisa_pass,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "critical_failures": self.critical_failures,
            "high_failures": self.high_failures,
            "failed_rules": [f.rule_id for f in self.findings if not f.passed],
        }


def _build_report(
    target_name: str,
    target_kind: str,
    findings: List[HardeningFinding],
) -> HardeningReport:
    total_weight = sum(f.weight for f in findings)
    passed_weight = sum(f.weight for f in findings if f.passed)
    failed_weight = total_weight - passed_weight
    compliance_pct = (100.0 * passed_weight / total_weight) if total_weight > 0 else 100.0
    risk_score = max(0, 100 - failed_weight)

    pss_pass = all(
        f.passed for f in findings if f.control_framework.startswith("PSS-Restricted")
    )
    cis_pass = all(f.passed for f in findings if f.control_framework.startswith("CIS"))
    nsa_pass = all(
        f.passed
        for f in findings
        if f.control_framework.startswith(("NSA-CISA", "PSS-Restricted", "NVIDIA-CDI"))
    )

    passed_count = sum(1 for f in findings if f.passed)
    failed_count = len(findings) - passed_count
    critical_failures = sum(
        1 for f in findings if not f.passed and f.severity == "CRITICAL"
    )
    high_failures = sum(1 for f in findings if not f.passed and f.severity == "HIGH")

    return HardeningReport(
        target_name=target_name,
        target_kind=target_kind,
        compliance_pct=compliance_pct,
        risk_score=risk_score,
        pss_restricted_pass=pss_pass,
        cis_pass=cis_pass,
        nsa_cisa_pass=nsa_pass,
        passed_count=passed_count,
        failed_count=failed_count,
        critical_failures=critical_failures,
        high_failures=high_failures,
        findings=tuple(findings),
    )


def lint_inference_pod(spec: PodSecuritySpec) -> HardeningReport:
    """Evaluate a Kubernetes GPU inference pod against PSS Restricted, CIS, NSA-CISA, and CDI rules."""
    findings: List[HardeningFinding] = []

    def add(
        rule_id: str,
        framework: str,
        severity: str,
        passed: bool,
        message: str,
        remediation: str,
    ) -> None:
        findings.append(
            HardeningFinding(
                rule_id=rule_id,
                control_framework=framework,
                severity=severity,
                passed=passed,
                weight=SEVERITY_WEIGHTS[severity],
                message=message,
                remediation=remediation,
            )
        )

    # 1. Non-root execution
    non_root_ok = spec.run_as_non_root and spec.run_as_user >= 1000
    add(
        "POD-001",
        "PSS-Restricted",
        "CRITICAL",
        non_root_ok,
        (
            f"Container runs as non-root UID {spec.run_as_user}."
            if non_root_ok
            else f"Container may run as root (runAsNonRoot={spec.run_as_non_root}, runAsUser={spec.run_as_user})."
        ),
        "Set securityContext.runAsNonRoot: true and runAsUser: 10001 (UID >= 1000).",
    )

    # 2. Disallow privilege escalation
    no_priv_esc = not spec.allow_privilege_escalation
    add(
        "POD-002",
        "PSS-Restricted",
        "CRITICAL",
        no_priv_esc,
        (
            "Privilege escalation is disabled."
            if no_priv_esc
            else "allowPrivilegeEscalation is true, permitting setuid/capability gain."
        ),
        "Set securityContext.allowPrivilegeEscalation: false.",
    )

    # 3. Disallow privileged container
    no_priv = not spec.privileged
    add(
        "POD-003",
        "PSS-Restricted",
        "CRITICAL",
        no_priv,
        (
            "Container is unprivileged."
            if no_priv
            else "Container runs in privileged mode with full host device access."
        ),
        "Set securityContext.privileged: false and expose GPUs solely via CDI or NVIDIA device plugin.",
    )

    # 4. Drop ALL Linux capabilities and add none
    dropped_all = "ALL" in {c.upper() for c in spec.capabilities_drop}
    added_none = len(spec.capabilities_add) == 0
    caps_ok = dropped_all and added_none
    add(
        "POD-004",
        "PSS-Restricted",
        "CRITICAL",
        caps_ok,
        (
            "All Linux capabilities dropped with zero capabilities added."
            if caps_ok
            else f"Capabilities misconfigured (drop={spec.capabilities_drop}, add={spec.capabilities_add})."
        ),
        "Set capabilities.drop: ['ALL'] and remove all entries from capabilities.add.",
    )

    # 5. Seccomp profile RuntimeDefault or Localhost
    seccomp_ok = spec.seccomp_profile in {"RuntimeDefault", "Localhost"}
    add(
        "POD-005",
        "PSS-Restricted",
        "HIGH",
        seccomp_ok,
        (
            f"Seccomp profile is enforced ({spec.seccomp_profile})."
            if seccomp_ok
            else f"Seccomp profile is {spec.seccomp_profile}, leaving syscalls unfiltered."
        ),
        "Set securityContext.seccompProfile.type: RuntimeDefault (or a vetted Localhost profile).",
    )

    # 6. Read-only root filesystem
    add(
        "POD-006",
        "NSA-CISA",
        "HIGH",
        spec.read_only_root_filesystem,
        (
            "Root filesystem is mounted read-only."
            if spec.read_only_root_filesystem
            else "Root filesystem is writable, enabling runtime binary/weight tampering."
        ),
        "Set securityContext.readOnlyRootFilesystem: true and mount bounded tmpfs/emptyDir for scratch.",
    )

    # 7. Disallow host namespaces (hostNetwork, hostPID, hostIPC)
    host_ns_ok = not (spec.host_network or spec.host_pid or spec.host_ipc)
    add(
        "POD-007",
        "PSS-Restricted",
        "CRITICAL",
        host_ns_ok,
        (
            "Pod is isolated from host network, PID, and IPC namespaces."
            if host_ns_ok
            else (
                f"Host namespace shared (hostNetwork={spec.host_network}, "
                f"hostPID={spec.host_pid}, hostIPC={spec.host_ipc})."
            )
        ),
        "Set hostNetwork: false, hostPID: false, and hostIPC: false.",
    )

    # 8. No hostPath volumes
    host_paths = [v for v in spec.volumes if v.volume_type == "hostPath"]
    no_host_path = len(host_paths) == 0
    add(
        "POD-008",
        "PSS-Restricted",
        "CRITICAL",
        no_host_path,
        (
            "No hostPath volumes mounted."
            if no_host_path
            else f"Found {len(host_paths)} hostPath mount(s): {[v.mount_path for v in host_paths]}."
        ),
        "Remove hostPath volumes; mount model weights via read-only PVC or OCI image volume and scratch via bounded emptyDir/tmpfs.",
    )

    # 9. Writable emptyDir/tmpfs volumes must carry explicit sizeLimit bounds
    unbounded_scratch = [
        v
        for v in spec.volumes
        if v.volume_type in {"emptyDir", "tmpfs"}
        and not v.read_only
        and (v.size_limit_mib is None or v.size_limit_mib <= 0)
    ]
    bounded_scratch_ok = len(unbounded_scratch) == 0
    add(
        "POD-009",
        "CIS-5.2",
        "MEDIUM",
        bounded_scratch_ok,
        (
            "All writable scratch volumes carry explicit sizeLimit bounds."
            if bounded_scratch_ok
            else f"Unbounded writable scratch volume(s): {[v.mount_path for v in unbounded_scratch]}."
        ),
        "Set explicit sizeLimit on every writable emptyDir/tmpfs mount to prevent node memory/disk exhaustion.",
    )

    # 10. Immutable image digest pinning
    digest_pinned = bool(SHA256_DIGEST_RE.search(spec.image))
    add(
        "POD-010",
        "CIS-5.5",
        "HIGH",
        digest_pinned,
        (
            "Container image is pinned by immutable SHA-256 digest."
            if digest_pinned
            else f"Image '{spec.image}' uses a mutable tag instead of an immutable @sha256 digest."
        ),
        "Pin container images by digest (registry/repo@sha256:<64-hex>) verified against the signed release manifest.",
    )

    # 11. Minimal NVIDIA GPU exposure via CDI or device plugin + restricted driver capabilities
    caps_lower = {c.lower() for c in spec.nvidia_driver_capabilities}
    gpu_mode_ok = spec.gpu_exposure_mode in {"cdi", "device-plugin"}
    nvidia_caps_ok = (
        len(caps_lower) > 0
        and caps_lower.issubset(ALLOWED_NVIDIA_CAPS)
        and caps_lower.isdisjoint(DANGEROUS_NVIDIA_CAPS)
    )
    gpu_hardened = (spec.gpu_count == 0) or (gpu_mode_ok and nvidia_caps_ok)
    add(
        "POD-011",
        "NVIDIA-CDI",
        "HIGH",
        gpu_hardened,
        (
            f"GPU exposure uses {spec.gpu_exposure_mode} with minimal driver capabilities {sorted(caps_lower)}."
            if gpu_hardened
            else (
                f"Over-broad GPU exposure (mode={spec.gpu_exposure_mode}, "
                f"NVIDIA_DRIVER_CAPABILITIES={sorted(caps_lower)})."
            )
        ),
        "Expose GPUs through NVIDIA CDI or device plugin and set NVIDIA_DRIVER_CAPABILITIES=compute,utility.",
    )

    # 12. Disable automatic ServiceAccount token mount
    sa_ok = not spec.automount_service_account_token
    add(
        "POD-012",
        "CIS-5.1.6",
        "MEDIUM",
        sa_ok,
        (
            "automountServiceAccountToken is disabled."
            if sa_ok
            else "Default ServiceAccount token is mounted into the inference container."
        ),
        "Set automountServiceAccountToken: false unless a dedicated projected short-lived token is explicitly required.",
    )

    # 13. Non-zero fsGroup and Default procMount
    fs_proc_ok = spec.fs_group >= 1000 and spec.proc_mount == "Default"
    add(
        "POD-013",
        "PSS-Restricted",
        "LOW",
        fs_proc_ok,
        (
            f"fsGroup={spec.fs_group} and procMount=Default."
            if fs_proc_ok
            else f"fsGroup={spec.fs_group} or procMount={spec.proc_mount} deviates from Restricted profile."
        ),
        "Set pod securityContext.fsGroup >= 1000 and keep procMount: Default.",
    )

    return _build_report(f"{spec.namespace}/{spec.name}", "Pod", findings)


def lint_gpu_node(node: GpuNodeSpec) -> HardeningReport:
    """Evaluate a Kubernetes GPU worker node against CIS and NSA-CISA node hardening controls."""
    findings: List[HardeningFinding] = []

    def add(
        rule_id: str,
        framework: str,
        severity: str,
        passed: bool,
        message: str,
        remediation: str,
    ) -> None:
        findings.append(
            HardeningFinding(
                rule_id=rule_id,
                control_framework=framework,
                severity=severity,
                passed=passed,
                weight=SEVERITY_WEIGHTS[severity],
                message=message,
                remediation=remediation,
            )
        )

    add(
        "NODE-001",
        "CIS-4.2.1",
        "CRITICAL",
        not node.kubelet_anonymous_auth,
        "Kubelet anonymous authentication is disabled."
        if not node.kubelet_anonymous_auth
        else "Kubelet allows anonymous authentication.",
        "Set --anonymous-auth=false in kubelet configuration.",
    )
    add(
        "NODE-002",
        "CIS-4.2.4",
        "HIGH",
        node.kubelet_read_only_port == 0,
        "Kubelet read-only port (10255) is disabled."
        if node.kubelet_read_only_port == 0
        else f"Kubelet read-only port is open on {node.kubelet_read_only_port}.",
        "Set readOnlyPort: 0 in kubelet configuration.",
    )
    add(
        "NODE-003",
        "CIS-4.2.6",
        "MEDIUM",
        node.kubelet_protect_kernel_defaults,
        "Kubelet protectKernelDefaults is enabled."
        if node.kubelet_protect_kernel_defaults
        else "Kubelet protectKernelDefaults is disabled.",
        "Set protectKernelDefaults: true and enforce sysctl baseline via node provisioning.",
    )
    add(
        "NODE-004",
        "NSA-CISA",
        "HIGH",
        node.kernel_core_pattern_disabled,
        "Host core dumps are disabled (kernel.core_pattern=|/bin/false, RLIMIT_CORE=0)."
        if node.kernel_core_pattern_disabled
        else "Core dumps are enabled, risking prompt/secret leakage on inference crashes.",
        "Set sysctl kernel.core_pattern=|/bin/false and fs.suid_dumpable=0 on GPU nodes.",
    )
    add(
        "NODE-005",
        "NVIDIA-CDI",
        "HIGH",
        node.nvidia_cdi_enabled and node.nvidia_driver_pinned,
        "NVIDIA CDI is enabled with pinned signed driver version."
        if (node.nvidia_cdi_enabled and node.nvidia_driver_pinned)
        else f"NVIDIA CDI={node.nvidia_cdi_enabled}, driver_pinned={node.nvidia_driver_pinned}.",
        "Enable Container Device Interface (CDI) in containerd and pin signed GPU driver packages.",
    )
    imds_ok = node.imds_hop_limit in {0, 1}
    add(
        "NODE-006",
        "NSA-CISA",
        "CRITICAL",
        imds_ok,
        f"Instance metadata service hop limit is {node.imds_hop_limit} (container SSRF blocked)."
        if imds_ok
        else f"IMDS hop limit is {node.imds_hop_limit} (>1), allowing pod SSRF to steal node IAM credentials.",
        "Enforce IMDSv2 with http-put-response-hop-limit=1 (or disable metadata route in air-gapped segments).",
    )
    add(
        "NODE-007",
        "CIS-1.2.30",
        "CRITICAL",
        node.etcd_encryption_kms_v2,
        "Cluster etcd encrypts Secret objects at rest via KMS v2 envelope encryption."
        if node.etcd_encryption_kms_v2
        else "Cluster etcd lacks KMS v2 envelope encryption for Secret objects.",
        "Configure EncryptionConfiguration with kms v2 provider and disable plaintext fallback.",
    )
    add(
        "NODE-008",
        "CIS-1.2.22",
        "HIGH",
        node.audit_policy_enabled,
        "Kubernetes API server audit policy is active."
        if node.audit_policy_enabled
        else "Kubernetes API server audit logging is disabled.",
        "Enable kube-apiserver audit policy logging at Metadata level for Secrets and RequestResponse for RBAC/admissions.",
    )
    add(
        "NODE-009",
        "NSA-CISA",
        "HIGH",
        node.network_policy_enforced,
        "CNI NetworkPolicy enforcement is active with default-deny egress."
        if node.network_policy_enforced
        else "NetworkPolicy is not enforced on this GPU node.",
        "Deploy a NetworkPolicy-capable CNI (e.g., Cilium) with default-deny ingress and egress.",
    )

    return _build_report(node.node_name, "GpuNode", findings)


@dataclass(frozen=True)
class TmpfsBudget:
    """Bounded tmpfs/emptyDir memory budget for a read-only-root GPU inference pod."""

    gpu_count: int
    shm_mib: int
    jit_cache_mib: int
    tmp_scratch_mib: int
    total_mib: int
    total_gib: float  # binary GiB (2^30 bytes)
    total_gb: float  # decimal GB (10^9 bytes)
    host_ram_pct: float


def compute_tmpfs_budget(
    gpu_count: int,
    host_ram_gib: float,
    shm_per_gpu_mib: int = 1024,
    jit_cache_mib: int = 2048,
    tmp_scratch_mib: int = 512,
) -> TmpfsBudget:
    """Compute bounded writable tmpfs/emptyDir allocations for a read-only inference pod.

    Distinguishes binary GiB (1024^3 bytes) from decimal GB (1000^3 bytes).
    """
    if gpu_count < 1:
        raise ValueError("gpu_count must be >= 1")
    if host_ram_gib <= 0:
        raise ValueError("host_ram_gib must be > 0")
    if shm_per_gpu_mib < 64:
        raise ValueError("shm_per_gpu_mib must be >= 64 MiB for NCCL/IPC safety")

    shm_mib = gpu_count * shm_per_gpu_mib
    total_mib = shm_mib + jit_cache_mib + tmp_scratch_mib
    total_bytes = total_mib * (1024**2)
    total_gib = total_bytes / (1024**3)
    total_gb = total_bytes / (1000**3)
    host_ram_pct = 100.0 * total_gib / host_ram_gib

    return TmpfsBudget(
        gpu_count=gpu_count,
        shm_mib=shm_mib,
        jit_cache_mib=jit_cache_mib,
        tmp_scratch_mib=tmp_scratch_mib,
        total_mib=total_mib,
        total_gib=total_gib,
        total_gb=total_gb,
        host_ram_pct=host_ram_pct,
    )


def saffron_unhardened_pod() -> PodSecuritySpec:
    """Synthetic baseline pod mirroring a quick 'helm install' before hardening."""
    return PodSecuritySpec(
        name="vllm-triage-baseline",
        namespace="saffron-inference",
        image="vllm/vllm-openai:latest",
        run_as_non_root=False,
        run_as_user=0,
        fs_group=0,
        allow_privilege_escalation=True,
        privileged=True,
        read_only_root_filesystem=False,
        capabilities_drop=(),
        capabilities_add=("SYS_ADMIN",),
        seccomp_profile="Unconfined",
        host_network=True,
        host_pid=False,
        host_ipc=True,
        automount_service_account_token=True,
        gpu_count=1,
        gpu_exposure_mode="host-dev-mount",
        nvidia_driver_capabilities=("all",),
        volumes=(
            VolumeMountSpec(
                name="models",
                mount_path="/models",
                volume_type="hostPath",
                read_only=False,
                host_path="/mnt/nvme/models",
            ),
            VolumeMountSpec(
                name="dshm",
                mount_path="/dev/shm",
                volume_type="tmpfs",
                read_only=False,
                size_limit_mib=None,
            ),
        ),
    )


def saffron_hardened_pod() -> PodSecuritySpec:
    """Synthetic hardened Saffron Ledger EU fallback inference pod (ADR-0002 / Gemma 4 31B on 1x H100)."""
    return PodSecuritySpec(
        name="vllm-eu-fallback",
        namespace="saffron-eu-inference",
        image=(
            "registry.saffron.internal/inference/vllm-openai"
            "@sha256:4a9c6e2b7f1d0385c4e9b2a1d6f80c3e7a5b9d1f2c4e6a8b0d2f4a6c8e0b1d3f"
        ),
        run_as_non_root=True,
        run_as_user=10001,
        fs_group=10001,
        allow_privilege_escalation=False,
        privileged=False,
        read_only_root_filesystem=True,
        capabilities_drop=("ALL",),
        capabilities_add=(),
        seccomp_profile="RuntimeDefault",
        host_network=False,
        host_pid=False,
        host_ipc=False,
        automount_service_account_token=False,
        gpu_count=1,
        gpu_exposure_mode="cdi",
        nvidia_driver_capabilities=("compute", "utility"),
        volumes=(
            VolumeMountSpec(
                name="model-weights",
                mount_path="/models",
                volume_type="pvc",
                read_only=True,
            ),
            VolumeMountSpec(
                name="dshm",
                mount_path="/dev/shm",
                volume_type="tmpfs",
                read_only=False,
                size_limit_mib=1024,
            ),
            VolumeMountSpec(
                name="jit-cache",
                mount_path="/var/cache/triton",
                volume_type="emptyDir",
                read_only=False,
                size_limit_mib=2048,
            ),
            VolumeMountSpec(
                name="tmp",
                mount_path="/tmp",
                volume_type="tmpfs",
                read_only=False,
                size_limit_mib=512,
            ),
        ),
    )


def aldermoor_airgap_pod() -> PodSecuritySpec:
    """Synthetic hardened Aldermoor Health Data GmbH 4-GPU replica pod (Leipzig air-gapped 8x H100 node)."""
    return PodSecuritySpec(
        name="vllm-records-sum-r0",
        namespace="aldermoor-airgap",
        image=(
            "mirror.aldermoor.local/llm/vllm-airgap"
            "@sha256:9f2e1c4b8a7d6053e2f1a9c8b7d6e5f4a3b2c1d0e9f8a7b6c5d4e3f2a1b0c9d8"
        ),
        run_as_non_root=True,
        run_as_user=20001,
        fs_group=20001,
        allow_privilege_escalation=False,
        privileged=False,
        read_only_root_filesystem=True,
        capabilities_drop=("ALL",),
        capabilities_add=(),
        seccomp_profile="Localhost",
        host_network=False,
        host_pid=False,
        host_ipc=False,
        automount_service_account_token=False,
        gpu_count=4,
        gpu_exposure_mode="cdi",
        nvidia_driver_capabilities=("compute", "utility"),
        volumes=(
            VolumeMountSpec(
                name="verified-weights",
                mount_path="/models",
                volume_type="pvc",
                read_only=True,
            ),
            VolumeMountSpec(
                name="dshm",
                mount_path="/dev/shm",
                volume_type="tmpfs",
                read_only=False,
                size_limit_mib=4096,
            ),
            VolumeMountSpec(
                name="jit-cache",
                mount_path="/var/cache/triton",
                volume_type="emptyDir",
                read_only=False,
                size_limit_mib=2048,
            ),
            VolumeMountSpec(
                name="tmp",
                mount_path="/tmp",
                volume_type="tmpfs",
                read_only=False,
                size_limit_mib=512,
            ),
        ),
    )
