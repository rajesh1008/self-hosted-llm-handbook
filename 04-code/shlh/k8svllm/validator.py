"""Strict static validator for Kubernetes vLLM Deployment + PDB bundles.

Evaluates 14 deterministic production invariants (K8S-001 through K8S-014)
covering image digest pinning, Guaranteed QoS, /dev/shm sizing, tmpfs cgroup
OOM accounting, probe timing budgets, graceful SSE stream draining, hardened
securityContext, GPU surge/PDB deadlock detection, and air-gap enforcement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")
SLEEP_RE = re.compile(r"sleep\s+(\d+)")
MEM_GI_RE = re.compile(r"^(\d+(?:\.\d+)?)Gi$")
MEM_MI_RE = re.compile(r"^(\d+(?:\.\d+)?)Mi$")


def parse_k8s_memory_gib(val: str | None) -> float:
    """Parse Kubernetes binary memory string ('64Gi', '512Mi') into GiB."""
    if not val:
        return 0.0
    m_gi = MEM_GI_RE.match(val.strip())
    if m_gi:
        return float(m_gi.group(1))
    m_mi = MEM_MI_RE.match(val.strip())
    if m_mi:
        return float(m_mi.group(1)) / 1024.0
    raise ValueError(f"Unsupported Kubernetes memory quantity: {val!r}")


@dataclass(frozen=True)
class ValidationFinding:
    """Single rule evaluation outcome."""

    rule_id: str
    severity: str  # CRITICAL, HIGH, MEDIUM
    passed: bool
    summary: str
    measured: str
    required: str
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "passed": self.passed,
            "summary": self.summary,
            "measured": self.measured,
            "required": self.required,
            "remediation": self.remediation,
        }


@dataclass(frozen=True)
class ValidationReport:
    """Aggregate static audit report for a Kubernetes deployment bundle."""

    deployment_name: str
    passed: bool
    critical_failures: int
    high_failures: int
    medium_failures: int
    findings: tuple[ValidationFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment_name": self.deployment_name,
            "passed": self.passed,
            "critical_failures": self.critical_failures,
            "high_failures": self.high_failures,
            "medium_failures": self.medium_failures,
            "total_rules": len(self.findings),
            "passed_rules": sum(1 for f in self.findings if f.passed),
            "findings": [f.to_dict() for f in self.findings],
        }


def _extract_prestop_sleep_s(container: dict[str, Any]) -> int:
    lifecycle = container.get("lifecycle") or {}
    prestop = lifecycle.get("preStop") or {}
    cmd = (prestop.get("exec") or {}).get("command") or []
    joined = " ".join(str(x) for x in cmd)
    m = SLEEP_RE.search(joined)
    return int(m.group(1)) if m else 0


def validate_k8s_bundle(
    deployment: dict[str, Any],
    pdb: dict[str, Any] | None,
    *,
    cold_start_worst_s: float,
    p99_stream_s: float,
    expected_process_rss_gib: float,
    spare_gpus: int,
    min_prestop_s: int = 10,
    flush_margin_s: float = 15.0,
    require_airgap: bool = False,
    multi_node_cluster: bool = True,
) -> ValidationReport:
    """Run all 14 static production checks on a rendered Deployment + PDB."""
    meta = deployment.get("metadata") or {}
    name = str(meta.get("name", "unknown"))
    spec = deployment.get("spec") or {}
    replicas = int(spec.get("replicas", 1))
    pod_spec = (spec.get("template") or {}).get("spec") or {}
    containers = pod_spec.get("containers") or []
    if not containers:
        raise ValueError("Deployment contains no containers")
    c = containers[0]

    resources = c.get("resources") or {}
    req = resources.get("requests") or {}
    lim = resources.get("limits") or {}

    gpu_key = next((k for k in lim if k.endswith("/gpu")), "nvidia.com/gpu")
    tp_size = int(lim.get(gpu_key, req.get(gpu_key, 1)))

    findings: list[ValidationFinding] = []

    # K8S-001: Immutable SHA-256 image digest pinning
    image = str(c.get("image", ""))
    has_digest = bool(DIGEST_RE.search(image))
    findings.append(
        ValidationFinding(
            rule_id="K8S-001",
            severity="CRITICAL",
            passed=has_digest,
            summary="Container image pinned by immutable @sha256 digest",
            measured=image,
            required="image@sha256:<64-hex>",
            remediation="Pin the exact container image digest rather than :latest or mutable tags.",
        )
    )

    # K8S-002: Guaranteed QoS (requests == limits for CPU, memory, and GPU)
    qos_ok = (
        req.get("cpu") is not None
        and req.get("cpu") == lim.get("cpu")
        and req.get("memory") is not None
        and req.get("memory") == lim.get("memory")
        and req.get(gpu_key) is not None
        and req.get(gpu_key) == lim.get(gpu_key)
    )
    findings.append(
        ValidationFinding(
            rule_id="K8S-002",
            severity="HIGH",
            passed=qos_ok,
            summary="Pod configured for Guaranteed QoS (requests == limits)",
            measured=f"req=({req.get('cpu')},{req.get('memory')}) lim=({lim.get('cpu')},{lim.get('memory')})",
            required="requests == limits for cpu, memory, and gpu",
            remediation="Set CPU and memory requests equal to limits so kubelet places the pod in Guaranteed QoS.",
        )
    )

    # K8S-003: /dev/shm emptyDir with medium: Memory and adequate sizeLimit
    volumes = {v.get("name"): v for v in (pod_spec.get("volumes") or [])}
    mounts = {m.get("mountPath"): m for m in (c.get("volumeMounts") or [])}
    shm_mount = mounts.get("/dev/shm")
    shm_gib = 0.0
    shm_medium_ok = False
    if shm_mount:
        vol = volumes.get(shm_mount.get("name"), {})
        ed = vol.get("emptyDir") or {}
        shm_medium_ok = ed.get("medium") == "Memory"
        if ed.get("sizeLimit"):
            shm_gib = parse_k8s_memory_gib(str(ed["sizeLimit"]))
    shm_min_gib = 4.0 if tp_size == 1 else float(4 * tp_size)
    shm_ok = shm_mount is not None and shm_medium_ok and shm_gib >= shm_min_gib
    findings.append(
        ValidationFinding(
            rule_id="K8S-003",
            severity="CRITICAL",
            passed=shm_ok,
            summary="/dev/shm memory-backed emptyDir sized above NCCL/PyTorch floor",
            measured=f"{shm_gib:.2f}Gi (medium_memory={shm_medium_ok})" if shm_mount else "default 64Mi (unmounted)",
            required=f">= {shm_min_gib:.1f}Gi emptyDir(medium: Memory)",
            remediation="Mount an emptyDir volume with medium: Memory at /dev/shm to prevent SIGBUS (exit 135) crashes.",
        )
    )

    # K8S-004: cgroup memory limit includes /dev/shm tmpfs + process RSS
    mem_lim_gib = parse_k8s_memory_gib(lim.get("memory"))
    required_mem_gib = expected_process_rss_gib + shm_gib
    cgroup_ok = mem_lim_gib >= required_mem_gib
    findings.append(
        ValidationFinding(
            rule_id="K8S-004",
            severity="CRITICAL",
            passed=cgroup_ok,
            summary="Container memory limit accounts for both process RSS and /dev/shm tmpfs",
            measured=f"limit={mem_lim_gib:.1f}Gi vs rss({expected_process_rss_gib:.1f}Gi)+shm({shm_gib:.1f}Gi)={required_mem_gib:.1f}Gi",
            required=f">= {required_mem_gib:.1f}Gi",
            remediation="Increase memory limit because tmpfs (/dev/shm) usage counts toward the pod cgroup memory limit.",
        )
    )

    # K8S-005: startupProbe covers worst-case cold start
    sp = c.get("startupProbe")
    if sp:
        sp_budget = int(sp.get("initialDelaySeconds", 0)) + int(sp.get("failureThreshold", 3)) * int(
            sp.get("periodSeconds", 10)
        )
    else:
        sp_budget = 0
    startup_ok = sp is not None and sp_budget > cold_start_worst_s
    findings.append(
        ValidationFinding(
            rule_id="K8S-005",
            severity="CRITICAL",
            passed=startup_ok,
            summary="startupProbe budget exceeds worst-case model cold-start duration",
            measured=f"{sp_budget}s" if sp else "missing (0s)",
            required=f"> {cold_start_worst_s:.1f}s",
            remediation="Add startupProbe with initialDelaySeconds + failureThreshold*periodSeconds > T_cold_worst.",
        )
    )

    # K8S-006: livenessProbe avoids false kills during heavy prefill / GC stalls
    lp = c.get("livenessProbe")
    if lp:
        lp_window = int(lp.get("failureThreshold", 3)) * int(lp.get("periodSeconds", 10))
        lp_timeout = int(lp.get("timeoutSeconds", 1))
        # Must tolerate >= 60s stalls, have >= 5s timeout, and never run unprotected without startupProbe
        lp_ok = lp_window >= 60 and lp_timeout >= 5 and (sp is not None)
        lp_measured = f"window={lp_window}s, timeout={lp_timeout}s, startup_present={sp is not None}"
    else:
        lp_ok = False
        lp_measured = "missing"
    findings.append(
        ValidationFinding(
            rule_id="K8S-006",
            severity="CRITICAL",
            passed=lp_ok,
            summary="livenessProbe protects against false kills during long prefill/GC pauses",
            measured=lp_measured,
            required="window >= 60s, timeout >= 5s, guarded by startupProbe",
            remediation="Increase livenessProbe period/failureThreshold/timeout and guard it with a startupProbe.",
        )
    )

    # K8S-007: readinessProbe configured on /health or /v1/models with timeout >= 3s
    rp = c.get("readinessProbe")
    if rp:
        rp_path = str(((rp.get("httpGet") or {}).get("path")) or "")
        rp_timeout = int(rp.get("timeoutSeconds", 1))
        rp_ok = rp_path in {"/health", "/v1/models", "/ready"} and rp_timeout >= 3
        rp_measured = f"path={rp_path}, timeout={rp_timeout}s"
    else:
        rp_ok = False
        rp_measured = "missing"
    findings.append(
        ValidationFinding(
            rule_id="K8S-007",
            severity="HIGH",
            passed=rp_ok,
            summary="readinessProbe verifies serving endpoint with safe timeout",
            measured=rp_measured,
            required="httpGet /health or /v1/models, timeoutSeconds >= 3",
            remediation="Configure readinessProbe on /health or /v1/models with timeoutSeconds >= 3.",
        )
    )

    # K8S-008: preStop lifecycle hook flushes endpoint propagation before SIGTERM
    prestop_s = _extract_prestop_sleep_s(c)
    prestop_ok = prestop_s >= min_prestop_s
    findings.append(
        ValidationFinding(
            rule_id="K8S-008",
            severity="HIGH",
            passed=prestop_ok,
            summary="preStop hook delays SIGTERM until kube-proxy/LB endpoint removal propagates",
            measured=f"{prestop_s}s",
            required=f">= {min_prestop_s}s",
            remediation="Add lifecycle.preStop exec sleep (>= 10-15s) to prevent 502/503 endpoint-race errors.",
        )
    )

    # K8S-009: terminationGracePeriodSeconds exceeds preStop + p99 stream + flush margin
    grace_s = int(pod_spec.get("terminationGracePeriodSeconds", 30))
    required_grace_s = prestop_s + p99_stream_s + flush_margin_s
    grace_ok = grace_s >= required_grace_s
    findings.append(
        ValidationFinding(
            rule_id="K8S-009",
            severity="CRITICAL",
            passed=grace_ok,
            summary="terminationGracePeriodSeconds covers preStop + p99 SSE stream + flush margin",
            measured=f"{grace_s}s",
            required=f">= {required_grace_s:.1f}s (preStop {prestop_s}s + p99 {p99_stream_s:.1f}s + flush {flush_margin_s:.1f}s)",
            remediation="Raise terminationGracePeriodSeconds so active SSE streams finish cleanly before SIGKILL.",
        )
    )

    # K8S-010: Hardened non-root securityContext
    csec = c.get("securityContext") or {}
    caps_drop = ((csec.get("capabilities") or {}).get("drop")) or []
    seccomp_type = (csec.get("seccompProfile") or {}).get("type")
    sec_ok = (
        csec.get("runAsNonRoot") is True
        and csec.get("allowPrivilegeEscalation") is False
        and "ALL" in caps_drop
        and seccomp_type == "RuntimeDefault"
    )
    findings.append(
        ValidationFinding(
            rule_id="K8S-010",
            severity="CRITICAL",
            passed=sec_ok,
            summary="Hardened non-root container securityContext",
            measured=(
                f"runAsNonRoot={csec.get('runAsNonRoot')}, "
                f"allowPrivEsc={csec.get('allowPrivilegeEscalation')}, "
                f"drop={caps_drop}, seccomp={seccomp_type}"
            ),
            required="runAsNonRoot=True, allowPrivilegeEscalation=False, drop=[ALL], seccomp=RuntimeDefault",
            remediation="Enforce non-root UID, disable privilege escalation, drop ALL capabilities, and set RuntimeDefault seccomp.",
        )
    )

    # K8S-011: RollingUpdate strategy compatible with spare GPU budget (deadlock check)
    ru = ((spec.get("strategy") or {}).get("rollingUpdate")) or {}
    max_surge = int(ru.get("maxSurge", 1))
    max_unavail = int(ru.get("maxUnavailable", 0))
    surge_deadlock = (max_unavail == 0) and (spare_gpus < tp_size)
    full_outage = (replicas > 1) and (max_unavail >= replicas)
    ru_ok = (not surge_deadlock) and (not full_outage)
    findings.append(
        ValidationFinding(
            rule_id="K8S-011",
            severity="CRITICAL",
            passed=ru_ok,
            summary="RollingUpdate strategy avoids GPU scheduling deadlock and full-outage drop",
            measured=f"maxSurge={max_surge}, maxUnavailable={max_unavail}, spare_gpus={spare_gpus}, gpus_per_pod={tp_size}",
            required="If spare_gpus < gpus_per_pod use maxSurge=0,maxUnavailable=1; never maxUnavailable >= replicas",
            remediation="Align maxSurge/maxUnavailable with actual spare GPU capacity in the node pool.",
        )
    )

    # K8S-012: PodDisruptionBudget present and non-deadlocking
    if replicas == 1:
        pdb_ok = True
        pdb_measured = "single-replica deployment (PDB optional)"
    elif pdb is None:
        pdb_ok = False
        pdb_measured = "missing PDB"
    else:
        pdb_spec = pdb.get("spec") or {}
        min_avail = pdb_spec.get("minAvailable")
        max_unavail_pdb = pdb_spec.get("maxUnavailable")
        if min_avail is not None:
            pdb_ok = 1 <= int(min_avail) < replicas
            pdb_measured = f"minAvailable={min_avail} on replicas={replicas}"
        elif max_unavail_pdb is not None:
            pdb_ok = 1 <= int(max_unavail_pdb) < replicas
            pdb_measured = f"maxUnavailable={max_unavail_pdb} on replicas={replicas}"
        else:
            pdb_ok = False
            pdb_measured = "empty PDB spec"
    findings.append(
        ValidationFinding(
            rule_id="K8S-012",
            severity="HIGH",
            passed=pdb_ok,
            summary="PodDisruptionBudget protects availability without deadlocking node drains",
            measured=pdb_measured,
            required=f"1 <= minAvailable < {replicas}" if replicas > 1 else "N/A",
            remediation="Attach a PDB with minAvailable = replicas - 1 (or maxUnavailable = 1) for multi-replica pools.",
        )
    )

    # K8S-013: Air-gap & telemetry-off enforcement
    env_map = {e.get("name"): e.get("value") for e in (c.get("env") or [])}
    telemetry_off = env_map.get("VLLM_DO_NOT_TRACK") == "1"
    if require_airgap:
        airgap_ok = (
            env_map.get("HF_HUB_OFFLINE") == "1"
            and env_map.get("TRANSFORMERS_OFFLINE") == "1"
            and telemetry_off
            and csec.get("readOnlyRootFilesystem") is True
            and not image.startswith("vllm/")
            and not image.startswith("docker.io/")
        )
        req_str = "HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, VLLM_DO_NOT_TRACK=1, readOnlyRootFS=True, internal mirror"
    else:
        airgap_ok = telemetry_off
        req_str = "VLLM_DO_NOT_TRACK=1"
    findings.append(
        ValidationFinding(
            rule_id="K8S-013",
            severity="CRITICAL" if require_airgap else "MEDIUM",
            passed=airgap_ok,
            summary="Air-gap offline flags, read-only rootfs, and telemetry-off guard",
            measured=(
                f"HF_HUB_OFFLINE={env_map.get('HF_HUB_OFFLINE')}, "
                f"VLLM_DO_NOT_TRACK={env_map.get('VLLM_DO_NOT_TRACK')}, "
                f"readOnlyRootFS={csec.get('readOnlyRootFilesystem')}"
            ),
            required=req_str,
            remediation="Set offline env vars, disable usage telemetry, enable readOnlyRootFilesystem, and mirror images.",
        )
    )

    # K8S-014: Node placement hygiene (GPU nodeSelector + anti-affinity on multi-node clusters)
    has_selector = bool(pod_spec.get("nodeSelector"))
    has_anti = bool(((pod_spec.get("affinity") or {}).get("podAntiAffinity")))
    placement_ok = has_selector and (has_anti if (multi_node_cluster and replicas > 1) else True)
    findings.append(
        ValidationFinding(
            rule_id="K8S-014",
            severity="MEDIUM",
            passed=placement_ok,
            summary="GPU nodeSelector and multi-node podAntiAffinity hygiene",
            measured=f"nodeSelector={has_selector}, podAntiAffinity={has_anti}",
            required="nodeSelector present; podAntiAffinity present on multi-node multi-replica deployments",
            remediation="Spread replicas across GPU nodes using podAntiAffinity and explicit GPU nodeSelector.",
        )
    )

    crit = sum(1 for f in findings if not f.passed and f.severity == "CRITICAL")
    high = sum(1 for f in findings if not f.passed and f.severity == "HIGH")
    med = sum(1 for f in findings if not f.passed and f.severity == "MEDIUM")
    return ValidationReport(
        deployment_name=name,
        passed=(crit == 0 and high == 0 and med == 0),
        critical_failures=crit,
        high_failures=high,
        medium_failures=med,
        findings=tuple(findings),
    )
