"""Static production-hygiene linter, QoS classifier, and OOM-score calculator.

Implements Kubernetes resource quantity parsing (distinguishing decimal SI GB vs
binary IEC GiB), upstream Pod QoS classification (Guaranteed, Burstable,
BestEffort), Linux oom_score_adj estimation matching kubelet's qos/policy.go,
and 12 inference-specific production-hygiene checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import yaml


class QoSClass(str, Enum):
    GUARANTEED = "Guaranteed"
    BURSTABLE = "Burstable"
    BEST_EFFORT = "BestEffort"


_DEC_MULT = {
    "": 1,
    "k": 10**3,
    "M": 10**6,
    "G": 10**9,
    "T": 10**12,
    "P": 10**15,
    "E": 10**18,
}
_BIN_MULT = {
    "Ki": 2**10,
    "Mi": 2**20,
    "Gi": 2**30,
    "Ti": 2**40,
    "Pi": 2**50,
    "Ei": 2**60,
}

_QTY_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")


def parse_cpu_millicores(qty: Optional[Any]) -> int:
    """Parse a Kubernetes CPU quantity (e.g. '500m', '2', '1.5') to integer millicores."""
    if qty is None:
        return 0
    s = str(qty).strip()
    if not s:
        return 0
    m = _QTY_RE.match(s)
    if not m:
        raise ValueError(f"Invalid CPU quantity: {qty!r}")
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "m":
        return int(round(val))
    if unit == "":
        return int(round(val * 1000.0))
    raise ValueError(f"Unsupported CPU unit {unit!r} in {qty!r}")


def parse_memory_bytes(qty: Optional[Any]) -> int:
    """Parse a Kubernetes memory quantity (decimal SI vs binary IEC) to exact integer bytes."""
    if qty is None:
        return 0
    s = str(qty).strip()
    if not s:
        return 0
    m = _QTY_RE.match(s)
    if not m:
        raise ValueError(f"Invalid memory quantity: {qty!r}")
    val = float(m.group(1))
    unit = m.group(2)
    if unit in _BIN_MULT:
        return int(round(val * _BIN_MULT[unit]))
    if unit in _DEC_MULT:
        return int(round(val * _DEC_MULT[unit]))
    raise ValueError(f"Unsupported memory unit {unit!r} in {qty!r}")


def classify_qos(pod_spec: Dict[str, Any]) -> QoSClass:
    """Classify a PodSpec into Guaranteed, Burstable, or BestEffort per Kubernetes rules.

    Upstream Kubernetes rules (pkg/apis/core/v1/helper/qos/qos.go):
    - Guaranteed: every container (regular and init) specifies non-zero requests and
      limits for BOTH cpu and memory, and requests == limits for both.
    - BestEffort: no container specifies any cpu or memory request or limit.
    - Burstable: everything else.
    """
    containers = list(pod_spec.get("containers", [])) + list(pod_spec.get("initContainers", []))
    if not containers:
        return QoSClass.BEST_EFFORT

    all_guaranteed = True
    any_specified = False

    for c in containers:
        res = c.get("resources") or {}
        req = res.get("requests") or {}
        lim = res.get("limits") or {}

        cpu_req = parse_cpu_millicores(req.get("cpu"))
        cpu_lim = parse_cpu_millicores(lim.get("cpu"))
        mem_req = parse_memory_bytes(req.get("memory"))
        mem_lim = parse_memory_bytes(lim.get("memory"))

        if any(x > 0 for x in (cpu_req, cpu_lim, mem_req, mem_lim)):
            any_specified = True

        # Kubernetes defaults requests to limits if only limits are set,
        # so cpu_req == 0 and cpu_lim > 0 is implicitly Guaranteed for that resource;
        # however for explicit hygiene we still treat equal non-zero pairs as Guaranteed
        # and also mirror upstream defaulting when requests is omitted.
        eff_cpu_req = cpu_req if "cpu" in req else cpu_lim
        eff_mem_req = mem_req if "memory" in req else mem_lim

        if not (
            eff_cpu_req > 0
            and cpu_lim > 0
            and eff_cpu_req == cpu_lim
            and eff_mem_req > 0
            and mem_lim > 0
            and eff_mem_req == mem_lim
        ):
            all_guaranteed = False

    if not any_specified:
        return QoSClass.BEST_EFFORT
    if all_guaranteed:
        return QoSClass.GUARANTEED
    return QoSClass.BURSTABLE


def compute_oom_score_adj(
    qos: QoSClass,
    container_mem_request_bytes: int,
    node_total_mem_bytes: int,
) -> int:
    """Compute Linux oom_score_adj assigned by kubelet (pkg/kubelet/qos/policy.go).

    - Guaranteed: -997 (protected behind kubelet/runtime at -999, ahead of Burstable/BestEffort).
    - BestEffort: 1000 (first candidate killed under host memory pressure).
    - Burstable: clamp(1000 - floor(1000 * mem_request / node_memory), 2, 999).
    """
    if node_total_mem_bytes <= 0:
        raise ValueError("node_total_mem_bytes must be positive")
    if qos == QoSClass.GUARANTEED:
        return -997
    if qos == QoSClass.BEST_EFFORT:
        return 1000
    raw = 1000 - int((1000 * max(0, container_mem_request_bytes)) // node_total_mem_bytes)
    return max(2, min(999, raw))


@dataclass(frozen=True)
class LintFinding:
    rule_id: str
    severity: str  # ERROR | WARNING | INFO
    object_ref: str
    message: str
    remediation: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "object_ref": self.object_ref,
            "message": self.message,
            "remediation": self.remediation,
        }


@dataclass
class LintReport:
    findings: List[LintFinding] = field(default_factory=list)
    qos_by_workload: Dict[str, str] = field(default_factory=dict)
    oom_score_by_workload: Dict[str, int] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "WARNING")

    @property
    def score(self) -> int:
        penalty = self.error_count * 15 + self.warning_count * 5
        return max(0, 100 - penalty)

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "score": self.score,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "qos_by_workload": self.qos_by_workload,
            "oom_score_by_workload": self.oom_score_by_workload,
            "findings": [f.to_dict() for f in self.findings],
        }


def _extract_pod_specs(doc: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any], int, Dict[str, str]]]:
    """Return list of (ref, pod_spec, replicas, pod_labels) from a Kubernetes workload doc."""
    kind = doc.get("kind", "")
    meta = doc.get("metadata") or {}
    name = meta.get("name", "unnamed")
    ns = meta.get("namespace", "default")
    ref = f"{kind}/{ns}/{name}"
    spec = doc.get("spec") or {}

    if kind == "Pod":
        return [(ref, spec, 1, meta.get("labels") or {})]
    if kind in {"Deployment", "StatefulSet", "DaemonSet", "ReplicaSet"}:
        tpl = spec.get("template") or {}
        replicas = int(spec.get("replicas", 1))
        return [(ref, tpl.get("spec") or {}, replicas, (tpl.get("metadata") or {}).get("labels") or {})]
    if kind == "LeaderWorkerSet":
        lwt = spec.get("leaderWorkerTemplate") or {}
        replicas = int(spec.get("replicas", 1))
        out = []
        if "leaderTemplate" in lwt:
            lt = lwt["leaderTemplate"]
            out.append((f"{ref}[leader]", lt.get("spec") or {}, replicas, (lt.get("metadata") or {}).get("labels") or {}))
        if "workerTemplate" in lwt:
            wt = lwt["workerTemplate"]
            out.append((f"{ref}[worker]", wt.get("spec") or {}, replicas, (wt.get("metadata") or {}).get("labels") or {}))
        return out
    return []


def _selector_matches(selector: Dict[str, str], labels: Dict[str, str]) -> bool:
    if not selector:
        return False
    return all(labels.get(k) == v for k, v in selector.items())


def lint_manifests(
    docs: List[Dict[str, Any]],
    expected_cold_load_s: int = 120,
    node_memory_gib: int = 512,
    require_digest_pinning: bool = True,
) -> LintReport:
    """Run static production-hygiene checks across a bundle of Kubernetes manifests."""
    report = LintReport()
    node_mem_bytes = node_memory_gib * (2**30)

    # Index PodDisruptionBudgets for cross-object checks
    pdbs: List[Dict[str, Any]] = [d for d in docs if d.get("kind") == "PodDisruptionBudget"]

    for doc in docs:
        kind = doc.get("kind", "")
        meta = doc.get("metadata") or {}
        name = meta.get("name", "unnamed")
        ns = meta.get("namespace", "default")
        ref = f"{kind}/{ns}/{name}"

        # Legacy Ingress vs Gateway API check
        if kind == "Ingress":
            report.findings.append(
                LintFinding(
                    rule_id="K8S-NET-001",
                    severity="WARNING",
                    object_ref=ref,
                    message="Legacy Ingress resource detected; prefer Gateway API (Gateway + HTTPRoute) for typed streaming timeouts and canary weight splitting.",
                    remediation="Migrate routing rules to gateway.networking.k8s.io/v1 HTTPRoute with explicit request and backendRequest timeouts.",
                )
            )
        if kind == "HTTPRoute":
            rules = (doc.get("spec") or {}).get("rules") or []
            if not any("timeouts" in r for r in rules):
                report.findings.append(
                    LintFinding(
                        rule_id="K8S-NET-002",
                        severity="WARNING",
                        object_ref=ref,
                        message="HTTPRoute has no explicit timeouts; default proxy timeouts (often 15-60s) truncate long SSE inference streams.",
                        remediation="Set rules[].timeouts.request and rules[].timeouts.backendRequest to cover worst-case prefill + decode latency.",
                    )
                )

        # Pod-bearing workload checks
        for pod_ref, pod_spec, replicas, pod_labels in _extract_pod_specs(doc):
            qos = classify_qos(pod_spec)
            report.qos_by_workload[pod_ref] = qos.value

            containers = pod_spec.get("containers") or []
            all_containers = containers + (pod_spec.get("initContainers") or [])

            # Compute primary container memory request for OOM score estimate
            main_c = containers[0] if containers else {}
            main_req_mem = parse_memory_bytes(((main_c.get("resources") or {}).get("requests") or {}).get("memory"))
            report.oom_score_by_workload[pod_ref] = compute_oom_score_adj(
                qos, main_req_mem, node_mem_bytes
            )

            # 1. QoS Guaranteed check
            if qos != QoSClass.GUARANTEED:
                report.findings.append(
                    LintFinding(
                        rule_id="K8S-QOS-001",
                        severity="ERROR",
                        object_ref=pod_ref,
                        message=f"Workload QoS class is {qos.value} (oom_score_adj={report.oom_score_by_workload[pod_ref]}), not Guaranteed; host memory pressure can OOMKill the model server and destroy KV caches.",
                        remediation="Set identical non-zero cpu and memory requests and limits on every container and initContainer.",
                    )
                )

            # 2. Container-level checks: security, image digest, GPU, probes
            total_gpus = 0
            for c in all_containers:
                cname = c.get("name", "unnamed")
                cref = f"{pod_ref}:{cname}"
                img = str(c.get("image", ""))
                if require_digest_pinning and "@sha256:" not in img:
                    report.findings.append(
                        LintFinding(
                            rule_id="K8S-IMG-001",
                            severity="ERROR" if img.endswith(":latest") or ":" not in img else "WARNING",
                            object_ref=cref,
                            message=f"Container image '{img}' is not pinned by immutable @sha256 digest.",
                            remediation="Pin container images to immutable digests (image@sha256:...) so rollouts and air-gap mirrors are reproducible.",
                        )
                    )

                sc = c.get("securityContext") or {}
                pod_sc = pod_spec.get("securityContext") or {}
                run_non_root = sc.get("runAsNonRoot", pod_sc.get("runAsNonRoot", False))
                allow_priv = sc.get("allowPrivilegeEscalation", True)
                dropped = ((sc.get("capabilities") or {}).get("drop")) or []
                if not run_non_root or allow_priv is not False or "ALL" not in [d.upper() for d in dropped]:
                    report.findings.append(
                        LintFinding(
                            rule_id="K8S-SEC-001",
                            severity="ERROR",
                            object_ref=cref,
                            message="Container lacks hardened securityContext (runAsNonRoot=true, allowPrivilegeEscalation=false, capabilities.drop=['ALL']).",
                            remediation="Harden container securityContext to run non-root with zero Linux capabilities and no privilege escalation.",
                        )
                    )

                res = c.get("resources") or {}
                req = res.get("requests") or {}
                lim = res.get("limits") or {}
                gpu_req = req.get("nvidia.com/gpu")
                gpu_lim = lim.get("nvidia.com/gpu")
                if gpu_req is not None or gpu_lim is not None:
                    try:
                        g_req_i = int(str(gpu_req)) if gpu_req is not None else 0
                        g_lim_i = int(str(gpu_lim)) if gpu_lim is not None else 0
                    except ValueError:
                        g_req_i, g_lim_i = -1, -2
                    if g_req_i != g_lim_i or g_lim_i <= 0:
                        report.findings.append(
                            LintFinding(
                                rule_id="K8S-GPU-001",
                                severity="ERROR",
                                object_ref=cref,
                                message=f"Extended GPU resource invalid or mismatched (requests={gpu_req}, limits={gpu_lim}); Kubernetes requires equal positive integers.",
                                remediation="Set identical positive integer requests and limits for nvidia.com/gpu.",
                            )
                        )
                    else:
                        total_gpus += g_lim_i

            # GPU taint toleration & /dev/shm checks
            if total_gpus > 0:
                tolerations = pod_spec.get("tolerations") or []
                has_gpu_tol = any(
                    t.get("key") in {"nvidia.com/gpu", "gpu"} or t.get("operator") == "Exists" and not t.get("key")
                    for t in tolerations
                )
                if not has_gpu_tol:
                    report.findings.append(
                        LintFinding(
                            rule_id="K8S-GPU-002",
                            severity="WARNING",
                            object_ref=pod_ref,
                            message="GPU pod has no toleration for nvidia.com/gpu taint; it will remain Pending on dedicated tainted GPU node pools.",
                            remediation="Add toleration {key: nvidia.com/gpu, operator: Exists, effect: NoSchedule} and matching nodeSelector.",
                        )
                    )
            if total_gpus >= 2:
                vols = pod_spec.get("volumes") or []
                has_mem_shm = any(
                    isinstance(v.get("emptyDir"), dict) and v["emptyDir"].get("medium") == "Memory"
                    for v in vols
                )
                if not has_mem_shm:
                    report.findings.append(
                        LintFinding(
                            rule_id="K8S-SHM-001",
                            severity="ERROR",
                            object_ref=pod_ref,
                            message=f"Multi-GPU pod ({total_gpus} GPUs) has no memory-backed emptyDir for /dev/shm; default 64 MiB shm causes NCCL all-reduce crashes.",
                            remediation="Mount an emptyDir volume with medium: Memory (e.g. 16Gi) at /dev/shm.",
                        )
                    )

            # 3. Probe checks on primary inference container
            if main_c:
                startup = main_c.get("startupProbe")
                readiness = main_c.get("readinessProbe")
                liveness = main_c.get("livenessProbe")
                if not startup:
                    report.findings.append(
                        LintFinding(
                            rule_id="K8S-PROBE-001",
                            severity="ERROR",
                            object_ref=pod_ref,
                            message="Missing startupProbe on model server; livenessProbe will kill the container during cold weight loading and CUDA graph capture.",
                            remediation=f"Configure startupProbe with failureThreshold * periodSeconds >= {expected_cold_load_s}s.",
                        )
                    )
                else:
                    budget_s = int(startup.get("initialDelaySeconds", 0)) + int(
                        startup.get("periodSeconds", 10)
                    ) * int(startup.get("failureThreshold", 3))
                    if budget_s < expected_cold_load_s:
                        report.findings.append(
                            LintFinding(
                                rule_id="K8S-PROBE-001",
                                severity="ERROR",
                                object_ref=pod_ref,
                                message=f"startupProbe budget ({budget_s}s) is shorter than expected cold-load time ({expected_cold_load_s}s), risking CrashLoopBackOff.",
                                remediation=f"Increase startupProbe failureThreshold or periodSeconds so total budget >= {expected_cold_load_s}s.",
                            )
                        )
                if not readiness:
                    report.findings.append(
                        LintFinding(
                            rule_id="K8S-PROBE-002",
                            severity="ERROR",
                            object_ref=pod_ref,
                            message="Missing readinessProbe; Service endpoints will route prompts before model weights are loaded.",
                            remediation="Add readinessProbe pointing to lightweight /health endpoint.",
                        )
                    )
                if not liveness:
                    report.findings.append(
                        LintFinding(
                            rule_id="K8S-PROBE-003",
                            severity="WARNING",
                            object_ref=pod_ref,
                            message="Missing livenessProbe; wedged inference workers will not be restarted automatically.",
                            remediation="Add livenessProbe on /health with generous timeoutSeconds (>=5s) after startupProbe protects boot.",
                        )
                    )

            # 4. Graceful termination / SSE stream draining
            grace = int(pod_spec.get("terminationGracePeriodSeconds", 30))
            has_prestop = bool((main_c.get("lifecycle") or {}).get("preStop"))
            if grace < 60 or not has_prestop:
                report.findings.append(
                    LintFinding(
                        rule_id="K8S-DRAIN-001",
                        severity="WARNING",
                        object_ref=pod_ref,
                        message=f"Graceful drain incomplete (terminationGracePeriodSeconds={grace}s, preStop={has_prestop}); rolling updates may sever active SSE token streams.",
                        remediation="Set terminationGracePeriodSeconds >= 90 and add a preStop sleep (10-15s) so EndpointSlice removal propagates before SIGTERM.",
                    )
                )

            # 5. Multi-replica HA checks: PDB and topology spread
            if replicas > 1 and not pod_ref.endswith("[worker]"):
                matching_pdbs = [
                    p
                    for p in pdbs
                    if (p.get("metadata") or {}).get("namespace", "default") == ns
                    and _selector_matches(
                        ((p.get("spec") or {}).get("selector") or {}).get("matchLabels") or {},
                        pod_labels,
                    )
                ]
                if not matching_pdbs:
                    report.findings.append(
                        LintFinding(
                            rule_id="K8S-PDB-001",
                            severity="ERROR",
                            object_ref=pod_ref,
                            message=f"Multi-replica workload (replicas={replicas}) has no matching PodDisruptionBudget.",
                            remediation="Create a PodDisruptionBudget with minAvailable < replicas (e.g. minAvailable: 1) to guard capacity during node maintenance.",
                        )
                    )
                else:
                    for p in matching_pdbs:
                        min_av = (p.get("spec") or {}).get("minAvailable")
                        if isinstance(min_av, int) and min_av >= replicas:
                            report.findings.append(
                                LintFinding(
                                    rule_id="K8S-PDB-002",
                                    severity="ERROR",
                                    object_ref=pod_ref,
                                    message=f"PodDisruptionBudget minAvailable ({min_av}) >= replicas ({replicas}), which deadlocks voluntary node drains.",
                                    remediation=f"Reduce minAvailable to at most {replicas - 1} (or use maxUnavailable: 1).",
                                )
                            )

                if not pod_spec.get("topologySpreadConstraints"):
                    report.findings.append(
                        LintFinding(
                            rule_id="K8S-TOPO-001",
                            severity="WARNING",
                            object_ref=pod_ref,
                            message=f"Multi-replica workload (replicas={replicas}) lacks topologySpreadConstraints; all replicas may land in one failure domain.",
                            remediation="Add topologySpreadConstraints across topology.kubernetes.io/zone or kubernetes.io/hostname.",
                        )
                    )

    return report


def lint_yaml(
    yaml_text: str,
    expected_cold_load_s: int = 120,
    node_memory_gib: int = 512,
    require_digest_pinning: bool = True,
) -> LintReport:
    """Parse multi-document YAML and execute static production-hygiene linting."""
    docs = [d for d in yaml.safe_load_all(yaml_text) if isinstance(d, dict)]
    return lint_manifests(
        docs,
        expected_cold_load_s=expected_cold_load_s,
        node_memory_gib=node_memory_gib,
        require_digest_pinning=require_digest_pinning,
    )
