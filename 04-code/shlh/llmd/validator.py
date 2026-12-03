"""Validator for llm-d Kubernetes manifests (GAIE InferencePool, EPP, P/D sidecar, LWS, air-gap).

Verifies structural invariants, NIXL/RDMA alignment between Prefill and Decode pools,
LeaderWorkerSet gang parameters, and Aldermoor-grade air-gap / OSI-only compliance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


PUBLIC_REGISTRY_PREFIXES = (
    "ghcr.io/",
    "docker.io/",
    "quay.io/",
    "nvcr.io/",
    "gcr.io/",
    "registry.k8s.io/",
)

APPROVED_OSI_LICENCES = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-3-Clause",
        "BSD-2-Clause",
    }
)


@dataclass(frozen=True)
class ManifestFinding:
    """Single validation diagnostic emitted for a Kubernetes resource."""

    severity: str  # ERROR | WARNING
    rule_id: str
    resource: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Aggregated validation outcome for a set of llm-d manifests."""

    passed: bool
    error_count: int
    warning_count: int
    findings: Tuple[ManifestFinding, ...]
    checked_resources: int


def _resource_label(doc: Dict[str, Any]) -> str:
    kind = doc.get("kind", "UnknownKind")
    meta = doc.get("metadata", {}) or {}
    name = meta.get("name", "unnamed")
    return f"{kind}/{name}"


def _extract_containers(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    spec = doc.get("spec", {}) or {}
    pod_spec: Optional[Dict[str, Any]] = None
    if doc.get("kind") == "Deployment":
        pod_spec = (spec.get("template", {}) or {}).get("spec", {})
    elif doc.get("kind") == "LeaderWorkerSet":
        tmpl = (spec.get("leaderWorkerTemplate", {}) or {})
        worker_spec = (tmpl.get("workerTemplate", {}) or {}).get("spec", {})
        leader_spec = (tmpl.get("leaderTemplate", {}) or {}).get("spec", {})
        containers: List[Dict[str, Any]] = []
        for ps in (leader_spec, worker_spec):
            if ps:
                containers.extend(ps.get("initContainers", []) or [])
                containers.extend(ps.get("containers", []) or [])
        return containers
    if pod_spec:
        return list(pod_spec.get("initContainers", []) or []) + list(pod_spec.get("containers", []) or [])
    return []


def _extract_env_map(container: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in container.get("env", []) or []:
        name = item.get("name")
        if name is not None and "value" in item:
            out[str(name)] = str(item["value"])
    return out


def validate_llmd_manifests(
    manifests: Sequence[Dict[str, Any]],
    *,
    air_gap: bool = False,
    allowed_registries: Sequence[str] = ("registry.internal.local/",),
    require_pd_consistency: bool = False,
    require_wide_ep_lws: bool = False,
) -> ValidationReport:
    """Validate llm-d GAIE, EPP, vLLM P/D, LWS, and air-gap invariants."""
    findings: List[ManifestFinding] = []
    services_by_name: Dict[str, Dict[str, Any]] = {}
    deployments: List[Dict[str, Any]] = []
    pools: List[Dict[str, Any]] = []
    objectives: List[Dict[str, Any]] = []
    lws_list: List[Dict[str, Any]] = []

    for doc in manifests:
        kind = doc.get("kind", "")
        name = (doc.get("metadata", {}) or {}).get("name", "")
        if kind == "Service":
            services_by_name[name] = doc
        elif kind == "Deployment":
            deployments.append(doc)
        elif kind == "InferencePool":
            pools.append(doc)
        elif kind in ("InferenceObjective", "InferenceModel"):
            objectives.append(doc)
        elif kind == "LeaderWorkerSet":
            lws_list.append(doc)

    # 1. InferencePool checks
    if not pools:
        findings.append(
            ManifestFinding(
                severity="ERROR",
                rule_id="LLMD-GAIE-001",
                resource="Bundle",
                message="Missing Gateway API Inference Extension InferencePool resource.",
            )
        )
    pool_names = set()
    for pool in pools:
        res = _resource_label(pool)
        name = (pool.get("metadata", {}) or {}).get("name", "")
        pool_names.add(name)
        spec = pool.get("spec", {}) or {}
        if not spec.get("selector"):
            findings.append(
                ManifestFinding("ERROR", "LLMD-GAIE-002", res, "InferencePool must define a pod selector.")
            )
        ext_ref = spec.get("extensionRef", {}) or {}
        ext_name = ext_ref.get("name", "")
        if not ext_name:
            findings.append(
                ManifestFinding("ERROR", "LLMD-GAIE-003", res, "InferencePool missing extensionRef pointing to EPP Service.")
            )
        elif ext_name not in services_by_name:
            findings.append(
                ManifestFinding(
                    "ERROR",
                    "LLMD-GAIE-004",
                    res,
                    f"extensionRef Service '{ext_name}' not found in manifest bundle.",
                )
            )
        else:
            svc_ports = [p.get("port") for p in (services_by_name[ext_name].get("spec", {}) or {}).get("ports", [])]
            if 9002 not in svc_ports:
                findings.append(
                    ManifestFinding(
                        "WARNING",
                        "LLMD-GAIE-005",
                        res,
                        f"EPP Service '{ext_name}' does not expose standard ext-proc gRPC port 9002 (ports={svc_ports}).",
                    )
                )

    # 2. InferenceObjective / InferenceModel checks
    for obj in objectives:
        res = _resource_label(obj)
        spec = obj.get("spec", {}) or {}
        pool_ref = (spec.get("poolRef", {}) or {}).get("name", "")
        if pool_ref not in pool_names:
            findings.append(
                ManifestFinding(
                    "ERROR",
                    "LLMD-GAIE-006",
                    res,
                    f"References unknown InferencePool '{pool_ref}'.",
                )
            )
        prio = spec.get("priority")
        if prio is not None and not isinstance(prio, int):
            findings.append(
                ManifestFinding("ERROR", "LLMD-GAIE-007", res, "InferenceObjective priority must be an integer.")
            )

    # 3. Inspect Deployments for Prefill / Decode consistency & sidecar invariants
    prefill_deps: List[Dict[str, Any]] = []
    decode_deps: List[Dict[str, Any]] = []
    for dep in deployments:
        labels = ((dep.get("spec", {}) or {}).get("template", {}) or {}).get("metadata", {}).get("labels", {}) or {}
        role = labels.get("llm-d.ai/role", "")
        if role == "prefill":
            prefill_deps.append(dep)
        elif role == "decode":
            decode_deps.append(dep)

    if require_pd_consistency:
        if not prefill_deps or not decode_deps:
            findings.append(
                ManifestFinding(
                    "ERROR",
                    "LLMD-PD-001",
                    "Bundle",
                    "P/D disaggregation requires both llm-d.ai/role=prefill and llm-d.ai/role=decode Deployments.",
                )
            )
        else:
            p_models = set()
            d_models = set()
            p_nixl = False
            d_nixl = False
            d_sidecar = False
            for dep in prefill_deps:
                for c in _extract_containers(dep):
                    env = _extract_env_map(c)
                    if "MODEL_ID" in env:
                        p_models.add(env["MODEL_ID"])
                    if "VLLM_KV_TRANSFER_CONFIG" in env and "NixlConnector" in env["VLLM_KV_TRANSFER_CONFIG"]:
                        p_nixl = True
            for dep in decode_deps:
                for c in _extract_containers(dep):
                    env = _extract_env_map(c)
                    if "MODEL_ID" in env:
                        d_models.add(env["MODEL_ID"])
                    if "VLLM_KV_TRANSFER_CONFIG" in env and "NixlConnector" in env["VLLM_KV_TRANSFER_CONFIG"]:
                        d_nixl = True
                    if "routing-sidecar" in str(c.get("name", "")) or "routing-sidecar" in str(c.get("image", "")):
                        d_sidecar = True
            if not p_nixl or not d_nixl:
                findings.append(
                    ManifestFinding(
                        "ERROR",
                        "LLMD-PD-002",
                        "Bundle",
                        "Both Prefill and Decode vLLM containers must configure NixlConnector in VLLM_KV_TRANSFER_CONFIG.",
                    )
                )
            if not d_sidecar:
                findings.append(
                    ManifestFinding(
                        "ERROR",
                        "LLMD-PD-003",
                        "Bundle",
                        "Decode Deployment missing llm-d-routing-sidecar container to orchestrate P->D NIXL handoff.",
                    )
                )
            if p_models and d_models and p_models != d_models:
                findings.append(
                    ManifestFinding(
                        "ERROR",
                        "LLMD-PD-004",
                        "Bundle",
                        f"Prefill MODEL_ID ({sorted(p_models)}) does not match Decode MODEL_ID ({sorted(d_models)}).",
                    )
                )

    # 4. LeaderWorkerSet (Wide-EP) checks
    if require_wide_ep_lws and not lws_list:
        findings.append(
            ManifestFinding(
                "ERROR",
                "LLMD-LWS-001",
                "Bundle",
                "Wide-EP deployment requires a LeaderWorkerSet (leaderworkerset.x-k8s.io/v1) resource.",
            )
        )
    for lws in lws_list:
        res = _resource_label(lws)
        tmpl = (lws.get("spec", {}) or {}).get("leaderWorkerTemplate", {}) or {}
        size = int(tmpl.get("size", 0) or 0)
        if size < 2:
            findings.append(
                ManifestFinding("ERROR", "LLMD-LWS-002", res, f"LeaderWorkerSet size must be >= 2 for multi-node Wide-EP (got {size}).")
            )
        if tmpl.get("restartPolicy") != "RecreateGroupOnPodRestart":
            findings.append(
                ManifestFinding(
                    "ERROR",
                    "LLMD-LWS-003",
                    res,
                    "LeaderWorkerSet restartPolicy must be RecreateGroupOnPodRestart to avoid orphaned collective ranks.",
                )
            )
        worker_containers = _extract_containers(lws)
        has_rdma_res = any(
            any("rdma" in str(k).lower() for k in ((c.get("resources", {}) or {}).get("limits", {}) or {}))
            for c in worker_containers
        )
        if not has_rdma_res:
            findings.append(
                ManifestFinding(
                    "ERROR",
                    "LLMD-LWS-004",
                    res,
                    "Wide-EP LeaderWorkerSet containers must request an RDMA device limit (e.g., rdma/roce_gda or rdma/ib).",
                )
            )

    # 5. Air-gap & OSI compliance checks (Aldermoor change-board profile)
    if air_gap:
        for doc in manifests:
            res = _resource_label(doc)
            annotations = (doc.get("metadata", {}) or {}).get("annotations", {}) or {}
            licence = annotations.get("aldermoor.eu/licence", "")
            if doc.get("kind") in ("Deployment", "LeaderWorkerSet") and licence not in APPROVED_OSI_LICENCES:
                findings.append(
                    ManifestFinding(
                        "ERROR",
                        "LLMD-AIRGAP-001",
                        res,
                        f"Missing or non-OSI licence annotation '{licence}'; air-gap requires one of {sorted(APPROVED_OSI_LICENCES)}.",
                    )
                )

            for c in _extract_containers(doc):
                cname = c.get("name", "container")
                image = str(c.get("image", ""))
                if "@sha256:" not in image:
                    findings.append(
                        ManifestFinding(
                            "ERROR",
                            "LLMD-AIRGAP-002",
                            f"{res}:{cname}",
                            f"Container image '{image}' must be pinned by immutable @sha256 digest in air-gapped enclave.",
                        )
                    )
                if any(image.startswith(pub) for pub in PUBLIC_REGISTRY_PREFIXES) or not any(
                    image.startswith(reg) for reg in allowed_registries
                ):
                    findings.append(
                        ManifestFinding(
                            "ERROR",
                            "LLMD-AIRGAP-003",
                            f"{res}:{cname}",
                            f"Container image '{image}' is not from an approved internal air-gap registry {list(allowed_registries)}.",
                        )
                    )
                env = _extract_env_map(c)
                if "vllm" in cname.lower() or "vllm" in image.lower():
                    if env.get("HF_HUB_OFFLINE") != "1":
                        findings.append(
                            ManifestFinding(
                                "ERROR",
                                "LLMD-AIRGAP-004",
                                f"{res}:{cname}",
                                "vLLM container must set HF_HUB_OFFLINE=1 in air-gapped enclave.",
                            )
                        )
                otel_ep = env.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
                if otel_ep and ("http://" in otel_ep or "https://" in otel_ep) and not (
                    ".internal" in otel_ep or "127.0.0.1" in otel_ep or ".svc.cluster.local" in otel_ep
                ):
                    findings.append(
                        ManifestFinding(
                            "ERROR",
                            "LLMD-AIRGAP-005",
                            f"{res}:{cname}",
                            f"External telemetry endpoint '{otel_ep}' violates zero-egress air-gap policy.",
                        )
                    )

    errors = sum(1 for f in findings if f.severity == "ERROR")
    warnings = sum(1 for f in findings if f.severity == "WARNING")
    return ValidationReport(
        passed=(errors == 0),
        error_count=errors,
        warning_count=warnings,
        findings=tuple(findings),
        checked_resources=len(manifests),
    )


def build_reference_manifests(profile: str) -> List[Dict[str, Any]]:
    """Build clean reference llm-d manifests for Lab N and unit tests.

    Supported profiles:
    - 'saffron_path1': Intelligent Inference Scheduling (EPP + InferencePool + vLLM)
    - 'saffron_path2_pd': P/D Disaggregation with NIXL + routing sidecar
    - 'wide_ep_lws': Multi-node Wide-EP LeaderWorkerSet with RDMA
    - 'aldermoor_airgap_valid': Air-gap-compliant Path 1 bundle (pinned SHA-256, OSI, offline)
    - 'aldermoor_airgap_broken': Intentionally non-compliant bundle demonstrating 5 air-gap errors
    """
    if profile == "saffron_path1":
        return [
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": "saffron-epp-svc"},
                "spec": {"ports": [{"name": "grpc-ext-proc", "port": 9002}, {"name": "metrics", "port": 9090}]},
            },
            {
                "apiVersion": "inference.networking.k8s.io/v1",
                "kind": "InferencePool",
                "metadata": {"name": "saffron-pool"},
                "spec": {
                    "selector": {"matchLabels": {"app": "vllm-saffron-32b"}},
                    "targetPorts": [{"number": 8000}],
                    "extensionRef": {"name": "saffron-epp-svc"},
                },
            },
            {
                "apiVersion": "inference.networking.x-k8s.io/v1alpha2",
                "kind": "InferenceObjective",
                "metadata": {"name": "interactive-coding"},
                "spec": {"poolRef": {"name": "saffron-pool"}, "priority": 10},
            },
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "vllm-saffron-32b"},
                "spec": {
                    "replicas": 4,
                    "template": {
                        "metadata": {"labels": {"app": "vllm-saffron-32b", "llm-d.ai/role": "both"}},
                        "spec": {
                            "containers": [
                                {
                                    "name": "vllm",
                                    "image": "ghcr.io/llm-d/llm-d-cuda:v0.3.1",
                                    "env": [
                                        {"name": "MODEL_ID", "value": "saffron/gemma4-31b-fp8-v1"},
                                        {"name": "VLLM_ENABLE_PREFIX_CACHING", "value": "true"},
                                    ],
                                }
                            ]
                        },
                    },
                },
            },
        ]

    if profile == "saffron_path2_pd":
        return [
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": "saffron-pd-epp-svc"},
                "spec": {"ports": [{"name": "grpc-ext-proc", "port": 9002}]},
            },
            {
                "apiVersion": "inference.networking.k8s.io/v1",
                "kind": "InferencePool",
                "metadata": {"name": "saffron-pd-pool"},
                "spec": {
                    "selector": {"matchLabels": {"llm-d.ai/role": "decode"}},
                    "targetPorts": [{"number": 8000}],
                    "extensionRef": {"name": "saffron-pd-epp-svc"},
                },
            },
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "saffron-prefill"},
                "spec": {
                    "replicas": 4,
                    "template": {
                        "metadata": {"labels": {"llm-d.ai/role": "prefill"}},
                        "spec": {
                            "containers": [
                                {
                                    "name": "vllm-prefill",
                                    "image": "ghcr.io/llm-d/llm-d-cuda:v0.3.1",
                                    "env": [
                                        {"name": "MODEL_ID", "value": "saffron/32b-gqa-fp8-v2"},
                                        {
                                            "name": "VLLM_KV_TRANSFER_CONFIG",
                                            "value": '{"kv_connector":"NixlConnector","kv_role":"kv_both"}',
                                        },
                                    ],
                                }
                            ]
                        },
                    },
                },
            },
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "saffron-decode"},
                "spec": {
                    "replicas": 8,
                    "template": {
                        "metadata": {"labels": {"llm-d.ai/role": "decode"}},
                        "spec": {
                            "initContainers": [
                                {
                                    "name": "llm-d-routing-sidecar",
                                    "image": "ghcr.io/llm-d/llm-d-routing-sidecar:v0.3.1",
                                    "restartPolicy": "Always",
                                }
                            ],
                            "containers": [
                                {
                                    "name": "vllm-decode",
                                    "image": "ghcr.io/llm-d/llm-d-cuda:v0.3.1",
                                    "env": [
                                        {"name": "MODEL_ID", "value": "saffron/32b-gqa-fp8-v2"},
                                        {
                                            "name": "VLLM_KV_TRANSFER_CONFIG",
                                            "value": '{"kv_connector":"NixlConnector","kv_role":"kv_both"}',
                                        },
                                    ],
                                }
                            ],
                        },
                    },
                },
            },
        ]

    if profile == "wide_ep_lws":
        return [
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": "wide-ep-epp-svc"},
                "spec": {"ports": [{"name": "grpc-ext-proc", "port": 9002}]},
            },
            {
                "apiVersion": "inference.networking.k8s.io/v1",
                "kind": "InferencePool",
                "metadata": {"name": "wide-ep-pool"},
                "spec": {
                    "selector": {"matchLabels": {"app": "moe-671b-wide-ep"}},
                    "extensionRef": {"name": "wide-ep-epp-svc"},
                },
            },
            {
                "apiVersion": "leaderworkerset.x-k8s.io/v1",
                "kind": "LeaderWorkerSet",
                "metadata": {"name": "moe-671b-wide-ep"},
                "spec": {
                    "replicas": 2,
                    "leaderWorkerTemplate": {
                        "size": 2,
                        "restartPolicy": "RecreateGroupOnPodRestart",
                        "workerTemplate": {
                            "spec": {
                                "containers": [
                                    {
                                        "name": "vllm-moe",
                                        "image": "ghcr.io/llm-d/llm-d-cuda:v0.3.1",
                                        "resources": {
                                            "limits": {"nvidia.com/gpu": 8, "rdma/roce_gda": 1},
                                        },
                                    }
                                ]
                            }
                        },
                    },
                },
            },
        ]

    if profile == "aldermoor_airgap_valid":
        digest = "sha256:" + "a" * 64
        return [
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": "aldermoor-epp-svc"},
                "spec": {"ports": [{"name": "grpc-ext-proc", "port": 9002}]},
            },
            {
                "apiVersion": "inference.networking.k8s.io/v1",
                "kind": "InferencePool",
                "metadata": {"name": "aldermoor-records-pool"},
                "spec": {
                    "selector": {"matchLabels": {"app": "aldermoor-vllm"}},
                    "extensionRef": {"name": "aldermoor-epp-svc"},
                },
            },
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {
                    "name": "aldermoor-vllm-tp4",
                    "annotations": {"aldermoor.eu/licence": "Apache-2.0"},
                },
                "spec": {
                    "replicas": 2,
                    "template": {
                        "metadata": {"labels": {"app": "aldermoor-vllm"}},
                        "spec": {
                            "containers": [
                                {
                                    "name": "vllm-worker",
                                    "image": f"registry.aldermoor.internal/llmd/vllm-cuda@{digest}",
                                    "env": [
                                        {"name": "HF_HUB_OFFLINE", "value": "1"},
                                        {"name": "TRANSFORMERS_OFFLINE", "value": "1"},
                                        {
                                            "name": "OTEL_EXPORTER_OTLP_ENDPOINT",
                                            "value": "http://otel-collector.monitoring.svc.cluster.local:4317",
                                        },
                                    ],
                                }
                            ]
                        },
                    },
                },
            },
        ]

    if profile == "aldermoor_airgap_broken":
        return [
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": "aldermoor-epp-svc"},
                "spec": {"ports": [{"name": "grpc-ext-proc", "port": 9002}]},
            },
            {
                "apiVersion": "inference.networking.k8s.io/v1",
                "kind": "InferencePool",
                "metadata": {"name": "aldermoor-records-pool"},
                "spec": {
                    "selector": {"matchLabels": {"app": "aldermoor-vllm"}},
                    "extensionRef": {"name": "aldermoor-epp-svc"},
                },
            },
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {
                    "name": "aldermoor-vllm-tp4",
                    "annotations": {"aldermoor.eu/licence": "Custom-Source-Available"},
                },
                "spec": {
                    "replicas": 2,
                    "template": {
                        "metadata": {"labels": {"app": "aldermoor-vllm"}},
                        "spec": {
                            "containers": [
                                {
                                    "name": "vllm-worker",
                                    "image": "ghcr.io/llm-d/llm-d-cuda:latest",
                                    "env": [
                                        {"name": "HF_HUB_OFFLINE", "value": "0"},
                                        {
                                            "name": "OTEL_EXPORTER_OTLP_ENDPOINT",
                                            "value": "https://otlp.telemetry-vendor.example.com:4317",
                                        },
                                    ],
                                }
                            ]
                        },
                    },
                },
            },
        ]

    raise ValueError(f"Unknown reference manifest profile: {profile}")
