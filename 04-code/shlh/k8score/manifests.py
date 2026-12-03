"""Kubernetes manifest generator and Kustomize-style overlay diff engine.

Generates production-grade Kubernetes YAML bundles for self-hosted LLM inference
workloads (Deployment, StatefulSet, LeaderWorkerSet, Services, Gateway API
GatewayClass/Gateway/HTTPRoute, ConfigMap, PVC, PodDisruptionBudget) and supports
deterministic environment overlays (dev kind CPU mock, staging, Saffron Ledger
production GPU, and Aldermoor air-gapped digest-pinned production).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml


@dataclass(frozen=True)
class InferenceWorkloadSpec:
    """Declarative specification for an LLM inference workload on Kubernetes."""

    name: str
    namespace: str = "inference"
    kind: str = "Deployment"  # Deployment | StatefulSet | LeaderWorkerSet
    image: str = "registry.saffron.internal/inference/vllm-openai@sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
    model_id: str = "gemma-4-31b-fp8"
    model_mount_path: str = "/models"
    replicas: int = 2
    gpus_per_pod: int = 1
    cpu_cores: str = "8"
    memory: str = "64Gi"
    shm_size: str = "16Gi"
    port: int = 8000
    startup_period_s: int = 10
    startup_failure_threshold: int = 36  # 360 s cold-load budget
    readiness_period_s: int = 10
    liveness_period_s: int = 30
    termination_grace_s: int = 90
    prestop_sleep_s: int = 15
    gpu_taint_key: str = "nvidia.com/gpu"
    gpu_node_pool: str = "h100-sxm"
    storage_class: str = "nvme-local-fast"
    weights_pvc_size: str = "120Gi"
    include_verifier_init: bool = True
    include_metrics_sidecar: bool = True
    pdb_min_available: Optional[int] = 1
    lws_group_size: int = 2  # Leader + (size - 1) workers for LeaderWorkerSet
    extra_env: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class OverlayDiff:
    """Structural diff between a base manifest bundle and an overlaid bundle."""

    overlay_name: str
    added_objects: List[str]
    removed_objects: List[str]
    changed_fields: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overlay_name": self.overlay_name,
            "added_objects": self.added_objects,
            "removed_objects": self.removed_objects,
            "changed_field_count": len(self.changed_fields),
            "changed_fields": self.changed_fields,
        }


def _security_context_container() -> Dict[str, Any]:
    return {
        "runAsNonRoot": True,
        "runAsUser": 10001,
        "runAsGroup": 10001,
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
        "seccompProfile": {"type": "RuntimeDefault"},
    }


def _build_pod_template_spec(spec: InferenceWorkloadSpec) -> Dict[str, Any]:
    """Build a hardened, Guaranteed-QoS PodSpec for an LLM model server."""
    resources_req: Dict[str, str] = {"cpu": spec.cpu_cores, "memory": spec.memory}
    resources_lim: Dict[str, str] = {"cpu": spec.cpu_cores, "memory": spec.memory}
    if spec.gpus_per_pod > 0:
        resources_req["nvidia.com/gpu"] = str(spec.gpus_per_pod)
        resources_lim["nvidia.com/gpu"] = str(spec.gpus_per_pod)

    env_list = [
        {"name": "MODEL_ID", "value": spec.model_id},
        {"name": "MODEL_DIR", "value": spec.model_mount_path},
        {"name": "HF_HUB_OFFLINE", "value": "1"},
        {"name": "TRANSFORMERS_OFFLINE", "value": "1"},
        {"name": "VLLM_NO_USAGE_STATS", "value": "1"},
    ]
    for k, v in sorted(spec.extra_env.items()):
        env_list.append({"name": k, "value": v})

    volume_mounts: List[Dict[str, Any]] = [
        {"name": "model-weights", "mountPath": spec.model_mount_path, "readOnly": True},
        {"name": "tmp-scratch", "mountPath": "/tmp"},
        {"name": "engine-config", "mountPath": "/etc/inference", "readOnly": True},
    ]
    volumes: List[Dict[str, Any]] = [
        {"name": "tmp-scratch", "emptyDir": {"sizeLimit": "4Gi"}},
        {"name": "engine-config", "configMap": {"name": f"{spec.name}-config"}},
    ]
    if spec.kind != "StatefulSet":
        volumes.append(
            {
                "name": "model-weights",
                "persistentVolumeClaim": {"claimName": f"{spec.name}-weights"},
            }
        )
    if spec.gpus_per_pod >= 2:
        volume_mounts.append({"name": "dshm", "mountPath": "/dev/shm"})
        volumes.append(
            {
                "name": "dshm",
                "emptyDir": {"medium": "Memory", "sizeLimit": spec.shm_size},
            }
        )

    main_container: Dict[str, Any] = {
        "name": "model-server",
        "image": spec.image,
        "imagePullPolicy": "IfNotPresent",
        "ports": [{"name": "http", "containerPort": spec.port, "protocol": "TCP"}],
        "env": env_list,
        "resources": {"requests": resources_req, "limits": resources_lim},
        "securityContext": _security_context_container(),
        "volumeMounts": volume_mounts,
        "startupProbe": {
            "httpGet": {"path": "/health", "port": "http"},
            "initialDelaySeconds": 10,
            "periodSeconds": spec.startup_period_s,
            "timeoutSeconds": 5,
            "failureThreshold": spec.startup_failure_threshold,
        },
        "readinessProbe": {
            "httpGet": {"path": "/health", "port": "http"},
            "periodSeconds": spec.readiness_period_s,
            "timeoutSeconds": 3,
            "failureThreshold": 3,
        },
        "livenessProbe": {
            "httpGet": {"path": "/health", "port": "http"},
            "periodSeconds": spec.liveness_period_s,
            "timeoutSeconds": 5,
            "failureThreshold": 3,
        },
        "lifecycle": {
            "preStop": {
                "exec": {"command": ["/bin/sh", "-c", f"sleep {spec.prestop_sleep_s}"]}
            }
        },
    }

    containers: List[Dict[str, Any]] = [main_container]
    if spec.include_metrics_sidecar:
        containers.append(
            {
                "name": "metrics-proxy",
                "image": "registry.saffron.internal/platform/otel-sidecar@sha256:4b227777d4dd1fc61c6f884f48641d02b4d121d3fd328cb08b5531fcacdabf8a",
                "imagePullPolicy": "IfNotPresent",
                "ports": [{"name": "metrics", "containerPort": 9090, "protocol": "TCP"}],
                "resources": {
                    "requests": {"cpu": "250m", "memory": "256Mi"},
                    "limits": {"cpu": "250m", "memory": "256Mi"},
                },
                "securityContext": _security_context_container(),
                "volumeMounts": [
                    {"name": "engine-config", "mountPath": "/etc/inference", "readOnly": True}
                ],
            }
        )

    init_containers: List[Dict[str, Any]] = []
    if spec.include_verifier_init:
        init_containers.append(
            {
                "name": "verify-weights-sha256",
                "image": "registry.saffron.internal/platform/weight-verifier@sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "imagePullPolicy": "IfNotPresent",
                "command": ["/usr/local/bin/verify-manifest", "--dir", spec.model_mount_path],
                "resources": {
                    "requests": {"cpu": "500m", "memory": "512Mi"},
                    "limits": {"cpu": "500m", "memory": "512Mi"},
                },
                "securityContext": _security_context_container(),
                "volumeMounts": [
                    {"name": "model-weights", "mountPath": spec.model_mount_path, "readOnly": True}
                ],
            }
        )

    pod_spec: Dict[str, Any] = {
        "automountServiceAccountToken": False,
        "terminationGracePeriodSeconds": spec.termination_grace_s,
        "securityContext": {"fsGroup": 10001, "seccompProfile": {"type": "RuntimeDefault"}},
        "containers": containers,
        "volumes": volumes,
        "topologySpreadConstraints": [
            {
                "maxSkew": 1,
                "topologyKey": "topology.kubernetes.io/zone",
                "whenUnsatisfiable": "DoNotSchedule",
                "labelSelector": {"matchLabels": {"app.kubernetes.io/name": spec.name}},
            }
        ],
    }
    if init_containers:
        pod_spec["initContainers"] = init_containers

    if spec.gpus_per_pod > 0:
        pod_spec["nodeSelector"] = {"accelerator.saffron.io/pool": spec.gpu_node_pool}
        pod_spec["tolerations"] = [
            {
                "key": spec.gpu_taint_key,
                "operator": "Exists",
                "effect": "NoSchedule",
            }
        ]

    return pod_spec


def build_lws_manifest(spec: InferenceWorkloadSpec) -> Dict[str, Any]:
    """Generate a LeaderWorkerSet manifest for multi-node TP/PP inference groups."""
    labels = {
        "app.kubernetes.io/name": spec.name,
        "app.kubernetes.io/component": "inference-engine",
    }
    leader_pod = _build_pod_template_spec(spec)
    worker_pod = _build_pod_template_spec(spec)
    # Workers join leader over the headless service via LWS_LEADER_ADDRESS
    worker_pod["containers"][0]["env"].append(
        {"name": "LWS_ROLE", "value": "worker"}
    )
    leader_pod["containers"][0]["env"].append(
        {"name": "LWS_ROLE", "value": "leader"}
    )

    return {
        "apiVersion": "leaderworkerset.x-k8s.io/v1",
        "kind": "LeaderWorkerSet",
        "metadata": {"name": spec.name, "namespace": spec.namespace, "labels": labels},
        "spec": {
            "replicas": spec.replicas,
            "startupPolicy": "LeaderCreated",
            "rolloutStrategy": {
                "type": "RollingUpdate",
                "rollingUpdateConfiguration": {"maxUnavailable": 1, "maxSurge": 0},
            },
            "leaderWorkerTemplate": {
                "size": spec.lws_group_size,
                "restartPolicy": "RecreateGroupOnPodRestart",
                "leaderTemplate": {
                    "metadata": {"labels": {**labels, "role": "leader"}},
                    "spec": leader_pod,
                },
                "workerTemplate": {
                    "metadata": {"labels": {**labels, "role": "worker"}},
                    "spec": worker_pod,
                },
            },
        },
    }


def build_gateway_bundle(
    name: str,
    namespace: str,
    hostname: str,
    primary_service: str,
    primary_port: int = 8000,
    canary_service: Optional[str] = None,
    canary_weight: int = 0,
    request_timeout: str = "180s",
    backend_timeout: str = "175s",
) -> List[Dict[str, Any]]:
    """Build Gateway API resources: GatewayClass, Gateway, and HTTPRoute."""
    gw_class = {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "GatewayClass",
        "metadata": {"name": "saffron-envoy-gateway"},
        "spec": {"controllerName": "gateway.envoyproxy.io/gatewayclass-controller"},
    }
    gateway = {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "Gateway",
        "metadata": {"name": f"{name}-gateway", "namespace": namespace},
        "spec": {
            "gatewayClassName": "saffron-envoy-gateway",
            "listeners": [
                {
                    "name": "https-inference",
                    "protocol": "HTTPS",
                    "port": 443,
                    "hostname": hostname,
                    "tls": {
                        "mode": "Terminate",
                        "certificateRefs": [{"name": f"{name}-tls-cert"}],
                    },
                }
            ],
        },
    }
    backend_refs: List[Dict[str, Any]] = [
        {
            "name": primary_service,
            "port": primary_port,
            "weight": max(0, 100 - canary_weight),
        }
    ]
    if canary_service and canary_weight > 0:
        backend_refs.append(
            {"name": canary_service, "port": primary_port, "weight": canary_weight}
        )

    http_route = {
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "HTTPRoute",
        "metadata": {"name": f"{name}-route", "namespace": namespace},
        "spec": {
            "parentRefs": [{"name": f"{name}-gateway"}],
            "hostnames": [hostname],
            "rules": [
                {
                    "matches": [{"path": {"type": "PathPrefix", "value": "/v1/"}}],
                    "timeouts": {
                        "request": request_timeout,
                        "backendRequest": backend_timeout,
                    },
                    "backendRefs": backend_refs,
                }
            ],
        },
    }
    return [gw_class, gateway, http_route]


def build_inference_bundle(
    spec: InferenceWorkloadSpec,
    hostname: str = "llm.saffron.internal",
    canary_service: Optional[str] = None,
    canary_weight: int = 0,
) -> List[Dict[str, Any]]:
    """Generate a complete multi-object Kubernetes manifest bundle for an inference service."""
    labels = {
        "app.kubernetes.io/name": spec.name,
        "app.kubernetes.io/component": "inference-engine",
    }
    docs: List[Dict[str, Any]] = []

    # 1. ConfigMap
    docs.append(
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": f"{spec.name}-config", "namespace": spec.namespace, "labels": labels},
            "data": {
                "engine.yaml": (
                    f"model_id: {spec.model_id}\n"
                    f"max_model_len: 16384\n"
                    f"gpu_memory_utilization: 0.90\n"
                    f"enable_prefix_caching: true\n"
                )
            },
        }
    )

    # 2. PVC (for Deployment and LeaderWorkerSet; StatefulSet uses volumeClaimTemplates)
    if spec.kind != "StatefulSet":
        docs.append(
            {
                "apiVersion": "v1",
                "kind": "PersistentVolumeClaim",
                "metadata": {
                    "name": f"{spec.name}-weights",
                    "namespace": spec.namespace,
                    "labels": labels,
                },
                "spec": {
                    "accessModes": ["ReadOnlyMany"],
                    "storageClassName": spec.storage_class,
                    "resources": {"requests": {"storage": spec.weights_pvc_size}},
                },
            }
        )

    # 3. Core workload object
    pod_spec = _build_pod_template_spec(spec)
    if spec.kind == "Deployment":
        workload: Dict[str, Any] = {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": spec.name, "namespace": spec.namespace, "labels": labels},
            "spec": {
                "replicas": spec.replicas,
                "strategy": {
                    "type": "RollingUpdate",
                    "rollingUpdate": {"maxUnavailable": 0, "maxSurge": 1},
                },
                "selector": {"matchLabels": {"app.kubernetes.io/name": spec.name}},
                "template": {"metadata": {"labels": labels}, "spec": pod_spec},
            },
        }
    elif spec.kind == "StatefulSet":
        workload = {
            "apiVersion": "apps/v1",
            "kind": "StatefulSet",
            "metadata": {"name": spec.name, "namespace": spec.namespace, "labels": labels},
            "spec": {
                "serviceName": f"{spec.name}-headless",
                "replicas": spec.replicas,
                "podManagementPolicy": "Parallel",
                "selector": {"matchLabels": {"app.kubernetes.io/name": spec.name}},
                "template": {"metadata": {"labels": labels}, "spec": pod_spec},
                "volumeClaimTemplates": [
                    {
                        "metadata": {"name": "model-weights"},
                        "spec": {
                            "accessModes": ["ReadWriteOnce"],
                            "storageClassName": spec.storage_class,
                            "resources": {"requests": {"storage": spec.weights_pvc_size}},
                        },
                    }
                ],
            },
        }
    elif spec.kind == "LeaderWorkerSet":
        workload = build_lws_manifest(spec)
    else:
        raise ValueError(f"Unsupported workload kind: {spec.kind}")
    docs.append(workload)

    # 4. Services (ClusterIP + Headless if StatefulSet or LeaderWorkerSet)
    docs.append(
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": spec.name, "namespace": spec.namespace, "labels": labels},
            "spec": {
                "type": "ClusterIP",
                "selector": (
                    {"app.kubernetes.io/name": spec.name, "role": "leader"}
                    if spec.kind == "LeaderWorkerSet"
                    else {"app.kubernetes.io/name": spec.name}
                ),
                "ports": [
                    {"name": "http", "port": spec.port, "targetPort": "http", "protocol": "TCP"}
                ],
            },
        }
    )
    if spec.kind in {"StatefulSet", "LeaderWorkerSet"}:
        docs.append(
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {
                    "name": f"{spec.name}-headless",
                    "namespace": spec.namespace,
                    "labels": labels,
                },
                "spec": {
                    "clusterIP": "None",
                    "publishNotReadyAddresses": True,
                    "selector": {"app.kubernetes.io/name": spec.name},
                    "ports": [
                        {"name": "http", "port": spec.port, "targetPort": "http", "protocol": "TCP"}
                    ],
                },
            }
        )

    # 5. PodDisruptionBudget
    if spec.pdb_min_available is not None and spec.replicas > 1:
        docs.append(
            {
                "apiVersion": "policy/v1",
                "kind": "PodDisruptionBudget",
                "metadata": {"name": f"{spec.name}-pdb", "namespace": spec.namespace, "labels": labels},
                "spec": {
                    "minAvailable": spec.pdb_min_available,
                    "selector": {"matchLabels": {"app.kubernetes.io/name": spec.name}},
                },
            }
        )

    # 6. Gateway API bundle
    docs.extend(
        build_gateway_bundle(
            name=spec.name,
            namespace=spec.namespace,
            hostname=hostname,
            primary_service=spec.name,
            primary_port=spec.port,
            canary_service=canary_service,
            canary_weight=canary_weight,
        )
    )
    return docs


def _object_key(doc: Dict[str, Any]) -> str:
    meta = doc.get("metadata", {})
    ns = meta.get("namespace", "_cluster")
    return f"{doc.get('kind', 'Unknown')}/{ns}/{meta.get('name', 'unnamed')}"


def _deep_merge(base: Any, patch: Any) -> Any:
    """Strategic recursive merge approximating Kustomize patch overlays."""
    if isinstance(base, dict) and isinstance(patch, dict):
        result = copy.deepcopy(base)
        for k, v in patch.items():
            if v is None:
                result.pop(k, None)
            elif k in result and isinstance(result[k], dict) and isinstance(v, dict):
                result[k] = _deep_merge(result[k], v)
            else:
                result[k] = copy.deepcopy(v)
        return result
    return copy.deepcopy(patch)


def apply_kustomize_overlay(
    base_docs: List[Dict[str, Any]],
    overlay_patches: Dict[str, Dict[str, Any]],
    namespace_override: Optional[str] = None,
    common_labels: Optional[Dict[str, str]] = None,
    extra_docs: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Apply Kustomize-style strategic patches, namespace override, and common labels."""
    patched: List[Dict[str, Any]] = []
    for doc in base_docs:
        new_doc = copy.deepcopy(doc)
        key = _object_key(new_doc)
        kind_name_key = f"{new_doc.get('kind')}/{new_doc.get('metadata', {}).get('name')}"
        patch = overlay_patches.get(key) or overlay_patches.get(kind_name_key)
        if patch:
            new_doc = _deep_merge(new_doc, patch)
        if namespace_override and new_doc.get("kind") != "GatewayClass":
            new_doc.setdefault("metadata", {})["namespace"] = namespace_override
        if common_labels:
            labels = new_doc.setdefault("metadata", {}).setdefault("labels", {})
            labels.update(common_labels)
        patched.append(new_doc)
    if extra_docs:
        for extra in extra_docs:
            new_extra = copy.deepcopy(extra)
            if namespace_override and new_extra.get("kind") != "GatewayClass":
                new_extra.setdefault("metadata", {})["namespace"] = namespace_override
            patched.append(new_extra)
    return patched


def _flatten(obj: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k in sorted(obj.keys()):
            sub = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten(obj[k], sub))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            out.update(_flatten(item, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def diff_manifest_bundles(
    base_docs: List[Dict[str, Any]],
    overlay_docs: List[Dict[str, Any]],
    overlay_name: str,
) -> OverlayDiff:
    """Compute a deterministic structural diff between base and overlaid manifests."""
    base_by_id = {f"{d.get('kind')}/{d.get('metadata', {}).get('name')}": d for d in base_docs}
    over_by_id = {f"{d.get('kind')}/{d.get('metadata', {}).get('name')}": d for d in overlay_docs}

    added = sorted(set(over_by_id) - set(base_by_id))
    removed = sorted(set(base_by_id) - set(over_by_id))
    changes: List[Dict[str, Any]] = []

    for oid in sorted(set(base_by_id) & set(over_by_id)):
        f_base = _flatten(base_by_id[oid])
        f_over = _flatten(over_by_id[oid])
        for path in sorted(set(f_base) | set(f_over)):
            vb = f_base.get(path, "<absent>")
            vo = f_over.get(path, "<absent>")
            if vb != vo:
                changes.append({"object": oid, "path": path, "base": vb, "overlay": vo})

    return OverlayDiff(
        overlay_name=overlay_name,
        added_objects=added,
        removed_objects=removed,
        changed_fields=changes,
    )


def build_kind_dev_overlay(
    base_docs: List[Dict[str, Any]], workload_name: str
) -> List[Dict[str, Any]]:
    """CPU-only local kind/k3d validation overlay (strips GPU requests/taints, uses stub image)."""
    patches: Dict[str, Dict[str, Any]] = {
        f"Deployment/{workload_name}": {
            "spec": {
                "replicas": 1,
                "template": {
                    "spec": {
                        "nodeSelector": None,
                        "tolerations": None,
                        "containers": [
                            {
                                "name": "model-server",
                                "image": "localhost:5001/saffron/openai-stub@sha256:1111111111111111111111111111111111111111111111111111111111111111",
                                "imagePullPolicy": "IfNotPresent",
                                "ports": [{"name": "http", "containerPort": 8000, "protocol": "TCP"}],
                                "resources": {
                                    "requests": {"cpu": "500m", "memory": "512Mi"},
                                    "limits": {"cpu": "500m", "memory": "512Mi"},
                                },
                                "securityContext": _security_context_container(),
                                "startupProbe": {
                                    "httpGet": {"path": "/health", "port": "http"},
                                    "periodSeconds": 2,
                                    "failureThreshold": 15,
                                },
                                "readinessProbe": {
                                    "httpGet": {"path": "/health", "port": "http"},
                                    "periodSeconds": 5,
                                    "failureThreshold": 3,
                                },
                                "livenessProbe": {
                                    "httpGet": {"path": "/health", "port": "http"},
                                    "periodSeconds": 10,
                                    "failureThreshold": 3,
                                },
                                "lifecycle": {
                                    "preStop": {"exec": {"command": ["/bin/sh", "-c", "sleep 2"]}}
                                },
                            }
                        ],
                    }
                },
            }
        }
    }
    return apply_kustomize_overlay(
        base_docs,
        overlay_patches=patches,
        namespace_override="inference-dev-kind",
        common_labels={"environment": "kind-cpu-dev"},
    )


def build_saffron_prod_overlay(
    base_docs: List[Dict[str, Any]], workload_name: str, replicas: int = 4
) -> List[Dict[str, Any]]:
    """Saffron Ledger production overlay: 4 replicas, PDB minAvailable 3, canary weight 10%."""
    patches: Dict[str, Dict[str, Any]] = {
        f"Deployment/{workload_name}": {"spec": {"replicas": replicas}},
        f"PodDisruptionBudget/{workload_name}-pdb": {"spec": {"minAvailable": max(1, replicas - 1)}},
    }
    return apply_kustomize_overlay(
        base_docs,
        overlay_patches=patches,
        namespace_override="inference-prod-saffron",
        common_labels={"environment": "prod-saffron", "cost-centre": "saffron-platform"},
    )


def build_airgap_aldermoor_overlay(
    base_docs: List[Dict[str, Any]], workload_name: str
) -> List[Dict[str, Any]]:
    """Aldermoor air-gapped Leipzig overlay: offline pull policy, strict NetworkPolicy, digest-only."""
    netpol = {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": f"{workload_name}-zero-egress"},
        "spec": {
            "podSelector": {"matchLabels": {"app.kubernetes.io/name": workload_name}},
            "policyTypes": ["Ingress", "Egress"],
            "ingress": [
                {
                    "from": [
                        {"namespaceSelector": {"matchLabels": {"role": "inference-gateway"}}}
                    ],
                    "ports": [{"protocol": "TCP", "port": 8000}],
                }
            ],
            "egress": [],  # Zero outbound traffic inside the Leipzig air gap
        },
    }
    patches: Dict[str, Dict[str, Any]] = {
        f"Deployment/{workload_name}": {
            "metadata": {
                "annotations": {
                    "aldermoor.de/change-board-ticket": "CAB-2027-014",
                    "aldermoor.de/egress-policy": "deny-all",
                }
            },
            "spec": {"replicas": 2},
        }
    }
    overlaid = apply_kustomize_overlay(
        base_docs,
        overlay_patches=patches,
        namespace_override="airgap-prod-leipzig",
        common_labels={"environment": "airgap-leipzig", "licence-gate": "osi-only"},
        extra_docs=[netpol],
    )
    # Enforce Never pull policy (pre-loaded into local containerd mirror) on every container
    for doc in overlaid:
        if doc.get("kind") in {"Deployment", "StatefulSet"}:
            ps = doc["spec"]["template"]["spec"]
            for c in ps.get("containers", []) + ps.get("initContainers", []):
                c["imagePullPolicy"] = "Never"
                c["image"] = c["image"].replace(
                    "registry.saffron.internal", "harbor.airgap.aldermoor.local"
                )
    return overlaid


def dump_yaml_bundle(docs: Iterable[Dict[str, Any]]) -> str:
    """Serialise a list of Kubernetes objects as a multi-document YAML string."""
    return yaml.safe_dump_all(list(docs), sort_keys=False, default_flow_style=False)


def load_yaml_bundle(yaml_text: str) -> List[Dict[str, Any]]:
    """Parse a multi-document Kubernetes YAML string into non-empty object dicts."""
    return [doc for doc in yaml.safe_load_all(yaml_text) if isinstance(doc, dict)]
