"""Production Kubernetes manifest, Helm values, and Kustomize overlay generators
for vLLM (plus SGLang / TensorRT-LLM) serving deployments.

Includes canonical running-case presets for Saffron Ledger Services (staging
broken manifest and hardened production manifest) and Aldermoor Health Data
GmbH (hardened non-root air-gapped 2x4-GPU deployment).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import yaml


@dataclass(frozen=True)
class ProbeConfig:
    """HTTP probe settings for Kubernetes container lifecycle."""

    path: str
    port: int
    initial_delay_s: int
    period_s: int
    timeout_s: int
    failure_threshold: int
    success_threshold: int = 1

    def to_k8s(self) -> dict[str, Any]:
        return {
            "httpGet": {"path": self.path, "port": self.port},
            "initialDelaySeconds": self.initial_delay_s,
            "periodSeconds": self.period_s,
            "timeoutSeconds": self.timeout_s,
            "failureThreshold": self.failure_threshold,
            "successThreshold": self.success_threshold,
        }


@dataclass(frozen=True)
class VllmK8sSpec:
    """Declarative specification for a Kubernetes-hosted vLLM deployment."""

    name: str
    namespace: str
    model_id: str
    model_path: str
    image: str
    replicas: int
    tp_size: int
    gpu_resource_name: str = "nvidia.com/gpu"
    engine: str = "vllm"
    port: int = 8000
    cpu_request: int = 8
    cpu_limit: int = 8
    memory_request_gib: int = 64
    memory_limit_gib: int = 64
    shm_gib: int | None = 8
    startup_probe: ProbeConfig | None = None
    readiness_probe: ProbeConfig | None = None
    liveness_probe: ProbeConfig | None = None
    prestop_sleep_s: int | None = 15
    termination_grace_s: int = 180
    max_surge: int = 1
    max_unavailable: int = 0
    pdb_min_available: int | None = 1
    run_as_non_root: bool = True
    run_as_user: int = 10001
    run_as_group: int = 10001
    fs_group: int = 10001
    allow_privilege_escalation: bool = False
    drop_all_capabilities: bool = True
    seccomp_runtime_default: bool = True
    read_only_root_fs: bool = True
    air_gapped: bool = False
    disable_telemetry: bool = True
    model_pvc_name: str | None = "model-weights-pvc"
    gpu_node_selector_key: str = "accelerator"
    gpu_node_selector_val: str = "nvidia-h100-80gb"
    add_anti_affinity: bool = True
    extra_args: tuple[str, ...] = field(default_factory=tuple)
    extra_env: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    annotations: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def render_deployment(spec: VllmK8sSpec) -> dict[str, Any]:
    """Generate a Kubernetes apps/v1 Deployment manifest dict."""
    labels = {
        "app.kubernetes.io/name": spec.name,
        "app.kubernetes.io/component": "inference-engine",
        "app.kubernetes.io/managed-by": "helm",
        "shlh.io/engine": spec.engine,
    }

    env_list: list[dict[str, str]] = [
        {"name": "VLLM_USE_V1", "value": "1"},
        {"name": "OMP_NUM_THREADS", "value": str(max(1, spec.cpu_limit // max(1, spec.tp_size)))},
        {"name": "NCCL_DEBUG", "value": "WARN"},
    ]
    if spec.air_gapped:
        env_list.extend(
            [
                {"name": "HF_HUB_OFFLINE", "value": "1"},
                {"name": "TRANSFORMERS_OFFLINE", "value": "1"},
                {"name": "VLLM_DO_NOT_TRACK", "value": "1"},
                {"name": "DO_NOT_TRACK", "value": "1"},
            ]
        )
    elif spec.disable_telemetry:
        env_list.append({"name": "VLLM_DO_NOT_TRACK", "value": "1"})

    for k, v in spec.extra_env:
        env_list.append({"name": k, "value": v})

    args: list[str] = [
        "--model",
        spec.model_path,
        "--served-model-name",
        spec.model_id,
        "--host",
        "0.0.0.0",
        "--port",
        str(spec.port),
        "--tensor-parallel-size",
        str(spec.tp_size),
    ]
    args.extend(spec.extra_args)

    volume_mounts: list[dict[str, Any]] = []
    volumes: list[dict[str, Any]] = []

    if spec.shm_gib is not None:
        volume_mounts.append({"name": "dshm", "mountPath": "/dev/shm"})
        volumes.append(
            {
                "name": "dshm",
                "emptyDir": {
                    "medium": "Memory",
                    "sizeLimit": f"{spec.shm_gib}Gi",
                },
            }
        )

    if spec.model_pvc_name:
        volume_mounts.append(
            {"name": "model-weights", "mountPath": "/models", "readOnly": True}
        )
        volumes.append(
            {
                "name": "model-weights",
                "persistentVolumeClaim": {
                    "claimName": spec.model_pvc_name,
                    "readOnly": True,
                },
            }
        )

    if spec.read_only_root_fs:
        volume_mounts.extend(
            [
                {"name": "tmp-dir", "mountPath": "/tmp"},
                {"name": "vllm-cache", "mountPath": "/home/vllm/.cache"},
            ]
        )
        volumes.extend(
            [
                {"name": "tmp-dir", "emptyDir": {"sizeLimit": "4Gi"}},
                {"name": "vllm-cache", "emptyDir": {"sizeLimit": "8Gi"}},
            ]
        )

    container_sec: dict[str, Any] = {
        "runAsNonRoot": spec.run_as_non_root,
        "allowPrivilegeEscalation": spec.allow_privilege_escalation,
        "readOnlyRootFilesystem": spec.read_only_root_fs,
    }
    if spec.run_as_non_root:
        container_sec["runAsUser"] = spec.run_as_user
        container_sec["runAsGroup"] = spec.run_as_group
    if spec.drop_all_capabilities:
        container_sec["capabilities"] = {"drop": ["ALL"]}
    if spec.seccomp_runtime_default:
        container_sec["seccompProfile"] = {"type": "RuntimeDefault"}

    pod_sec: dict[str, Any] = {"runAsNonRoot": spec.run_as_non_root}
    if spec.run_as_non_root:
        pod_sec["runAsUser"] = spec.run_as_user
        pod_sec["runAsGroup"] = spec.run_as_group
        pod_sec["fsGroup"] = spec.fs_group
    if spec.seccomp_runtime_default:
        pod_sec["seccompProfile"] = {"type": "RuntimeDefault"}

    container: dict[str, Any] = {
        "name": spec.engine,
        "image": spec.image,
        "imagePullPolicy": "IfNotPresent",
        "command": ["python3", "-m", "vllm.entrypoints.openai.api_server"]
        if spec.engine == "vllm"
        else [spec.engine],
        "args": args,
        "ports": [{"name": "http", "containerPort": spec.port, "protocol": "TCP"}],
        "env": env_list,
        "resources": {
            "requests": {
                "cpu": str(spec.cpu_request),
                "memory": f"{spec.memory_request_gib}Gi",
                spec.gpu_resource_name: str(spec.tp_size),
            },
            "limits": {
                "cpu": str(spec.cpu_limit),
                "memory": f"{spec.memory_limit_gib}Gi",
                spec.gpu_resource_name: str(spec.tp_size),
            },
        },
        "securityContext": container_sec,
        "volumeMounts": volume_mounts,
    }

    if spec.startup_probe is not None:
        container["startupProbe"] = spec.startup_probe.to_k8s()
    if spec.readiness_probe is not None:
        container["readinessProbe"] = spec.readiness_probe.to_k8s()
    if spec.liveness_probe is not None:
        container["livenessProbe"] = spec.liveness_probe.to_k8s()
    if spec.prestop_sleep_s is not None and spec.prestop_sleep_s > 0:
        container["lifecycle"] = {
            "preStop": {
                "exec": {
                    "command": ["/bin/sh", "-c", f"sleep {spec.prestop_sleep_s}"]
                }
            }
        }

    pod_annotations = {
        "prometheus.io/scrape": "true",
        "prometheus.io/port": str(spec.port),
        "prometheus.io/path": "/metrics",
    }
    for k, v in spec.annotations:
        pod_annotations[k] = v

    pod_spec: dict[str, Any] = {
        "automountServiceAccountToken": False,
        "terminationGracePeriodSeconds": spec.termination_grace_s,
        "securityContext": pod_sec,
        "nodeSelector": {spec.gpu_node_selector_key: spec.gpu_node_selector_val},
        "tolerations": [
            {
                "key": spec.gpu_resource_name,
                "operator": "Exists",
                "effect": "NoSchedule",
            }
        ],
        "containers": [container],
        "volumes": volumes,
    }

    if spec.add_anti_affinity and spec.replicas > 1:
        pod_spec["affinity"] = {
            "podAntiAffinity": {
                "preferredDuringSchedulingIgnoredDuringExecution": [
                    {
                        "weight": 100,
                        "podAffinityTerm": {
                            "labelSelector": {
                                "matchLabels": {"app.kubernetes.io/name": spec.name}
                            },
                            "topologyKey": "kubernetes.io/hostname",
                        },
                    }
                ]
            }
        }

    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {
            "name": spec.name,
            "namespace": spec.namespace,
            "labels": labels,
        },
        "spec": {
            "replicas": spec.replicas,
            "revisionHistoryLimit": 5,
            "selector": {"matchLabels": {"app.kubernetes.io/name": spec.name}},
            "strategy": {
                "type": "RollingUpdate",
                "rollingUpdate": {
                    "maxSurge": spec.max_surge,
                    "maxUnavailable": spec.max_unavailable,
                },
            },
            "template": {
                "metadata": {
                    "labels": labels,
                    "annotations": pod_annotations,
                },
                "spec": pod_spec,
            },
        },
    }


def render_service(spec: VllmK8sSpec) -> dict[str, Any]:
    """Generate a ClusterIP Service exposing the vLLM OpenAI-compatible port."""
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": spec.name,
            "namespace": spec.namespace,
            "labels": {"app.kubernetes.io/name": spec.name},
        },
        "spec": {
            "type": "ClusterIP",
            "selector": {"app.kubernetes.io/name": spec.name},
            "ports": [
                {
                    "name": "http",
                    "port": 80,
                    "targetPort": "http",
                    "protocol": "TCP",
                }
            ],
        },
    }


def render_pdb(spec: VllmK8sSpec) -> dict[str, Any] | None:
    """Generate a policy/v1 PodDisruptionBudget manifest if configured."""
    if spec.pdb_min_available is None:
        return None
    return {
        "apiVersion": "policy/v1",
        "kind": "PodDisruptionBudget",
        "metadata": {
            "name": f"{spec.name}-pdb",
            "namespace": spec.namespace,
            "labels": {"app.kubernetes.io/name": spec.name},
        },
        "spec": {
            "minAvailable": spec.pdb_min_available,
            "selector": {"matchLabels": {"app.kubernetes.io/name": spec.name}},
        },
    }


def render_network_policy(spec: VllmK8sSpec, gateway_namespace: str = "llm-gateway") -> dict[str, Any]:
    """Generate a strict ingress + default-deny egress NetworkPolicy."""
    policy: dict[str, Any] = {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {
            "name": f"{spec.name}-netpol",
            "namespace": spec.namespace,
        },
        "spec": {
            "podSelector": {"matchLabels": {"app.kubernetes.io/name": spec.name}},
            "policyTypes": ["Ingress", "Egress"],
            "ingress": [
                {
                    "from": [
                        {
                            "namespaceSelector": {
                                "matchLabels": {
                                    "kubernetes.io/metadata.name": gateway_namespace
                                }
                            }
                        }
                    ],
                    "ports": [{"protocol": "TCP", "port": spec.port}],
                }
            ],
            # Empty egress list enforces zero outbound network egress (mandatory for air-gap)
            "egress": [] if spec.air_gapped else [
                {
                    "ports": [
                        {"protocol": "UDP", "port": 53},
                        {"protocol": "TCP", "port": 53},
                    ]
                }
            ],
        },
    }
    return policy


def render_helm_values(spec: VllmK8sSpec) -> dict[str, Any]:
    """Generate structured Helm chart values.yaml matching VllmK8sSpec."""
    repo, digest = (spec.image.split("@", 1) + [""])[:2] if "@" in spec.image else (spec.image, "")
    return {
        "replicaCount": spec.replicas,
        "image": {
            "repository": repo,
            "digest": digest,
            "pullPolicy": "IfNotPresent",
        },
        "model": {
            "servedName": spec.model_id,
            "mountPath": spec.model_path,
            "pvcName": spec.model_pvc_name,
            "tensorParallelSize": spec.tp_size,
            "extraArgs": list(spec.extra_args),
        },
        "resources": {
            "qosClass": "Guaranteed"
            if (spec.cpu_request == spec.cpu_limit and spec.memory_request_gib == spec.memory_limit_gib)
            else "Burstable",
            "cpu": str(spec.cpu_limit),
            "memory": f"{spec.memory_limit_gib}Gi",
            "gpuResource": spec.gpu_resource_name,
            "gpuCount": spec.tp_size,
            "shmSize": f"{spec.shm_gib}Gi" if spec.shm_gib is not None else None,
        },
        "probes": {
            "startup": spec.startup_probe.to_k8s() if spec.startup_probe else None,
            "readiness": spec.readiness_probe.to_k8s() if spec.readiness_probe else None,
            "liveness": spec.liveness_probe.to_k8s() if spec.liveness_probe else None,
        },
        "rollout": {
            "maxSurge": spec.max_surge,
            "maxUnavailable": spec.max_unavailable,
            "preStopSleepSeconds": spec.prestop_sleep_s,
            "terminationGracePeriodSeconds": spec.termination_grace_s,
            "pdbMinAvailable": spec.pdb_min_available,
        },
        "security": {
            "runAsNonRoot": spec.run_as_non_root,
            "runAsUser": spec.run_as_user,
            "runAsGroup": spec.run_as_group,
            "fsGroup": spec.fs_group,
            "readOnlyRootFilesystem": spec.read_only_root_fs,
            "allowPrivilegeEscalation": spec.allow_privilege_escalation,
            "dropAllCapabilities": spec.drop_all_capabilities,
            "airGapped": spec.air_gapped,
        },
    }


def render_kustomize_overlay(
    env_name: str,
    namespace: str,
    replicas: int,
    image_name: str,
    image_digest: str,
    max_surge: int,
    max_unavailable: int,
) -> dict[str, Any]:
    """Generate a Kustomize overlay kustomization.yaml for an environment."""
    return {
        "apiVersion": "kustomize.config.k8s.io/v1beta1",
        "kind": "Kustomization",
        "namespace": namespace,
        "resources": ["../../base"],
        "commonLabels": {"shlh.io/environment": env_name},
        "images": [{"name": image_name, "digest": image_digest}],
        "replicas": [{"name": "vllm-inference", "count": replicas}],
        "patches": [
            {
                "target": {"kind": "Deployment", "name": "vllm-inference"},
                "patch": (
                    f"- op: replace\n"
                    f"  path: /spec/strategy/rollingUpdate/maxSurge\n"
                    f"  value: {max_surge}\n"
                    f"- op: replace\n"
                    f"  path: /spec/strategy/rollingUpdate/maxUnavailable\n"
                    f"  value: {max_unavailable}\n"
                ),
            }
        ],
    }


def to_yaml(doc: dict[str, Any]) -> str:
    """Serialise a manifest dict to deterministic YAML."""
    return yaml.safe_dump(doc, sort_keys=False, default_flow_style=False)


# ---------------------------------------------------------------------------
# Canonical running-case presets (synthetic / fictional case ledger specs)
# ---------------------------------------------------------------------------

SAFFRON_IMAGE_DIGEST = (
    "registry.saffron-ledger.internal/ml/vllm-openai"
    "@sha256:8f4c1a2d9e7b6053c841f0b2a9d3e517c6f8a2b4d0e9f1a3b5c7d9e1f2a4b6c8"
)

ALDERMOOR_IMAGE_DIGEST = (
    "mirror.airgap.aldermoor.internal/inference/vllm-openai"
    "@sha256:3a91e7c4b2d805f6e1a9c3b5d7f2e4a6c8b0d2f4a6c8e0b2d4f6a8c0e2b4d6f8"
)


def saffron_staging_broken_spec() -> VllmK8sSpec:
    """Saffron Ledger's initial broken staging Deployment (CrashLoopBackOff post-mortem).

    Deliberately exhibits every classic K8s LLM failure mode:
      - Mutable :latest tag
      - Burstable QoS (requests != limits)
      - No /dev/shm emptyDir (defaults to 64 MiB Linux shm)
      - No startupProbe; 30 s livenessProbe kills pod during 95 s Gemma 4 31B load
      - No preStop hook; 30 s terminationGracePeriodSeconds severs SSE streams
      - Root container with privilege escalation allowed
      - No PodDisruptionBudget
    """
    return VllmK8sSpec(
        name="vllm-gemma4-31b-staging",
        namespace="saffron-staging",
        model_id="gemma-4-31b-fp8",
        model_path="/models/gemma-4-31b-fp8",
        image="vllm/vllm-openai:latest",
        replicas=2,
        tp_size=1,
        cpu_request=4,
        cpu_limit=8,
        memory_request_gib=32,
        memory_limit_gib=64,
        shm_gib=None,
        startup_probe=None,
        readiness_probe=ProbeConfig(
            path="/health", port=8000, initial_delay_s=10, period_s=5, timeout_s=1, failure_threshold=3
        ),
        liveness_probe=ProbeConfig(
            path="/health", port=8000, initial_delay_s=15, period_s=5, timeout_s=1, failure_threshold=3
        ),
        prestop_sleep_s=None,
        termination_grace_s=30,
        max_surge=1,
        max_unavailable=0,
        pdb_min_available=None,
        run_as_non_root=False,
        allow_privilege_escalation=True,
        drop_all_capabilities=False,
        seccomp_runtime_default=False,
        read_only_root_fs=False,
        air_gapped=False,
        disable_telemetry=False,
        add_anti_affinity=False,
    )


def saffron_prod_spec(*, spare_gpu_available: bool = True) -> VllmK8sSpec:
    """Saffron Ledger's hardened production Kubernetes vLLM Deployment (Gemma 4 31B FP8)."""
    return VllmK8sSpec(
        name="vllm-gemma4-31b",
        namespace="saffron-prod-eu",
        model_id="gemma-4-31b-fp8",
        model_path="/models/gemma-4-31b-fp8",
        image=SAFFRON_IMAGE_DIGEST,
        replicas=2,
        tp_size=1,
        cpu_request=8,
        cpu_limit=8,
        memory_request_gib=48,
        memory_limit_gib=48,
        shm_gib=8,
        startup_probe=ProbeConfig(
            path="/health", port=8000, initial_delay_s=10, period_s=10, timeout_s=5, failure_threshold=24
        ),
        readiness_probe=ProbeConfig(
            path="/health", port=8000, initial_delay_s=0, period_s=5, timeout_s=5, failure_threshold=2
        ),
        liveness_probe=ProbeConfig(
            path="/health", port=8000, initial_delay_s=0, period_s=20, timeout_s=10, failure_threshold=4
        ),
        prestop_sleep_s=15,
        termination_grace_s=180,
        max_surge=1 if spare_gpu_available else 0,
        max_unavailable=0 if spare_gpu_available else 1,
        pdb_min_available=1,
        run_as_non_root=True,
        run_as_user=10001,
        run_as_group=10001,
        fs_group=10001,
        allow_privilege_escalation=False,
        drop_all_capabilities=True,
        seccomp_runtime_default=True,
        read_only_root_fs=True,
        air_gapped=False,
        add_anti_affinity=True,
        extra_args=(
            "--quantization", "fp8",
            "--max-model-len", "49152",
            "--gpu-memory-utilization", "0.90",
            "--enable-prefix-caching",
            "--disable-log-requests",
        ),
    )


def aldermoor_airgap_spec() -> VllmK8sSpec:
    """Aldermoor Health Data GmbH's hardened non-root air-gapped Deployment.

    Matches Chapter 8 Case Ledger: 2 replicas x 4 H100 GPUs (TP=4) for
    gpt-oss-120b on its single 8x H100 air-gapped node (0 spare GPUs).
    """
    return VllmK8sSpec(
        name="vllm-gpt-oss-120b-airgap",
        namespace="aldermoor-clinical-airgap",
        model_id="gpt-oss-120b-mxfp4",
        model_path="/models/gpt-oss-120b-mxfp4",
        image=ALDERMOOR_IMAGE_DIGEST,
        replicas=2,
        tp_size=4,
        cpu_request=32,
        cpu_limit=32,
        memory_request_gib=168,
        memory_limit_gib=168,
        shm_gib=32,
        startup_probe=ProbeConfig(
            path="/health", port=8000, initial_delay_s=15, period_s=10, timeout_s=5, failure_threshold=24
        ),
        readiness_probe=ProbeConfig(
            path="/health", port=8000, initial_delay_s=0, period_s=5, timeout_s=5, failure_threshold=2
        ),
        liveness_probe=ProbeConfig(
            path="/health", port=8000, initial_delay_s=0, period_s=20, timeout_s=10, failure_threshold=5
        ),
        prestop_sleep_s=15,
        termination_grace_s=210,
        max_surge=0,
        max_unavailable=1,
        pdb_min_available=1,
        run_as_non_root=True,
        run_as_user=10001,
        run_as_group=10001,
        fs_group=10001,
        allow_privilege_escalation=False,
        drop_all_capabilities=True,
        seccomp_runtime_default=True,
        read_only_root_fs=True,
        air_gapped=True,
        model_pvc_name="aldermoor-signed-weights-pvc",
        add_anti_affinity=False,  # Single 8-GPU physical node in air-gapped segment
        extra_args=(
            "--max-model-len", "32768",
            "--gpu-memory-utilization", "0.90",
            "--enable-prefix-caching",
            "--disable-log-requests",
            "--disable-frontend-multiprocessing",
        ),
        annotations=(
            ("aldermoor.eu/weights-sha256-manifest", "sha256:9b2e4f1c7a8d0e3b5c6f1a2d4e8b9c0a"),
            ("aldermoor.eu/licence-class", "OSI-Apache-2.0"),
        ),
    )
