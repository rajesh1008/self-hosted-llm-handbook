"""KEDA ScaledObject YAML generator and static stability validator for LLM serving.

Generates production-ready KEDA v2 ScaledObject manifests backed by Prometheus
inference-native metrics (vLLM KV-cache occupancy, waiting request queue depth,
queued prompt tokens) plus optional diurnal cron pre-warming triggers, and
validates arbitrary ScaledObject manifests against operational stability rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple

import yaml


FORBIDDEN_NAIVE_METRIC_PATTERNS = (
    r"DCGM_FI_DEV_GPU_UTIL",
    r"container_cpu_usage_seconds_total",
    r"node_cpu_seconds_total",
)


@dataclass(frozen=True)
class KedaLlmSpec:
    """High-level specification for generating a hardened KEDA ScaledObject."""

    name: str
    namespace: str
    deployment_name: str
    prometheus_address: str = "http://kube-prometheus-stack-prometheus.monitoring.svc:9090"
    model_label: str = "saffron-31b-fp8"
    min_replicas: int = 2
    max_replicas: int = 8
    polling_interval_s: int = 15
    cooldown_period_s: int = 600
    tau_boot_s: int = 150
    kv_cache_threshold: float = 0.72         # Trigger at 72% KV occupancy
    waiting_queue_threshold: float = 4.0     # Trigger at 4 waiting requests per replica
    queued_tokens_threshold: float = 12000.0 # Trigger at 12,000 queued prompt tokens per replica
    scale_up_stabilisation_s: int = 30
    scale_down_stabilisation_s: int = 600
    max_scale_up_pods_per_min: int = 2
    max_scale_down_pods_per_3min: int = 1
    cron_schedules: Tuple[Dict[str, Any], ...] = (
        {
            "timezone": "Asia/Kolkata",
            "start": "18 8 * * 1-5",
            "end": "06 19 * * 1-5",
            "desiredReplicas": "4",
        },
        {
            "timezone": "Asia/Kolkata",
            "start": "03 14 * * 1-5",
            "end": "12 17 * * 1-5",
            "desiredReplicas": "6",
        },
    )


def build_keda_scaledobject_dict(spec: KedaLlmSpec) -> Dict[str, Any]:
    """Build a hardened KEDA v2 ScaledObject dictionary for LLM serving."""
    triggers: List[Dict[str, Any]] = [
        {
            "type": "prometheus",
            "name": "vllm-kv-cache-occupancy",
            "metricType": "AverageValue",
            "metadata": {
                "serverAddress": spec.prometheus_address,
                "query": (
                    f'avg(avg_over_time(vllm:kv_cache_usage_perc{{'
                    f'namespace="{spec.namespace}",model_name="{spec.model_label}"}}[2m]))'
                ),
                "threshold": f"{spec.kv_cache_threshold:.2f}",
                "activationThreshold": f"{max(0.10, spec.kv_cache_threshold - 0.25):.2f}",
            },
        },
        {
            "type": "prometheus",
            "name": "vllm-waiting-requests",
            "metricType": "AverageValue",
            "metadata": {
                "serverAddress": spec.prometheus_address,
                "query": (
                    f'avg(avg_over_time(vllm:num_requests_waiting{{'
                    f'namespace="{spec.namespace}",model_name="{spec.model_label}"}}[1m]))'
                ),
                "threshold": f"{spec.waiting_queue_threshold:.1f}",
                "activationThreshold": "1.0",
            },
        },
        {
            "type": "prometheus",
            "name": "vllm-queued-prompt-tokens",
            "metricType": "AverageValue",
            "metadata": {
                "serverAddress": spec.prometheus_address,
                "query": (
                    f'avg(avg_over_time(vllm:num_requests_waiting{{'
                    f'namespace="{spec.namespace}",model_name="{spec.model_label}"}}[1m])) * 2400'
                ),
                "threshold": f"{int(spec.queued_tokens_threshold)}",
                "activationThreshold": "2400",
            },
        },
    ]

    for idx, sched in enumerate(spec.cron_schedules, start=1):
        triggers.append({
            "type": "cron",
            "name": f"diurnal-prewarm-{idx}",
            "metadata": {
                "timezone": str(sched["timezone"]),
                "start": str(sched["start"]),
                "end": str(sched["end"]),
                "desiredReplicas": str(sched["desiredReplicas"]),
            },
        })

    return {
        "apiVersion": "keda.sh/v1alpha1",
        "kind": "ScaledObject",
        "metadata": {
            "name": spec.name,
            "namespace": spec.namespace,
            "labels": {
                "app.kubernetes.io/part-of": "saffron-llm-serving",
                "shlh.handbook/unit": "ch78",
            },
            "annotations": {
                "shlh.handbook/expected-tau-boot-seconds": str(spec.tau_boot_s),
                "shlh.handbook/hysteresis-deadband": "0.46-0.84",
            },
        },
        "spec": {
            "scaleTargetRef": {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "name": spec.deployment_name,
            },
            "pollingInterval": spec.polling_interval_s,
            "cooldownPeriod": spec.cooldown_period_s,
            "minReplicaCount": spec.min_replicas,
            "maxReplicaCount": spec.max_replicas,
            "fallback": {
                "failureThreshold": 3,
                "replicas": max(spec.min_replicas, min(spec.max_replicas, spec.min_replicas + 2)),
            },
            "advanced": {
                "restoreToOriginalReplicaCount": False,
                "horizontalPodAutoscalerConfig": {
                    "name": f"keda-hpa-{spec.name}",
                    "behavior": {
                        "scaleUp": {
                            "stabilizationWindowSeconds": spec.scale_up_stabilisation_s,
                            "selectPolicy": "Max",
                            "policies": [
                                {
                                    "type": "Pods",
                                    "value": spec.max_scale_up_pods_per_min,
                                    "periodSeconds": 60,
                                },
                                {
                                    "type": "Percent",
                                    "value": 50,
                                    "periodSeconds": 60,
                                },
                            ],
                        },
                        "scaleDown": {
                            "stabilizationWindowSeconds": spec.scale_down_stabilisation_s,
                            "selectPolicy": "Min",
                            "policies": [
                                {
                                    "type": "Pods",
                                    "value": spec.max_scale_down_pods_per_3min,
                                    "periodSeconds": 180,
                                },
                            ],
                        },
                    },
                },
            },
            "triggers": triggers,
        },
    }


def render_keda_scaledobject_yaml(spec: KedaLlmSpec) -> str:
    """Serialise a hardened KEDA ScaledObject to clean deterministic YAML."""
    doc = build_keda_scaledobject_dict(spec)
    return yaml.safe_dump(doc, sort_keys=False, width=100)


@dataclass(frozen=True)
class ValidationFinding:
    """Single rule finding from static KEDA ScaledObject stability validation."""

    rule_id: str
    severity: str       # ERROR | WARNING
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Aggregate result of validating a KEDA ScaledObject manifest."""

    valid: bool
    error_count: int
    warning_count: int
    findings: List[ValidationFinding] = field(default_factory=list)


def validate_keda_scaledobject(
    manifest: Dict[str, Any] | str,
    tau_boot_s: int = 150,
    interactive_slo: bool = True,
    max_cluster_gpus: int = 16,
) -> ValidationReport:
    """Validate a KEDA ScaledObject (dict or YAML) against LLM stability invariants.

    Enforced rules:
    - KEDA-001: apiVersion/kind/scaleTargetRef must be a valid KEDA ScaledObject.
    - KEDA-002: Must NOT scale LLM serving directly on raw CPU or DCGM_FI_DEV_GPU_UTIL.
    - KEDA-003: Must include at least one inference-native Prometheus signal
      (kv_cache_usage, num_requests_waiting, time_to_first_token, or prefill tokens).
    - KEDA-004: scaleDown.stabilizationWindowSeconds must be >= 3 * tau_boot_s
      to prevent limit-cycle oscillation.
    - KEDA-005: Asymmetric windows required (scaleDown window >= 4 * scaleUp window).
    - KEDA-006: scaleDown policy must be rate-limited (selectPolicy: Min, <= 2 pods/period).
    - KEDA-007: Interactive SLO workloads must not set minReplicaCount == 0 when tau_boot_s > 30 s.
    - KEDA-008: maxReplicaCount must be >= minReplicaCount and <= max_cluster_gpus.
    - KEDA-009: Prometheus queries must use range smoothing (avg_over_time / rate / histogram_quantile).
    - KEDA-010: Fallback block should be configured so Prometheus outages do not collapse capacity.
    """
    if isinstance(manifest, str):
        doc = yaml.safe_load(manifest)
    else:
        doc = manifest

    findings: List[ValidationFinding] = []
    if not isinstance(doc, dict):
        return ValidationReport(
            valid=False,
            error_count=1,
            warning_count=0,
            findings=[ValidationFinding("KEDA-001", "ERROR", "Manifest is not a valid YAML mapping.")],
        )

    if doc.get("kind") != "ScaledObject" or not str(doc.get("apiVersion", "")).startswith("keda.sh/"):
        findings.append(ValidationFinding("KEDA-001", "ERROR", "Expected apiVersion keda.sh/v1alpha1 and kind ScaledObject."))

    spec = doc.get("spec", {}) or {}
    if not spec.get("scaleTargetRef", {}).get("name"):
        findings.append(ValidationFinding("KEDA-001", "ERROR", "Missing spec.scaleTargetRef.name."))

    min_rep = int(spec.get("minReplicaCount", 0))
    max_rep = int(spec.get("maxReplicaCount", 0))
    if max_rep < min_rep or max_rep <= 0:
        findings.append(ValidationFinding("KEDA-008", "ERROR", f"Invalid replica bounds: min={min_rep}, max={max_rep}."))
    elif max_rep > max_cluster_gpus:
        findings.append(ValidationFinding("KEDA-008", "ERROR", f"maxReplicaCount ({max_rep}) exceeds cluster GPU quota ({max_cluster_gpus})."))

    if interactive_slo and min_rep == 0 and tau_boot_s > 30:
        findings.append(ValidationFinding(
            "KEDA-007",
            "ERROR",
            f"Interactive SLO workload sets minReplicaCount=0 with tau_boot={tau_boot_s}s; cold starts will breach TTFT SLO.",
        ))

    triggers = spec.get("triggers", []) or []
    has_inference_signal = False
    for trig in triggers:
        ttype = trig.get("type", "")
        meta = trig.get("metadata", {}) or {}
        if ttype in ("cpu", "memory"):
            findings.append(ValidationFinding(
                "KEDA-002",
                "ERROR",
                f"Trigger type '{ttype}' is decoupled from LLM KV-cache and decode load.",
            ))
        if ttype == "prometheus":
            query = str(meta.get("query", ""))
            for pat in FORBIDDEN_NAIVE_METRIC_PATTERNS:
                if re.search(pat, query):
                    findings.append(ValidationFinding(
                        "KEDA-002",
                        "ERROR",
                        f"Prometheus trigger '{trig.get('name', 'unnamed')}' uses misleading metric matching '{pat}'.",
                    ))
            if any(tok in query for tok in ("kv_cache", "num_requests_waiting", "time_to_first_token", "prefill_tokens", "num_requests_running")):
                has_inference_signal = True
            if not any(fn in query for fn in ("avg_over_time", "rate(", "irate(", "histogram_quantile", "quantile_over_time")):
                findings.append(ValidationFinding(
                    "KEDA-009",
                    "WARNING",
                    f"Prometheus trigger '{trig.get('name', 'unnamed')}' uses an unsmoothed instant query; add avg_over_time/rate window.",
                ))

    if not has_inference_signal:
        findings.append(ValidationFinding(
            "KEDA-003",
            "ERROR",
            "No inference-native Prometheus signal (KV occupancy, waiting queue, or TTFT) found in triggers.",
        ))

    hpa_cfg = (spec.get("advanced", {}) or {}).get("horizontalPodAutoscalerConfig", {}) or {}
    behavior = hpa_cfg.get("behavior", {}) or {}
    scale_up = behavior.get("scaleUp", {}) or {}
    scale_down = behavior.get("scaleDown", {}) or {}

    up_stab = int(scale_up.get("stabilizationWindowSeconds", 0))
    down_stab = int(scale_down.get("stabilizationWindowSeconds", 300 if not scale_down else 0))
    min_safe_down = 3 * tau_boot_s
    if down_stab < min_safe_down:
        findings.append(ValidationFinding(
            "KEDA-004",
            "ERROR",
            f"scaleDown.stabilizationWindowSeconds ({down_stab}s) < 3 * tau_boot ({min_safe_down}s); risks limit-cycle oscillation.",
        ))
    if up_stab > 0 and down_stab < 4 * up_stab:
        findings.append(ValidationFinding(
            "KEDA-005",
            "WARNING",
            f"Scale-down stabilisation ({down_stab}s) should be >= 4x scale-up stabilisation ({up_stab}s) for asymmetry.",
        ))

    down_policies = scale_down.get("policies", []) or []
    if not down_policies or scale_down.get("selectPolicy") != "Min":
        findings.append(ValidationFinding(
            "KEDA-006",
            "WARNING",
            "scaleDown should set selectPolicy: Min with explicit rate-limited Pods policies.",
        ))
    else:
        for pol in down_policies:
            if pol.get("type") == "Pods" and int(pol.get("value", 0)) > 2:
                findings.append(ValidationFinding(
                    "KEDA-006",
                    "WARNING",
                    f"scaleDown removes {pol.get('value')} pods per period; cap at <= 2 pods to avoid draining active decode batches.",
                ))

    if "fallback" not in spec:
        findings.append(ValidationFinding(
            "KEDA-010",
            "WARNING",
            "No spec.fallback configured; Prometheus scrape outage could leave scaling stuck or drop to minReplicaCount.",
        ))

    errors = sum(1 for f in findings if f.severity == "ERROR")
    warnings = sum(1 for f in findings if f.severity == "WARNING")
    return ValidationReport(
        valid=(errors == 0),
        error_count=errors,
        warning_count=warnings,
        findings=findings,
    )
