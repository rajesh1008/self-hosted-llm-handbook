"""Kubernetes Gateway API Inference Extension (GAIE) YAML generator and linter.

Generates and validates standards-aligned manifests for:
  - Gateway            (gateway.networking.k8s.io/v1)
  - InferencePool      (inference.networking.k8s.io/v1)
  - InferenceObjective (inference.networking.x-k8s.io/v1alpha2)
  - HTTPRoute          (gateway.networking.k8s.io/v1)

The static linter catches common production misconfigurations before `kubectl apply`,
including dangling poolRefs, Service-bypass HTTPRoutes, missing streaming timeouts,
missing criticality tier separation, single-replica EPP SPOFs, and FailOpen leaks
inside air-gapped or high-assurance enclaves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from .models import CriticalityTier


@dataclass(frozen=True)
class ObjectiveSpec:
    """Declarative specification for one GAIE InferenceObjective CRD."""

    name: str
    pool_name: str
    model_name: str
    criticality: CriticalityTier
    target_models: Tuple[Tuple[str, int], ...]  # ((lora_or_model_name, weight), ...)
    target_ttft_ms: int = 500
    target_tpot_ms: int = 40
    priority: Optional[int] = None

    @property
    def effective_priority(self) -> int:
        return (
            self.priority
            if self.priority is not None
            else self.criticality.default_priority
        )


@dataclass(frozen=True)
class PoolManifestSpec:
    """Declarative specification for a GAIE InferencePool + Gateway + HTTPRoute."""

    namespace: str
    gateway_name: str
    gateway_class: str
    pool_name: str
    selector_labels: Mapping[str, str]
    target_port: int = 8000
    epp_service_name: str = "epp-vllm-pool"
    epp_grpc_port: int = 9002
    epp_failure_mode: str = "FailClose"  # FailClose | FailOpen
    epp_replicas: int = 2
    route_name: str = "llm-inference-route"
    route_path_prefix: str = "/v1"
    request_timeout: str = "300s"
    backend_request_timeout: str = "300s"
    hostname: str = "llm.internal.saffronledger.in"
    air_gapped: bool = False


@dataclass(frozen=True)
class LintFinding:
    """Single diagnostic finding emitted by the GAIE manifest linter."""

    code: str
    severity: str  # "ERROR" | "WARN"
    resource: str
    message: str


def build_gaie_manifests(
    pool: PoolManifestSpec,
    objectives: Sequence[ObjectiveSpec],
) -> List[Dict[str, Any]]:
    """Build structured Kubernetes resource dicts for Gateway, InferencePool, Objectives, and HTTPRoute."""
    docs: List[Dict[str, Any]] = []

    # 1. Gateway (gateway.networking.k8s.io/v1)
    docs.append(
        {
            "apiVersion": "gateway.networking.k8s.io/v1",
            "kind": "Gateway",
            "metadata": {
                "name": pool.gateway_name,
                "namespace": pool.namespace,
                "labels": {"app.kubernetes.io/part-of": "shlh-gaie"},
            },
            "spec": {
                "gatewayClassName": pool.gateway_class,
                "listeners": [
                    {
                        "name": "http-inference",
                        "protocol": "HTTP",
                        "port": 80,
                        "hostname": pool.hostname,
                        "allowedRoutes": {"namespaces": {"from": "Same"}},
                    }
                ],
            },
        }
    )

    # 2. InferencePool (inference.networking.k8s.io/v1)
    docs.append(
        {
            "apiVersion": "inference.networking.k8s.io/v1",
            "kind": "InferencePool",
            "metadata": {
                "name": pool.pool_name,
                "namespace": pool.namespace,
                "annotations": {
                    "shlh.io/epp-replicas": str(pool.epp_replicas),
                    "shlh.io/air-gapped": str(pool.air_gapped).lower(),
                },
            },
            "spec": {
                "targetPorts": [{"number": pool.target_port}],
                "selector": {"matchLabels": dict(pool.selector_labels)},
                "endpointPickerRef": {
                    "name": pool.epp_service_name,
                    "port": {"number": pool.epp_grpc_port},
                    "failureMode": pool.epp_failure_mode,
                },
            },
        }
    )

    # 3. InferenceObjectives (inference.networking.x-k8s.io/v1alpha2)
    for obj in objectives:
        docs.append(
            {
                "apiVersion": "inference.networking.x-k8s.io/v1alpha2",
                "kind": "InferenceObjective",
                "metadata": {
                    "name": obj.name,
                    "namespace": pool.namespace,
                    "annotations": {
                        "shlh.io/criticality-tier": obj.criticality.value,
                        "shlh.io/target-ttft-ms": str(obj.target_ttft_ms),
                        "shlh.io/target-tpot-ms": str(obj.target_tpot_ms),
                    },
                },
                "spec": {
                    "priority": obj.effective_priority,
                    "poolRef": {
                        "group": "inference.networking.k8s.io",
                        "kind": "InferencePool",
                        "name": obj.pool_name,
                    },
                    "modelName": obj.model_name,
                    "targetModels": [
                        {"name": name, "weight": weight}
                        for name, weight in obj.target_models
                    ],
                },
            }
        )

    # 4. HTTPRoute (gateway.networking.k8s.io/v1) targeting InferencePool
    docs.append(
        {
            "apiVersion": "gateway.networking.k8s.io/v1",
            "kind": "HTTPRoute",
            "metadata": {
                "name": pool.route_name,
                "namespace": pool.namespace,
            },
            "spec": {
                "parentRefs": [
                    {
                        "group": "gateway.networking.k8s.io",
                        "kind": "Gateway",
                        "name": pool.gateway_name,
                    }
                ],
                "hostnames": [pool.hostname],
                "rules": [
                    {
                        "matches": [
                            {
                                "path": {
                                    "type": "PathPrefix",
                                    "value": pool.route_path_prefix,
                                }
                            }
                        ],
                        "timeouts": {
                            "request": pool.request_timeout,
                            "backendRequest": pool.backend_request_timeout,
                        },
                        "backendRefs": [
                            {
                                "group": "inference.networking.k8s.io",
                                "kind": "InferencePool",
                                "name": pool.pool_name,
                                "weight": 1,
                            }
                        ],
                    }
                ],
            },
        }
    )

    return docs


def render_gaie_yaml(
    pool: PoolManifestSpec,
    objectives: Sequence[ObjectiveSpec],
) -> str:
    """Render a valid multi-document Kubernetes YAML string."""
    docs = build_gaie_manifests(pool, objectives)
    return yaml.safe_dump_all(docs, sort_keys=False)


def _parse_duration_seconds(value: Optional[str]) -> Optional[float]:
    if not value or not isinstance(value, str):
        return None
    s = value.strip().lower()
    try:
        if s.endswith("ms"):
            return float(s[:-2]) / 1000.0
        if s.endswith("s"):
            return float(s[:-1])
        if s.endswith("m"):
            return float(s[:-1]) * 60.0
    except ValueError:
        return None
    return None


def lint_gaie_yaml(yaml_text: str, require_air_gap_fail_close: bool = False) -> List[LintFinding]:
    """Parse and lint a multi-document GAIE YAML bundle."""
    docs = [d for d in yaml.safe_load_all(yaml_text) if d is not None]
    return lint_gaie_manifests(docs, require_air_gap_fail_close=require_air_gap_fail_close)


def lint_gaie_manifests(
    docs: Sequence[Mapping[str, Any]],
    require_air_gap_fail_close: bool = False,
) -> List[LintFinding]:
    """Run static correctness, resilience, and SLO-governance checks on GAIE manifests."""
    findings: List[LintFinding] = []
    pools: Dict[str, Mapping[str, Any]] = {}
    gateways: Dict[str, Mapping[str, Any]] = {}
    objectives: List[Mapping[str, Any]] = []
    routes: List[Mapping[str, Any]] = []

    for idx, doc in enumerate(docs):
        kind = str(doc.get("kind", ""))
        meta = doc.get("metadata") or {}
        name = str(meta.get("name", f"unnamed-{idx}"))
        res_id = f"{kind}/{name}"

        if not kind or not doc.get("apiVersion"):
            findings.append(
                LintFinding(
                    code="GAIE-001",
                    severity="ERROR",
                    resource=res_id,
                    message="Manifest missing required apiVersion or kind.",
                )
            )
            continue

        if kind == "Gateway":
            gateways[name] = doc
        elif kind == "InferencePool":
            pools[name] = doc
        elif kind == "InferenceObjective":
            objectives.append(doc)
        elif kind == "HTTPRoute":
            routes.append(doc)

    # Validate InferencePools
    for name, pool in pools.items():
        res_id = f"InferencePool/{name}"
        spec = pool.get("spec") or {}
        meta = pool.get("metadata") or {}
        ann = meta.get("annotations") or {}

        selector = (spec.get("selector") or {}).get("matchLabels") or {}
        if not selector:
            findings.append(
                LintFinding(
                    code="GAIE-002",
                    severity="ERROR",
                    resource=res_id,
                    message="InferencePool selector.matchLabels is empty; no model pods will match.",
                )
            )

        target_ports = spec.get("targetPorts") or []
        if not target_ports and not spec.get("targetPortNumber"):
            findings.append(
                LintFinding(
                    code="GAIE-003",
                    severity="ERROR",
                    resource=res_id,
                    message="InferencePool missing targetPorts.",
                )
            )

        epp = spec.get("endpointPickerRef") or spec.get("extensionRef") or {}
        if not epp or not epp.get("name"):
            findings.append(
                LintFinding(
                    code="GAIE-004",
                    severity="ERROR",
                    resource=res_id,
                    message="InferencePool missing endpointPickerRef.name; Envoy cannot invoke EPP.",
                )
            )
        else:
            fmode = str(epp.get("failureMode", "FailClose"))
            air_gap_flag = str(ann.get("shlh.io/air-gapped", "false")).lower() == "true"
            if fmode not in ("FailClose", "FailOpen"):
                findings.append(
                    LintFinding(
                        code="GAIE-005",
                        severity="ERROR",
                        resource=res_id,
                        message=f"Invalid endpointPickerRef.failureMode '{fmode}'; expected FailClose or FailOpen.",
                    )
                )
            elif fmode == "FailOpen" and (require_air_gap_fail_close or air_gap_flag):
                findings.append(
                    LintFinding(
                        code="GAIE-006",
                        severity="ERROR",
                        resource=res_id,
                        message="FailOpen is forbidden in air-gapped or strict-SLO pools: EPP outage would bypass shedding and overload GPUs.",
                    )
                )

        epp_replicas_str = ann.get("shlh.io/epp-replicas")
        if epp_replicas_str is not None:
            try:
                if int(epp_replicas_str) < 2:
                    findings.append(
                        LintFinding(
                            code="GAIE-007",
                            severity="WARN",
                            resource=res_id,
                            message="EPP configured with < 2 replicas (single point of failure on ext-proc critical path).",
                        )
                    )
            except ValueError:
                pass

    # Validate InferenceObjectives
    seen_models_by_pool: Dict[Tuple[str, str], str] = {}
    priorities_by_pool: Dict[str, set] = {}
    for obj in objectives:
        meta = obj.get("metadata") or {}
        name = str(meta.get("name", "unnamed"))
        res_id = f"InferenceObjective/{name}"
        spec = obj.get("spec") or {}

        pool_ref = spec.get("poolRef") or {}
        pool_name = str(pool_ref.get("name", ""))
        if not pool_name or pool_name not in pools:
            findings.append(
                LintFinding(
                    code="GAIE-008",
                    severity="ERROR",
                    resource=res_id,
                    message=f"Dangling poolRef '{pool_name}': InferencePool does not exist in bundle.",
                )
            )
        else:
            prio = spec.get("priority", 0)
            priorities_by_pool.setdefault(pool_name, set()).add(prio)
            model_key = (pool_name, str(spec.get("modelName", "")))
            if model_key[1] and model_key in seen_models_by_pool:
                # Multiple objectives sharing base model is valid only if distinct names/tiers; flag duplicate targetModels
                pass
            seen_models_by_pool[model_key] = name

        target_models = spec.get("targetModels") or []
        if not target_models:
            findings.append(
                LintFinding(
                    code="GAIE-009",
                    severity="WARN",
                    resource=res_id,
                    message="InferenceObjective defines no targetModels; LoRA affinity scoring will be inactive.",
                )
            )
        else:
            weight_sum = sum(int(m.get("weight", 0)) for m in target_models)
            if weight_sum <= 0 or any(int(m.get("weight", 0)) < 0 for m in target_models):
                findings.append(
                    LintFinding(
                        code="GAIE-010",
                        severity="ERROR",
                        resource=res_id,
                        message="targetModels weights must be non-negative and sum to > 0.",
                    )
                )
            elif weight_sum != 100:
                findings.append(
                    LintFinding(
                        code="GAIE-011",
                        severity="WARN",
                        resource=res_id,
                        message=f"targetModels weights sum to {weight_sum} rather than 100.",
                    )
                )

    for pname, prios in priorities_by_pool.items():
        if len(prios) == 1 and len(objectives) >= 2:
            findings.append(
                LintFinding(
                    code="GAIE-012",
                    severity="WARN",
                    resource=f"InferencePool/{pname}",
                    message="All InferenceObjectives share identical priority; EPP cannot shed batch traffic before interactive requests.",
                )
            )

    # Validate HTTPRoutes
    for route in routes:
        meta = route.get("metadata") or {}
        name = str(meta.get("name", "unnamed"))
        res_id = f"HTTPRoute/{name}"
        spec = route.get("spec") or {}

        for pref in spec.get("parentRefs") or []:
            gname = str(pref.get("name", ""))
            if gateways and gname not in gateways:
                findings.append(
                    LintFinding(
                        code="GAIE-013",
                        severity="ERROR",
                        resource=res_id,
                        message=f"HTTPRoute parentRef Gateway '{gname}' not found in bundle.",
                    )
                )

        for r_idx, rule in enumerate(spec.get("rules") or []):
            timeouts = rule.get("timeouts") or {}
            req_t = _parse_duration_seconds(timeouts.get("request"))
            be_t = _parse_duration_seconds(timeouts.get("backendRequest"))
            if req_t is None or be_t is None:
                findings.append(
                    LintFinding(
                        code="GAIE-014",
                        severity="WARN",
                        resource=res_id,
                        message=f"Rule {r_idx} omits timeouts.request/backendRequest; Envoy default 15s timeout will terminate long reasoning SSE streams.",
                    )
                )
            elif req_t < 60.0 or be_t < 60.0:
                findings.append(
                    LintFinding(
                        code="GAIE-015",
                        severity="WARN",
                        resource=res_id,
                        message=f"Rule {r_idx} timeout ({req_t}s / {be_t}s) is below 60s and may truncate multi-thousand-token generations.",
                    )
                )

            for bref in rule.get("backendRefs") or []:
                bkind = str(bref.get("kind", "Service"))
                bname = str(bref.get("name", ""))
                if bkind == "Service":
                    findings.append(
                        LintFinding(
                            code="GAIE-016",
                            severity="ERROR",
                            resource=res_id,
                            message=f"Rule {r_idx} routes directly to core Service '{bname}', bypassing InferencePool and Endpoint Picker.",
                        )
                    )
                elif bkind == "InferencePool" and bname not in pools:
                    findings.append(
                        LintFinding(
                            code="GAIE-017",
                            severity="ERROR",
                            resource=res_id,
                            message=f"Rule {r_idx} references unknown InferencePool '{bname}'.",
                        )
                    )

    return findings
