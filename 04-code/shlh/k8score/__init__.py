"""Kubernetes core engineering toolkit for LLM inference engineers (Unit 71).

Provides:
- Declarative YAML manifest generation (Deployment, StatefulSet, LeaderWorkerSet,
  Service, Gateway API GatewayClass/Gateway/HTTPRoute, PodDisruptionBudget, PVC,
  ConfigMap) and Kustomize-style overlay patching & structural diffing.
- Static production-hygiene linting, exact Kubernetes QoS classification,
  Linux oom_score_adj calculation, and binary/decimal quantity parsing.
- Kube-scheduler filter/score simulation (GPU bin-packing vs spreading,
  taints/tolerations, topology spread), control-plane & GitOps reconciliation
  timing, cold-start/probe-loop analysis, and K8s adoption break-even economics.
"""

from .linter import (
    LintFinding,
    LintReport,
    QoSClass,
    classify_qos,
    compute_oom_score_adj,
    lint_manifests,
    lint_yaml,
    parse_cpu_millicores,
    parse_memory_bytes,
)
from .manifests import (
    InferenceWorkloadSpec,
    OverlayDiff,
    apply_kustomize_overlay,
    build_airgap_aldermoor_overlay,
    build_gateway_bundle,
    build_inference_bundle,
    build_kind_dev_overlay,
    build_lws_manifest,
    build_saffron_prod_overlay,
    diff_manifest_bundles,
    dump_yaml_bundle,
    load_yaml_bundle,
)
from .scheduler import (
    AdoptionBreakevenResult,
    ClusterNode,
    ColdStartBreakdown,
    GitOpsDriftRun,
    PodSpecSim,
    SchedulingReport,
    compute_cold_start_timeline,
    compute_k8s_adoption_breakeven,
    simulate_gitops_reconciliation,
    simulate_probe_crashloop,
    simulate_scheduling,
)

__all__ = [
    "AdoptionBreakevenResult",
    "ClusterNode",
    "ColdStartBreakdown",
    "GitOpsDriftRun",
    "InferenceWorkloadSpec",
    "LintFinding",
    "LintReport",
    "OverlayDiff",
    "PodSpecSim",
    "QoSClass",
    "SchedulingReport",
    "apply_kustomize_overlay",
    "build_airgap_aldermoor_overlay",
    "build_gateway_bundle",
    "build_inference_bundle",
    "build_kind_dev_overlay",
    "build_lws_manifest",
    "build_saffron_prod_overlay",
    "classify_qos",
    "compute_cold_start_timeline",
    "compute_k8s_adoption_breakeven",
    "compute_oom_score_adj",
    "diff_manifest_bundles",
    "dump_yaml_bundle",
    "lint_manifests",
    "lint_yaml",
    "load_yaml_bundle",
    "parse_cpu_millicores",
    "parse_memory_bytes",
    "simulate_gitops_reconciliation",
    "simulate_probe_crashloop",
    "simulate_scheduling",
]
