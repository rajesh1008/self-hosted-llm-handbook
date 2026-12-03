"""Framework 12 Canary Launch Gate Verifier and Production K8s / OpenTofu / GAIE Manifest Generator.

Provides automated progressive rollout gating (0% shadow -> 5% -> 25% -> 50% -> 100%)
with deterministic rollback decisions and syntactically valid Kubernetes/OpenTofu blueprints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class CanaryGateThresholds:
    """Framework 12 non-negotiable launch gate thresholds."""

    max_p95_ttft_ms: float = 1_200.0
    max_p95_itl_ms: float = 45.0
    max_error_rate_pct: float = 0.50
    min_accuracy_delta_pp: float = -0.50
    max_residency_violations: int = 0
    require_pss_and_isolation_pass: bool = True


@dataclass(frozen=True)
class CanaryStageMetrics:
    """Observed telemetry for one progressive rollout stage."""

    stage_name: str
    traffic_weight_pct: int
    soak_hours: float
    p95_ttft_ms: float
    p95_itl_ms: float
    error_rate_pct: float
    accuracy_delta_pp: float
    residency_violations: int
    pss_and_isolation_passed: bool


@dataclass(frozen=True)
class CanaryStageDecision:
    """Gate evaluation verdict for one rollout stage."""

    stage_name: str
    traffic_weight_pct: int
    passed: bool
    action: str  # "PROMOTE" | "COMPLETE_LAUNCH" | "ROLLBACK_IMMEDIATE"
    failed_invariants: Tuple[str, ...]


@dataclass(frozen=True)
class CanaryRolloutReport:
    """End-to-end Framework 12 progressive launch report."""

    release_id: str
    business_unit: str
    final_status: str  # "LAUNCHED_100PCT" | "ROLLED_BACK"
    halted_at_stage: str
    stages: Tuple[CanaryStageDecision, ...]


def evaluate_canary_stage(
    metrics: CanaryStageMetrics,
    thresholds: CanaryGateThresholds = CanaryGateThresholds(),
    is_final_stage: bool = False,
) -> CanaryStageDecision:
    """Evaluate a single canary stage against all six Framework 12 invariants."""
    failures: List[str] = []
    if metrics.p95_ttft_ms > thresholds.max_p95_ttft_ms:
        failures.append(
            f"p95_ttft_ms={metrics.p95_ttft_ms:.1f} > {thresholds.max_p95_ttft_ms:.1f}"
        )
    if metrics.p95_itl_ms > thresholds.max_p95_itl_ms:
        failures.append(
            f"p95_itl_ms={metrics.p95_itl_ms:.1f} > {thresholds.max_p95_itl_ms:.1f}"
        )
    if metrics.error_rate_pct > thresholds.max_error_rate_pct:
        failures.append(
            f"error_rate_pct={metrics.error_rate_pct:.2f}% > {thresholds.max_error_rate_pct:.2f}%"
        )
    if metrics.accuracy_delta_pp < thresholds.min_accuracy_delta_pp:
        failures.append(
            f"accuracy_delta_pp={metrics.accuracy_delta_pp:.2f} < {thresholds.min_accuracy_delta_pp:.2f}"
        )
    if metrics.residency_violations > thresholds.max_residency_violations:
        failures.append(
            f"residency_violations={metrics.residency_violations} > {thresholds.max_residency_violations}"
        )
    if thresholds.require_pss_and_isolation_pass and not metrics.pss_and_isolation_passed:
        failures.append("pss_and_isolation_audit=FAILED")

    passed = len(failures) == 0
    if not passed:
        action = "ROLLBACK_IMMEDIATE"
    elif is_final_stage:
        action = "COMPLETE_LAUNCH"
    else:
        action = "PROMOTE"

    return CanaryStageDecision(
        stage_name=metrics.stage_name,
        traffic_weight_pct=metrics.traffic_weight_pct,
        passed=passed,
        action=action,
        failed_invariants=tuple(failures),
    )


def run_canary_rollout(
    release_id: str,
    business_unit: str,
    stage_sequence: Sequence[CanaryStageMetrics],
    thresholds: CanaryGateThresholds = CanaryGateThresholds(),
) -> CanaryRolloutReport:
    """Execute sequential Framework 12 canary gates, halting on first failed invariant."""
    if not stage_sequence:
        raise ValueError("stage_sequence must not be empty")

    decisions: List[CanaryStageDecision] = []
    for idx, stage in enumerate(stage_sequence):
        is_final = idx == len(stage_sequence) - 1
        decision = evaluate_canary_stage(stage, thresholds=thresholds, is_final_stage=is_final)
        decisions.append(decision)
        if not decision.passed:
            return CanaryRolloutReport(
                release_id=release_id,
                business_unit=business_unit,
                final_status="ROLLED_BACK",
                halted_at_stage=stage.stage_name,
                stages=tuple(decisions),
            )

    return CanaryRolloutReport(
        release_id=release_id,
        business_unit=business_unit,
        final_status="LAUNCHED_100PCT",
        halted_at_stage="",
        stages=tuple(decisions),
    )


# ---------------------------------------------------------------------------
# Production Blueprint Manifest Generators (OpenTofu, DRA, GAIE, PSS, OTel)
# ---------------------------------------------------------------------------

def generate_opentofu_gpu_pool_hcl(
    cluster_name: str = "saffron-ai-in-prod",
    region: str = "ap-south-1",
    gpu_node_count: int = 2,
    gpu_instance_type: str = "p5e.4xlarge-h100-4x",
) -> str:
    """Generate a minimal, reproducible OpenTofu HCL block for a tainted GPU node pool."""
    return f'''# OpenTofu 1.9+ — Ref Arch 9/15 GPU Node Pool (Synthetic Saffron Ledger Blueprint)
resource "k8s_node_pool" "{cluster_name}_gpu_h100" {{
  cluster_name  = "{cluster_name}"
  region        = "{region}"
  instance_type = "{gpu_instance_type}"
  desired_nodes = {gpu_node_count}
  min_nodes     = {gpu_node_count}
  max_nodes     = {gpu_node_count + 2}

  node_labels = {{
    "saffron.ai/pool"        = "h100-fp8-serving"
    "saffron.ai/residency"   = "IN-CONFIDENTIAL"
    "nvidia.com/mig.config"  = "all-disabled"
  }}

  taint {{
    key    = "nvidia.com/gpu"
    value  = "present"
    effect = "NoSchedule"
  }}

  nvme_local_cache_gib = 3840
  rdma_fabric_enabled  = true
}}
'''


def generate_dra_mig_claim_yaml(
    namespace: str = "ai-inference",
    claim_name: str = "guardrail-mig-1g10gb",
    mig_profile: str = "1g.10gb",
) -> str:
    """Generate Kubernetes Dynamic Resource Allocation (DRA) DeviceClass & ResourceClaimTemplate."""
    return f'''apiVersion: resource.k8s.io/v1beta1
kind: DeviceClass
metadata:
  name: nvidia-h100-mig-{mig_profile.replace(".", "-")}
spec:
  selectors:
    - cel:
        expression: 'device.driver == "gpu.nvidia.com" && device.attributes["gpu.nvidia.com"].migProfile == "{mig_profile}"'
---
apiVersion: resource.k8s.io/v1beta1
kind: ResourceClaimTemplate
metadata:
  name: {claim_name}
  namespace: {namespace}
spec:
  spec:
    devices:
      requests:
        - name: mig-slice
          deviceClassName: nvidia-h100-mig-{mig_profile.replace(".", "-")}
          count: 1
'''


def generate_gaie_inference_pool_yaml(
    namespace: str = "ai-inference",
    pool_name: str = "saffron-rag-32b-pool",
    model_name: str = "saffron/rag-32b-fp8",
    criticality: str = "Standard",
) -> str:
    """Generate Gateway API Inference Extension (GAIE) InferencePool & InferenceModel YAML."""
    return f'''apiVersion: inference.networking.x-k8s.io/v1alpha2
kind: InferencePool
metadata:
  name: {pool_name}
  namespace: {namespace}
spec:
  targetPortNumber: 8000
  selector:
    app.kubernetes.io/name: vllm-rag-32b
    saffron.ai/residency: IN-INTERNAL
  extensionRef:
    name: {pool_name}-epp
    portNumber: 9002
    failureMode: FailClose
---
apiVersion: inference.networking.x-k8s.io/v1alpha2
kind: InferenceModel
metadata:
  name: {pool_name}-model
  namespace: {namespace}
spec:
  modelName: {model_name}
  criticality: {criticality}
  poolRef:
    name: {pool_name}
  targetModels:
    - name: {model_name}-stable
      weight: 95
    - name: {model_name}-canary
      weight: 5
'''


def generate_tenant_pss_isolation_yaml(
    tenant_namespace: str = "bu-tax-ops",
    residency_class: str = "IN-CONFIDENTIAL",
) -> str:
    """Generate PSS Restricted Namespace + Default-Deny NetworkPolicy for multi-tenant isolation."""
    return f'''apiVersion: v1
kind: Namespace
metadata:
  name: {tenant_namespace}
  labels:
    pod-security.kubernetes.io/enforce: restricted
    pod-security.kubernetes.io/enforce-version: latest
    pod-security.kubernetes.io/audit: restricted
    pod-security.kubernetes.io/warn: restricted
    saffron.ai/tenant: {tenant_namespace}
    saffron.ai/residency: {residency_class}
---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: default-deny-all-egress-ingress
  namespace: {tenant_namespace}
spec:
  podSelector: {{}}
  policyTypes:
    - Ingress
    - Egress
  egress:
    - to:
        - namespaceSelector:
            matchLabels:
              kubernetes.io/metadata.name: ai-gateway
      ports:
        - protocol: TCP
          port: 8443
    - to:
        - namespaceSelector:
            matchLabels:
              kubernetes.io/metadata.name: kube-system
      ports:
        - protocol: UDP
          port: 53
'''


def generate_observability_alerts_yaml() -> str:
    """Generate Prometheus/DCGM + OTel GenAI golden-signal alert rules."""
    return '''apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: saffron-llm-golden-signals
  namespace: ai-observability
spec:
  groups:
    - name: inference.slo.rules
      interval: 30s
      rules:
        - alert: InferenceCriticalTtftBurn
          expr: histogram_quantile(0.95, sum(rate(gen_ai_server_time_to_first_token_bucket{criticality="Critical"}[5m])) by (le, model_pool)) > 1.2
          for: 5m
          labels:
            severity: page
        - alert: VllmKvCacheSaturation
          expr: avg by (model_pool) (vllm:gpu_cache_usage_perc) > 0.88
          for: 3m
          labels:
            severity: warning
        - alert: DcgmXidHardwareFault
          expr: increase(DCGM_FI_DEV_XID_ERRORS[5m]) > 0
          for: 1m
          labels:
            severity: page
        - alert: ResidencyPolicyViolationBlocked
          expr: increase(saffron_gateway_residency_blocked_total[5m]) > 0
          for: 1m
          labels:
            severity: security_page
'''


def generate_production_launch_bundle() -> Dict[str, str]:
    """Return the complete bundle of verified starter manifests for Lab R."""
    return {
        "opentofu_gpu_pool.tf": generate_opentofu_gpu_pool_hcl(),
        "dra_mig_guardrail.yaml": generate_dra_mig_claim_yaml(),
        "gaie_inference_pool.yaml": generate_gaie_inference_pool_yaml(),
        "tenant_pss_isolation.yaml": generate_tenant_pss_isolation_yaml(),
        "observability_alerts.yaml": generate_observability_alerts_yaml(),
    }
