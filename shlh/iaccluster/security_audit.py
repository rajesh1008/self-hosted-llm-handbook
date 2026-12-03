"""Immutable-image drift modelling, TLS/mTLS certificate rotation analysis, and
secrets/cluster security readiness auditor (Mandatory Expansion E5.13).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Dict, List


@dataclass(frozen=True)
class DriftSimulation:
    """Analytical configuration-drift risk model for mutable vs immutable GPU fleets."""

    fleet_nodes: int
    daily_manual_touch_rate: float      # lambda: expected ad-hoc SSH/package edits per node-day
    horizon_days: int
    prob_zero_drift_fleet: float        # P(0 drifted nodes across fleet) = exp(-N * lambda * T)
    expected_drifted_nodes: float       # N * (1 - exp(-lambda * T))
    expected_drifted_fraction: float    # 1 - exp(-lambda * T)
    mutable_node_mttr_min: float        # cold OS + NVIDIA driver + CUDA + kubeadm convergence
    immutable_node_mttr_min: float      # pre-baked golden image / Talos PXE boot + join
    mttr_speedup_ratio: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CertRotationAnalysis:
    """Safety margin and key-compromise exposure analysis for internal mTLS certificates."""

    scheme_name: str
    cert_ttl_hours: float
    renew_before_fraction: float        # fraction of TTL elapsed when renewal starts (e.g. 0.667)
    ca_outage_hours: float              # assumed control-plane / CA downtime window
    renewal_window_hours: float         # (1 - renew_before_fraction) * cert_ttl_hours
    safety_margin_hours: float          # renewal_window_hours - ca_outage_hours
    survives_outage: bool
    max_compromise_exposure_hours: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SecretsControlState:
    """Boolean/scalar posture of the 8 core E5.13 security and immutability controls."""

    etcd_kms_envelope_encryption: bool
    external_secrets_operator: bool      # ESO/Vault-agent syncing secrets, zero static K8s Secrets in Git
    short_lived_workload_identity: bool  # IRSA / Pod Identity / GKE WI / SPIFFE SVIDs
    secret_lease_ttl_hours: float        # dynamic credential TTL (<= 24h recommended; <= 1h ideal)
    zero_secrets_in_git_and_env: bool    # verified by pre-commit + image-layer scan; mounted tmpfs only
    split_horizon_private_dns: bool      # internal inference endpoints resolve only to RFC1918/private IPs
    strict_internal_mtls: bool           # SPIFFE/SPIRE or service-mesh PeerAuthentication STRICT
    immutable_node_os: bool              # Talos / Bottlerocket / Packer golden image with no SSH


@dataclass(frozen=True)
class ReadinessReport:
    cluster_name: str
    score_out_of_100: int
    grade: str
    passed_controls: List[str]
    failed_controls: List[str]
    blocking_gaps: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def simulate_configuration_drift(
    fleet_nodes: int,
    daily_manual_touch_rate: float,
    horizon_days: int,
    mutable_node_mttr_min: float = 38.0,
    immutable_node_mttr_min: float = 4.5,
) -> DriftSimulation:
    """Compute fleet configuration drift probability under a Poisson manual-touch process.

    For N independent nodes, each experiencing ad-hoc mutable changes (SSH hotfixes,
    unpinned apt upgrades, CUDA kernel module rebuilds) at rate lambda per day:
        P(node clean after T days) = exp(-lambda * T)
        P(entire fleet clean)      = exp(-N * lambda * T)
        E[drifted nodes]           = N * (1 - exp(-lambda * T))
    For an immutable fleet (Talos Linux / no SSH / read-only rootfs), lambda = 0.
    """
    if fleet_nodes <= 0:
        raise ValueError("fleet_nodes must be positive")
    if daily_manual_touch_rate < 0:
        raise ValueError("daily_manual_touch_rate must be non-negative")
    if horizon_days < 0:
        raise ValueError("horizon_days must be non-negative")
    if immutable_node_mttr_min <= 0 or mutable_node_mttr_min <= 0:
        raise ValueError("MTTR values must be positive")

    p_node_clean = math.exp(-daily_manual_touch_rate * horizon_days)
    p_fleet_clean = math.exp(-fleet_nodes * daily_manual_touch_rate * horizon_days)
    drifted_frac = 1.0 - p_node_clean
    drifted_nodes = fleet_nodes * drifted_frac

    return DriftSimulation(
        fleet_nodes=fleet_nodes,
        daily_manual_touch_rate=daily_manual_touch_rate,
        horizon_days=horizon_days,
        prob_zero_drift_fleet=round(p_fleet_clean, 6),
        expected_drifted_nodes=round(drifted_nodes, 3),
        expected_drifted_fraction=round(drifted_frac, 6),
        mutable_node_mttr_min=mutable_node_mttr_min,
        immutable_node_mttr_min=immutable_node_mttr_min,
        mttr_speedup_ratio=round(mutable_node_mttr_min / immutable_node_mttr_min, 2),
    )


def analyse_cert_rotation(
    scheme_name: str,
    cert_ttl_hours: float,
    renew_before_fraction: float,
    ca_outage_hours: float,
) -> CertRotationAnalysis:
    """Evaluate mTLS certificate renewal safety margin vs CA outage duration.

    Renewal starts once `renew_before_fraction` of `cert_ttl_hours` has elapsed, leaving
    a renewal window W_renew = (1 - renew_before_fraction) * cert_ttl_hours.
    If the issuing CA or SPIRE server is unavailable for `ca_outage_hours` > W_renew,
    certificates expire before rotation and internal mTLS handshakes fail closed.
    """
    if cert_ttl_hours <= 0:
        raise ValueError("cert_ttl_hours must be positive")
    if not (0.0 < renew_before_fraction < 1.0):
        raise ValueError("renew_before_fraction must be in (0, 1)")
    if ca_outage_hours < 0:
        raise ValueError("ca_outage_hours must be non-negative")

    renewal_window = (1.0 - renew_before_fraction) * cert_ttl_hours
    margin = renewal_window - ca_outage_hours

    return CertRotationAnalysis(
        scheme_name=scheme_name,
        cert_ttl_hours=cert_ttl_hours,
        renew_before_fraction=renew_before_fraction,
        ca_outage_hours=ca_outage_hours,
        renewal_window_hours=round(renewal_window, 3),
        safety_margin_hours=round(margin, 3),
        survives_outage=margin >= 0.0,
        max_compromise_exposure_hours=cert_ttl_hours,
    )


# Control weights summing to 100
CONTROL_WEIGHTS: Dict[str, int] = {
    "etcd_kms_envelope_encryption": 15,
    "external_secrets_operator": 15,
    "short_lived_workload_identity": 15,
    "secret_lease_ttl_bounded": 10,
    "zero_secrets_in_git_and_env": 15,
    "split_horizon_private_dns": 10,
    "strict_internal_mtls": 10,
    "immutable_node_os": 10,
}

BLOCKING_CONTROLS = {
    "etcd_kms_envelope_encryption",
    "zero_secrets_in_git_and_env",
    "strict_internal_mtls",
}


def audit_cluster_readiness(
    cluster_name: str,
    state: SecretsControlState,
    max_allowed_lease_hours: float = 24.0,
) -> ReadinessReport:
    """Score a cluster's E5.13 security, immutability, mTLS, and secrets posture (0-100)."""
    checks: Dict[str, bool] = {
        "etcd_kms_envelope_encryption": state.etcd_kms_envelope_encryption,
        "external_secrets_operator": state.external_secrets_operator,
        "short_lived_workload_identity": state.short_lived_workload_identity,
        "secret_lease_ttl_bounded": 0.0 < state.secret_lease_ttl_hours <= max_allowed_lease_hours,
        "zero_secrets_in_git_and_env": state.zero_secrets_in_git_and_env,
        "split_horizon_private_dns": state.split_horizon_private_dns,
        "strict_internal_mtls": state.strict_internal_mtls,
        "immutable_node_os": state.immutable_node_os,
    }

    score = 0
    passed: List[str] = []
    failed: List[str] = []
    blocking: List[str] = []
    for name, ok in checks.items():
        if ok:
            score += CONTROL_WEIGHTS[name]
            passed.append(name)
        else:
            failed.append(name)
            if name in BLOCKING_CONTROLS:
                blocking.append(name)

    if score >= 90 and not blocking:
        grade = "PRODUCTION_READY"
    elif score >= 70 and not blocking:
        grade = "PILOT_ONLY"
    else:
        grade = "BLOCKED"

    return ReadinessReport(
        cluster_name=cluster_name,
        score_out_of_100=score,
        grade=grade,
        passed_controls=passed,
        failed_controls=failed,
        blocking_gaps=blocking,
    )
