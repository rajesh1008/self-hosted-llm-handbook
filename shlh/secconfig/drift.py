"""Continuous GitOps desired-state vs live-cluster configuration drift detector.

Normalises benign volatile Kubernetes metadata fields while computing immutable SHA-256
manifest digests, classifying security regressions, computing Mean Time to Drift Detection
(MTTD) across polling vs watch/admission architectures, and scoring compliance.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple


VOLATILE_METADATA_KEYS = frozenset(
    {
        "resourceVersion",
        "uid",
        "creationTimestamp",
        "generation",
        "managedFields",
        "selfLink",
    }
)

CRITICAL_SECURITY_PATH_MARKERS = (
    "securityContext",
    "privileged",
    "allowPrivilegeEscalation",
    "runAsNonRoot",
    "runAsUser",
    "readOnlyRootFilesystem",
    "capabilities",
    "seccompProfile",
    "hostNetwork",
    "hostPID",
    "hostIPC",
    "hostPath",
    "NetworkPolicy",
    "automountServiceAccountToken",
    "policyTypes",
    "egress",
)

HIGH_SECURITY_PATH_MARKERS = (
    ".image",
    ".env",
    "volumeMounts",
    "volumes",
    "args",
    "command",
    "rules",
    "subjects",
)


def normalise_manifest(resource: Dict[str, Any]) -> Dict[str, Any]:
    """Strip volatile Kubernetes runtime status/metadata fields to obtain canonical desired/live form."""
    out: Dict[str, Any] = {}
    for k, v in resource.items():
        if k == "status":
            continue
        if k == "metadata" and isinstance(v, dict):
            cleaned_meta = {
                mk: mv for mk, mv in v.items() if mk not in VOLATILE_METADATA_KEYS
            }
            out["metadata"] = cleaned_meta
        else:
            out[k] = v
    return out


def manifest_digest(resource: Dict[str, Any]) -> str:
    """Compute immutable SHA-256 digest of a normalised Kubernetes resource."""
    norm = normalise_manifest(resource)
    blob = json.dumps(norm, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def bundle_digest(resources: Sequence[Dict[str, Any]]) -> str:
    """Compute a single deterministic SHA-256 digest over an ordered GitOps manifest bundle."""
    keyed = sorted((resource_key(r), manifest_digest(r)) for r in resources)
    blob = json.dumps(keyed, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def resource_key(resource: Dict[str, Any]) -> str:
    """Return canonical identifier Kind/namespace/name for a Kubernetes manifest."""
    kind = str(resource.get("kind", "Unknown"))
    meta = resource.get("metadata", {})
    ns = str(meta.get("namespace", "_cluster"))
    name = str(meta.get("name", "unnamed"))
    return f"{kind}/{ns}/{name}"


@dataclass(frozen=True)
class FieldDiff:
    """Single leaf-level difference between desired and live configuration."""

    path: str
    desired_value: Any
    live_value: Any


def _diff_recursive(desired: Any, live: Any, path: str, diffs: List[FieldDiff]) -> None:
    if type(desired) is not type(live):
        diffs.append(FieldDiff(path=path or "$", desired_value=desired, live_value=live))
        return

    if isinstance(desired, dict):
        all_keys = sorted(set(desired.keys()) | set(live.keys()))
        for k in all_keys:
            child_path = f"{path}.{k}" if path else k
            if k not in desired:
                diffs.append(FieldDiff(path=child_path, desired_value=None, live_value=live[k]))
            elif k not in live:
                diffs.append(FieldDiff(path=child_path, desired_value=desired[k], live_value=None))
            else:
                _diff_recursive(desired[k], live[k], child_path, diffs)
    elif isinstance(desired, list):
        max_len = max(len(desired), len(live))
        for i in range(max_len):
            child_path = f"{path}[{i}]"
            if i >= len(desired):
                diffs.append(FieldDiff(path=child_path, desired_value=None, live_value=live[i]))
            elif i >= len(live):
                diffs.append(FieldDiff(path=child_path, desired_value=desired[i], live_value=None))
            else:
                _diff_recursive(desired[i], live[i], child_path, diffs)
    else:
        if desired != live:
            diffs.append(FieldDiff(path=path or "$", desired_value=desired, live_value=live))


@dataclass(frozen=True)
class DriftItem:
    """Classified configuration drift detected between GitOps desired state and live cluster."""

    resource_id: str
    drift_type: str  # "ADDED_UNMANAGED", "DELETED_REQUIRED", "SECURITY_REGRESSION", "IMAGE_MUTATION", "CONFIG_MODIFIED"
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "LOW"
    remediation_action: str  # "QUARANTINE_AND_PAGE", "AUTO_RECONCILE", "BLOCK_PROMOTION"
    desired_digest: Optional[str]
    live_digest: Optional[str]
    field_diffs: Tuple[FieldDiff, ...]


@dataclass(frozen=True)
class DriftReport:
    """Full GitOps desired-vs-live drift comparison report."""

    desired_bundle_digest: str
    live_bundle_digest: str
    total_desired: int
    total_live: int
    in_sync_count: int
    drifted_count: int
    critical_drifts: int
    high_drifts: int
    drift_free_pct: float
    compliance_score: int  # 0..100
    items: Tuple[DriftItem, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "desired_bundle_digest": self.desired_bundle_digest,
            "live_bundle_digest": self.live_bundle_digest,
            "total_desired": self.total_desired,
            "total_live": self.total_live,
            "in_sync_count": self.in_sync_count,
            "drifted_count": self.drifted_count,
            "critical_drifts": self.critical_drifts,
            "high_drifts": self.high_drifts,
            "drift_free_pct": round(self.drift_free_pct, 2),
            "compliance_score": self.compliance_score,
            "drifted_resources": [
                {
                    "resource_id": item.resource_id,
                    "drift_type": item.drift_type,
                    "severity": item.severity,
                    "remediation_action": item.remediation_action,
                    "diff_count": len(item.field_diffs),
                }
                for item in self.items
            ],
        }


def _classify_field_diffs(resource_id: str, diffs: Sequence[FieldDiff]) -> Tuple[str, str, str]:
    paths = [d.path for d in diffs]
    if any(any(m in p for m in CRITICAL_SECURITY_PATH_MARKERS) for p in paths) or resource_id.startswith(
        "NetworkPolicy/"
    ):
        return ("SECURITY_REGRESSION", "CRITICAL", "QUARANTINE_AND_PAGE")
    if any(p.endswith(".image") or ".image" in p for p in paths):
        return ("IMAGE_MUTATION", "HIGH", "QUARANTINE_AND_PAGE")
    if any(any(m in p for m in HIGH_SECURITY_PATH_MARKERS) for p in paths):
        return ("CONFIG_MODIFIED", "HIGH", "AUTO_RECONCILE")
    return ("CONFIG_MODIFIED", "MEDIUM", "AUTO_RECONCILE")


def detect_cluster_drift(
    desired_resources: Sequence[Dict[str, Any]],
    live_resources: Sequence[Dict[str, Any]],
) -> DriftReport:
    """Compare GitOps desired-state manifests against live Kubernetes cluster resources."""
    desired_map = {resource_key(r): r for r in desired_resources}
    live_map = {resource_key(r): r for r in live_resources}

    items: List[DriftItem] = []
    in_sync = 0

    for key in sorted(set(desired_map.keys()) | set(live_map.keys())):
        if key in desired_map and key not in live_map:
            sev = "CRITICAL" if key.startswith(("NetworkPolicy/", "ValidatingAdmissionPolicy/")) else "HIGH"
            items.append(
                DriftItem(
                    resource_id=key,
                    drift_type="DELETED_REQUIRED",
                    severity=sev,
                    remediation_action="QUARANTINE_AND_PAGE" if sev == "CRITICAL" else "AUTO_RECONCILE",
                    desired_digest=manifest_digest(desired_map[key]),
                    live_digest=None,
                    field_diffs=(),
                )
            )
            continue

        if key not in desired_map and key in live_map:
            items.append(
                DriftItem(
                    resource_id=key,
                    drift_type="ADDED_UNMANAGED",
                    severity="HIGH",
                    remediation_action="QUARANTINE_AND_PAGE",
                    desired_digest=None,
                    live_digest=manifest_digest(live_map[key]),
                    field_diffs=(),
                )
            )
            continue

        d_norm = normalise_manifest(desired_map[key])
        l_norm = normalise_manifest(live_map[key])
        d_dig = manifest_digest(d_norm)
        l_dig = manifest_digest(l_norm)

        if d_dig == l_dig:
            in_sync += 1
            continue

        diffs: List[FieldDiff] = []
        _diff_recursive(d_norm, l_norm, "", diffs)
        drift_type, severity, action = _classify_field_diffs(key, diffs)
        items.append(
            DriftItem(
                resource_id=key,
                drift_type=drift_type,
                severity=severity,
                remediation_action=action,
                desired_digest=d_dig,
                live_digest=l_dig,
                field_diffs=tuple(diffs),
            )
        )

    union_count = len(set(desired_map.keys()) | set(live_map.keys()))
    drift_free_pct = (100.0 * in_sync / union_count) if union_count > 0 else 100.0

    penalties = {"CRITICAL": 30, "HIGH": 15, "MEDIUM": 8, "LOW": 3}
    total_penalty = sum(penalties[item.severity] for item in items)
    compliance_score = max(0, 100 - total_penalty)

    return DriftReport(
        desired_bundle_digest=bundle_digest(desired_resources),
        live_bundle_digest=bundle_digest(live_resources),
        total_desired=len(desired_resources),
        total_live=len(live_resources),
        in_sync_count=in_sync,
        drifted_count=len(items),
        critical_drifts=sum(1 for i in items if i.severity == "CRITICAL"),
        high_drifts=sum(1 for i in items if i.severity == "HIGH"),
        drift_free_pct=drift_free_pct,
        compliance_score=compliance_score,
        items=tuple(items),
    )


@dataclass(frozen=True)
class DriftDetectionLatency:
    """Analytical Mean Time to Drift Detection (MTTD) and expected exposed calls."""

    mode: str
    poll_interval_seconds: float
    watch_dispatch_seconds: float
    expected_mttd_seconds: float
    worst_case_detection_seconds: float
    requests_per_second: float
    expected_exposed_requests: float


def compute_drift_mttd(
    mode: str,
    poll_interval_seconds: float,
    requests_per_second: float,
    watch_dispatch_seconds: float = 2.0,
) -> DriftDetectionLatency:
    """Compare periodic GitOps polling vs event-driven API watch / admission blocking.

    - Periodic polling at interval T_poll: E[MTTD] = T_poll / 2, worst case = T_poll.
    - Informer/watch reconciliation: E[MTTD] = watch_dispatch_seconds.
    - ValidatingAdmissionPolicy (preventive): E[MTTD] = 0.0 (drift blocked before etcd commit).
    """
    if requests_per_second < 0:
        raise ValueError("requests_per_second must be >= 0")

    if mode == "admission-block":
        mttd = 0.0
        worst = 0.0
    elif mode == "watch-reconcile":
        if watch_dispatch_seconds < 0:
            raise ValueError("watch_dispatch_seconds must be >= 0")
        mttd = watch_dispatch_seconds
        worst = watch_dispatch_seconds * 2.0
    elif mode == "gitops-poll":
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be > 0")
        mttd = poll_interval_seconds / 2.0
        worst = poll_interval_seconds
    else:
        raise ValueError(f"Unsupported detection mode: {mode}")

    return DriftDetectionLatency(
        mode=mode,
        poll_interval_seconds=poll_interval_seconds,
        watch_dispatch_seconds=watch_dispatch_seconds,
        expected_mttd_seconds=mttd,
        worst_case_detection_seconds=worst,
        requests_per_second=requests_per_second,
        expected_exposed_requests=mttd * requests_per_second,
    )
