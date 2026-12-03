"""Internal Mirror Completeness, Capacity Sizing, and Offline CVE-Staleness Auditor.

Covers the four mandatory internal mirror tiers for air-gapped self-hosted LLM clusters:
  1. Private OCI Registry (Harbor / Zot)
  2. Internal Model Weight & Tokeniser Mirror (Hugging Face layout / S3 / NFS)
  3. Python Wheelhouse & OS Package Mirrors (uv --offline / devpi / apt / rpm)
  4. Offline CVE & Advisory Feeds (Trivy / Grype / NVD / OSV)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

from shlh.airgap.netpol import BYTES_PER_GB, BYTES_PER_GIB


@dataclass(frozen=True)
class MirrorInventory:
    """Snapshot of artefacts currently present across the four internal mirrors."""

    oci_digests: frozenset[str]
    model_files: frozenset[str]  # format: "<repo>@<rev>:<filename>"
    python_wheels: frozenset[str]  # format: "<pkg>==<ver>:<platform_tag>"
    os_packages: frozenset[str]  # format: "<pkg>==<ver>"
    cve_db_age_days: float


@dataclass(frozen=True)
class DeploymentBOM:
    """Complete closure of artefacts required to deploy an inference workload offline."""

    workload_name: str
    required_oci_digests: frozenset[str]
    required_model_files: frozenset[str]
    required_python_wheels: frozenset[str]
    required_os_packages: frozenset[str]
    max_cve_db_age_days: float = 14.0


@dataclass(frozen=True)
class MirrorCompletenessReport:
    """Completeness audit comparing a workload BOM against internal mirrors."""

    workload_name: str
    total_required: int
    total_present: int
    completeness_pct: float
    missing_oci: tuple[str, ...]
    missing_model_files: tuple[str, ...]
    missing_python_wheels: tuple[str, ...]
    missing_os_packages: tuple[str, ...]
    cve_db_age_days: float
    cve_db_fresh: bool
    ready_for_offline_boot: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_name": self.workload_name,
            "total_required": self.total_required,
            "total_present": self.total_present,
            "completeness_pct": self.completeness_pct,
            "missing_oci": list(self.missing_oci),
            "missing_model_files": list(self.missing_model_files),
            "missing_python_wheels": list(self.missing_python_wheels),
            "missing_os_packages": list(self.missing_os_packages),
            "cve_db_age_days": self.cve_db_age_days,
            "cve_db_fresh": self.cve_db_fresh,
            "ready_for_offline_boot": self.ready_for_offline_boot,
        }


def audit_mirror_completeness(
    bom: DeploymentBOM,
    inventory: MirrorInventory,
) -> MirrorCompletenessReport:
    """Audit whether every transitive artefact in a workload BOM is mirrored locally."""
    miss_oci = tuple(sorted(bom.required_oci_digests - inventory.oci_digests))
    miss_model = tuple(sorted(bom.required_model_files - inventory.model_files))
    miss_wheels = tuple(sorted(bom.required_python_wheels - inventory.python_wheels))
    miss_os = tuple(sorted(bom.required_os_packages - inventory.os_packages))

    total_req = (
        len(bom.required_oci_digests)
        + len(bom.required_model_files)
        + len(bom.required_python_wheels)
        + len(bom.required_os_packages)
    )
    total_miss = len(miss_oci) + len(miss_model) + len(miss_wheels) + len(miss_os)
    total_present = total_req - total_miss
    pct = 100.0 if total_req == 0 else round(100.0 * total_present / total_req, 2)
    cve_fresh = inventory.cve_db_age_days <= bom.max_cve_db_age_days

    ready = (total_miss == 0) and cve_fresh
    return MirrorCompletenessReport(
        workload_name=bom.workload_name,
        total_required=total_req,
        total_present=total_present,
        completeness_pct=pct,
        missing_oci=miss_oci,
        missing_model_files=miss_model,
        missing_python_wheels=miss_wheels,
        missing_os_packages=miss_os,
        cve_db_age_days=inventory.cve_db_age_days,
        cve_db_fresh=cve_fresh,
        ready_for_offline_boot=ready,
    )


def size_internal_mirrors(
    active_model_weights_gib: float,
    rollback_generations: int = 2,
    quarantine_copy_factor: float = 1.0,
    oci_raw_images_gib: float = 85.0,
    oci_layer_dedup_factor: float = 0.55,
    wheelhouse_and_os_gib: float = 64.0,
    cve_and_audit_logs_gib: float = 24.0,
    filesystem_headroom_fraction: float = 0.25,
) -> dict[str, float]:
    """Calculate total storage required for internal mirrors in both GiB/TiB and GB/TB.

    Separates binary GiB (2^30 B) from decimal GB (10^9 B):
        S_models_gib = active_model_weights_gib * (1 + rollback_generations + quarantine_copy_factor)
        S_oci_gib = oci_raw_images_gib * oci_layer_dedup_factor
        S_raw_gib = S_models_gib + S_oci_gib + wheelhouse_and_os_gib + cve_and_audit_logs_gib
        S_provisioned_gib = S_raw_gib / (1 - filesystem_headroom_fraction)
    """
    if active_model_weights_gib <= 0:
        raise ValueError("active_model_weights_gib must be positive")
    if rollback_generations < 0:
        raise ValueError("rollback_generations must be >= 0")
    if not (0.0 < oci_layer_dedup_factor <= 1.0):
        raise ValueError("oci_layer_dedup_factor must be in (0, 1]")
    if not (0.0 <= filesystem_headroom_fraction < 0.8):
        raise ValueError("filesystem_headroom_fraction must be in [0, 0.8)")

    models_gib = active_model_weights_gib * (1.0 + rollback_generations + quarantine_copy_factor)
    oci_gib = oci_raw_images_gib * oci_layer_dedup_factor
    raw_gib = models_gib + oci_gib + wheelhouse_and_os_gib + cve_and_audit_logs_gib
    provisioned_gib = raw_gib / (1.0 - filesystem_headroom_fraction)

    gib_to_gb = BYTES_PER_GIB / BYTES_PER_GB  # 1.073741824

    return {
        "models_total_gib": round(models_gib, 2),
        "oci_dedup_gib": round(oci_gib, 2),
        "wheelhouse_and_os_gib": round(wheelhouse_and_os_gib, 2),
        "cve_and_audit_logs_gib": round(cve_and_audit_logs_gib, 2),
        "raw_data_gib": round(raw_gib, 2),
        "provisioned_gib": round(provisioned_gib, 2),
        "provisioned_tib": round(provisioned_gib / 1024.0, 3),
        "provisioned_gb": round(provisioned_gib * gib_to_gb, 2),
        "provisioned_tb": round((provisioned_gib * gib_to_gb) / 1000.0, 3),
    }


@dataclass(frozen=True)
class CveStalenessPoint:
    """Analytical risk and labour cost for a given air-gap CVE sync cadence."""

    sync_interval_days: int
    mean_exposure_days: float
    prob_at_least_one_undetected_crit: float
    expected_undetected_crits_per_window: float
    transfers_per_year: float
    annual_custodian_hours: float
    annual_custodian_cost_usd: float


def evaluate_cve_staleness(
    sync_intervals_days: Sequence[int] = (7, 14, 30, 60, 90),
    critical_cve_rate_per_day: float = 0.03,
    scan_delay_days: float = 0.5,
    patch_rollout_days: float = 1.5,
    custodian_hours_per_transfer: float = 3.5,
    loaded_hourly_rate_usd: float = 95.0,
) -> list[dict[str, Any]]:
    """Evaluate offline CVE exposure window, Poisson risk, and custodian labour cost.

    For periodic air-gap feed refresh interval Delta_T (days):
      - Mean exposure window before a newly published CVE is patched inside the air gap:
            E[W_exp] = Delta_T / 2 + T_scan + T_patch
      - Under Poisson arrival rate lambda_crit (Critical CVEs/day affecting the LLM/CUDA/OS stack):
            P(>= 1 undetected Critical CVE in window) = 1 - exp(-lambda_crit * Delta_T)
    """
    if critical_cve_rate_per_day < 0:
        raise ValueError("critical_cve_rate_per_day must be non-negative")
    results: list[dict[str, Any]] = []
    for dt in sync_intervals_days:
        if dt <= 0:
            raise ValueError("sync_interval_days must be positive")
        mean_exp = (dt / 2.0) + scan_delay_days + patch_rollout_days
        lam_dt = critical_cve_rate_per_day * dt
        prob_undetected = 1.0 - math.exp(-lam_dt)
        transfers_yr = 365.0 / dt
        # Two custodians participate in each air-gap ceremony
        annual_hours = transfers_yr * custodian_hours_per_transfer * 2.0
        annual_cost = annual_hours * loaded_hourly_rate_usd
        pt = CveStalenessPoint(
            sync_interval_days=dt,
            mean_exposure_days=round(mean_exp, 2),
            prob_at_least_one_undetected_crit=round(prob_undetected, 4),
            expected_undetected_crits_per_window=round(lam_dt, 4),
            transfers_per_year=round(transfers_yr, 2),
            annual_custodian_hours=round(annual_hours, 1),
            annual_custodian_cost_usd=round(annual_cost, 2),
        )
        results.append(asdict(pt))
    return results
