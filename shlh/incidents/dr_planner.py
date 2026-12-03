"""Disaster Recovery engineering: RPO/RTO critical-path DAGs, restore-drill verifier, and Pareto solver.

Explicit unit conventions enforced throughout:
- Binary storage sizes in GiB (1 GiB = 2^30 bytes = 1,073,741,824 bytes).
- Decimal network throughput in Gbps (1 Gbps = 10^9 bits/s) or decimal MB/s (10^6 bytes/s).
- Effective transfer rate converts binary bytes * 8 bits/byte divided by (link_gbps * 1e9 * protocol_efficiency).
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

BYTES_PER_GIB: int = 1024 ** 3  # 1,073,741,824 bytes (IEC binary gibibyte)
BITS_PER_BYTE: int = 8
INR_PER_USD: float = 90.0  # Case ledger planning rate (synthetic)


@dataclass(frozen=True)
class StatefulComponent:
    """One stateful tier in a self-hosted LLM estate with RPO/RTO physics parameters."""

    component_id: str
    name: str
    size_gib: float  # binary GiB to transfer/restore on cold disaster
    rpo_target_min: float
    rto_target_min: float
    snapshot_interval_min: float
    replication_lag_min: float
    is_sync_replicated: bool
    infra_provision_min: float
    link_gbps: float  # decimal Gbps (1e9 bits/s)
    protocol_efficiency: float  # e.g., 0.85 for TLS + S3/TCP overhead
    verify_and_decrypt_min: float
    warmup_min: float  # e.g., NVMe->HBM load + CUDA graph capture + smoke test
    dependencies: Tuple[str, ...] = ()
    worm_object_lock_mode: str = "COMPLIANCE"
    kms_independent_dr_key: bool = True


@dataclass(frozen=True)
class ComponentRecoveryMetrics:
    """Derived RPO and RTO breakdown for a single stateful component."""

    component_id: str
    name: str
    size_gib: float
    size_decimal_gb: float
    effective_throughput_mbps_bytes: float  # decimal MB/s
    transfer_time_min: float
    achieved_rpo_min: float
    achieved_rto_min: float
    rpo_target_min: float
    rto_target_min: float
    rpo_pass: bool
    rto_pass: bool


@dataclass(frozen=True)
class CriticalPathResult:
    """DAG-scheduled system RTO across all stateful components."""

    detect_and_decision_min: float
    component_metrics: Tuple[ComponentRecoveryMetrics, ...]
    earliest_finish_min: Dict[str, float]
    critical_path: Tuple[str, ...]
    system_rto_min: float
    naive_sum_rto_min: float
    naive_max_rto_min: float
    system_rpo_worst_min: float
    all_rpo_pass: bool
    all_rto_pass: bool


@dataclass(frozen=True)
class BackupArtifact:
    """Immutable backup artefact verified during a clean-room restore drill."""

    artifact_id: str
    component_id: str
    payload_bytes: bytes
    expected_sha256: str
    manifest_hmac_hex: str
    worm_mode: str  # COMPLIANCE | GOVERNANCE | NONE
    retention_days: int
    encrypted_with_dr_kms: bool
    osi_licence_pinned: bool = True
    tokenizer_manifest_pinned: bool = True


@dataclass(frozen=True)
class RestoreDrillReport:
    """Cryptographic and timing verification report for an encrypted backup restore drill."""

    organisation: str
    site_pair: str
    air_gapped: bool
    artifacts_checked: int
    artifacts_passed: int
    hash_verified: bool
    hmac_verified: bool
    worm_compliant: bool
    kms_independent: bool
    licence_and_tokenizer_pinned: bool
    simulated_restore_rto_min: float
    rto_sla_min: float
    overall_pass: bool
    findings: Tuple[str, ...]


@dataclass(frozen=True)
class DRTopologySpec:
    """Multi-region failover topology cost and recovery model."""

    topology_id: str
    name: str
    monthly_gpu_cost_usd: float
    monthly_storage_net_cost_usd: float
    monthly_ops_drill_cost_usd: float
    achieved_rpo_min: float
    achieved_rto_min: float
    capacity_exhaustion_risk: str  # HIGH | MEDIUM | LOW | NEGLIGIBLE
    notes: str


@dataclass(frozen=True)
class ParetoPoint:
    """Evaluated DR topology on the Cost vs RTO Pareto curve."""

    topology_id: str
    name: str
    monthly_cost_usd: float
    monthly_cost_inr: float
    annual_steady_cost_usd: float
    achieved_rpo_min: float
    achieved_rto_min: float
    expected_annual_outage_loss_usd: float
    total_risk_adjusted_annual_usd: float
    is_pareto_optimal: bool
    marginal_usd_per_month_per_min_rto_saved: float | None
    capacity_exhaustion_risk: str


def compute_component_rpo_rto(comp: StatefulComponent) -> ComponentRecoveryMetrics:
    """Derive exact RPO and RTO from binary GiB, decimal Gbps, and verification/warmup physics."""
    if comp.size_gib < 0.0:
        raise ValueError(f"{comp.component_id}: size_gib must be non-negative.")
    if comp.link_gbps <= 0.0 or not (0.0 < comp.protocol_efficiency <= 1.0):
        raise ValueError(f"{comp.component_id}: invalid link_gbps or protocol_efficiency.")

    total_bytes = comp.size_gib * BYTES_PER_GIB
    size_decimal_gb = total_bytes / 1e9
    eff_bits_per_s = comp.link_gbps * 1e9 * comp.protocol_efficiency
    eff_bytes_per_s = eff_bits_per_s / BITS_PER_BYTE
    transfer_sec = (total_bytes * BITS_PER_BYTE) / eff_bits_per_s
    transfer_min = transfer_sec / 60.0

    achieved_rpo = (
        comp.replication_lag_min
        if comp.is_sync_replicated
        else (comp.snapshot_interval_min + comp.replication_lag_min)
    )
    achieved_rto = (
        comp.infra_provision_min
        + transfer_min
        + comp.verify_and_decrypt_min
        + comp.warmup_min
    )

    return ComponentRecoveryMetrics(
        component_id=comp.component_id,
        name=comp.name,
        size_gib=round(comp.size_gib, 2),
        size_decimal_gb=round(size_decimal_gb, 2),
        effective_throughput_mbps_bytes=round(eff_bytes_per_s / 1e6, 2),
        transfer_time_min=round(transfer_min, 2),
        achieved_rpo_min=round(achieved_rpo, 2),
        achieved_rto_min=round(achieved_rto, 2),
        rpo_target_min=comp.rpo_target_min,
        rto_target_min=comp.rto_target_min,
        rpo_pass=achieved_rpo <= comp.rpo_target_min,
        rto_pass=achieved_rto <= comp.rto_target_min,
    )


def compute_critical_path_rto(
    components: Sequence[StatefulComponent],
    detect_and_decision_min: float = 5.0,
) -> CriticalPathResult:
    """Compute true parallel DAG critical-path RTO across all stateful LLM components."""
    if detect_and_decision_min < 0.0:
        raise ValueError("detect_and_decision_min must be non-negative.")
    if not components:
        raise ValueError("At least one stateful component is required.")

    by_id: Dict[str, StatefulComponent] = {c.component_id: c for c in components}
    metrics_map: Dict[str, ComponentRecoveryMetrics] = {
        c.component_id: compute_component_rpo_rto(c) for c in components
    }

    # Validate dependencies and run topological longest-path DP
    in_degree: Dict[str, int] = {c.component_id: 0 for c in components}
    children: Dict[str, List[str]] = {c.component_id: [] for c in components}
    for c in components:
        for dep in c.dependencies:
            if dep not in by_id:
                raise ValueError(f"Component '{c.component_id}' depends on unknown '{dep}'.")
            children[dep].append(c.component_id)
            in_degree[c.component_id] += 1

    queue = [cid for cid, deg in in_degree.items() if deg == 0]
    topo_order: List[str] = []
    while queue:
        cid = queue.pop(0)
        topo_order.append(cid)
        for nxt in children[cid]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo_order) != len(components):
        raise ValueError("Stateful component dependency graph contains a cycle.")

    earliest_finish: Dict[str, float] = {}
    predecessor: Dict[str, str | None] = {}
    for cid in topo_order:
        comp = by_id[cid]
        dur = metrics_map[cid].achieved_rto_min
        if not comp.dependencies:
            earliest_start = detect_and_decision_min
            best_dep = None
        else:
            best_dep = max(comp.dependencies, key=lambda d: earliest_finish[d])
            earliest_start = earliest_finish[best_dep]
        earliest_finish[cid] = round(earliest_start + dur, 2)
        predecessor[cid] = best_dep

    sink = max(topo_order, key=lambda cid: earliest_finish[cid])
    path: List[str] = []
    curr: str | None = sink
    while curr is not None:
        path.append(curr)
        curr = predecessor[curr]
    path.reverse()

    ordered_metrics = tuple(metrics_map[c.component_id] for c in components)
    system_rto = earliest_finish[sink]
    naive_sum = round(
        detect_and_decision_min + sum(m.achieved_rto_min for m in ordered_metrics), 2
    )
    naive_max = round(
        detect_and_decision_min + max(m.achieved_rto_min for m in ordered_metrics), 2
    )
    worst_rpo = max(m.achieved_rpo_min for m in ordered_metrics)

    return CriticalPathResult(
        detect_and_decision_min=detect_and_decision_min,
        component_metrics=ordered_metrics,
        earliest_finish_min=earliest_finish,
        critical_path=tuple(path),
        system_rto_min=system_rto,
        naive_sum_rto_min=naive_sum,
        naive_max_rto_min=naive_max,
        system_rpo_worst_min=worst_rpo,
        all_rpo_pass=all(m.rpo_pass for m in ordered_metrics),
        all_rto_pass=all(m.rto_pass for m in ordered_metrics),
    )


def sign_backup_artifact(
    artifact_id: str,
    component_id: str,
    payload_bytes: bytes,
    signing_key: bytes,
    worm_mode: str = "COMPLIANCE",
    retention_days: int = 365,
    encrypted_with_dr_kms: bool = True,
    osi_licence_pinned: bool = True,
    tokenizer_manifest_pinned: bool = True,
) -> BackupArtifact:
    """Create a deterministically hashed and HMAC-signed immutable backup artefact."""
    sha = hashlib.sha256(payload_bytes).hexdigest()
    mac = hmac.new(signing_key, f"{artifact_id}:{component_id}:{sha}".encode("utf-8"), hashlib.sha256).hexdigest()
    return BackupArtifact(
        artifact_id=artifact_id,
        component_id=component_id,
        payload_bytes=payload_bytes,
        expected_sha256=sha,
        manifest_hmac_hex=mac,
        worm_mode=worm_mode,
        retention_days=retention_days,
        encrypted_with_dr_kms=encrypted_with_dr_kms,
        osi_licence_pinned=osi_licence_pinned,
        tokenizer_manifest_pinned=tokenizer_manifest_pinned,
    )


def run_restore_drill(
    organisation: str,
    site_pair: str,
    air_gapped: bool,
    artifacts: Sequence[BackupArtifact],
    signing_key: bytes,
    simulated_restore_rto_min: float,
    rto_sla_min: float,
    min_retention_days: int = 90,
) -> RestoreDrillReport:
    """Execute a Tier T0 cryptographic clean-room backup-and-restore verification drill."""
    if not artifacts:
        raise ValueError("Restore drill requires at least one BackupArtifact.")

    findings: List[str] = []
    passed_count = 0
    all_hash_ok = True
    all_hmac_ok = True
    all_worm_ok = True
    all_kms_ok = True
    all_pin_ok = True

    for art in artifacts:
        art_ok = True
        actual_sha = hashlib.sha256(art.payload_bytes).hexdigest()
        if not hmac.compare_digest(actual_sha, art.expected_sha256):
            all_hash_ok = False
            art_ok = False
            findings.append(f"{art.artifact_id}: SHA-256 digest mismatch (corrupted or tampered backup).")

        expected_mac = hmac.new(
            signing_key,
            f"{art.artifact_id}:{art.component_id}:{actual_sha}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(expected_mac, art.manifest_hmac_hex):
            all_hmac_ok = False
            art_ok = False
            findings.append(f"{art.artifact_id}: HMAC manifest signature verification failed.")

        if art.worm_mode != "COMPLIANCE" or art.retention_days < min_retention_days:
            all_worm_ok = False
            art_ok = False
            findings.append(
                f"{art.artifact_id}: WORM policy non-compliant (mode={art.worm_mode}, "
                f"retention={art.retention_days}d < {min_retention_days}d)."
            )

        if not art.encrypted_with_dr_kms:
            all_kms_ok = False
            art_ok = False
            findings.append(
                f"{art.artifact_id}: FATAL KMS circular dependency — backup encrypted only with "
                "primary-region KMS key (unrecoverable during full primary-region loss)."
            )

        if air_gapped and (not art.osi_licence_pinned or not art.tokenizer_manifest_pinned):
            all_pin_ok = False
            art_ok = False
            findings.append(
                f"{art.artifact_id}: Air-gap governance violation — LICENSE or tokenizer manifest not pinned."
            )

        if art_ok:
            passed_count += 1

    if simulated_restore_rto_min > rto_sla_min:
        findings.append(
            f"Restore RTO breach: measured {simulated_restore_rto_min:.2f} min > SLA {rto_sla_min:.2f} min."
        )

    overall_pass = (
        passed_count == len(artifacts)
        and simulated_restore_rto_min <= rto_sla_min
    )
    return RestoreDrillReport(
        organisation=organisation,
        site_pair=site_pair,
        air_gapped=air_gapped,
        artifacts_checked=len(artifacts),
        artifacts_passed=passed_count,
        hash_verified=all_hash_ok,
        hmac_verified=all_hmac_ok,
        worm_compliant=all_worm_ok,
        kms_independent=all_kms_ok,
        licence_and_tokenizer_pinned=all_pin_ok,
        simulated_restore_rto_min=round(simulated_restore_rto_min, 2),
        rto_sla_min=round(rto_sla_min, 2),
        overall_pass=overall_pass,
        findings=tuple(findings),
    )


def solve_dr_pareto(
    topologies: Sequence[DRTopologySpec],
    expected_catastrophic_events_per_year: float = 0.5,
    downtime_cost_usd_per_hour: float = 3_600.0,
    data_loss_cost_usd_per_min_rpo: float = 180.0,
) -> List[ParetoPoint]:
    """Compute the exact non-dominated Pareto frontier in (monthly_cost_usd, achieved_rto_min).

    Also evaluates expected annual outage loss (EAL) and total risk-adjusted annual cost
    so architects can justify the knee of the Pareto curve to a CFO (e.g. Farah Siddiqui).
    """
    if not topologies:
        raise ValueError("At least one DRTopologySpec is required.")

    raw: List[Dict[str, object]] = []
    for t in topologies:
        monthly_usd = (
            t.monthly_gpu_cost_usd
            + t.monthly_storage_net_cost_usd
            + t.monthly_ops_drill_cost_usd
        )
        annual_steady = monthly_usd * 12.0
        eal = expected_catastrophic_events_per_year * (
            (t.achieved_rto_min / 60.0) * downtime_cost_usd_per_hour
            + t.achieved_rpo_min * data_loss_cost_usd_per_min_rpo
        )
        raw.append(
            {
                "spec": t,
                "monthly_usd": monthly_usd,
                "annual_steady": annual_steady,
                "eal": eal,
                "total_risk_adj": annual_steady + eal,
            }
        )

    # Sort ascending by monthly cost, then ascending by RTO
    raw.sort(key=lambda r: (float(r["monthly_usd"]), float(r["spec"].achieved_rto_min)))  # type: ignore[union-attr]

    # Identify Pareto-optimal points (no other topology is <= cost AND <= RTO with at least one strict)
    pareto_flags: List[bool] = []
    for i, item_i in enumerate(raw):
        ci = float(item_i["monthly_usd"])
        ri = float(item_i["spec"].achieved_rto_min)  # type: ignore[union-attr]
        dominated = False
        for j, item_j in enumerate(raw):
            if i == j:
                continue
            cj = float(item_j["monthly_usd"])
            rj = float(item_j["spec"].achieved_rto_min)  # type: ignore[union-attr]
            if cj <= ci and rj <= ri and (cj < ci or rj < ri):
                dominated = True
                break
        pareto_flags.append(not dominated)

    # Compute marginal cost per minute of RTO saved along the Pareto frontier
    results: List[ParetoPoint] = []
    prev_pareto: Tuple[float, float] | None = None
    for item, is_opt in zip(raw, pareto_flags):
        t: DRTopologySpec = item["spec"]  # type: ignore[assignment]
        monthly_usd = float(item["monthly_usd"])
        marginal: float | None = None
        if is_opt:
            if prev_pareto is not None:
                prev_cost, prev_rto = prev_pareto
                delta_rto = prev_rto - t.achieved_rto_min
                if delta_rto > 0.0:
                    marginal = round((monthly_usd - prev_cost) / delta_rto, 2)
            prev_pareto = (monthly_usd, t.achieved_rto_min)

        results.append(
            ParetoPoint(
                topology_id=t.topology_id,
                name=t.name,
                monthly_cost_usd=round(monthly_usd, 2),
                monthly_cost_inr=round(monthly_usd * INR_PER_USD, 0),
                annual_steady_cost_usd=round(float(item["annual_steady"]), 2),
                achieved_rpo_min=t.achieved_rpo_min,
                achieved_rto_min=t.achieved_rto_min,
                expected_annual_outage_loss_usd=round(float(item["eal"]), 2),
                total_risk_adjusted_annual_usd=round(float(item["total_risk_adj"]), 2),
                is_pareto_optimal=is_opt,
                marginal_usd_per_month_per_min_rto_saved=marginal,
                capacity_exhaustion_risk=t.capacity_exhaustion_risk,
            )
        )

    return results


def build_saffron_components() -> Tuple[StatefulComponent, ...]:
    """Six stateful LLM components for Saffron Ledger (Mumbai primary -> Pune DR pilot-light/warm)."""
    return (
        StatefulComponent(
            component_id="gitops_state",
            name="GitOps cluster, Terraform state & KMS metadata",
            size_gib=1.2,
            rpo_target_min=5.0,
            rto_target_min=8.0,
            snapshot_interval_min=0.0,
            replication_lag_min=0.5,
            is_sync_replicated=True,
            infra_provision_min=3.0,
            link_gbps=10.0,
            protocol_efficiency=0.85,
            verify_and_decrypt_min=1.5,
            warmup_min=1.0,
            dependencies=(),
        ),
        StatefulComponent(
            component_id="gateway_db",
            name="Gateway API-key, tenant quota & routing policy DB",
            size_gib=4.5,
            rpo_target_min=1.0,
            rto_target_min=10.0,
            snapshot_interval_min=0.0,
            replication_lag_min=0.1,
            is_sync_replicated=True,
            infra_provision_min=2.0,
            link_gbps=10.0,
            protocol_efficiency=0.85,
            verify_and_decrypt_min=1.5,
            warmup_min=1.0,
            dependencies=("gitops_state",),
        ),
        StatefulComponent(
            component_id="audit_logs",
            name="Metering & cryptographic WORM audit ledger",
            size_gib=64.0,
            rpo_target_min=5.0,
            rto_target_min=20.0,
            snapshot_interval_min=1.0,
            replication_lag_min=0.5,
            is_sync_replicated=False,
            infra_provision_min=1.5,
            link_gbps=10.0,
            protocol_efficiency=0.85,
            verify_and_decrypt_min=2.0,
            warmup_min=1.0,
            dependencies=("gitops_state",),
        ),
        StatefulComponent(
            component_id="weight_mirror",
            name="Signed model weight mirror (Gemma 4 31B, gpt-oss-120B, Qwen3.6)",
            size_gib=420.0,
            rpo_target_min=60.0,
            rto_target_min=35.0,
            snapshot_interval_min=15.0,
            replication_lag_min=2.0,
            is_sync_replicated=False,
            infra_provision_min=4.0,
            link_gbps=10.0,  # 10 Gbps Mumbai-Pune dedicated DCI
            protocol_efficiency=0.85,
            verify_and_decrypt_min=3.5,
            warmup_min=4.5,  # NVMe->HBM load + CUDA graph capture + smoke test
            dependencies=("gitops_state",),
        ),
        StatefulComponent(
            component_id="lora_registry",
            name="Versioned LoRA adapter registry & golden-set proofs",
            size_gib=18.0,
            rpo_target_min=15.0,
            rto_target_min=15.0,
            snapshot_interval_min=5.0,
            replication_lag_min=1.0,
            is_sync_replicated=False,
            infra_provision_min=1.0,
            link_gbps=10.0,
            protocol_efficiency=0.85,
            verify_and_decrypt_min=1.5,
            warmup_min=1.5,
            dependencies=("weight_mirror",),
        ),
        StatefulComponent(
            component_id="rag_indexes",
            name="RAG HNSW vector + BM25 hybrid compliance indexes",
            size_gib=85.0,
            rpo_target_min=15.0,
            rto_target_min=25.0,
            snapshot_interval_min=5.0,
            replication_lag_min=1.5,
            is_sync_replicated=False,
            infra_provision_min=2.5,
            link_gbps=10.0,
            protocol_efficiency=0.85,
            verify_and_decrypt_min=2.0,
            warmup_min=5.5,  # mmap + HNSW graph warm-up
            dependencies=("gateway_db",),
        ),
    )


def build_aldermoor_components() -> Tuple[StatefulComponent, ...]:
    """Six stateful components for Aldermoor Health Data GmbH (air-gapped Leipzig bunker)."""
    return (
        StatefulComponent(
            component_id="gitops_state",
            name="Air-gapped GitOps, Ansible & Shamir HSM recovery bundle",
            size_gib=0.8,
            rpo_target_min=1440.0,
            rto_target_min=30.0,
            snapshot_interval_min=720.0,
            replication_lag_min=0.0,
            is_sync_replicated=False,
            infra_provision_min=12.0,  # 3-of-5 Shamir HSM quorum ceremony
            link_gbps=4.0,  # local LTO-9 / optical SAS bus (~400 MB/s raw)
            protocol_efficiency=0.85,
            verify_and_decrypt_min=4.0,
            warmup_min=2.0,
            dependencies=(),
        ),
        StatefulComponent(
            component_id="gateway_db",
            name="Local clinical gateway auth & RBAC policy DB",
            size_gib=2.0,
            rpo_target_min=60.0,
            rto_target_min=20.0,
            snapshot_interval_min=15.0,
            replication_lag_min=0.5,
            is_sync_replicated=False,
            infra_provision_min=3.0,
            link_gbps=10.0,
            protocol_efficiency=0.85,
            verify_and_decrypt_min=2.0,
            warmup_min=1.5,
            dependencies=("gitops_state",),
        ),
        StatefulComponent(
            component_id="audit_logs",
            name="Immutable clinical inference WORM audit ledger",
            size_gib=96.0,
            rpo_target_min=60.0,
            rto_target_min=45.0,
            snapshot_interval_min=15.0,
            replication_lag_min=1.0,
            is_sync_replicated=False,
            infra_provision_min=2.0,
            link_gbps=4.0,
            protocol_efficiency=0.85,
            verify_and_decrypt_min=5.0,
            warmup_min=1.5,
            dependencies=("gitops_state",),
        ),
        StatefulComponent(
            component_id="weight_mirror",
            name="Air-gapped OSI-only weights + wheelhouse + LICENSE mirror",
            size_gib=310.0,
            rpo_target_min=1440.0,
            rto_target_min=60.0,
            snapshot_interval_min=720.0,
            replication_lag_min=0.0,
            is_sync_replicated=False,
            infra_provision_min=6.0,
            link_gbps=4.0,  # LTO-9 / optical vault restore to spare 8xH100 NVMe RAID
            protocol_efficiency=0.85,
            verify_and_decrypt_min=8.0,  # strict full SHA-256 verification of every shard
            warmup_min=6.0,
            dependencies=("gitops_state",),
        ),
        StatefulComponent(
            component_id="lora_registry",
            name="Board-approved clinical adapters & replay reference sets",
            size_gib=8.0,
            rpo_target_min=1440.0,
            rto_target_min=20.0,
            snapshot_interval_min=720.0,
            replication_lag_min=0.0,
            is_sync_replicated=False,
            infra_provision_min=1.0,
            link_gbps=10.0,
            protocol_efficiency=0.85,
            verify_and_decrypt_min=2.0,
            warmup_min=2.0,
            dependencies=("weight_mirror",),
        ),
        StatefulComponent(
            component_id="rag_indexes",
            name="Leipzig pseudonymised clinical corpus HNSW + BM25 store",
            size_gib=140.0,
            rpo_target_min=60.0,
            rto_target_min=40.0,
            snapshot_interval_min=30.0,
            replication_lag_min=1.0,
            is_sync_replicated=False,
            infra_provision_min=3.0,
            link_gbps=10.0,
            protocol_efficiency=0.85,
            verify_and_decrypt_min=4.0,
            warmup_min=7.0,
            dependencies=("gateway_db",),
        ),
    )


def default_dr_topologies() -> Tuple[DRTopologySpec, ...]:
    """Synthetic monthly cost and recovery figures for Saffron Ledger (Mumbai -> Pune DR).

    Based on Chapter 2/4 synthetic GPU endpoint cost bands (~USD 4,008/month per dedicated
    H100-class endpoint-month; Mumbai primary = 4 GPUs = USD 16,032/month baseline).
    """
    return (
        DRTopologySpec(
            topology_id="backup_restore",
            name="Backup & Restore (Cold)",
            monthly_gpu_cost_usd=0.0,
            monthly_storage_net_cost_usd=680.0,
            monthly_ops_drill_cost_usd=720.0,
            achieved_rpo_min=15.0,
            achieved_rto_min=185.0,
            capacity_exhaustion_risk="HIGH",
            notes="Encrypted WORM snapshots in Pune; zero standby GPUs; risks cloud GPU stockout on regional outage.",
        ),
        DRTopologySpec(
            topology_id="pilot_light",
            name="Pilot Light (Warm Mirror + Replicated DB)",
            monthly_gpu_cost_usd=1_150.0,  # capacity reservation voucher + CPU control plane
            monthly_storage_net_cost_usd=1_450.0,
            monthly_ops_drill_cost_usd=950.0,
            achieved_rpo_min=5.0,
            achieved_rto_min=38.0,
            capacity_exhaustion_risk="MEDIUM",
            notes="Pre-synced Pune NVMe weight mirror + synchronous Postgres replica; GPU nodes boot from reserved pool.",
        ),
        DRTopologySpec(
            topology_id="pilot_light_api_bridge",
            name="Pilot Light + Pre-Qualified Standby API Bridge",
            monthly_gpu_cost_usd=1_150.0,
            monthly_storage_net_cost_usd=1_450.0,
            monthly_ops_drill_cost_usd=1_210.0,  # includes ADR-0002 EU/IN standby upkeep
            achieved_rpo_min=5.0,
            achieved_rto_min=12.0,  # degraded continuity within 12 min while Pune GPUs boot
            capacity_exhaustion_risk="LOW",
            notes="Routes critical triage/contracts to pre-qualified sovereign fallback API while Pune GPUs warm up.",
        ),
        DRTopologySpec(
            topology_id="warm_standby",
            name="Warm Standby (25% Live GPU Pool in Pune)",
            monthly_gpu_cost_usd=4_008.0,  # 1 live H100-class replica preloaded with weights
            monthly_storage_net_cost_usd=1_820.0,
            monthly_ops_drill_cost_usd=1_100.0,
            achieved_rpo_min=1.0,
            achieved_rto_min=6.0,
            capacity_exhaustion_risk="LOW",
            notes="Live 1-GPU Pune standby serves shadow/canary probes and absorbs immediate failover while scaling out.",
        ),
        DRTopologySpec(
            topology_id="unoptimised_cold_duplicate",
            name="Idle Unwarmed Duplicate (Anti-pattern, Dominated)",
            monthly_gpu_cost_usd=8_016.0,  # 2 idle GPUs without automated failover or weight sync
            monthly_storage_net_cost_usd=1_600.0,
            monthly_ops_drill_cost_usd=900.0,
            achieved_rpo_min=15.0,
            achieved_rto_min=45.0,
            capacity_exhaustion_risk="LOW",
            notes="Dominated anti-pattern: pays for idle GPUs without automated DNS/gateway cutover or pre-synced weights.",
        ),
        DRTopologySpec(
            topology_id="active_active",
            name="Active-Active (Dual Live Mumbai + Pune)",
            monthly_gpu_cost_usd=16_032.0,  # full 4-GPU live mirror in Pune
            monthly_storage_net_cost_usd=3_150.0,
            monthly_ops_drill_cost_usd=1_650.0,
            achieved_rpo_min=0.1,
            achieved_rto_min=0.8,  # 48-second automated gateway health-check cutover
            capacity_exhaustion_risk="NEGLIGIBLE",
            notes="Dual live serving across Mumbai and Pune with global KV-aware gateway and synchronous policy DB.",
        ),
    )
