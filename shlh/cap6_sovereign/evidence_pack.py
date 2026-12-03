"""Three-plane zero-egress proof, tamper-evident WORM audit log, and regulatory evidence pack.

Implements Framework 2 & Framework 10 empirical sovereignty verification and
regulatory readiness for Aldermoor Health Data GmbH (Leipzig, EU):
- Empirical three-plane zero-egress verification (Runtime, Host/K8s Network, Perimeter TAP)
  with exact Clopper-Pearson one-sided 95% upper confidence bound on undetected leak rate.
- Tamper-evident SHA-256 hash-chained WORM audit log generator & verifier.
- EU AI Act (Regulation (EU) 2024/1689 as amended by Regulation (EU) 2026/1744, Digital
  Omnibus on AI) + GDPR (Regulation (EU) 2016/679) + ISO/IEC 42001:2023 evidence map
  and cryptographically sealed Auditor Inspection Pack assembler.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

# Required offline environment locks inside Aldermoor's air-gapped Leipzig segment
REQUIRED_OFFLINE_ENV_LOCKS: Mapping[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "OLLAMA_NO_CLOUD": "1",
    "VLLM_USAGE_STATS_DISABLED": "1",
    "DO_NOT_TRACK": "1",
    "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
}


@dataclass(frozen=True)
class RuntimePlaneTelemetry:
    """Plane 1: Application & inference runtime offline-lock and honey-probe telemetry."""

    env_vars: Mapping[str, str]
    bind_address: str
    cold_start_hub_probes_attempted: int
    cold_start_hub_probes_blocked: int
    telemetry_beacons_sent: int
    multi_user_session_isolation_verified: bool


@dataclass(frozen=True)
class HostNetworkPlaneTelemetry:
    """Plane 2: Linux nftables/eBPF & Kubernetes NetworkPolicy default-deny telemetry."""

    default_deny_egress_active: bool
    allowed_internal_cidrs: Tuple[str, ...]
    external_sockets_permitted: int
    external_syn_packets_blocked: int
    internal_mirror_requests_ok: int
    non_rfc1918_dns_queries_permitted: int


@dataclass(frozen=True)
class PerimeterTapPlaneTelemetry:
    """Plane 3: Out-of-band passive optical SPAN/TAP & perimeter firewall soak telemetry."""

    soak_hours: float
    inspected_requests: int
    inspected_packets: int
    external_bytes_transmitted: int
    external_dns_queries_observed: int
    unexpected_tls_sni_handshakes: int
    tap_capture_sha256: str


@dataclass(frozen=True)
class ZeroEgressProofReport:
    """Empirical three-plane zero-egress proof report with statistical confidence bound."""

    plane1_runtime_pass: bool
    plane2_network_pass: bool
    plane3_perimeter_pass: bool
    all_three_planes_pass: bool
    soak_hours: float
    inspected_requests: int
    clopper_pearson_95_upper_leak_prob: float
    clopper_pearson_95_upper_ppm: float
    findings: Tuple[str, ...]
    proof_digest_sha256: str
    verdict: str


@dataclass(frozen=True)
class AuditLogEntry:
    """Single tamper-evident record in Aldermoor's WORM hash-chained clinical audit log."""

    seq_no: int
    timestamp_utc: str
    clinician_pseudonym: str
    model_manifest_sha256: str
    generation_profile_fingerprint: str
    prompt_sha256: str
    summary_sha256: str
    replay_batch_invariant_flag: bool
    prev_hash: str
    entry_hash: str


@dataclass(frozen=True)
class RegulatoryControlEvidence:
    """One statutory or ISO/IEC 42001 control mapped to its concrete engineering artefact."""

    control_id: str
    regime: str          # EU_AI_ACT | GDPR | ISO_42001
    citation: str
    requirement: str
    artefact_id: str
    artefact_path: str
    artefact_sha256: str
    collected_date: str  # ISO-8601 YYYY-MM-DD
    max_age_days: int
    owner_role: str


def clopper_pearson_zero_event_upper_bound(n_trials: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound when k = 0 events occur.

    For k = 0 observed leaks in N independent inspected requests/packets, the exact
    (1 - alpha) upper bound on true per-request leak probability p is:
        p_upper = 1 - alpha^(1 / N)
    For alpha = 0.05 and N = 100,000, p_upper = 2.9957e-5 (29.96 ppm).
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly between 0 and 1")
    return 1.0 - (alpha ** (1.0 / float(n_trials)))


def verify_three_plane_zero_egress(
    plane1: RuntimePlaneTelemetry,
    plane2: HostNetworkPlaneTelemetry,
    plane3: PerimeterTapPlaneTelemetry,
    min_soak_hours: float = 72.0,
) -> ZeroEgressProofReport:
    """Verify empirical zero-egress across Runtime, Host/K8s Network, and Perimeter TAP planes."""
    findings: List[str] = []

    # Plane 1: Runtime offline lock
    p1_ok = True
    for k, expected in REQUIRED_OFFLINE_ENV_LOCKS.items():
        actual = plane1.env_vars.get(k)
        if actual != expected:
            p1_ok = False
            findings.append(f"Plane 1 env lock violation: {k}={actual!r} (expected {expected!r})")
    if plane1.bind_address not in {"127.0.0.1", "10.42.10.20"} and not plane1.bind_address.startswith("10.42."):
        p1_ok = False
        findings.append(f"Plane 1 unsafe bind_address '{plane1.bind_address}' outside localhost/air-gap VLAN")
    if plane1.telemetry_beacons_sent != 0:
        p1_ok = False
        findings.append(f"Plane 1 emitted {plane1.telemetry_beacons_sent} external telemetry beacons")
    if plane1.cold_start_hub_probes_attempted > plane1.cold_start_hub_probes_blocked:
        p1_ok = False
        findings.append("Plane 1 honey-probe escaped runtime offline block")
    if not plane1.multi_user_session_isolation_verified:
        p1_ok = False
        findings.append("Plane 1 failed two-browser multi-user session isolation check (Ch 15 rule)")

    # Plane 2: Host kernel / K8s NetworkPolicy
    p2_ok = True
    if not plane2.default_deny_egress_active:
        p2_ok = False
        findings.append("Plane 2 Kubernetes NetworkPolicy / nftables default-deny egress is inactive")
    if plane2.external_sockets_permitted != 0:
        p2_ok = False
        findings.append(f"Plane 2 permitted {plane2.external_sockets_permitted} external sockets")
    if plane2.non_rfc1918_dns_queries_permitted != 0:
        p2_ok = False
        findings.append(
            f"Plane 2 permitted {plane2.non_rfc1918_dns_queries_permitted} external DNS queries"
        )
    if not plane2.allowed_internal_cidrs:
        p2_ok = False
        findings.append("Plane 2 missing explicit internal mirror CIDR allowlist")

    # Plane 3: Physical Perimeter SPAN/TAP soak
    p3_ok = True
    if plane3.soak_hours < min_soak_hours:
        p3_ok = False
        findings.append(f"Plane 3 soak duration {plane3.soak_hours}h < required {min_soak_hours}h")
    if plane3.external_bytes_transmitted != 0:
        p3_ok = False
        findings.append(
            f"Plane 3 perimeter TAP observed {plane3.external_bytes_transmitted} external bytes!"
        )
    if plane3.external_dns_queries_observed != 0:
        p3_ok = False
        findings.append(
            f"Plane 3 perimeter TAP observed {plane3.external_dns_queries_observed} external DNS queries"
        )
    if plane3.unexpected_tls_sni_handshakes != 0:
        p3_ok = False
        findings.append(
            f"Plane 3 perimeter TAP observed {plane3.unexpected_tls_sni_handshakes} unexpected TLS SNIs"
        )
    if len(plane3.tap_capture_sha256) != 64:
        p3_ok = False
        findings.append("Plane 3 TAP capture SHA-256 digest is missing or malformed")

    upper_p = clopper_pearson_zero_event_upper_bound(max(1, plane3.inspected_requests), alpha=0.05)
    all_ok = p1_ok and p2_ok and p3_ok

    canonical_payload = json.dumps(
        {
            "p1": p1_ok,
            "p2": p2_ok,
            "p3": p3_ok,
            "soak_hours": plane3.soak_hours,
            "inspected_requests": plane3.inspected_requests,
            "tap_sha256": plane3.tap_capture_sha256,
            "findings": findings,
        },
        sort_keys=True,
    )
    proof_digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

    return ZeroEgressProofReport(
        plane1_runtime_pass=p1_ok,
        plane2_network_pass=p2_ok,
        plane3_perimeter_pass=p3_ok,
        all_three_planes_pass=all_ok,
        soak_hours=plane3.soak_hours,
        inspected_requests=plane3.inspected_requests,
        clopper_pearson_95_upper_leak_prob=round(upper_p, 8),
        clopper_pearson_95_upper_ppm=round(upper_p * 1_000_000.0, 2),
        findings=tuple(findings),
        proof_digest_sha256=proof_digest,
        verdict="ZERO_EGRESS_PROVEN" if all_ok else "ZERO_EGRESS_FAILED",
    )


def _compute_audit_entry_hash(
    seq_no: int,
    timestamp_utc: str,
    clinician_pseudonym: str,
    model_manifest_sha256: str,
    generation_profile_fingerprint: str,
    prompt_sha256: str,
    summary_sha256: str,
    replay_flag: bool,
    prev_hash: str,
) -> str:
    body = "|".join(
        [
            str(seq_no),
            timestamp_utc,
            clinician_pseudonym,
            model_manifest_sha256,
            generation_profile_fingerprint,
            prompt_sha256,
            summary_sha256,
            "1" if replay_flag else "0",
            prev_hash,
        ]
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def build_hash_chained_audit_log(
    records: Sequence[Mapping[str, Any]],
    genesis_seed: str = "ALDERMOOR-LEIPZIG-WORM-GENESIS-2026-12",
) -> List[AuditLogEntry]:
    """Create a tamper-evident SHA-256 hash-chained WORM clinical audit log."""
    prev_hash = hashlib.sha256(genesis_seed.encode("utf-8")).hexdigest()
    chain: List[AuditLogEntry] = []
    for idx, rec in enumerate(records, start=1):
        eh = _compute_audit_entry_hash(
            seq_no=idx,
            timestamp_utc=str(rec["timestamp_utc"]),
            clinician_pseudonym=str(rec["clinician_pseudonym"]),
            model_manifest_sha256=str(rec["model_manifest_sha256"]),
            generation_profile_fingerprint=str(rec["generation_profile_fingerprint"]),
            prompt_sha256=str(rec["prompt_sha256"]),
            summary_sha256=str(rec["summary_sha256"]),
            replay_flag=bool(rec.get("replay_batch_invariant_flag", False)),
            prev_hash=prev_hash,
        )
        entry = AuditLogEntry(
            seq_no=idx,
            timestamp_utc=str(rec["timestamp_utc"]),
            clinician_pseudonym=str(rec["clinician_pseudonym"]),
            model_manifest_sha256=str(rec["model_manifest_sha256"]),
            generation_profile_fingerprint=str(rec["generation_profile_fingerprint"]),
            prompt_sha256=str(rec["prompt_sha256"]),
            summary_sha256=str(rec["summary_sha256"]),
            replay_batch_invariant_flag=bool(rec.get("replay_batch_invariant_flag", False)),
            prev_hash=prev_hash,
            entry_hash=eh,
        )
        chain.append(entry)
        prev_hash = eh
    return chain


def verify_hash_chained_audit_log(
    chain: Sequence[AuditLogEntry],
    genesis_seed: str = "ALDERMOOR-LEIPZIG-WORM-GENESIS-2026-12",
) -> Tuple[bool, List[str]]:
    """Verify unbroken sequence numbering, prev_hash linkage, and SHA-256 integrity."""
    errors: List[str] = []
    if not chain:
        return False, ["Audit log chain is empty"]

    expected_prev = hashlib.sha256(genesis_seed.encode("utf-8")).hexdigest()
    for idx, entry in enumerate(chain, start=1):
        if entry.seq_no != idx:
            errors.append(f"Sequence gap/reorder at position {idx}: found seq_no={entry.seq_no}")
        if entry.prev_hash != expected_prev:
            errors.append(f"Broken hash link at seq_no={entry.seq_no}")
        recomputed = _compute_audit_entry_hash(
            seq_no=entry.seq_no,
            timestamp_utc=entry.timestamp_utc,
            clinician_pseudonym=entry.clinician_pseudonym,
            model_manifest_sha256=entry.model_manifest_sha256,
            generation_profile_fingerprint=entry.generation_profile_fingerprint,
            prompt_sha256=entry.prompt_sha256,
            summary_sha256=entry.summary_sha256,
            replay_flag=entry.replay_batch_invariant_flag,
            prev_hash=entry.prev_hash,
        )
        if recomputed != entry.entry_hash:
            errors.append(f"Tampered entry payload detected at seq_no={entry.seq_no}")
        expected_prev = entry.entry_hash

    return len(errors) == 0, errors


def _synth_sha256(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def default_aldermoor_regulatory_controls(
    transfer_merkle_root: str,
    zero_egress_digest: str,
    audit_log_tip_hash: str,
) -> List[RegulatoryControlEvidence]:
    """Complete 18-control EU AI Act (2024/1689 + 2026/1744) + GDPR + ISO/IEC 42001 evidence map."""
    return [
        # --- EU AI Act (Reg (EU) 2024/1689 as amended by Reg (EU) 2026/1744) ---
        RegulatoryControlEvidence(
            control_id="EUAI-01",
            regime="EU_AI_ACT",
            citation="Art. 9 & Art. 6 (Reg 2024/1689 + 2026/1744)",
            requirement="Continuous AI risk management & MDR/Annex I clinical boundary classification",
            artefact_id="ART-RISK-REG-2026Q4",
            artefact_path="evidence/eu_ai_act/risk_management_register_v4.json",
            artefact_sha256=_synth_sha256("ART-RISK-REG-2026Q4"),
            collected_date="2026-11-20",
            max_age_days=180,
            owner_role="Clinical Safety Officer & DPO",
        ),
        RegulatoryControlEvidence(
            control_id="EUAI-02",
            regime="EU_AI_ACT",
            citation="Art. 10 (Data & Data Governance)",
            requirement="Golden-set curation, calibration text provenance & zero unauthorised training proof",
            artefact_id="ART-DATA-GOV-2026Q4",
            artefact_path="evidence/eu_ai_act/calibration_and_eval_provenance.json",
            artefact_sha256=_synth_sha256("ART-DATA-GOV-2026Q4"),
            collected_date="2026-11-28",
            max_age_days=180,
            owner_role="ML Governance Lead",
        ),
        RegulatoryControlEvidence(
            control_id="EUAI-03",
            regime="EU_AI_ACT",
            citation="Art. 11 & Annex IV (Technical Documentation)",
            requirement="Complete AI-BOM, pinned model/tokenizer/LICENSE manifest & hardware sizing dossier",
            artefact_id="ART-TRANSFER-MANIFEST",
            artefact_path="evidence/supply_chain/signed_transfer_manifest.json",
            artefact_sha256=transfer_merkle_root,
            collected_date="2026-12-03",
            max_age_days=90,
            owner_role="Platform Engineering Lead",
        ),
        RegulatoryControlEvidence(
            control_id="EUAI-04",
            regime="EU_AI_ACT",
            citation="Art. 12 & Art. 26(6) (Automatic Logging & Retention)",
            requirement="Tamper-evident hash-chained WORM inference log with profile fingerprints (>=6 mo EU AI Act / 10 yr clinical)",
            artefact_id="ART-WORM-AUDIT-LOG",
            artefact_path="evidence/logging/worm_hash_chain_tip.json",
            artefact_sha256=audit_log_tip_hash,
            collected_date="2026-12-03",
            max_age_days=30,
            owner_role="SRE / Security Engineering",
        ),
        RegulatoryControlEvidence(
            control_id="EUAI-05",
            regime="EU_AI_ACT",
            citation="Art. 13 & Art. 50 (Transparency — grace ended 2 Dec 2026)",
            requirement="Clinician UI AI-generation disclosure banner, non-diagnostic disclaimer & model version stamp",
            artefact_id="ART-ART50-DISCLOSURE",
            artefact_path="evidence/eu_ai_act/art50_transparency_verification.json",
            artefact_sha256=_synth_sha256("ART-ART50-DISCLOSURE-20261202"),
            collected_date="2026-12-02",
            max_age_days=90,
            owner_role="Clinical Product Owner",
        ),
        RegulatoryControlEvidence(
            control_id="EUAI-06",
            regime="EU_AI_ACT",
            citation="Art. 14 & Art. 26(2) (Human Oversight)",
            requirement="Mandatory clinician review workflow, override logging & nightly 2% batch-invariant replay",
            artefact_id="ART-HUMAN-OVERSIGHT",
            artefact_path="evidence/eu_ai_act/clinician_oversight_and_replay_report.json",
            artefact_sha256=_synth_sha256("ART-HUMAN-OVERSIGHT-2026Q4"),
            collected_date="2026-12-01",
            max_age_days=90,
            owner_role="Chief Medical Information Officer",
        ),
        RegulatoryControlEvidence(
            control_id="EUAI-07",
            regime="EU_AI_ACT",
            citation="Art. 15 (Accuracy, Robustness & Cybersecurity)",
            requirement="Pickle-blocking quarantine receipt, offline CVE scan & clinical golden-set parity proof",
            artefact_id="ART-SEC-ROBUSTNESS",
            artefact_path="evidence/security/quarantine_cve_and_redteam_pack.json",
            artefact_sha256=_synth_sha256("ART-SEC-ROBUSTNESS-202612"),
            collected_date="2026-11-30",
            max_age_days=30,
            owner_role="CISO / Security Team",
        ),
        # --- EU GDPR (Regulation (EU) 2016/679) ---
        RegulatoryControlEvidence(
            control_id="GDPR-01",
            regime="GDPR",
            citation="Art. 6(1) & Art. 9(2)(h) (Special-Category Health Data)",
            requirement="Lawful basis register & hospital data-processing mandate for clinical summarisation",
            artefact_id="ART-GDPR-ART9-BASIS",
            artefact_path="evidence/gdpr/art9_health_data_basis_and_dpa.json",
            artefact_sha256=_synth_sha256("ART-GDPR-ART9-BASIS"),
            collected_date="2026-10-15",
            max_age_days=365,
            owner_role="Data Protection Officer",
        ),
        RegulatoryControlEvidence(
            control_id="GDPR-02",
            regime="GDPR",
            citation="Art. 28 & Art. 30 (Processor Obligations & RoPA)",
            requirement="Record of Processing Activities confirming zero external AI sub-processors in air gap",
            artefact_id="ART-GDPR-ROPA",
            artefact_path="evidence/gdpr/ropa_aldermoor_leipzig_2026.json",
            artefact_sha256=_synth_sha256("ART-GDPR-ROPA-2026"),
            collected_date="2026-11-10",
            max_age_days=180,
            owner_role="Data Protection Officer",
        ),
        RegulatoryControlEvidence(
            control_id="GDPR-03",
            regime="GDPR",
            citation="Art. 32 (Security of Processing & Isolation)",
            requirement="Two-browser session isolation proof, localhost bind check, rack cage & TPM measured boot",
            artefact_id="ART-GDPR-ART32-SEC",
            artefact_path="evidence/gdpr/art32_technical_organisational_measures.json",
            artefact_sha256=_synth_sha256("ART-GDPR-ART32-SEC"),
            collected_date="2026-11-29",
            max_age_days=90,
            owner_role="CISO / Infrastructure Lead",
        ),
        RegulatoryControlEvidence(
            control_id="GDPR-04",
            regime="GDPR",
            citation="Art. 33 & Art. 34 (72-Hour Breach Notification Drill)",
            requirement="Tested 24h NIS2 / 72h GDPR incident notification runbook & tabletop drill transcript",
            artefact_id="ART-BREACH-DRILL",
            artefact_path="evidence/gdpr/breach_72h_tabletop_drill_2026Q4.json",
            artefact_sha256=_synth_sha256("ART-BREACH-DRILL-2026Q4"),
            collected_date="2026-10-28",
            max_age_days=180,
            owner_role="DPO & Incident Commander",
        ),
        RegulatoryControlEvidence(
            control_id="GDPR-05",
            regime="GDPR",
            citation="Art. 35 (Data Protection Impact Assessment)",
            requirement="Signed DPIA for Leipzig air-gapped records summarisation & sovereign cloud coding partition",
            artefact_id="ART-GDPR-DPIA",
            artefact_path="evidence/gdpr/dpia_aldermoor_records_v3.json",
            artefact_sha256=_synth_sha256("ART-GDPR-DPIA-V3"),
            collected_date="2026-11-15",
            max_age_days=180,
            owner_role="Data Protection Officer",
        ),
        RegulatoryControlEvidence(
            control_id="GDPR-06",
            regime="GDPR",
            citation="Chapter V Art. 44-49 (Zero Third-Country Transfer)",
            requirement="Empirical three-plane 72-hour zero-egress proof (Runtime + K8s/nftables + Perimeter TAP)",
            artefact_id="ART-ZERO-EGRESS-PROOF",
            artefact_path="evidence/sovereignty/three_plane_zero_egress_proof.json",
            artefact_sha256=zero_egress_digest,
            collected_date="2026-12-03",
            max_age_days=90,
            owner_role="Network Security & DPO",
        ),
        # --- ISO/IEC 42001:2023 (AI Management System) ---
        RegulatoryControlEvidence(
            control_id="ISO42-01",
            regime="ISO_42001",
            citation="Clause 6.1 & 8.2 (AI Risk Assessment & Treatment)",
            requirement="Change Board risk-treatment register & strict OSI-only model admission policy",
            artefact_id="ART-ISO42-RISK",
            artefact_path="evidence/iso42001/clause_6_1_risk_treatment.json",
            artefact_sha256=_synth_sha256("ART-ISO42-RISK"),
            collected_date="2026-11-18",
            max_age_days=180,
            owner_role="AIMS Manager",
        ),
        RegulatoryControlEvidence(
            control_id="ISO42-02",
            regime="ISO_42001",
            citation="Clause 8.4 (AI System Impact Assessment)",
            requirement="Patient & clinician impact assessment covering omission, hallucination & language equity",
            artefact_id="ART-ISO42-AIIA",
            artefact_path="evidence/iso42001/clause_8_4_ai_impact_assessment.json",
            artefact_sha256=_synth_sha256("ART-ISO42-AIIA"),
            collected_date="2026-11-22",
            max_age_days=180,
            owner_role="AIMS Manager & Clinical Lead",
        ),
        RegulatoryControlEvidence(
            control_id="ISO42-03",
            regime="ISO_42001",
            citation="Clause 9.1 (Monitoring, Measurement & Evaluation)",
            requirement="Continuous clinical summary quality telemetry, drift alerts & exit-drill clock (12 <= 60 days)",
            artefact_id="ART-ISO42-MON",
            artefact_path="evidence/iso42001/clause_9_1_monitoring_and_exit_drill.json",
            artefact_sha256=_synth_sha256("ART-ISO42-MON"),
            collected_date="2026-11-25",
            max_age_days=90,
            owner_role="Platform Engineering Lead",
        ),
        RegulatoryControlEvidence(
            control_id="ISO42-04",
            regime="ISO_42001",
            citation="Clause 9.2 & 9.3 (Internal AIMS Audit & Management Review)",
            requirement="Annual independent internal audit findings & Leipzig executive board sign-off minutes",
            artefact_id="ART-ISO42-AUDIT",
            artefact_path="evidence/iso42001/clause_9_2_internal_audit_2026.json",
            artefact_sha256=_synth_sha256("ART-ISO42-AUDIT-2026"),
            collected_date="2026-11-05",
            max_age_days=365,
            owner_role="Internal Audit & Managing Director",
        ),
        RegulatoryControlEvidence(
            control_id="ISO42-05",
            regime="ISO_42001",
            citation="Annex A.6 / A.7 / A.10 (Lifecycle, Data & Third-Party Suppliers)",
            requirement="Dual-custodian outside/inside environment parity record & five-registry mirror inventory",
            artefact_id="ART-ISO42-LIFECYCLE",
            artefact_path="evidence/iso42001/annex_a_supply_chain_and_mirrors.json",
            artefact_sha256=_synth_sha256("ART-ISO42-LIFECYCLE"),
            collected_date="2026-12-01",
            max_age_days=90,
            owner_role="Release Engineering Lead",
        ),
    ]


def assemble_auditor_inspection_pack(
    controls: Sequence[RegulatoryControlEvidence],
    inspection_date: date = date(2026, 12, 3),
    organisation: str = "Aldermoor Health Data GmbH (Leipzig, EU)",
) -> Dict[str, Any]:
    """Evaluate freshness/completeness of every regulatory artefact and seal the Auditor Pack."""
    evaluated: List[Dict[str, Any]] = []
    stale_controls: List[str] = []
    missing_digest_controls: List[str] = []
    regime_counts: Dict[str, Dict[str, int]] = {}

    for ctrl in controls:
        collected = date.fromisoformat(ctrl.collected_date)
        age_days = (inspection_date - collected).days
        if age_days < 0:
            raise ValueError(
                f"Control {ctrl.control_id} collected_date {ctrl.collected_date} is in the future"
            )
        fresh = age_days <= ctrl.max_age_days
        digest_ok = len(ctrl.artefact_sha256) == 64
        if not fresh:
            stale_controls.append(ctrl.control_id)
        if not digest_ok:
            missing_digest_controls.append(ctrl.control_id)

        ctrl_pass = fresh and digest_ok
        bucket = regime_counts.setdefault(ctrl.regime, {"total": 0, "passed": 0, "stale": 0})
        bucket["total"] += 1
        if ctrl_pass:
            bucket["passed"] += 1
        if not fresh:
            bucket["stale"] += 1

        evaluated.append(
            {
                **asdict(ctrl),
                "age_days": age_days,
                "days_until_expiry": ctrl.max_age_days - age_days,
                "fresh": fresh,
                "digest_valid": digest_ok,
                "status": "PASS" if ctrl_pass else ("STALE" if not fresh else "MISSING_DIGEST"),
            }
        )

    # Seal canonical pack Merkle root
    canonical_lines = [
        f"{row['control_id']}|{row['artefact_id']}|{row['artefact_sha256']}|{row['status']}"
        for row in sorted(evaluated, key=lambda r: r["control_id"])
    ]
    pack_seal_sha256 = hashlib.sha256("\n".join(canonical_lines).encode("utf-8")).hexdigest()

    if missing_digest_controls:
        verdict = "BLOCKED_MISSING_EVIDENCE"
    elif stale_controls:
        verdict = "BLOCKED_STALE_EVIDENCE"
    else:
        verdict = "AUDIT_READY"

    passed_total = sum(1 for r in evaluated if r["status"] == "PASS")
    return {
        "organisation": organisation,
        "inspection_date": inspection_date.isoformat(),
        "total_controls": len(evaluated),
        "passed_controls": passed_total,
        "coverage_pct": round(100.0 * passed_total / max(1, len(evaluated)), 1),
        "stale_controls": stale_controls,
        "missing_digest_controls": missing_digest_controls,
        "regime_summary": regime_counts,
        "pack_seal_sha256": pack_seal_sha256,
        "verdict": verdict,
        "controls": evaluated,
    }
