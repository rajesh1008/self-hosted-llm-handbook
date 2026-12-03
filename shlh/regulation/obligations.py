"""Jurisdiction-separated obligation mapper and compliance engineering calculators.

Maps ClassificationResult objects onto machine-verifiable obligations linked to
concrete engineering artefacts (AI-BOM, Model Card, hash-chained audit logs,
zero-egress proof, red-team receipt, DR/exit drill, etc.). Also provides exact
storage-sizing (GB vs GiB), breach-clock SLA margin, and evidence-decay maths.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
import math
from typing import Dict, List, Tuple

from shlh.regulation.classifier import (
    ClassificationResult,
    CrossBorderTransferPosture,
    DPDP_PHASE2_DATE,
    DPDP_PHASE3_DATE,
    DPDPRole,
    DORA_EFFECTIVE_DATE,
    EU_AI_ACT_ANNEX_I_DATE,
    EU_AI_ACT_ANNEX_III_DATE,
    EU_AI_ACT_ART50_GRACE_END,
    EU_AI_ACT_ART5_DATE,
    EU_AI_ACT_GPAI_DATE,
    EUAIActRiskTier,
    EUAIActRole,
    GDPR_EFFECTIVE_DATE,
    GDPRRole,
    HIPAA_EFFECTIVE_DATE,
    Jurisdiction,
    SectorOverlay,
)

BYTES_PER_DECIMAL_GB = 1_000_000_000
BYTES_PER_BINARY_GIB = 1_073_741_824  # 2**30
SHA256_RAW_BYTES = 32
SHA256_HEX_ASCII_BYTES = 64


class EvidenceType(str, Enum):
    AI_BOM = "ai_bom"
    MODEL_CARD = "model_card"
    HASH_CHAIN_AUDIT_LOG = "hash_chain_audit_log"
    ZERO_EGRESS_PROOF = "zero_egress_proof"
    RED_TEAM_RECEIPT = "red_team_receipt"
    DR_EXIT_DRILL = "dr_exit_drill"
    DPA_ZERO_RETENTION = "dpa_zero_retention"
    DPIA_TRA = "dpia_tra"
    TRANSPARENCY_NOTICE = "transparency_notice"
    CONSENT_NOTICE_LOG = "consent_notice_log"
    ANNEX_IV_TECH_FILE = "annex_iv_tech_file"
    BREACH_RUNBOOK_DRILL = "breach_runbook_drill"
    BAA_SAFEGUARD_ATTESTATION = "baa_safeguard_attestation"
    AIMS_INTERNAL_AUDIT = "aims_internal_audit"


class ObligationSeverity(str, Enum):
    BLOCKING = "blocking"
    HIGH = "high"
    ADVISORY = "advisory"


@dataclass(frozen=True)
class RegulatoryObligation:
    """Single machine-checkable regulatory obligation linked to engineering evidence."""

    obligation_id: str
    jurisdiction: Jurisdiction
    statute_ref: str
    title: str
    effective_date: date
    required_evidence: Tuple[EvidenceType, ...]
    max_evidence_age_days: int
    severity: ObligationSeverity
    breach_sla_hours: int | None = None
    notes: str = ""

    def is_enforceable(self, as_of_date: date) -> bool:
        return as_of_date >= self.effective_date

    def days_until_effective(self, as_of_date: date) -> int:
        return max(0, (self.effective_date - as_of_date).days)


def map_obligations(result: ClassificationResult) -> Tuple[RegulatoryObligation, ...]:
    """Derive the exact jurisdiction-separated obligation list for a classified workload."""
    obligations: List[RegulatoryObligation] = []

    # ------------------------------------------------------------------
    # 1. EU AI Act (Regulation (EU) 2024/1689 + Regulation (EU) 2026/1744)
    # ------------------------------------------------------------------
    aia = result.eu_ai_act
    if aia.role != EUAIActRole.OUT_OF_SCOPE:
        if aia.risk_tier == EUAIActRiskTier.PROHIBITED:
            obligations.append(
                RegulatoryObligation(
                    obligation_id="EU-AIA-ART5-PROHIBITION",
                    jurisdiction=Jurisdiction.EU_AI_ACT,
                    statute_ref="Reg (EU) 2024/1689 Art. 5 (amended 2026/1744)",
                    title="Prohibited AI practice hard block (deployment forbidden)",
                    effective_date=EU_AI_ACT_ART5_DATE,
                    required_evidence=(EvidenceType.DPIA_TRA, EvidenceType.RED_TEAM_RECEIPT),
                    max_evidence_age_days=90,
                    severity=ObligationSeverity.BLOCKING,
                    notes="Prohibited practices cannot be remediated by documentation alone.",
                )
            )

        if aia.role in (EUAIActRole.GPAI_PROVIDER, EUAIActRole.GPAI_OPEN_SOURCE_EXEMPT):
            req_ev = (
                (EvidenceType.AI_BOM, EvidenceType.MODEL_CARD)
                if aia.open_source_gpai_exempt
                else (
                    EvidenceType.AI_BOM,
                    EvidenceType.MODEL_CARD,
                    EvidenceType.RED_TEAM_RECEIPT,
                )
            )
            obligations.append(
                RegulatoryObligation(
                    obligation_id="EU-AIA-ART53-GPAI",
                    jurisdiction=Jurisdiction.EU_AI_ACT,
                    statute_ref="Reg (EU) 2024/1689 Art. 53(1)-(2)",
                    title=(
                        "Open-source GPAI training-data summary & copyright policy"
                        if aia.open_source_gpai_exempt
                        else "Full GPAI technical documentation, copyright policy & model evals"
                    ),
                    effective_date=EU_AI_ACT_GPAI_DATE,
                    required_evidence=req_ev,
                    max_evidence_age_days=180,
                    severity=ObligationSeverity.BLOCKING,
                )
            )

        if aia.risk_tier in (
            EUAIActRiskTier.LIMITED_TRANSPARENCY_ART50,
            EUAIActRiskTier.HIGH_RISK_ANNEX_III,
            EUAIActRiskTier.HIGH_RISK_ANNEX_I,
        ):
            obligations.append(
                RegulatoryObligation(
                    obligation_id="EU-AIA-ART50-TRANSPARENCY",
                    jurisdiction=Jurisdiction.EU_AI_ACT,
                    statute_ref="Reg (EU) 2024/1689 Art. 50 (grace end 2 Dec 2026 via 2026/1744)",
                    title="AI interaction disclosure & machine-readable synthetic-content marking",
                    effective_date=EU_AI_ACT_ART50_GRACE_END,
                    required_evidence=(
                        EvidenceType.TRANSPARENCY_NOTICE,
                        EvidenceType.MODEL_CARD,
                    ),
                    max_evidence_age_days=180,
                    severity=ObligationSeverity.BLOCKING,
                )
            )

        if aia.risk_tier in (EUAIActRiskTier.HIGH_RISK_ANNEX_III, EUAIActRiskTier.HIGH_RISK_ANNEX_I):
            hr_date = (
                EU_AI_ACT_ANNEX_I_DATE
                if aia.risk_tier == EUAIActRiskTier.HIGH_RISK_ANNEX_I
                else EU_AI_ACT_ANNEX_III_DATE
            )
            if aia.role in (EUAIActRole.PROVIDER, EUAIActRole.DEPLOYER_FLIPPED_TO_PROVIDER):
                obligations.append(
                    RegulatoryObligation(
                        obligation_id="EU-AIA-ART11-ANNEX4",
                        jurisdiction=Jurisdiction.EU_AI_ACT,
                        statute_ref="Reg (EU) 2024/1689 Arts. 11, 12, 16, 25 & Annex IV (amended 2026/1744)",
                        title="High-risk provider Annex IV technical file, AI-BOM, logging & red-teaming",
                        effective_date=hr_date,
                        required_evidence=(
                            EvidenceType.ANNEX_IV_TECH_FILE,
                            EvidenceType.AI_BOM,
                            EvidenceType.MODEL_CARD,
                            EvidenceType.HASH_CHAIN_AUDIT_LOG,
                            EvidenceType.RED_TEAM_RECEIPT,
                        ),
                        max_evidence_age_days=180,
                        severity=ObligationSeverity.BLOCKING,
                    )
                )
            else:
                obligations.append(
                    RegulatoryObligation(
                        obligation_id="EU-AIA-ART26-DEPLOYER",
                        jurisdiction=Jurisdiction.EU_AI_ACT,
                        statute_ref="Reg (EU) 2024/1689 Art. 26 & Art. 27 (amended 2026/1744)",
                        title="High-risk deployer human oversight, log retention (>=6 mo) & FRIA",
                        effective_date=hr_date,
                        required_evidence=(
                            EvidenceType.HASH_CHAIN_AUDIT_LOG,
                            EvidenceType.DPIA_TRA,
                            EvidenceType.MODEL_CARD,
                        ),
                        max_evidence_age_days=180,
                        severity=ObligationSeverity.HIGH,
                    )
                )

    # ------------------------------------------------------------------
    # 2. EU GDPR (Regulation (EU) 2016/679)
    # ------------------------------------------------------------------
    gdpr = result.gdpr
    if gdpr.role != GDPRRole.OUT_OF_SCOPE:
        obligations.append(
            RegulatoryObligation(
                obligation_id="EU-GDPR-ART28-ART32-SEC",
                jurisdiction=Jurisdiction.EU_GDPR,
                statute_ref="Reg (EU) 2016/679 Arts. 5, 6, 28 & 32",
                title="Processor/controller contract, zero-retention & technical security safeguards",
                effective_date=GDPR_EFFECTIVE_DATE,
                required_evidence=(
                    EvidenceType.DPA_ZERO_RETENTION,
                    EvidenceType.AI_BOM,
                    EvidenceType.RED_TEAM_RECEIPT,
                    EvidenceType.HASH_CHAIN_AUDIT_LOG,
                ),
                max_evidence_age_days=180,
                severity=ObligationSeverity.BLOCKING,
            )
        )
        obligations.append(
            RegulatoryObligation(
                obligation_id="EU-GDPR-ART33-BREACH72H",
                jurisdiction=Jurisdiction.EU_GDPR,
                statute_ref="Reg (EU) 2016/679 Arts. 33 & 34",
                title="72-hour supervisory authority breach notification readiness & forensic audit trail",
                effective_date=GDPR_EFFECTIVE_DATE,
                required_evidence=(
                    EvidenceType.HASH_CHAIN_AUDIT_LOG,
                    EvidenceType.BREACH_RUNBOOK_DRILL,
                ),
                max_evidence_age_days=180,
                severity=ObligationSeverity.HIGH,
                breach_sla_hours=72,
            )
        )
        if gdpr.special_category_art9:
            obligations.append(
                RegulatoryObligation(
                    obligation_id="EU-GDPR-ART9-ART35-DPIA",
                    jurisdiction=Jurisdiction.EU_GDPR,
                    statute_ref="Reg (EU) 2016/679 Arts. 9 & 35",
                    title="Special-category (health) lawful basis & Data Protection Impact Assessment",
                    effective_date=GDPR_EFFECTIVE_DATE,
                    required_evidence=(EvidenceType.DPIA_TRA, EvidenceType.DPA_ZERO_RETENTION),
                    max_evidence_age_days=365,
                    severity=ObligationSeverity.BLOCKING,
                )
            )
        if gdpr.transfer_posture in (
            CrossBorderTransferPosture.ELIMINATED_BY_AIRGAP,
            CrossBorderTransferPosture.BLOCKED_UNVERIFIED_EGRESS,
        ):
            obligations.append(
                RegulatoryObligation(
                    obligation_id="EU-GDPR-CH5-ZERO-EGRESS",
                    jurisdiction=Jurisdiction.EU_GDPR,
                    statute_ref="Reg (EU) 2016/679 Chapter V (Arts. 44-49)",
                    title="Air-gap zero-egress cryptographic & firewall proof eliminating third-country transfer",
                    effective_date=GDPR_EFFECTIVE_DATE,
                    required_evidence=(EvidenceType.ZERO_EGRESS_PROOF,),
                    max_evidence_age_days=90,
                    severity=ObligationSeverity.BLOCKING,
                )
            )
        elif gdpr.transfer_posture == CrossBorderTransferPosture.SCC_PLUS_TIA_REQUIRED:
            obligations.append(
                RegulatoryObligation(
                    obligation_id="EU-GDPR-CH5-TIA-SCC",
                    jurisdiction=Jurisdiction.EU_GDPR,
                    statute_ref="Reg (EU) 2016/679 Chapter V (Arts. 44-46, Schrems II)",
                    title="Standard Contractual Clauses, Transfer Impact Assessment & supplementary exit control",
                    effective_date=GDPR_EFFECTIVE_DATE,
                    required_evidence=(
                        EvidenceType.DPIA_TRA,
                        EvidenceType.DPA_ZERO_RETENTION,
                        EvidenceType.DR_EXIT_DRILL,
                    ),
                    max_evidence_age_days=180,
                    severity=ObligationSeverity.BLOCKING,
                )
            )

    # ------------------------------------------------------------------
    # 3. India DPDP Act, 2023 & DPDP Rules, 2025 (G.S.R. 846(E))
    # ------------------------------------------------------------------
    dpdp = result.dpdp
    if dpdp.role != DPDPRole.OUT_OF_SCOPE:
        obligations.append(
            RegulatoryObligation(
                obligation_id="IN-DPDP-R3-NOTICE-CONSENT",
                jurisdiction=Jurisdiction.INDIA_DPDP,
                statute_ref="DPDP Act 2023 Sec. 5-6; DPDP Rules 2025 Rule 3",
                title="Itemised privacy notice, purpose limitation & verifiable consent audit log",
                effective_date=DPDP_PHASE3_DATE,
                required_evidence=(
                    EvidenceType.CONSENT_NOTICE_LOG,
                    EvidenceType.DPA_ZERO_RETENTION,
                ),
                max_evidence_age_days=180,
                severity=ObligationSeverity.HIGH,
            )
        )
        obligations.append(
            RegulatoryObligation(
                obligation_id="IN-DPDP-R6-SAFEGUARDS",
                jurisdiction=Jurisdiction.INDIA_DPDP,
                statute_ref="DPDP Act 2023 Sec. 8(5); DPDP Rules 2025 Rule 6",
                title="Reasonable security safeguards, encryption & >=1-year access/inference log retention",
                effective_date=DPDP_PHASE3_DATE,
                required_evidence=(
                    EvidenceType.HASH_CHAIN_AUDIT_LOG,
                    EvidenceType.AI_BOM,
                    EvidenceType.RED_TEAM_RECEIPT,
                ),
                max_evidence_age_days=180,
                severity=ObligationSeverity.BLOCKING,
            )
        )
        obligations.append(
            RegulatoryObligation(
                obligation_id="IN-DPDP-R7-BREACH72H",
                jurisdiction=Jurisdiction.INDIA_DPDP,
                statute_ref="DPDP Act 2023 Sec. 8(6); DPDP Rules 2025 Rule 7",
                title="Immediate DPBI & Data Principal breach notice + 72-hour detailed report",
                effective_date=DPDP_PHASE3_DATE,
                required_evidence=(
                    EvidenceType.BREACH_RUNBOOK_DRILL,
                    EvidenceType.HASH_CHAIN_AUDIT_LOG,
                ),
                max_evidence_age_days=180,
                severity=ObligationSeverity.HIGH,
                breach_sla_hours=72,
            )
        )
        if dpdp.requires_sdf_controls:
            obligations.append(
                RegulatoryObligation(
                    obligation_id="IN-DPDP-R13-SDF",
                    jurisdiction=Jurisdiction.INDIA_DPDP,
                    statute_ref="DPDP Act 2023 Sec. 10; DPDP Rules 2025 Rule 13",
                    title="Significant Data Fiduciary annual DPIA, independent audit & algorithmic due diligence",
                    effective_date=DPDP_PHASE3_DATE,
                    required_evidence=(
                        EvidenceType.DPIA_TRA,
                        EvidenceType.MODEL_CARD,
                        EvidenceType.RED_TEAM_RECEIPT,
                    ),
                    max_evidence_age_days=365,
                    severity=ObligationSeverity.BLOCKING,
                )
            )

    # ------------------------------------------------------------------
    # 4. Sector Overlays (DORA, RBI/SEBI, HIPAA, ISO/IEC 42001)
    # ------------------------------------------------------------------
    for overlay in result.sector_overlays:
        if overlay == SectorOverlay.DORA:
            obligations.append(
                RegulatoryObligation(
                    obligation_id="SEC-DORA-ART28-EXIT",
                    jurisdiction=Jurisdiction.SECTOR_OVERLAY,
                    statute_ref="Reg (EU) 2022/2554 (DORA) Arts. 17, 24 & 28-30",
                    title="ICT third-party exit strategy drill, resilience testing & major-incident trail",
                    effective_date=DORA_EFFECTIVE_DATE,
                    required_evidence=(
                        EvidenceType.DR_EXIT_DRILL,
                        EvidenceType.RED_TEAM_RECEIPT,
                        EvidenceType.HASH_CHAIN_AUDIT_LOG,
                    ),
                    max_evidence_age_days=180,
                    severity=ObligationSeverity.BLOCKING,
                )
            )
        elif overlay == SectorOverlay.RBI_IT_OUTSOURCING:
            obligations.append(
                RegulatoryObligation(
                    obligation_id="SEC-RBI-IT-OUTSOURCING",
                    jurisdiction=Jurisdiction.SECTOR_OVERLAY,
                    statute_ref="RBI Master Direction on Outsourcing of IT Services (2023) & FREE-AI",
                    title="RBI IT outsourcing audit rights, Indian-region log retention & BCP exit drill",
                    effective_date=date(2023, 10, 1),
                    required_evidence=(
                        EvidenceType.DR_EXIT_DRILL,
                        EvidenceType.HASH_CHAIN_AUDIT_LOG,
                        EvidenceType.DPA_ZERO_RETENTION,
                    ),
                    max_evidence_age_days=180,
                    severity=ObligationSeverity.HIGH,
                )
            )
        elif overlay == SectorOverlay.SEBI_CSCRF:
            obligations.append(
                RegulatoryObligation(
                    obligation_id="SEC-SEBI-CSCRF",
                    jurisdiction=Jurisdiction.SECTOR_OVERLAY,
                    statute_ref="SEBI CSCRF (2024) & AI/ML Reporting Circulars",
                    title="SEBI cyber resilience testing, SBOM/AI-BOM inventory & red-team receipt",
                    effective_date=date(2025, 1, 1),
                    required_evidence=(
                        EvidenceType.AI_BOM,
                        EvidenceType.RED_TEAM_RECEIPT,
                        EvidenceType.DR_EXIT_DRILL,
                    ),
                    max_evidence_age_days=180,
                    severity=ObligationSeverity.HIGH,
                )
            )
        elif overlay == SectorOverlay.HIPAA:
            obligations.append(
                RegulatoryObligation(
                    obligation_id="SEC-HIPAA-SECURITY-BAA",
                    jurisdiction=Jurisdiction.SECTOR_OVERLAY,
                    statute_ref="45 CFR Parts 160 & 164 (HIPAA Security & Breach Rules)",
                    title="HIPAA Business Associate Agreement, PHI access audit controls & safeguard proof",
                    effective_date=HIPAA_EFFECTIVE_DATE,
                    required_evidence=(
                        EvidenceType.BAA_SAFEGUARD_ATTESTATION,
                        EvidenceType.HASH_CHAIN_AUDIT_LOG,
                        EvidenceType.BREACH_RUNBOOK_DRILL,
                    ),
                    max_evidence_age_days=365,
                    severity=ObligationSeverity.BLOCKING,
                    breach_sla_hours=1440,  # 60 calendar days = 1,440 hours
                )
            )
        elif overlay == SectorOverlay.ISO_42001:
            obligations.append(
                RegulatoryObligation(
                    obligation_id="SEC-ISO42001-AIMS",
                    jurisdiction=Jurisdiction.SECTOR_OVERLAY,
                    statute_ref="ISO/IEC 42001:2023 Clauses 6, 8, 9 & Annex A",
                    title="AI Management System (AIMS) Model Card, AI-BOM & annual internal audit",
                    effective_date=date(2024, 1, 1),
                    required_evidence=(
                        EvidenceType.MODEL_CARD,
                        EvidenceType.AI_BOM,
                        EvidenceType.AIMS_INTERNAL_AUDIT,
                    ),
                    max_evidence_age_days=365,
                    severity=ObligationSeverity.ADVISORY,
                )
            )

    return tuple(obligations)


# ---------------------------------------------------------------------------
# Quantitative Compliance Engineering Calculators
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AuditStorageSizing:
    """Exact storage footprint for hash-chained regulatory audit logs."""

    monthly_requests: int
    retention_months: int
    total_records: int
    payload_bytes_per_record: int
    hash_overhead_bytes_per_record: int
    effective_bytes_per_record: int
    compression_ratio: float
    uncompressed_bytes: int
    uncompressed_gb_decimal: float
    uncompressed_gib_binary: float
    compressed_bytes: int
    compressed_gb_decimal: float
    compressed_gib_binary: float
    merkle_anchors_count: int
    merkle_anchor_bytes: int
    monthly_cold_storage_usd: float
    annual_cold_storage_usd: float


def compute_audit_log_storage(
    monthly_requests: int,
    retention_months: int,
    payload_bytes_per_record: int = 896,
    store_hex_hashes: bool = True,
    compression_ratio: float = 3.2,
    merkle_anchor_interval_records: int = 10_000,
    cold_storage_usd_per_gb_month: float = 0.023,
) -> AuditStorageSizing:
    """Compute exact uncompressed & compressed audit-log storage in decimal GB and binary GiB.

    Each hash-chained record stores:
      - JSON payload (request_id, timestamp, caller_id, model_sha256, profile_fingerprint,
        prompt_hash, response_hash, policy_decision, token_counts): `payload_bytes_per_record`
      - Chaining hashes (`prev_hash` + `record_hash`): 2 x 64 = 128 ASCII hex bytes
        (or 2 x 32 = 64 raw binary bytes when `store_hex_hashes=False`).
    Periodic Merkle roots (128 bytes each including timestamp & signature) anchor every
    `merkle_anchor_interval_records` entries to prevent whole-log truncation.
    """
    if monthly_requests < 0:
        raise ValueError("monthly_requests must be non-negative")
    if retention_months <= 0:
        raise ValueError("retention_months must be positive")
    if payload_bytes_per_record <= 0:
        raise ValueError("payload_bytes_per_record must be positive")
    if compression_ratio < 1.0:
        raise ValueError("compression_ratio must be >= 1.0")
    if merkle_anchor_interval_records <= 0:
        raise ValueError("merkle_anchor_interval_records must be positive")

    total_records = monthly_requests * retention_months
    hash_overhead = (2 * SHA256_HEX_ASCII_BYTES) if store_hex_hashes else (2 * SHA256_RAW_BYTES)
    effective_per_record = payload_bytes_per_record + hash_overhead

    merkle_anchors = math.ceil(total_records / merkle_anchor_interval_records) if total_records > 0 else 0
    merkle_bytes = merkle_anchors * 128

    uncompressed_bytes = total_records * effective_per_record + merkle_bytes
    # Note: cryptographic hashes have ~8 bits/byte entropy and do not compress,
    # whereas structured JSON payload fields compress by `compression_ratio`.
    compressed_payload_bytes = math.ceil((total_records * payload_bytes_per_record) / compression_ratio)
    compressed_hash_bytes = total_records * hash_overhead + merkle_bytes
    compressed_bytes = compressed_payload_bytes + compressed_hash_bytes

    uncomp_gb = uncompressed_bytes / BYTES_PER_DECIMAL_GB
    uncomp_gib = uncompressed_bytes / BYTES_PER_BINARY_GIB
    comp_gb = compressed_bytes / BYTES_PER_DECIMAL_GB
    comp_gib = compressed_bytes / BYTES_PER_BINARY_GIB

    # Steady-state storage at full retention window (billing uses decimal GB)
    monthly_usd = comp_gb * cold_storage_usd_per_gb_month
    annual_usd = monthly_usd * 12.0

    return AuditStorageSizing(
        monthly_requests=monthly_requests,
        retention_months=retention_months,
        total_records=total_records,
        payload_bytes_per_record=payload_bytes_per_record,
        hash_overhead_bytes_per_record=hash_overhead,
        effective_bytes_per_record=effective_per_record,
        compression_ratio=compression_ratio,
        uncompressed_bytes=uncompressed_bytes,
        uncompressed_gb_decimal=round(uncomp_gb, 4),
        uncompressed_gib_binary=round(uncomp_gib, 4),
        compressed_bytes=compressed_bytes,
        compressed_gb_decimal=round(comp_gb, 4),
        compressed_gib_binary=round(comp_gib, 4),
        merkle_anchors_count=merkle_anchors,
        merkle_anchor_bytes=merkle_bytes,
        monthly_cold_storage_usd=round(monthly_usd, 4),
        annual_cold_storage_usd=round(annual_usd, 2),
    )


@dataclass(frozen=True)
class BreachClockBudget:
    """Deterministic time-budget check against the 72-hour statutory breach SLA."""

    sla_hours: float
    detect_hours: float
    triage_hours: float
    forensic_scope_hours: float
    legal_draft_and_signoff_hours: float
    total_hours: float
    margin_hours: float
    passes_sla: bool


def evaluate_breach_clock(
    detect_hours: float,
    triage_hours: float,
    forensic_scope_hours: float,
    legal_draft_and_signoff_hours: float,
    sla_hours: float = 72.0,
) -> BreachClockBudget:
    """Evaluate whether incident detection + forensics + filing fits within 72h (GDPR Art. 33 / DPDP Rule 7)."""
    for val in (detect_hours, triage_hours, forensic_scope_hours, legal_draft_and_signoff_hours, sla_hours):
        if val < 0:
            raise ValueError("time durations must be non-negative")
    total = detect_hours + triage_hours + forensic_scope_hours + legal_draft_and_signoff_hours
    margin = sla_hours - total
    return BreachClockBudget(
        sla_hours=sla_hours,
        detect_hours=detect_hours,
        triage_hours=triage_hours,
        forensic_scope_hours=forensic_scope_hours,
        legal_draft_and_signoff_hours=legal_draft_and_signoff_hours,
        total_hours=round(total, 2),
        margin_hours=round(margin, 2),
        passes_sla=(total <= sla_hours),
    )
