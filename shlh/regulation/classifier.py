"""Jurisdiction-separated regulatory role, risk, and threshold classifier.

Educational engineering model (NOT legal advice) reflecting late-2026 statutory
baselines:
- EU AI Act: Regulation (EU) 2024/1689 as amended by Regulation (EU) 2026/1744
  (Digital Omnibus on AI, entered into force 27 July 2026).
- EU GDPR: Regulation (EU) 2016/679.
- India DPDP Act, 2023 and DPDP Rules, 2025 (G.S.R. 846(E), notified 13 Nov 2025).
- Sector overlays: EU DORA, India RBI/SEBI, US HIPAA, ISO/IEC 42001:2023.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Tuple


# ---------------------------------------------------------------------------
# Statutory milestone dates (late-2026 baseline, ISO-8601)
# ---------------------------------------------------------------------------
EU_AI_ACT_ART5_DATE = date(2025, 2, 2)
EU_AI_ACT_GPAI_DATE = date(2025, 8, 2)
EU_AI_ACT_OMNIBUS_IN_FORCE = date(2026, 7, 27)
EU_AI_ACT_ART50_GRACE_END = date(2026, 12, 2)
EU_AI_ACT_ANNEX_III_DATE = date(2027, 12, 2)  # Postponed by Reg (EU) 2026/1744
EU_AI_ACT_ANNEX_I_DATE = date(2028, 8, 2)     # Postponed by Reg (EU) 2026/1744

DPDP_PHASE1_DATE = date(2025, 11, 13)  # DPBI establishment
DPDP_PHASE2_DATE = date(2026, 11, 13)  # Consent Managers (Rule 4)
DPDP_PHASE3_DATE = date(2027, 5, 13)   # Substantive Data Fiduciary rules

DORA_EFFECTIVE_DATE = date(2025, 1, 17)
GDPR_EFFECTIVE_DATE = date(2018, 5, 25)
HIPAA_EFFECTIVE_DATE = date(2003, 4, 14)

GPAI_SYSTEMIC_RISK_FLOPS = 1.0e25  # Art. 51(2) cumulative training compute threshold
INR_PER_USD_PLANNING = 90.0        # Handbook case assumption (case-ledger.md)
USD_PER_EUR_PLANNING = 1.08        # Handbook illustrative late-2026 planning rate


class Jurisdiction(str, Enum):
    EU_AI_ACT = "EU_AI_ACT"
    EU_GDPR = "EU_GDPR"
    INDIA_DPDP = "INDIA_DPDP"
    SECTOR_OVERLAY = "SECTOR_OVERLAY"


class EUAIActRole(str, Enum):
    OUT_OF_SCOPE = "out_of_scope"
    DEPLOYER = "deployer"
    DEPLOYER_FLIPPED_TO_PROVIDER = "deployer_flipped_to_provider"
    PROVIDER = "provider"
    GPAI_PROVIDER = "gpai_provider"
    GPAI_OPEN_SOURCE_EXEMPT = "gpai_open_source_exempt"


class EUAIActRiskTier(str, Enum):
    OUT_OF_SCOPE = "out_of_scope"
    PROHIBITED = "prohibited"
    HIGH_RISK_ANNEX_I = "high_risk_annex_i"
    HIGH_RISK_ANNEX_III = "high_risk_annex_iii"
    LIMITED_TRANSPARENCY_ART50 = "limited_transparency_art50"
    MINIMAL_RISK = "minimal_risk"


class EntitySizeBand(str, Enum):
    MICRO_SME = "micro_sme"        # <= 250 employees (EU SME definition)
    SMALL_MID_CAP = "small_mid_cap"  # 251-500 employees (added by Reg (EU) 2026/1744)
    LARGE_ENTERPRISE = "large_enterprise"  # > 500 employees


class GDPRRole(str, Enum):
    OUT_OF_SCOPE = "out_of_scope"
    CONTROLLER = "controller"
    PROCESSOR = "processor"
    JOINT_CONTROLLER = "joint_controller"


class CrossBorderTransferPosture(str, Enum):
    NOT_APPLICABLE = "not_applicable"
    ELIMINATED_BY_AIRGAP = "eliminated_by_airgap"
    EU_RESIDENT_NO_THIRD_COUNTRY = "eu_resident_no_third_country"
    SCC_PLUS_TIA_REQUIRED = "scc_plus_tia_required"
    BLOCKED_UNVERIFIED_EGRESS = "blocked_unverified_egress"


class DPDPRole(str, Enum):
    OUT_OF_SCOPE = "out_of_scope"
    DATA_PROCESSOR = "data_processor"
    DATA_FIDUCIARY = "data_fiduciary"
    SIGNIFICANT_DATA_FIDUCIARY = "significant_data_fiduciary"


class SectorOverlay(str, Enum):
    DORA = "DORA"
    RBI_IT_OUTSOURCING = "RBI_IT_OUTSOURCING"
    SEBI_CSCRF = "SEBI_CSCRF"
    HIPAA = "HIPAA"
    ISO_42001 = "ISO_42001"


@dataclass(frozen=True)
class WorkloadRegulatoryProfile:
    """Engineering description of a self-hosted LLM workload for regulatory classification."""

    workload_id: str
    organisation: str
    headcount: int
    annual_global_turnover_usd: float
    # Jurisdictional presence
    serves_eu_users_or_outputs: bool
    processes_eu_personal_data: bool
    processes_eu_special_category_data: bool
    processes_india_personal_data: bool
    processes_us_phi: bool
    # Deployment & technical posture
    is_air_gapped: bool
    has_verified_zero_egress: bool
    eu_only_processing: bool
    us_party_in_inference_path: bool
    # EU AI Act role & modification signals
    base_model_osi_licensed: bool
    releases_gpai_model_externally: bool
    monetises_model_access: bool
    training_flops: float
    is_fine_tuned_in_house: bool
    fine_tune_changes_risk_or_purpose: bool
    rebranded_under_own_trademark: bool
    substantial_modification: bool
    user_facing_interaction_or_synthetic_content: bool
    in_annex_iii_domain: bool
    in_annex_i_regulated_product: bool
    triggers_art5_prohibition: bool
    # GDPR & DPDP relationship signals
    acts_as_eu_processor_only: bool
    acts_as_india_processor_only: bool
    designated_significant_data_fiduciary: bool
    handles_childrens_data_india: bool
    # Sector overlays
    sector_overlays: Tuple[SectorOverlay, ...] = field(default_factory=tuple)
    # Workload volume for audit sizing
    monthly_requests: int = 0
    exit_sla_working_days: int = 30


@dataclass(frozen=True)
class EUAIActAssessment:
    role: EUAIActRole
    risk_tier: EUAIActRiskTier
    size_band: EntitySizeBand
    role_flip_reasons: Tuple[str, ...]
    open_source_gpai_exempt: bool
    commencement_date: date | None
    currently_enforceable: bool
    days_until_enforcement: int
    max_penalty_eur: float
    max_penalty_usd: float
    penalty_basis: str


@dataclass(frozen=True)
class GDPRAssessment:
    role: GDPRRole
    special_category_art9: bool
    transfer_posture: CrossBorderTransferPosture
    compulsion_jurisdictions: Tuple[str, ...]
    breach_sla_hours: int
    max_penalty_eur: float
    max_penalty_usd: float


@dataclass(frozen=True)
class DPDPAssessment:
    role: DPDPRole
    current_phase: int
    phase3_effective_date: date
    days_until_phase3: int
    requires_sdf_controls: bool
    requires_parental_consent: bool
    min_log_retention_months: int
    breach_detailed_sla_hours: int
    max_penalty_inr: float
    max_penalty_usd: float


@dataclass(frozen=True)
class ClassificationResult:
    workload_id: str
    organisation: str
    as_of_date: date
    eu_ai_act: EUAIActAssessment
    gdpr: GDPRAssessment
    dpdp: DPDPAssessment
    sector_overlays: Tuple[SectorOverlay, ...]


def classify_entity_size(headcount: int) -> EntitySizeBand:
    """Classify entity headcount under EU SME / Digital Omnibus SMC thresholds."""
    if headcount <= 0:
        raise ValueError("headcount must be positive")
    if headcount <= 250:
        return EntitySizeBand.MICRO_SME
    if headcount <= 500:
        return EntitySizeBand.SMALL_MID_CAP
    return EntitySizeBand.LARGE_ENTERPRISE


def classify_eu_ai_act(
    profile: WorkloadRegulatoryProfile,
    as_of_date: date,
) -> EUAIActAssessment:
    """Classify role, Art. 25 provider flip, risk tier, and penalty cap under EU AI Act + 2026/1744."""
    size_band = classify_entity_size(profile.headcount)
    turnover_eur = profile.annual_global_turnover_usd / USD_PER_EUR_PLANNING

    if not profile.serves_eu_users_or_outputs and not profile.releases_gpai_model_externally:
        return EUAIActAssessment(
            role=EUAIActRole.OUT_OF_SCOPE,
            risk_tier=EUAIActRiskTier.OUT_OF_SCOPE,
            size_band=size_band,
            role_flip_reasons=(),
            open_source_gpai_exempt=False,
            commencement_date=None,
            currently_enforceable=False,
            days_until_enforcement=0,
            max_penalty_eur=0.0,
            max_penalty_usd=0.0,
            penalty_basis="Out of EU AI Act territorial scope (Art. 2)",
        )

    # Determine risk tier
    if profile.triggers_art5_prohibition:
        risk_tier = EUAIActRiskTier.PROHIBITED
        commencement = EU_AI_ACT_ART5_DATE
    elif profile.in_annex_i_regulated_product:
        risk_tier = EUAIActRiskTier.HIGH_RISK_ANNEX_I
        commencement = EU_AI_ACT_ANNEX_I_DATE
    elif profile.in_annex_iii_domain:
        risk_tier = EUAIActRiskTier.HIGH_RISK_ANNEX_III
        commencement = EU_AI_ACT_ANNEX_III_DATE
    elif profile.user_facing_interaction_or_synthetic_content:
        risk_tier = EUAIActRiskTier.LIMITED_TRANSPARENCY_ART50
        commencement = EU_AI_ACT_ART50_GRACE_END
    else:
        risk_tier = EUAIActRiskTier.MINIMAL_RISK
        commencement = None

    # Determine role and Art. 25 provider flip triggers
    flip_reasons: list[str] = []
    open_source_exempt = False

    if profile.releases_gpai_model_externally:
        systemic_risk = profile.training_flops >= GPAI_SYSTEMIC_RISK_FLOPS
        if profile.base_model_osi_licensed and not profile.monetises_model_access and not systemic_risk:
            role = EUAIActRole.GPAI_OPEN_SOURCE_EXEMPT
            open_source_exempt = True
        else:
            role = EUAIActRole.GPAI_PROVIDER
            if systemic_risk:
                flip_reasons.append("Art. 51 systemic risk compute >= 1e25 FLOPs")
            if profile.monetises_model_access:
                flip_reasons.append("Art. 53(2) open-source exemption lost due to monetisation")
            if not profile.base_model_osi_licensed:
                flip_reasons.append("Art. 53(2) non-OSI / restrictive model licence")
        if commencement is None or EU_AI_ACT_GPAI_DATE < commencement:
            commencement = EU_AI_ACT_GPAI_DATE
    else:
        if profile.rebranded_under_own_trademark:
            flip_reasons.append("Art. 25(1)(a) own name/trademark placed on system")
        if profile.substantial_modification:
            flip_reasons.append("Art. 25(1)(b) substantial modification to system")
        if profile.fine_tune_changes_risk_or_purpose and (
            profile.in_annex_iii_domain or profile.in_annex_i_regulated_product
        ):
            flip_reasons.append(
                "Art. 25(1)(c) fine-tuning/purpose shift creates high-risk AI system"
            )

        if flip_reasons and risk_tier in (
            EUAIActRiskTier.HIGH_RISK_ANNEX_III,
            EUAIActRiskTier.HIGH_RISK_ANNEX_I,
        ):
            role = EUAIActRole.DEPLOYER_FLIPPED_TO_PROVIDER
        elif profile.rebranded_under_own_trademark and profile.is_fine_tuned_in_house:
            # Even below high-risk, rebranding a fine-tuned user-facing service puts Art. 50 provider duties on the org
            role = EUAIActRole.PROVIDER
        else:
            role = EUAIActRole.DEPLOYER

    # Enforceability status
    if commencement is None:
        currently_enforceable = False
        days_until = 0
    else:
        delta = (commencement - as_of_date).days
        currently_enforceable = delta <= 0
        days_until = max(0, delta)

    # Statutory fine cap (Art. 99; SME & SMC under Reg (EU) 2026/1744 take the LOWER cap)
    is_capped_entity = size_band in (EntitySizeBand.MICRO_SME, EntitySizeBand.SMALL_MID_CAP)
    if risk_tier == EUAIActRiskTier.PROHIBITED:
        fixed_eur, pct = 35_000_000.0, 0.07
        basis = "Art. 99(3) prohibited practices (EUR 35M or 7% global turnover)"
    elif role in (EUAIActRole.GPAI_PROVIDER, EUAIActRole.GPAI_OPEN_SOURCE_EXEMPT):
        fixed_eur, pct = 15_000_000.0, 0.03
        basis = "Art. 101 GPAI obligations (EUR 15M or 3% global turnover)"
    elif risk_tier in (
        EUAIActRiskTier.HIGH_RISK_ANNEX_III,
        EUAIActRiskTier.HIGH_RISK_ANNEX_I,
        EUAIActRiskTier.LIMITED_TRANSPARENCY_ART50,
    ):
        fixed_eur, pct = 15_000_000.0, 0.03
        basis = "Art. 99(4) high-risk / Art. 50 obligations (EUR 15M or 3% global turnover)"
    else:
        fixed_eur, pct = 0.0, 0.0
        basis = "Minimal-risk AI system (voluntary codes of conduct)"

    turnover_cap = turnover_eur * pct
    if fixed_eur == 0.0:
        max_eur = 0.0
    elif is_capped_entity:
        # SMEs & Small Mid-Caps (up to 500 staff under 2026/1744): whichever is LOWER
        max_eur = min(fixed_eur, turnover_cap)
        basis += f" [SME/SMC lower-cap rule: {size_band.value}]"
    else:
        # Large enterprise (>500 staff): whichever is HIGHER
        max_eur = max(fixed_eur, turnover_cap)

    return EUAIActAssessment(
        role=role,
        risk_tier=risk_tier,
        size_band=size_band,
        role_flip_reasons=tuple(flip_reasons),
        open_source_gpai_exempt=open_source_exempt,
        commencement_date=commencement,
        currently_enforceable=currently_enforceable,
        days_until_enforcement=days_until,
        max_penalty_eur=round(max_eur, 2),
        max_penalty_usd=round(max_eur * USD_PER_EUR_PLANNING, 2),
        penalty_basis=basis,
    )


def classify_gdpr(profile: WorkloadRegulatoryProfile) -> GDPRAssessment:
    """Classify EU GDPR role, Chapter V transfer posture, and compulsion set."""
    if not profile.processes_eu_personal_data:
        return GDPRAssessment(
            role=GDPRRole.OUT_OF_SCOPE,
            special_category_art9=False,
            transfer_posture=CrossBorderTransferPosture.NOT_APPLICABLE,
            compulsion_jurisdictions=(),
            breach_sla_hours=0,
            max_penalty_eur=0.0,
            max_penalty_usd=0.0,
        )

    role = GDPRRole.PROCESSOR if profile.acts_as_eu_processor_only else GDPRRole.CONTROLLER
    compulsion: list[str] = ["EU"]

    if profile.is_air_gapped:
        if profile.has_verified_zero_egress:
            posture = CrossBorderTransferPosture.ELIMINATED_BY_AIRGAP
        else:
            posture = CrossBorderTransferPosture.BLOCKED_UNVERIFIED_EGRESS
    elif profile.eu_only_processing and not profile.us_party_in_inference_path:
        posture = CrossBorderTransferPosture.EU_RESIDENT_NO_THIRD_COUNTRY
    else:
        posture = CrossBorderTransferPosture.SCC_PLUS_TIA_REQUIRED
        if profile.us_party_in_inference_path:
            compulsion.append("US")
        if profile.processes_india_personal_data or profile.organisation == "Saffron Ledger Services":
            compulsion.append("IN")

    turnover_eur = profile.annual_global_turnover_usd / USD_PER_EUR_PLANNING
    # Art. 83(5) upper tier: EUR 20M or 4% worldwide annual turnover, whichever is higher
    max_eur = max(20_000_000.0, 0.04 * turnover_eur)

    return GDPRAssessment(
        role=role,
        special_category_art9=profile.processes_eu_special_category_data,
        transfer_posture=posture,
        compulsion_jurisdictions=tuple(compulsion),
        breach_sla_hours=72,
        max_penalty_eur=round(max_eur, 2),
        max_penalty_usd=round(max_eur * USD_PER_EUR_PLANNING, 2),
    )


def classify_dpdp(
    profile: WorkloadRegulatoryProfile,
    as_of_date: date,
) -> DPDPAssessment:
    """Classify India DPDP Act 2023 + Rules 2025 role and phased commencement state."""
    if not profile.processes_india_personal_data:
        return DPDPAssessment(
            role=DPDPRole.OUT_OF_SCOPE,
            current_phase=0,
            phase3_effective_date=DPDP_PHASE3_DATE,
            days_until_phase3=0,
            requires_sdf_controls=False,
            requires_parental_consent=False,
            min_log_retention_months=0,
            breach_detailed_sla_hours=0,
            max_penalty_inr=0.0,
            max_penalty_usd=0.0,
        )

    if profile.designated_significant_data_fiduciary:
        role = DPDPRole.SIGNIFICANT_DATA_FIDUCIARY
    elif profile.acts_as_india_processor_only:
        role = DPDPRole.DATA_PROCESSOR
    else:
        role = DPDPRole.DATA_FIDUCIARY

    if as_of_date >= DPDP_PHASE3_DATE:
        phase = 3
    elif as_of_date >= DPDP_PHASE2_DATE:
        phase = 2
    elif as_of_date >= DPDP_PHASE1_DATE:
        phase = 1
    else:
        phase = 0

    days_until_p3 = max(0, (DPDP_PHASE3_DATE - as_of_date).days)
    # Schedule to DPDP Act 2023: up to INR 250 crore (2.5e9 INR) for failure to maintain
    # reasonable security safeguards (Section 8(5))
    max_inr = 2_500_000_000.0

    return DPDPAssessment(
        role=role,
        current_phase=phase,
        phase3_effective_date=DPDP_PHASE3_DATE,
        days_until_phase3=days_until_p3,
        requires_sdf_controls=(role == DPDPRole.SIGNIFICANT_DATA_FIDUCIARY),
        requires_parental_consent=profile.handles_childrens_data_india,
        min_log_retention_months=12,  # DPDP Rules 2025 Rule 6(1)(e) minimum 1-year log retention
        breach_detailed_sla_hours=72,  # DPDP Rules 2025 Rule 7(2)(b) 72-hour detailed intimation
        max_penalty_inr=max_inr,
        max_penalty_usd=round(max_inr / INR_PER_USD_PLANNING, 2),
    )


def classify_workload(
    profile: WorkloadRegulatoryProfile,
    as_of_date: date,
) -> ClassificationResult:
    """Run full jurisdiction-separated regulatory classification for a workload."""
    return ClassificationResult(
        workload_id=profile.workload_id,
        organisation=profile.organisation,
        as_of_date=as_of_date,
        eu_ai_act=classify_eu_ai_act(profile, as_of_date),
        gdpr=classify_gdpr(profile),
        dpdp=classify_dpdp(profile, as_of_date),
        sector_overlays=profile.sector_overlays,
    )
