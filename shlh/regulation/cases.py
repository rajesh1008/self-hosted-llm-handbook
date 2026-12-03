"""Reference regulatory evidence-map generator for Saffron Ledger, Aldermoor, and Nilgiri Labs.

All organisations, personnel, request volumes, and artefact dates are synthetic/fictional
(continuing workspace/00-plan/case-ledger.md). Statutory commencement timelines reflect
late-2026 primary sources (EU AI Act 2024/1689 + Digital Omnibus 2026/1744, GDPR,
India DPDP Act 2023 + DPDP Rules 2025).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Tuple

from shlh.regulation.classifier import (
    ClassificationResult,
    SectorOverlay,
    WorkloadRegulatoryProfile,
    classify_workload,
)
from shlh.regulation.obligations import (
    AuditStorageSizing,
    EvidenceType,
    RegulatoryObligation,
    compute_audit_log_storage,
    map_obligations,
)
from shlh.regulation.verifier import (
    EvidenceArtifact,
    EvidencePackReport,
    deterministic_sha256,
    verify_evidence_pack,
)

DEFAULT_AUDIT_DATE = date(2026, 12, 3)  # Day after EU AI Act Art. 50 grace period ended


@dataclass(frozen=True)
class EstateWorkloadScenario:
    profile: WorkloadRegulatoryProfile
    active_model_sha256: str
    initial_artifacts: Tuple[EvidenceArtifact, ...]
    remediated_artifacts: Tuple[EvidenceArtifact, ...]


def _sha(label: str) -> str:
    return deterministic_sha256(f"shlh-ch101-synthetic::{label}")


def build_reference_scenarios() -> Tuple[EstateWorkloadScenario, ...]:
    """Build synthetic reference estates for Saffron Ledger, Aldermoor, and Nilgiri Labs."""
    # ------------------------------------------------------------------
    # 1. Saffron Ledger Services — Invoice Extraction (LoRA fine-tuned)
    # ------------------------------------------------------------------
    saffron_inv_model = _sha("saffron/gemma4-26b-invoice-lora:v3")
    saffron_inv_old_model = _sha("saffron/gemma4-26b-invoice-lora:v2")
    saffron_inv = WorkloadRegulatoryProfile(
        workload_id="saffron/invoice_extraction",
        organisation="Saffron Ledger Services",
        headcount=900,
        annual_global_turnover_usd=41_000_000.0,
        serves_eu_users_or_outputs=True,
        processes_eu_personal_data=True,
        processes_eu_special_category_data=False,
        processes_india_personal_data=True,
        processes_us_phi=False,
        is_air_gapped=False,
        has_verified_zero_egress=False,
        eu_only_processing=False,
        us_party_in_inference_path=True,
        base_model_osi_licensed=True,
        releases_gpai_model_externally=False,
        monetises_model_access=False,
        training_flops=1.0e22,
        is_fine_tuned_in_house=True,
        fine_tune_changes_risk_or_purpose=False,
        rebranded_under_own_trademark=False,
        substantial_modification=False,
        user_facing_interaction_or_synthetic_content=False,
        in_annex_iii_domain=False,
        in_annex_i_regulated_product=False,
        triggers_art5_prohibition=False,
        acts_as_eu_processor_only=True,
        acts_as_india_processor_only=True,
        designated_significant_data_fiduciary=False,
        handles_childrens_data_india=False,
        sector_overlays=(SectorOverlay.ISO_42001,),
        monthly_requests=1_200_000,
        exit_sla_working_days=30,
    )
    saffron_inv_initial = (
        EvidenceArtifact(
            "EV-SAF-INV-BOM", EvidenceType.AI_BOM, saffron_inv.workload_id,
            date(2026, 11, 20), 180, _sha("ev-saf-inv-bom"), "Meera Iyer",
            bound_model_sha256=saffron_inv_model,
        ),
        EvidenceArtifact(
            "EV-SAF-INV-MC", EvidenceType.MODEL_CARD, saffron_inv.workload_id,
            date(2026, 11, 20), 180, _sha("ev-saf-inv-mc"), "Meera Iyer",
            bound_model_sha256=saffron_inv_model,
        ),
        # Deliberate Chapter 100/101 defect: red-team receipt expired 18 Nov 2026 AND bound to v2
        EvidenceArtifact(
            "EV-SAF-INV-RT-OLD", EvidenceType.RED_TEAM_RECEIPT, saffron_inv.workload_id,
            date(2026, 5, 22), 180, _sha("ev-saf-inv-rt-old"), "Daniel Okafor",
            bound_model_sha256=saffron_inv_old_model,
        ),
        EvidenceArtifact(
            "EV-SAF-INV-LOG", EvidenceType.HASH_CHAIN_AUDIT_LOG, saffron_inv.workload_id,
            date(2026, 12, 1), 90, _sha("ev-saf-inv-log"), "Platform Gateway",
            bound_model_sha256=saffron_inv_model,
        ),
        EvidenceArtifact(
            "EV-SAF-INV-DPA", EvidenceType.DPA_ZERO_RETENTION, saffron_inv.workload_id,
            date(2026, 9, 15), 365, _sha("ev-saf-inv-dpa"), "Leena Kapoor",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-SAF-INV-TIA", EvidenceType.DPIA_TRA, saffron_inv.workload_id,
            date(2026, 10, 1), 365, _sha("ev-saf-inv-tia"), "Leena Kapoor",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-SAF-INV-EXIT", EvidenceType.DR_EXIT_DRILL, saffron_inv.workload_id,
            date(2026, 11, 10), 180, _sha("ev-saf-inv-exit"), "Rohan Desai",
            bound_model_sha256=saffron_inv_model,
        ),
        EvidenceArtifact(
            "EV-SAF-INV-BREACH", EvidenceType.BREACH_RUNBOOK_DRILL, saffron_inv.workload_id,
            date(2026, 10, 15), 180, _sha("ev-saf-inv-breach"), "Daniel Okafor",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-SAF-INV-AIMS", EvidenceType.AIMS_INTERNAL_AUDIT, saffron_inv.workload_id,
            date(2026, 10, 5), 365, _sha("ev-saf-inv-aims"), "Leena Kapoor",
            requires_model_binding=False,
        ),
        # Deliberate upcoming gap for DPDP Phase 3 (13 May 2027): CONSENT_NOTICE_LOG missing
    )
    saffron_inv_remediated = tuple(
        a for a in saffron_inv_initial if a.artifact_id != "EV-SAF-INV-RT-OLD"
    ) + (
        EvidenceArtifact(
            "EV-SAF-INV-RT-V3", EvidenceType.RED_TEAM_RECEIPT, saffron_inv.workload_id,
            date(2026, 12, 3), 180, _sha("ev-saf-inv-rt-v3"), "Daniel Okafor",
            bound_model_sha256=saffron_inv_model,
        ),
        EvidenceArtifact(
            "EV-SAF-INV-CONSENT", EvidenceType.CONSENT_NOTICE_LOG, saffron_inv.workload_id,
            date(2026, 12, 3), 180, _sha("ev-saf-inv-consent"), "Leena Kapoor",
            requires_model_binding=False,
        ),
    )

    # ------------------------------------------------------------------
    # 2. Saffron Ledger Services — EU Contract Review (GDPR + DORA + Art. 50)
    # ------------------------------------------------------------------
    saffron_cr_model = _sha("saffron/gemma4-31b-eu-standby:v1")
    saffron_cr = WorkloadRegulatoryProfile(
        workload_id="saffron/contract_review_eu",
        organisation="Saffron Ledger Services",
        headcount=900,
        annual_global_turnover_usd=41_000_000.0,
        serves_eu_users_or_outputs=True,
        processes_eu_personal_data=True,
        processes_eu_special_category_data=False,
        processes_india_personal_data=False,
        processes_us_phi=False,
        is_air_gapped=False,
        has_verified_zero_egress=False,
        eu_only_processing=True,
        us_party_in_inference_path=True,  # Incumbent frontier API has US corporate reach (ADR-0002)
        base_model_osi_licensed=True,
        releases_gpai_model_externally=False,
        monetises_model_access=False,
        training_flops=5.0e23,
        is_fine_tuned_in_house=False,
        fine_tune_changes_risk_or_purpose=False,
        rebranded_under_own_trademark=False,
        substantial_modification=False,
        user_facing_interaction_or_synthetic_content=True,
        in_annex_iii_domain=False,
        in_annex_i_regulated_product=False,
        triggers_art5_prohibition=False,
        acts_as_eu_processor_only=True,
        acts_as_india_processor_only=True,
        designated_significant_data_fiduciary=False,
        handles_childrens_data_india=False,
        sector_overlays=(SectorOverlay.DORA, SectorOverlay.ISO_42001),
        monthly_requests=2_400,  # 40% of 6,000 monthly contract reviews are EU clients
        exit_sla_working_days=30,
    )
    saffron_cr_initial = (
        EvidenceArtifact(
            "EV-SAF-CR-BOM", EvidenceType.AI_BOM, saffron_cr.workload_id,
            date(2026, 11, 28), 180, _sha("ev-saf-cr-bom"), "Meera Iyer",
            bound_model_sha256=saffron_cr_model,
        ),
        EvidenceArtifact(
            "EV-SAF-CR-MC", EvidenceType.MODEL_CARD, saffron_cr.workload_id,
            date(2026, 11, 28), 180, _sha("ev-saf-cr-mc"), "Meera Iyer",
            bound_model_sha256=saffron_cr_model,
        ),
        EvidenceArtifact(
            "EV-SAF-CR-LOG", EvidenceType.HASH_CHAIN_AUDIT_LOG, saffron_cr.workload_id,
            date(2026, 12, 2), 90, _sha("ev-saf-cr-log"), "EU Gateway",
            bound_model_sha256=saffron_cr_model,
        ),
        EvidenceArtifact(
            "EV-SAF-CR-RT", EvidenceType.RED_TEAM_RECEIPT, saffron_cr.workload_id,
            date(2026, 11, 15), 180, _sha("ev-saf-cr-rt"), "Daniel Okafor",
            bound_model_sha256=saffron_cr_model,
        ),
        EvidenceArtifact(
            "EV-SAF-CR-DPA", EvidenceType.DPA_ZERO_RETENTION, saffron_cr.workload_id,
            date(2026, 11, 26), 365, _sha("ev-saf-cr-dpa"), "Leena Kapoor",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-SAF-CR-TIA", EvidenceType.DPIA_TRA, saffron_cr.workload_id,
            date(2026, 11, 26), 365, _sha("ev-saf-cr-tia"), "Leena Kapoor",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-SAF-CR-EXIT", EvidenceType.DR_EXIT_DRILL, saffron_cr.workload_id,
            date(2026, 11, 29), 180, _sha("ev-saf-cr-exit"), "Meera Iyer",
            bound_model_sha256=saffron_cr_model,
        ),
        EvidenceArtifact(
            "EV-SAF-CR-BREACH", EvidenceType.BREACH_RUNBOOK_DRILL, saffron_cr.workload_id,
            date(2026, 10, 20), 180, _sha("ev-saf-cr-breach"), "Daniel Okafor",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-SAF-CR-AIMS", EvidenceType.AIMS_INTERNAL_AUDIT, saffron_cr.workload_id,
            date(2026, 10, 5), 365, _sha("ev-saf-cr-aims"), "Leena Kapoor",
            requires_model_binding=False,
        ),
        # Missing TRANSPARENCY_NOTICE as of 3 Dec 2026 (Art. 50 grace ended 2 Dec 2026!)
    )
    saffron_cr_remediated = saffron_cr_initial + (
        EvidenceArtifact(
            "EV-SAF-CR-ART50", EvidenceType.TRANSPARENCY_NOTICE, saffron_cr.workload_id,
            date(2026, 12, 3), 180, _sha("ev-saf-cr-art50"), "Leena Kapoor",
            bound_model_sha256=saffron_cr_model,
        ),
    )

    # ------------------------------------------------------------------
    # 3. Saffron Ledger Services — Saffron Ask Portal (DPDP Fiduciary + Art. 50)
    # ------------------------------------------------------------------
    saffron_ask_model = _sha("saffron/gpt-oss-20b-ask:v1")
    saffron_ask = WorkloadRegulatoryProfile(
        workload_id="saffron/saffron_ask_portal",
        organisation="Saffron Ledger Services",
        headcount=900,
        annual_global_turnover_usd=41_000_000.0,
        serves_eu_users_or_outputs=True,
        processes_eu_personal_data=True,
        processes_eu_special_category_data=False,
        processes_india_personal_data=True,
        processes_us_phi=False,
        is_air_gapped=False,
        has_verified_zero_egress=False,
        eu_only_processing=False,
        us_party_in_inference_path=False,
        base_model_osi_licensed=True,
        releases_gpai_model_externally=False,
        monetises_model_access=False,
        training_flops=2.0e23,
        is_fine_tuned_in_house=False,
        fine_tune_changes_risk_or_purpose=False,
        rebranded_under_own_trademark=False,
        substantial_modification=False,
        user_facing_interaction_or_synthetic_content=True,
        in_annex_iii_domain=False,
        in_annex_i_regulated_product=False,
        triggers_art5_prohibition=False,
        acts_as_eu_processor_only=False,
        acts_as_india_processor_only=False,
        designated_significant_data_fiduciary=True,  # Planning posture if notified as SDF
        handles_childrens_data_india=False,
        sector_overlays=(SectorOverlay.RBI_IT_OUTSOURCING, SectorOverlay.ISO_42001),
        monthly_requests=180_000,
        exit_sla_working_days=30,
    )
    saffron_ask_initial = (
        EvidenceArtifact(
            "EV-SAF-ASK-BOM", EvidenceType.AI_BOM, saffron_ask.workload_id,
            date(2026, 11, 28), 180, _sha("ev-saf-ask-bom"), "Meera Iyer",
            bound_model_sha256=saffron_ask_model,
        ),
        EvidenceArtifact(
            "EV-SAF-ASK-MC", EvidenceType.MODEL_CARD, saffron_ask.workload_id,
            date(2026, 11, 28), 180, _sha("ev-saf-ask-mc"), "Meera Iyer",
            bound_model_sha256=saffron_ask_model,
        ),
        EvidenceArtifact(
            "EV-SAF-ASK-LOG", EvidenceType.HASH_CHAIN_AUDIT_LOG, saffron_ask.workload_id,
            date(2026, 12, 2), 90, _sha("ev-saf-ask-log"), "Gateway",
            bound_model_sha256=saffron_ask_model,
        ),
        EvidenceArtifact(
            "EV-SAF-ASK-RT", EvidenceType.RED_TEAM_RECEIPT, saffron_ask.workload_id,
            date(2026, 11, 25), 180, _sha("ev-saf-ask-rt"), "Daniel Okafor",
            bound_model_sha256=saffron_ask_model,
        ),
        EvidenceArtifact(
            "EV-SAF-ASK-DPA", EvidenceType.DPA_ZERO_RETENTION, saffron_ask.workload_id,
            date(2026, 11, 20), 365, _sha("ev-saf-ask-dpa"), "Leena Kapoor",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-SAF-ASK-TIA", EvidenceType.DPIA_TRA, saffron_ask.workload_id,
            date(2026, 11, 20), 365, _sha("ev-saf-ask-tia"), "Leena Kapoor",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-SAF-ASK-EXIT", EvidenceType.DR_EXIT_DRILL, saffron_ask.workload_id,
            date(2026, 11, 18), 180, _sha("ev-saf-ask-exit"), "Rohan Desai",
            bound_model_sha256=saffron_ask_model,
        ),
        EvidenceArtifact(
            "EV-SAF-ASK-BREACH", EvidenceType.BREACH_RUNBOOK_DRILL, saffron_ask.workload_id,
            date(2026, 10, 15), 180, _sha("ev-saf-ask-breach"), "Daniel Okafor",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-SAF-ASK-AIMS", EvidenceType.AIMS_INTERNAL_AUDIT, saffron_ask.workload_id,
            date(2026, 10, 5), 365, _sha("ev-saf-ask-aims"), "Leena Kapoor",
            requires_model_binding=False,
        ),
        # Missing TRANSPARENCY_NOTICE (enforceable now) and CONSENT_NOTICE_LOG (DPDP Phase 3)
    )
    saffron_ask_remediated = saffron_ask_initial + (
        EvidenceArtifact(
            "EV-SAF-ASK-ART50", EvidenceType.TRANSPARENCY_NOTICE, saffron_ask.workload_id,
            date(2026, 12, 3), 180, _sha("ev-saf-ask-art50"), "Leena Kapoor",
            bound_model_sha256=saffron_ask_model,
        ),
        EvidenceArtifact(
            "EV-SAF-ASK-CONSENT", EvidenceType.CONSENT_NOTICE_LOG, saffron_ask.workload_id,
            date(2026, 12, 3), 180, _sha("ev-saf-ask-consent"), "Leena Kapoor",
            requires_model_binding=False,
        ),
    )

    # ------------------------------------------------------------------
    # 4. Aldermoor Health Data GmbH — Air-Gapped Clinical Records Summarisation
    # ------------------------------------------------------------------
    aldermoor_model = _sha("aldermoor/gpt-oss-120b-mxfp4-osi:v1")
    aldermoor_airgap = WorkloadRegulatoryProfile(
        workload_id="aldermoor/records_summarisation_airgap",
        organisation="Aldermoor Health Data GmbH",
        headcount=320,  # Synthetic planning assumption: Small Mid-Cap (251-500) under 2026/1744
        annual_global_turnover_usd=28_000_000.0,
        serves_eu_users_or_outputs=True,
        processes_eu_personal_data=True,
        processes_eu_special_category_data=True,  # Art. 9 health data
        processes_india_personal_data=False,
        processes_us_phi=False,
        is_air_gapped=True,
        has_verified_zero_egress=True,  # Eliminates GDPR Chapter V third-country transfer risk
        eu_only_processing=True,
        us_party_in_inference_path=False,
        base_model_osi_licensed=True,   # Strict OSI-only rule in Leipzig air gap
        releases_gpai_model_externally=False,
        monetises_model_access=False,
        training_flops=1.2e24,
        is_fine_tuned_in_house=False,
        fine_tune_changes_risk_or_purpose=False,
        rebranded_under_own_trademark=False,
        substantial_modification=False,
        user_facing_interaction_or_synthetic_content=True,
        in_annex_iii_domain=True,  # Hospital triage/clinical access workflow boundary
        in_annex_i_regulated_product=False,
        triggers_art5_prohibition=False,
        acts_as_eu_processor_only=True,
        acts_as_india_processor_only=False,
        designated_significant_data_fiduciary=False,
        handles_childrens_data_india=False,
        sector_overlays=(SectorOverlay.ISO_42001,),
        monthly_requests=150_000,
        exit_sla_working_days=60,
    )
    aldermoor_initial = (
        EvidenceArtifact(
            "EV-ALD-BOM", EvidenceType.AI_BOM, aldermoor_airgap.workload_id,
            date(2026, 11, 28), 180, _sha("ev-ald-bom"), "Aldermoor Change Board",
            bound_model_sha256=aldermoor_model,
        ),
        EvidenceArtifact(
            "EV-ALD-MC", EvidenceType.MODEL_CARD, aldermoor_airgap.workload_id,
            date(2026, 11, 28), 180, _sha("ev-ald-mc"), "Aldermoor Change Board",
            bound_model_sha256=aldermoor_model,
        ),
        EvidenceArtifact(
            "EV-ALD-LOG", EvidenceType.HASH_CHAIN_AUDIT_LOG, aldermoor_airgap.workload_id,
            date(2026, 12, 2), 90, _sha("ev-ald-log"), "Airgap Gateway",
            bound_model_sha256=aldermoor_model,
        ),
        EvidenceArtifact(
            "EV-ALD-RT", EvidenceType.RED_TEAM_RECEIPT, aldermoor_airgap.workload_id,
            date(2026, 11, 10), 180, _sha("ev-ald-rt"), "Leipzig SecOps",
            bound_model_sha256=aldermoor_model,
        ),
        EvidenceArtifact(
            "EV-ALD-DPA", EvidenceType.DPA_ZERO_RETENTION, aldermoor_airgap.workload_id,
            date(2026, 9, 1), 365, _sha("ev-ald-dpa"), "Aldermoor DPO",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-ALD-DPIA", EvidenceType.DPIA_TRA, aldermoor_airgap.workload_id,
            date(2026, 10, 15), 365, _sha("ev-ald-dpia"), "Aldermoor DPO",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-ALD-BREACH", EvidenceType.BREACH_RUNBOOK_DRILL, aldermoor_airgap.workload_id,
            date(2026, 11, 1), 180, _sha("ev-ald-breach"), "Leipzig SecOps",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-ALD-ART50", EvidenceType.TRANSPARENCY_NOTICE, aldermoor_airgap.workload_id,
            date(2026, 11, 25), 180, _sha("ev-ald-art50"), "Aldermoor DPO",
            bound_model_sha256=aldermoor_model,
        ),
        EvidenceArtifact(
            "EV-ALD-AIMS", EvidenceType.AIMS_INTERNAL_AUDIT, aldermoor_airgap.workload_id,
            date(2026, 10, 1), 365, _sha("ev-ald-aims"), "Aldermoor Change Board",
            requires_model_binding=False,
        ),
        # Deliberate defect: zero-egress proof expired 95 days ago (valid_days=90)
        EvidenceArtifact(
            "EV-ALD-EGRESS-OLD", EvidenceType.ZERO_EGRESS_PROOF, aldermoor_airgap.workload_id,
            date(2026, 8, 25), 90, _sha("ev-ald-egress-old"), "Leipzig Network Audit",
            bound_model_sha256=aldermoor_model,
        ),
    )
    aldermoor_remediated = tuple(
        a for a in aldermoor_initial if a.artifact_id != "EV-ALD-EGRESS-OLD"
    ) + (
        EvidenceArtifact(
            "EV-ALD-EGRESS-DEC", EvidenceType.ZERO_EGRESS_PROOF, aldermoor_airgap.workload_id,
            date(2026, 12, 3), 90, _sha("ev-ald-egress-dec"), "Leipzig Network Audit",
            bound_model_sha256=aldermoor_model,
        ),
    )

    # ------------------------------------------------------------------
    # 5. Aldermoor Hypothetical Fine-Tuned Triage Classifier (Art. 25 Flip Demo)
    # ------------------------------------------------------------------
    aldermoor_flip_model = _sha("aldermoor/clinical-triage-ft:v1")
    aldermoor_flip = WorkloadRegulatoryProfile(
        workload_id="aldermoor/clinical_triage_finetuned_demo",
        organisation="Aldermoor Health Data GmbH",
        headcount=320,
        annual_global_turnover_usd=28_000_000.0,
        serves_eu_users_or_outputs=True,
        processes_eu_personal_data=True,
        processes_eu_special_category_data=True,
        processes_india_personal_data=False,
        processes_us_phi=False,
        is_air_gapped=True,
        has_verified_zero_egress=True,
        eu_only_processing=True,
        us_party_in_inference_path=False,
        base_model_osi_licensed=True,
        releases_gpai_model_externally=False,
        monetises_model_access=False,
        training_flops=1.2e24,
        is_fine_tuned_in_house=True,
        fine_tune_changes_risk_or_purpose=True,  # Shifts GPAI into Annex III emergency triage!
        rebranded_under_own_trademark=True,
        substantial_modification=True,
        user_facing_interaction_or_synthetic_content=True,
        in_annex_iii_domain=True,
        in_annex_i_regulated_product=False,
        triggers_art5_prohibition=False,
        acts_as_eu_processor_only=False,
        acts_as_india_processor_only=False,
        designated_significant_data_fiduciary=False,
        handles_childrens_data_india=False,
        sector_overlays=(SectorOverlay.ISO_42001,),
        monthly_requests=40_000,
        exit_sla_working_days=60,
    )
    aldermoor_flip_initial = (
        EvidenceArtifact(
            "EV-ALD-FT-BOM", EvidenceType.AI_BOM, aldermoor_flip.workload_id,
            date(2026, 12, 1), 180, _sha("ev-ald-ft-bom"), "Aldermoor Change Board",
            bound_model_sha256=aldermoor_flip_model,
        ),
        EvidenceArtifact(
            "EV-ALD-FT-MC", EvidenceType.MODEL_CARD, aldermoor_flip.workload_id,
            date(2026, 12, 1), 180, _sha("ev-ald-ft-mc"), "Aldermoor Change Board",
            bound_model_sha256=aldermoor_flip_model,
        ),
        EvidenceArtifact(
            "EV-ALD-FT-LOG", EvidenceType.HASH_CHAIN_AUDIT_LOG, aldermoor_flip.workload_id,
            date(2026, 12, 2), 90, _sha("ev-ald-ft-log"), "Airgap Gateway",
            bound_model_sha256=aldermoor_flip_model,
        ),
        EvidenceArtifact(
            "EV-ALD-FT-RT", EvidenceType.RED_TEAM_RECEIPT, aldermoor_flip.workload_id,
            date(2026, 12, 1), 180, _sha("ev-ald-ft-rt"), "Leipzig SecOps",
            bound_model_sha256=aldermoor_flip_model,
        ),
        EvidenceArtifact(
            "EV-ALD-FT-DPA", EvidenceType.DPA_ZERO_RETENTION, aldermoor_flip.workload_id,
            date(2026, 11, 1), 365, _sha("ev-ald-ft-dpa"), "Aldermoor DPO",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-ALD-FT-DPIA", EvidenceType.DPIA_TRA, aldermoor_flip.workload_id,
            date(2026, 11, 1), 365, _sha("ev-ald-ft-dpia"), "Aldermoor DPO",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-ALD-FT-EGRESS", EvidenceType.ZERO_EGRESS_PROOF, aldermoor_flip.workload_id,
            date(2026, 12, 1), 90, _sha("ev-ald-ft-egress"), "Leipzig Network Audit",
            bound_model_sha256=aldermoor_flip_model,
        ),
        EvidenceArtifact(
            "EV-ALD-FT-BREACH", EvidenceType.BREACH_RUNBOOK_DRILL, aldermoor_flip.workload_id,
            date(2026, 11, 1), 180, _sha("ev-ald-ft-breach"), "Leipzig SecOps",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-ALD-FT-ART50", EvidenceType.TRANSPARENCY_NOTICE, aldermoor_flip.workload_id,
            date(2026, 12, 1), 180, _sha("ev-ald-ft-art50"), "Aldermoor DPO",
            bound_model_sha256=aldermoor_flip_model,
        ),
        EvidenceArtifact(
            "EV-ALD-FT-AIMS", EvidenceType.AIMS_INTERNAL_AUDIT, aldermoor_flip.workload_id,
            date(2026, 11, 1), 365, _sha("ev-ald-ft-aims"), "Aldermoor Change Board",
            requires_model_binding=False,
        ),
        # Deliberate upcoming gap before 2 Dec 2027: ANNEX_IV_TECH_FILE missing!
    )
    aldermoor_flip_remediated = aldermoor_flip_initial + (
        EvidenceArtifact(
            "EV-ALD-FT-ANNEX4", EvidenceType.ANNEX_IV_TECH_FILE, aldermoor_flip.workload_id,
            date(2026, 12, 3), 180, _sha("ev-ald-ft-annex4"), "Aldermoor QA",
            bound_model_sha256=aldermoor_flip_model,
        ),
    )

    # ------------------------------------------------------------------
    # 6. Nilgiri Labs — Hosted Agent API (Micro-SME + India DPDP + EU Art. 50)
    # ------------------------------------------------------------------
    nilgiri_model = _sha("nilgiri/gemma4-26b-diff-ft:v1")
    nilgiri_api = WorkloadRegulatoryProfile(
        workload_id="nilgiri/hosted_agent_api",
        organisation="Nilgiri Labs",
        headcount=6,
        annual_global_turnover_usd=660_000.0,  # ~USD 55k/mo Oct 2026 annualised
        serves_eu_users_or_outputs=True,
        processes_eu_personal_data=False,
        processes_eu_special_category_data=False,
        processes_india_personal_data=True,
        processes_us_phi=False,
        is_air_gapped=False,
        has_verified_zero_egress=False,
        eu_only_processing=False,
        us_party_in_inference_path=False,
        base_model_osi_licensed=True,
        releases_gpai_model_externally=False,
        monetises_model_access=True,
        training_flops=8.0e22,
        is_fine_tuned_in_house=True,
        fine_tune_changes_risk_or_purpose=False,
        rebranded_under_own_trademark=True,
        substantial_modification=False,
        user_facing_interaction_or_synthetic_content=True,
        in_annex_iii_domain=False,
        in_annex_i_regulated_product=False,
        triggers_art5_prohibition=False,
        acts_as_eu_processor_only=False,
        acts_as_india_processor_only=False,
        designated_significant_data_fiduciary=False,
        handles_childrens_data_india=False,
        sector_overlays=(),
        monthly_requests=85_000,
        exit_sla_working_days=50,
    )
    nilgiri_initial = (
        EvidenceArtifact(
            "EV-NIL-BOM", EvidenceType.AI_BOM, nilgiri_api.workload_id,
            date(2026, 11, 28), 180, _sha("ev-nil-bom"), "Nilgiri CTO",
            bound_model_sha256=nilgiri_model,
        ),
        EvidenceArtifact(
            "EV-NIL-MC", EvidenceType.MODEL_CARD, nilgiri_api.workload_id,
            date(2026, 11, 28), 180, _sha("ev-nil-mc"), "Nilgiri CTO",
            bound_model_sha256=nilgiri_model,
        ),
        EvidenceArtifact(
            "EV-NIL-ART50", EvidenceType.TRANSPARENCY_NOTICE, nilgiri_api.workload_id,
            date(2026, 11, 30), 180, _sha("ev-nil-art50"), "Nilgiri CTO",
            bound_model_sha256=nilgiri_model,
        ),
        EvidenceArtifact(
            "EV-NIL-LOG", EvidenceType.HASH_CHAIN_AUDIT_LOG, nilgiri_api.workload_id,
            date(2026, 12, 1), 90, _sha("ev-nil-log"), "Nilgiri Gateway",
            bound_model_sha256=nilgiri_model,
        ),
        # Upcoming DPDP Phase 3 gaps: CONSENT_NOTICE_LOG, DPA_ZERO_RETENTION, RED_TEAM_RECEIPT, BREACH_RUNBOOK_DRILL
    )
    nilgiri_remediated = nilgiri_initial + (
        EvidenceArtifact(
            "EV-NIL-CONSENT", EvidenceType.CONSENT_NOTICE_LOG, nilgiri_api.workload_id,
            date(2026, 12, 3), 180, _sha("ev-nil-consent"), "Nilgiri CTO",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-NIL-DPA", EvidenceType.DPA_ZERO_RETENTION, nilgiri_api.workload_id,
            date(2026, 12, 3), 365, _sha("ev-nil-dpa"), "Nilgiri CTO",
            requires_model_binding=False,
        ),
        EvidenceArtifact(
            "EV-NIL-RT", EvidenceType.RED_TEAM_RECEIPT, nilgiri_api.workload_id,
            date(2026, 12, 3), 180, _sha("ev-nil-rt"), "Nilgiri CTO",
            bound_model_sha256=nilgiri_model,
        ),
        EvidenceArtifact(
            "EV-NIL-BREACH", EvidenceType.BREACH_RUNBOOK_DRILL, nilgiri_api.workload_id,
            date(2026, 12, 3), 180, _sha("ev-nil-breach"), "Nilgiri CTO",
            requires_model_binding=False,
        ),
    )

    return (
        EstateWorkloadScenario(saffron_inv, saffron_inv_model, saffron_inv_initial, saffron_inv_remediated),
        EstateWorkloadScenario(saffron_cr, saffron_cr_model, saffron_cr_initial, saffron_cr_remediated),
        EstateWorkloadScenario(saffron_ask, saffron_ask_model, saffron_ask_initial, saffron_ask_remediated),
        EstateWorkloadScenario(aldermoor_airgap, aldermoor_model, aldermoor_initial, aldermoor_remediated),
        EstateWorkloadScenario(aldermoor_flip, aldermoor_flip_model, aldermoor_flip_initial, aldermoor_flip_remediated),
        EstateWorkloadScenario(nilgiri_api, nilgiri_model, nilgiri_initial, nilgiri_remediated),
    )


@dataclass(frozen=True)
class WorkloadEvidenceMapResult:
    workload_id: str
    organisation: str
    classification: ClassificationResult
    obligations: Tuple[RegulatoryObligation, ...]
    initial_report: EvidencePackReport
    remediated_report: EvidencePackReport
    audit_storage_12m: AuditStorageSizing


def generate_estate_evidence_map(
    as_of_date: date = DEFAULT_AUDIT_DATE,
) -> Tuple[WorkloadEvidenceMapResult, ...]:
    """Generate the full jurisdiction-separated Regulatory Evidence Map for all reference estates."""
    results: List[WorkloadEvidenceMapResult] = []
    for scenario in build_reference_scenarios():
        cls = classify_workload(scenario.profile, as_of_date)
        obs = map_obligations(cls)
        init_rep = verify_evidence_pack(
            workload_id=scenario.profile.workload_id,
            obligations=obs,
            artifacts=scenario.initial_artifacts,
            as_of_date=as_of_date,
            current_model_sha256=scenario.active_model_sha256,
        )
        rem_rep = verify_evidence_pack(
            workload_id=scenario.profile.workload_id,
            obligations=obs,
            artifacts=scenario.remediated_artifacts,
            as_of_date=as_of_date,
            current_model_sha256=scenario.active_model_sha256,
        )
        storage = compute_audit_log_storage(
            monthly_requests=scenario.profile.monthly_requests,
            retention_months=12,
        )
        results.append(
            WorkloadEvidenceMapResult(
                workload_id=scenario.profile.workload_id,
                organisation=scenario.profile.organisation,
                classification=cls,
                obligations=obs,
                initial_report=init_rep,
                remediated_report=rem_rep,
                audit_storage_12m=storage,
            )
        )
    return tuple(results)
