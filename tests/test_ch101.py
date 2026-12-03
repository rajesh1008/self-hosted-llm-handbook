"""Comprehensive test suite for Unit 101 (shlh.regulation & Lab O)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.regulation import (
    ArtifactStatus,
    BYTES_PER_BINARY_GIB,
    BYTES_PER_DECIMAL_GB,
    CrossBorderTransferPosture,
    DEFAULT_AUDIT_DATE,
    DPDP_PHASE2_DATE,
    DPDP_PHASE3_DATE,
    DPDPRole,
    EU_AI_ACT_ANNEX_I_DATE,
    EU_AI_ACT_ANNEX_III_DATE,
    EU_AI_ACT_ART50_GRACE_END,
    EUAIActRiskTier,
    EUAIActRole,
    EntitySizeBand,
    EvidenceArtifact,
    EvidenceType,
    GDPRRole,
    GPAI_SYSTEMIC_RISK_FLOPS,
    Jurisdiction,
    PackVerdict,
    SectorOverlay,
    WorkloadRegulatoryProfile,
    build_hash_chain,
    classify_dpdp,
    classify_entity_size,
    classify_eu_ai_act,
    classify_gdpr,
    classify_workload,
    compute_audit_log_storage,
    deterministic_sha256,
    evaluate_breach_clock,
    generate_estate_evidence_map,
    is_valid_sha256,
    map_obligations,
    verify_evidence_pack,
    verify_hash_chain,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


def _base_profile(**overrides) -> WorkloadRegulatoryProfile:
    defaults = dict(
        workload_id="test/workload",
        organisation="Test Org",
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
        training_flops=1.0e23,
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
        sector_overlays=(),
        monthly_requests=100_000,
        exit_sla_working_days=30,
    )
    defaults.update(overrides)
    return WorkloadRegulatoryProfile(**defaults)


# ---------------------------------------------------------------------------
# 1. Entity size & Digital Omnibus (2026/1744) SMC penalty cap rules
# ---------------------------------------------------------------------------

def test_entity_size_bands_and_invalid_headcount():
    assert classify_entity_size(6) == EntitySizeBand.MICRO_SME
    assert classify_entity_size(250) == EntitySizeBand.MICRO_SME
    assert classify_entity_size(251) == EntitySizeBand.SMALL_MID_CAP
    assert classify_entity_size(500) == EntitySizeBand.SMALL_MID_CAP
    assert classify_entity_size(501) == EntitySizeBand.LARGE_ENTERPRISE
    with pytest.raises(ValueError):
        classify_entity_size(0)


def test_smc_takes_lower_penalty_cap_while_enterprise_takes_higher():
    smc = _base_profile(headcount=320, annual_global_turnover_usd=28_000_000.0)
    ent = _base_profile(headcount=900, annual_global_turnover_usd=41_000_000.0)
    res_smc = classify_eu_ai_act(smc, DEFAULT_AUDIT_DATE)
    res_ent = classify_eu_ai_act(ent, DEFAULT_AUDIT_DATE)
    # 3% of (28M / 1.08) = EUR 777,777.78 < EUR 15M -> SMC gets the LOWER cap
    assert res_smc.size_band == EntitySizeBand.SMALL_MID_CAP
    assert pytest.approx(res_smc.max_penalty_eur, rel=1e-4) == (28_000_000.0 / 1.08) * 0.03
    # Large enterprise (>500 staff) gets HIGHER of EUR 15M or 3% turnover -> EUR 15,000,000
    assert res_ent.size_band == EntitySizeBand.LARGE_ENTERPRISE
    assert res_ent.max_penalty_eur == 15_000_000.0


# ---------------------------------------------------------------------------
# 2. EU AI Act Art. 25 provider flip, GPAI open-source exemption & timelines
# ---------------------------------------------------------------------------

def test_art25_deployer_flips_to_provider_on_high_risk_finetune_or_rebrand():
    plain_deployer = _base_profile(in_annex_iii_domain=True)
    flipped = _base_profile(
        in_annex_iii_domain=True,
        is_fine_tuned_in_house=True,
        fine_tune_changes_risk_or_purpose=True,
        rebranded_under_own_trademark=True,
    )
    a_dep = classify_eu_ai_act(plain_deployer, DEFAULT_AUDIT_DATE)
    a_flip = classify_eu_ai_act(flipped, DEFAULT_AUDIT_DATE)
    assert a_dep.role == EUAIActRole.DEPLOYER
    assert a_flip.role == EUAIActRole.DEPLOYER_FLIPPED_TO_PROVIDER
    assert len(a_flip.role_flip_reasons) >= 2
    assert a_flip.commencement_date == EU_AI_ACT_ANNEX_III_DATE
    assert not a_flip.currently_enforceable  # 2 Dec 2027 > 3 Dec 2026
    assert a_flip.days_until_enforcement == 364


def test_annex_i_commencement_date_postponed_to_aug_2028():
    p = _base_profile(in_annex_i_regulated_product=True)
    res = classify_eu_ai_act(p, DEFAULT_AUDIT_DATE)
    assert res.risk_tier == EUAIActRiskTier.HIGH_RISK_ANNEX_I
    assert res.commencement_date == EU_AI_ACT_ANNEX_I_DATE
    assert not res.currently_enforceable


def test_art50_grace_period_boundary_2_dec_vs_3_dec_2026():
    p = _base_profile(user_facing_interaction_or_synthetic_content=True)
    before = classify_eu_ai_act(p, date(2026, 12, 1))
    on_day = classify_eu_ai_act(p, EU_AI_ACT_ART50_GRACE_END)
    after = classify_eu_ai_act(p, date(2026, 12, 3))
    assert not before.currently_enforceable and before.days_until_enforcement == 1
    assert on_day.currently_enforceable and on_day.days_until_enforcement == 0
    assert after.currently_enforceable and after.days_until_enforcement == 0


def test_gpai_open_source_exemption_and_disqualifiers():
    exempt_p = _base_profile(
        releases_gpai_model_externally=True,
        base_model_osi_licensed=True,
        monetises_model_access=False,
        training_flops=5.0e23,
    )
    monetised_p = _base_profile(
        releases_gpai_model_externally=True,
        base_model_osi_licensed=True,
        monetises_model_access=True,
        training_flops=5.0e23,
    )
    systemic_p = _base_profile(
        releases_gpai_model_externally=True,
        base_model_osi_licensed=True,
        monetises_model_access=False,
        training_flops=GPAI_SYSTEMIC_RISK_FLOPS,
    )
    assert classify_eu_ai_act(exempt_p, DEFAULT_AUDIT_DATE).role == EUAIActRole.GPAI_OPEN_SOURCE_EXEMPT
    assert classify_eu_ai_act(monetised_p, DEFAULT_AUDIT_DATE).role == EUAIActRole.GPAI_PROVIDER
    assert classify_eu_ai_act(systemic_p, DEFAULT_AUDIT_DATE).role == EUAIActRole.GPAI_PROVIDER


def test_art5_prohibited_practice_hard_block_and_highest_penalty():
    p = _base_profile(triggers_art5_prohibition=True, headcount=900)
    res = classify_eu_ai_act(p, DEFAULT_AUDIT_DATE)
    assert res.risk_tier == EUAIActRiskTier.PROHIBITED
    assert res.currently_enforceable
    assert res.max_penalty_eur == 35_000_000.0


# ---------------------------------------------------------------------------
# 3. EU GDPR Chapter V & India DPDP phased commencement
# ---------------------------------------------------------------------------

def test_gdpr_airgap_eliminates_third_country_transfer_only_when_verified():
    verified = _base_profile(is_air_gapped=True, has_verified_zero_egress=True, eu_only_processing=True)
    unverified = _base_profile(is_air_gapped=True, has_verified_zero_egress=False, eu_only_processing=True)
    us_api = _base_profile(is_air_gapped=False, eu_only_processing=True, us_party_in_inference_path=True)

    g_ver = classify_gdpr(verified)
    g_unv = classify_gdpr(unverified)
    g_us = classify_gdpr(us_api)

    assert g_ver.transfer_posture == CrossBorderTransferPosture.ELIMINATED_BY_AIRGAP
    assert g_ver.compulsion_jurisdictions == ("EU",)
    assert g_unv.transfer_posture == CrossBorderTransferPosture.BLOCKED_UNVERIFIED_EGRESS
    assert g_us.transfer_posture == CrossBorderTransferPosture.SCC_PLUS_TIA_REQUIRED
    assert "US" in g_us.compulsion_jurisdictions


def test_dpdp_phased_commencement_and_sdf_role():
    p = _base_profile(designated_significant_data_fiduciary=True)
    p1 = classify_dpdp(p, date(2026, 6, 1))
    p2 = classify_dpdp(p, DEFAULT_AUDIT_DATE)  # 3 Dec 2026 -> Phase 2 active, 161 days to Phase 3
    p3 = classify_dpdp(p, DPDP_PHASE3_DATE)

    assert p1.current_phase == 1
    assert p2.current_phase == 2
    assert p2.days_until_phase3 == (DPDP_PHASE3_DATE - DEFAULT_AUDIT_DATE).days
    assert p2.role == DPDPRole.SIGNIFICANT_DATA_FIDUCIARY
    assert p2.requires_sdf_controls
    assert p2.min_log_retention_months == 12
    assert p3.current_phase == 3 and p3.days_until_phase3 == 0


# ---------------------------------------------------------------------------
# 4. Quantitative storage sizing (GB vs GiB) & 72h breach-clock budget
# ---------------------------------------------------------------------------

def test_audit_log_storage_gb_vs_gib_and_entropy_compression_math():
    s_hex = compute_audit_log_storage(
        monthly_requests=1_200_000,
        retention_months=12,
        payload_bytes_per_record=896,
        store_hex_hashes=True,
        compression_ratio=3.2,
    )
    s_raw = compute_audit_log_storage(
        monthly_requests=1_200_000,
        retention_months=12,
        payload_bytes_per_record=896,
        store_hex_hashes=False,
        compression_ratio=3.2,
    )
    assert s_hex.total_records == 14_400_000
    assert s_hex.hash_overhead_bytes_per_record == 128
    assert s_raw.hash_overhead_bytes_per_record == 64
    # Decimal GB is strictly larger numerically than binary GiB for the same byte count
    assert s_hex.uncompressed_gb_decimal > s_hex.uncompressed_gib_binary
    ratio = s_hex.uncompressed_bytes / BYTES_PER_DECIMAL_GB
    assert pytest.approx(s_hex.uncompressed_gb_decimal, abs=1e-4) == ratio
    assert pytest.approx(s_hex.uncompressed_gib_binary, abs=1e-4) == s_hex.uncompressed_bytes / BYTES_PER_BINARY_GIB
    # Raw 32-byte binary hashes save exactly 64 bytes/record = 921,600,000 bytes over 14.4M records
    assert s_hex.compressed_bytes - s_raw.compressed_bytes == 14_400_000 * 64


def test_audit_log_storage_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        compute_audit_log_storage(-1, 12)
    with pytest.raises(ValueError):
        compute_audit_log_storage(1000, 0)
    with pytest.raises(ValueError):
        compute_audit_log_storage(1000, 12, compression_ratio=0.5)


def test_breach_clock_72h_pass_and_fail_margins():
    fail_case = evaluate_breach_clock(18.0, 12.0, 42.0, 14.0, sla_hours=72.0)
    pass_case = evaluate_breach_clock(6.0, 4.5, 12.0, 14.0, sla_hours=72.0)
    assert not fail_case.passes_sla and fail_case.total_hours == 86.0 and fail_case.margin_hours == -14.0
    assert pass_case.passes_sla and pass_case.total_hours == 36.5 and pass_case.margin_hours == 35.5
    with pytest.raises(ValueError):
        evaluate_breach_clock(-1.0, 2.0, 3.0, 4.0)


# ---------------------------------------------------------------------------
# 5. Hash-chain audit log integrity & tamper detection
# ---------------------------------------------------------------------------

def _sample_events(n: int = 6):
    m = deterministic_sha256("test-model")
    return [
        {
            "timestamp_utc": f"2026-12-03T10:00:{i:02d}Z",
            "request_id": f"req-{i}",
            "workload_id": "test/workload",
            "caller_id": "svc-test",
            "model_sha256": m,
            "profile_fingerprint": "abcd1234abcd1234",
            "prompt_sha256": deterministic_sha256(f"p-{i}"),
            "response_sha256": deterministic_sha256(f"r-{i}"),
            "jurisdiction_tag": "EU-GDPR",
        }
        for i in range(n)
    ]


def test_hash_chain_verifies_clean_and_catches_all_tamper_modes():
    chain = build_hash_chain(_sample_events(6))
    ok = verify_hash_chain(chain)
    assert ok.valid and ok.entries_checked == 6 and ok.first_broken_seq is None

    # Empty chain fails
    assert not verify_hash_chain([]).valid

    # Single-bit payload mutation
    tampered = list(chain)
    tampered[3] = replace(tampered[3], caller_id="svc-tesX")
    r1 = verify_hash_chain(tampered)
    assert not r1.valid and r1.first_broken_seq == 3

    # Entry deletion
    deleted = list(chain[:2]) + list(chain[3:])
    r2 = verify_hash_chain(deleted)
    assert not r2.valid and r2.first_broken_seq == 3

    # Timestamp rollback
    rolled = list(chain)
    rolled[4] = replace(rolled[4], timestamp_utc="2026-12-03T10:00:01Z")
    r3 = verify_hash_chain(rolled)
    assert not r3.valid and r3.first_broken_seq == 4

    # Broken prev_hash link
    broken_link = list(chain)
    broken_link[2] = replace(broken_link[2], prev_hash="f" * 64)
    r4 = verify_hash_chain(broken_link)
    assert not r4.valid and r4.first_broken_seq == 2


# ---------------------------------------------------------------------------
# 6. Evidence pack verifier failure modes (missing, expired, stale model, digest, future)
# ---------------------------------------------------------------------------

def test_evidence_pack_catches_stale_model_binding_and_invalid_digest_and_future_date():
    p = _base_profile(
        processes_eu_personal_data=False,
        processes_india_personal_data=False,
        serves_eu_users_or_outputs=True,
        user_facing_interaction_or_synthetic_content=True,
    )
    cls = classify_workload(p, DEFAULT_AUDIT_DATE)
    obs = map_obligations(cls)  # Requires TRANSPARENCY_NOTICE and MODEL_CARD
    active_sha = deterministic_sha256("active-v2")
    old_sha = deterministic_sha256("old-v1")

    arts = (
        EvidenceArtifact(
            "EV-1", EvidenceType.TRANSPARENCY_NOTICE, p.workload_id,
            date(2026, 12, 1), 180, deterministic_sha256("ev1"), "DPO",
            bound_model_sha256=old_sha,  # Stale binding!
        ),
        EvidenceArtifact(
            "EV-2", EvidenceType.MODEL_CARD, p.workload_id,
            date(2026, 12, 1), 180, "not-a-valid-sha256", "Eng",  # Bad digest!
            bound_model_sha256=active_sha,
        ),
    )
    rep = verify_evidence_pack(p.workload_id, obs, arts, DEFAULT_AUDIT_DATE, active_sha)
    assert rep.verdict == PackVerdict.NON_COMPLIANT_BLOCKING
    statuses = {c.evidence_type: c.status for c in rep.checks}
    assert statuses[EvidenceType.TRANSPARENCY_NOTICE] == ArtifactStatus.STALE_MODEL_BINDING
    assert statuses[EvidenceType.MODEL_CARD] == ArtifactStatus.INVALID_DIGEST

    # Future-dated check
    future_arts = (
        EvidenceArtifact(
            "EV-3", EvidenceType.TRANSPARENCY_NOTICE, p.workload_id,
            date(2026, 12, 10), 180, deterministic_sha256("ev3"), "DPO",
            bound_model_sha256=active_sha,
        ),
    )
    rep_fut = verify_evidence_pack(p.workload_id, obs, future_arts, DEFAULT_AUDIT_DATE, active_sha)
    fut_statuses = {c.evidence_type: c.status for c in rep_fut.checks}
    assert fut_statuses[EvidenceType.TRANSPARENCY_NOTICE] == ArtifactStatus.FUTURE_DATED
    assert fut_statuses[EvidenceType.MODEL_CARD] == ArtifactStatus.MISSING


def test_evidence_pack_rejects_bad_current_model_sha256():
    p = _base_profile()
    obs = map_obligations(classify_workload(p, DEFAULT_AUDIT_DATE))
    with pytest.raises(ValueError):
        verify_evidence_pack(p.workload_id, obs, (), DEFAULT_AUDIT_DATE, "deadbeef")


def test_sector_overlays_add_expected_obligations():
    p = _base_profile(
        sector_overlays=(
            SectorOverlay.DORA,
            SectorOverlay.RBI_IT_OUTSOURCING,
            SectorOverlay.SEBI_CSCRF,
            SectorOverlay.HIPAA,
            SectorOverlay.ISO_42001,
        )
    )
    obs = map_obligations(classify_workload(p, DEFAULT_AUDIT_DATE))
    ids = {o.obligation_id for o in obs}
    assert {
        "SEC-DORA-ART28-EXIT",
        "SEC-RBI-IT-OUTSOURCING",
        "SEC-SEBI-CSCRF",
        "SEC-HIPAA-SECURITY-BAA",
        "SEC-ISO42001-AIMS",
    }.issubset(ids)


# ---------------------------------------------------------------------------
# 7. Reference estate map & Lab O CLI end-to-end invariant checks
# ---------------------------------------------------------------------------

def test_reference_estates_initial_defects_and_remediated_audit_ready():
    results = {r.workload_id: r for r in generate_estate_evidence_map(DEFAULT_AUDIT_DATE)}
    assert len(results) == 6

    # Saffron invoice extraction initially fails on stale/expired red-team receipt
    assert results["saffron/invoice_extraction"].initial_report.verdict == PackVerdict.NON_COMPLIANT_BLOCKING
    assert results["saffron/invoice_extraction"].remediated_report.verdict == PackVerdict.AUDIT_READY

    # Saffron contract review initially fails on overdue Art. 50 notice (3 Dec 2026)
    assert results["saffron/contract_review_eu"].initial_report.verdict == PackVerdict.NON_COMPLIANT_BLOCKING
    assert results["saffron/contract_review_eu"].remediated_report.verdict == PackVerdict.AUDIT_READY

    # Aldermoor air-gap initially fails on expired zero-egress proof
    ald = results["aldermoor/records_summarisation_airgap"]
    assert ald.classification.gdpr.transfer_posture == CrossBorderTransferPosture.ELIMINATED_BY_AIRGAP
    assert ald.initial_report.verdict == PackVerdict.NON_COMPLIANT_BLOCKING
    assert ald.remediated_report.verdict == PackVerdict.AUDIT_READY

    # Aldermoor fine-tuned demo flips to provider and has UPCOMING_GAPS for Annex IV before 2 Dec 2027
    ald_ft = results["aldermoor/clinical_triage_finetuned_demo"]
    assert ald_ft.classification.eu_ai_act.role == EUAIActRole.DEPLOYER_FLIPPED_TO_PROVIDER
    assert ald_ft.initial_report.verdict == PackVerdict.UPCOMING_GAPS
    assert ald_ft.remediated_report.verdict == PackVerdict.AUDIT_READY

    # Nilgiri has UPCOMING_GAPS for India DPDP Phase 3 (13 May 2027)
    nil = results["nilgiri/hosted_agent_api"]
    assert nil.initial_report.verdict == PackVerdict.UPCOMING_GAPS
    assert nil.remediated_report.verdict == PackVerdict.AUDIT_READY


def test_lab_o_cli_runs_deterministically_and_writes_valid_summary_json():
    runner = CODE_ROOT / "labs" / "ch101" / "run_ch101.py"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary_path = CODE_ROOT / "runs" / "ch101" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 101
    assert data["lab"] == "Lab O"
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert len(data["workloads"]) == 6
    assert data["hash_chain_drill"]["clean_verification"]["valid"] is True
    assert data["hash_chain_drill"]["tamper_payload_seq5"]["valid"] is False
    assert data["hash_chain_drill"]["tamper_delete_seq4"]["valid"] is False
    assert data["hash_chain_drill"]["tamper_timestamp_seq8"]["valid"] is False
    for w in data["workloads"]:
        assert is_valid_sha256(w["remediated_audit"]["pack_manifest_sha256"])
        assert w["remediated_audit"]["verdict"] == "audit_ready"
