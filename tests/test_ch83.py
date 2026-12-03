"""Unit 83 (Consolidated Chapter 21.2) test suite for shlh.reqidentity and Lab O."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.reqidentity import (
    ActorClaim,
    ConfusedDeputyDetector,
    DelegationPolicyError,
    DocumentChunk,
    HeaderInjectionGuard,
    HopTelemetryEvent,
    IdentityTokenClaims,
    IdentityTrace,
    IdentityTraceAuditor,
    KeyRing,
    LoRAAdapterResource,
    MCPToolResource,
    ModelResource,
    RBACABACPolicyEngine,
    SPIFFESVID,
    ScopeEscalationError,
    TokenAuthority,
    TokenExchangeService,
    TokenVerificationError,
    acl_staleness_exposure,
    analyse_privilege_lattice,
    compute_auth_latency_budget,
    compute_revocation_window,
    post_filter_recall_metrics,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
NOW = 1_809_500_000.0


def _make_authority() -> tuple[TokenAuthority, TokenExchangeService]:
    kr = KeyRing()
    kr.generate_key("k1", seed_label="test-ch83-seed-k1")
    auth = TokenAuthority("https://idp.saffronledger.example", kr, max_clock_skew_s=5.0)
    sts = TokenExchangeService(auth, trusted_domain="saffron.internal", max_delegation_depth=4)
    return auth, sts


def _sample_claims(aud: str = "spiffe://saffron.internal/ns/gw/sa/ai-gw", **overrides) -> IdentityTokenClaims:
    base = dict(
        iss="https://idp.saffronledger.example",
        sub="user:meera.iyer@saffronledger.example",
        aud=aud,
        jti="jti-001",
        iat=NOW,
        nbf=NOW,
        exp=NOW + 600.0,
        tenant_id="tenant:saffron-in",
        data_classification="CONFIDENTIAL",
        purpose="tax_notice_triage",
        scopes=frozenset({"model:invoke:gpt-oss-120b", "lora:use:tax-in", "rag:read:tax", "mcp:tool:ledger_read"}),
        roles=frozenset({"tax_analyst"}),
        groups=frozenset({"grp:pune-tax"}),
        region="IN",
    )
    base.update(overrides)
    return IdentityTokenClaims(**base)


def test_01_ed25519_sign_and_verify_roundtrip() -> None:
    auth, _ = _make_authority()
    claims = _sample_claims()
    tok = auth.issue_token(claims)
    verified = auth.verify_token(tok, expected_audience=claims.aud, now=NOW + 10.0)
    assert verified.sub == claims.sub
    assert verified.tenant_id == claims.tenant_id
    assert verified.scopes == claims.scopes


def test_02_tampered_jwt_signature_rejected() -> None:
    auth, _ = _make_authority()
    tok = auth.issue_token(_sample_claims())
    h, p, s = tok.split(".")
    flipped = s[:-1] + ("A" if s[-1] != "A" else "B")
    with pytest.raises(TokenVerificationError):
        auth.verify_token(f"{h}.{p}.{flipped}", expected_audience="spiffe://saffron.internal/ns/gw/sa/ai-gw", now=NOW)


def test_03_expired_token_and_clock_skew_boundary() -> None:
    auth, _ = _make_authority()
    claims = _sample_claims(exp=NOW + 100.0)
    tok = auth.issue_token(claims)
    # Within 5s clock skew: allowed
    assert auth.verify_token(tok, expected_audience=claims.aud, now=NOW + 104.9).sub == claims.sub
    # Beyond 5s clock skew: rejected
    with pytest.raises(TokenVerificationError, match="expired"):
        auth.verify_token(tok, expected_audience=claims.aud, now=NOW + 105.1)


def test_04_revoked_jti_rejected() -> None:
    auth, _ = _make_authority()
    claims = _sample_claims(jti="jti-revoke-me")
    tok = auth.issue_token(claims)
    auth.revoke("jti-revoke-me")
    with pytest.raises(TokenVerificationError, match="revoked"):
        auth.verify_token(tok, expected_audience=claims.aud, now=NOW)


def test_05_audience_confusion_rejected() -> None:
    auth, _ = _make_authority()
    tok = auth.issue_token(_sample_claims(aud="spiffe://saffron.internal/ns/inf/sa/vllm"))
    with pytest.raises(TokenVerificationError, match="Audience mismatch"):
        auth.verify_token(tok, expected_audience="spiffe://saffron.internal/ns/tools/sa/mcp-erp", now=NOW)


def test_06_obo_monotonic_scope_and_ttl_attenuation() -> None:
    auth, sts = _make_authority()
    svid_gw = SPIFFESVID.issue("saffron.internal", "gw", "ai-gw", now=NOW, seed_material="s1")
    svid_inf = SPIFFESVID.issue("saffron.internal", "inf", "vllm", now=NOW, seed_material="s2")
    parent_tok = auth.issue_token(_sample_claims(aud=svid_gw.spiffe_id, exp=NOW + 90.0))

    # Requested hop_ttl_s=300 must be clamped to parent's remaining 90 s!
    ex = sts.exchange_obo(
        subject_token=parent_tok,
        expected_subject_audience=svid_gw.spiffe_id,
        actor_svid=svid_gw,
        hop_name="gw_to_inf",
        target_audience=svid_inf.spiffe_id,
        actor_max_scopes={"model:invoke:gpt-oss-120b", "rag:read:tax"},
        hop_ttl_s=300.0,
        now=NOW,
    )
    assert ex.claims.exp == pytest.approx(NOW + 90.0)
    assert ex.attenuated_scopes == frozenset({"model:invoke:gpt-oss-120b", "rag:read:tax"})
    assert ex.claims.actor_chain == [svid_gw.spiffe_id]
    assert ex.claims.cnf_x5t_s256 == svid_gw.cert_sha256_b64u


def test_07_obo_scope_escalation_raises() -> None:
    auth, sts = _make_authority()
    svid_gw = SPIFFESVID.issue("saffron.internal", "gw", "ai-gw", now=NOW, seed_material="s3")
    tok = auth.issue_token(_sample_claims(aud=svid_gw.spiffe_id))
    with pytest.raises(ScopeEscalationError):
        sts.exchange_obo(
            subject_token=tok,
            expected_subject_audience=svid_gw.spiffe_id,
            actor_svid=svid_gw,
            hop_name="bad_hop",
            target_audience="spiffe://saffron.internal/ns/tools/sa/mcp",
            actor_max_scopes={"model:invoke:gpt-oss-120b", "mcp:tool:admin_drop"},
            requested_scopes={"mcp:tool:admin_drop"},
            now=NOW,
        )


def test_08_obo_classification_downgrade_and_cycle_rejected() -> None:
    auth, sts = _make_authority()
    svid_gw = SPIFFESVID.issue("saffron.internal", "gw", "ai-gw", now=NOW, seed_material="s4")
    tok = auth.issue_token(_sample_claims(aud=svid_gw.spiffe_id, data_classification="EU_RESTRICTED"))
    with pytest.raises(DelegationPolicyError, match="downgrade"):
        sts.exchange_obo(
            subject_token=tok,
            expected_subject_audience=svid_gw.spiffe_id,
            actor_svid=svid_gw,
            hop_name="downgrade",
            target_audience="spiffe://saffron.internal/ns/inf/sa/vllm",
            actor_max_scopes={"model:invoke:gpt-oss-120b"},
            new_classification="INTERNAL",
            now=NOW,
        )

    # Delegation cycle check: svid_gw cannot re-delegate to itself
    ex1 = sts.exchange_obo(
        subject_token=tok,
        expected_subject_audience=svid_gw.spiffe_id,
        actor_svid=svid_gw,
        hop_name="hop1",
        target_audience=svid_gw.spiffe_id,
        actor_max_scopes={"model:invoke:gpt-oss-120b"},
        now=NOW,
    )
    with pytest.raises(DelegationPolicyError, match="cycle"):
        sts.exchange_obo(
            subject_token=ex1.access_token,
            expected_subject_audience=svid_gw.spiffe_id,
            actor_svid=svid_gw,
            hop_name="hop2",
            target_audience="spiffe://saffron.internal/ns/inf/sa/vllm",
            actor_max_scopes={"model:invoke:gpt-oss-120b"},
            now=NOW,
        )


def test_09_mtls_cnf_sender_constraint_blocks_stolen_token() -> None:
    auth, sts = _make_authority()
    svid_legit = SPIFFESVID.issue("saffron.internal", "gw", "ai-gw", now=NOW, seed_material="legit")
    svid_attacker = SPIFFESVID.issue("saffron.internal", "dev", "stolen-pod", now=NOW, seed_material="atk")
    tok = auth.issue_token(_sample_claims(aud=svid_legit.spiffe_id))
    ex = sts.exchange_obo(
        subject_token=tok,
        expected_subject_audience=svid_legit.spiffe_id,
        actor_svid=svid_legit,
        hop_name="gw_to_inf",
        target_audience="spiffe://saffron.internal/ns/inf/sa/vllm",
        actor_max_scopes={"model:invoke:gpt-oss-120b"},
        now=NOW,
    )
    # Legit SVID passes
    assert auth.verify_token(
        ex.access_token,
        expected_audience="spiffe://saffron.internal/ns/inf/sa/vllm",
        now=NOW,
        peer_svid=svid_legit,
        require_mtls_binding=True,
    ).sub == "user:meera.iyer@saffronledger.example"

    # Attacker SVID fails
    with pytest.raises(TokenVerificationError, match="sender-constraint"):
        auth.verify_token(
            ex.access_token,
            expected_audience="spiffe://saffron.internal/ns/inf/sa/vllm",
            now=NOW,
            peer_svid=svid_attacker,
            require_mtls_binding=True,
        )


def test_10_rbac_abac_sovereignty_and_airgap_osi_rules() -> None:
    pdp = RBACABACPolicyEngine()
    eu_claims = _sample_claims(
        data_classification="EU_RESTRICTED",
        purpose="contract_review",
        region="EU",
        scopes=frozenset({"m:eu"}),
    )
    us_model = ModelResource(
        "m-us", "us_commercial_api", "EU", "EU_RESTRICTED",
        frozenset({"contract_review"}), frozenset(), "m:eu",
        osi_licensed=False, us_jurisdiction_reach=True,
    )
    dec_us = pdp.evaluate_model(eu_claims, us_model)
    assert not dec_us.allowed and dec_us.reason_code == "EU_US_COMPULSION_BLOCKED"

    phi_claims = _sample_claims(
        data_classification="CLINICAL_PHI",
        purpose="clinical_summarisation",
        region="AIRGAP-DE",
        scopes=frozenset({"m:air"}),
    )
    non_osi_airgap = ModelResource(
        "mistral-4", "airgap_node", "AIRGAP-DE", "CLINICAL_PHI",
        frozenset({"clinical_summarisation"}), frozenset(), "m:air",
        osi_licensed=False, us_jurisdiction_reach=False,
    )
    dec_osi = pdp.evaluate_model(phi_claims, non_osi_airgap)
    assert not dec_osi.allowed and dec_osi.reason_code == "AIRGAP_NON_OSI_LICENCE_BLOCKED"


def test_11_lora_tenant_isolation_and_explicit_doc_deny() -> None:
    pdp = RBACABACPolicyEngine()
    claims = _sample_claims(tenant_id="tenant:acme")
    lora = LoRAAdapterResource(
        "saffron-tax-in", "gpt-oss-120b", "tenant:saffron-in",
        frozenset({"tenant:saffron-in"}), "CONFIDENTIAL",
        frozenset({"tax_notice_triage"}), frozenset({"tax_analyst"}), "lora:use:tax-in",
    )
    assert pdp.evaluate_lora(claims, lora).reason_code == "CROSS_TENANT_LORA_DENIED"

    in_claims = _sample_claims(tenant_id="tenant:saffron-in")
    doc = DocumentChunk(
        "d1", "c1", "tenant:saffron-in", "CONFIDENTIAL", "IN",
        allowed_groups=frozenset({"grp:pune-tax"}),
        deny_principals=frozenset({in_claims.sub}),
    )
    assert pdp.evaluate_document_acl(in_claims, doc, now=NOW).reason_code == "EXPLICIT_PRINCIPAL_DENY"


def test_12_mcp_step_up_hitl_and_autonomous_fabricate_blocked() -> None:
    auth, sts = _make_authority()
    svid_gw = SPIFFESVID.issue("saffron.internal", "gw", "ai-gw", now=NOW, seed_material="hitl")
    tok = auth.issue_token(_sample_claims(aud=svid_gw.spiffe_id, human_confirmed=False))
    # Agent cannot fabricate human_confirmed=True
    with pytest.raises(DelegationPolicyError, match="fabricate"):
        sts.exchange_obo(
            subject_token=tok,
            expected_subject_audience=svid_gw.spiffe_id,
            actor_svid=svid_gw,
            hop_name="try_fabricate",
            target_audience="spiffe://saffron.internal/ns/tools/sa/mcp",
            actor_max_scopes={"mcp:tool:ledger_read"},
            human_confirmed_override=True,
            now=NOW,
        )

    pdp = RBACABACPolicyEngine()
    tool = MCPToolResource(
        "erp_post", "spiffe://saffron.internal/ns/tools/sa/mcp",
        "state_mutating", frozenset({"mcp:tool:ledger_read"}),
        frozenset({"tax_notice_triage"}), "CONFIDENTIAL",
        requires_human_confirmation=True, allow_autonomous_agent=True,
    )
    del_claims = _sample_claims(
        act=ActorClaim("spiffe://saffron.internal/ns/ag/sa/a1", "ag", NOW),
        human_confirmed=False,
    )
    assert pdp.evaluate_mcp_tool(del_claims, tool).reason_code == "STEP_UP_HUMAN_CONFIRMATION_REQUIRED"


def test_13_header_injection_guard_detects_spoofing_and_crlf() -> None:
    guard = HeaderInjectionGuard()
    claims = _sample_claims()
    res = guard.sanitise_and_check(
        [
            ("X-User-Id", "user:farah.siddiqui@saffronledger.example"),
            ("X-Custom", "ok\r\nX-Tenant-Id: evil"),
            ("Accept", "application/json"),
            ("Accept", "text/event-stream"),
        ],
        verified_claims=claims,
    )
    assert res.spoofing_detected
    assert "x-user-id" not in res.sanitised_headers
    assert any("HEADER_SPOOFING" in f for f in res.findings)
    assert any("CRLF_INJECTION" in f for f in res.findings)
    assert any("DUPLICATE_HEADER_SMUGGLING" in f for f in res.findings)


def test_14_privilege_lattice_math_correctness() -> None:
    res = analyse_privilege_lattice(
        subject_permissions={"a", "b", "c", "d"},
        hop_actor_capabilities=[{"a", "b", "e", "f", "g", "h", "i", "j"}],
        hop_requested_grants=[{"a", "b"}],
    )
    assert res.effective_obo_permissions == frozenset({"a", "b"})
    assert len(res.amplified_permissions) == 6
    assert res.privilege_amplification_ratio == pytest.approx(3.0)
    assert res.blast_radius_reduction_pct == pytest.approx(75.0)


def test_15_post_filter_recall_math_exactness() -> None:
    m = post_filter_recall_metrics(alpha=0.05, k=10, relevance_odds_ratio=1.0, target_min_chunks=5)
    assert m.p_auth == pytest.approx(0.05)
    assert m.expected_surviving == pytest.approx(0.5)
    assert m.empty_context_prob == pytest.approx(0.95 ** 10, rel=1e-9)
    assert m.required_overfetch_k_99 > 100  # Need >100 candidates to guarantee >=5 hits at 99% when alpha=0.05

    # Boundary: alpha=1.0 gives zero starvation and 1.0x multiplier
    m_full = post_filter_recall_metrics(alpha=1.0, k=10, relevance_odds_ratio=1.0, target_min_chunks=5)
    assert m_full.empty_context_prob == pytest.approx(0.0)
    assert m_full.overfetch_multiplier_99 == pytest.approx(1.0)


def test_16_acl_staleness_exposure_math() -> None:
    s = acl_staleness_exposure(revocations_per_day=12.0, sync_interval_s=3600.0, queries_against_revoked_doc_per_day=2.0)
    # Mean window = 1800 s; expected per rev = 1800 * (2 / 86400) = 1/24; per year = 12 * 365 / 24 = 182.5
    assert s.mean_exposure_window_s == pytest.approx(1800.0)
    assert s.expected_stale_reads_per_year == pytest.approx(182.5, rel=1e-9)
    assert s.prob_at_least_one_stale_read_per_year == pytest.approx(1.0 - math.exp(-182.5), rel=1e-9)


def test_17_auth_latency_and_revocation_window_models() -> None:
    lat = compute_auth_latency_budget("p", hops=5, verify_ms_per_hop=0.2, sts_exchange_ms=2.0, sts_hops=3, pdp_ms_per_hop=0.1, mtls_handshake_ms=4.0, requests_per_connection=1000)
    assert lat.total_verify_ms == pytest.approx(1.0)
    assert lat.total_sts_exchange_ms == pytest.approx(6.0)
    assert lat.total_pdp_ms == pytest.approx(0.5)
    assert lat.total_mtls_amortised_ms == pytest.approx(0.02)
    assert lat.total_auth_overhead_ms == pytest.approx(7.52)

    rev = compute_revocation_window(900.0, 60.0, max_clock_skew_s=5.0, revocation_cache_ttl_s=10.0)
    assert rev.stateless_worst_case_s == pytest.approx(905.0)
    assert rev.obo_hop_worst_case_s == pytest.approx(65.0)
    assert rev.push_revocation_worst_case_s == pytest.approx(15.0)


def test_18_trace_auditor_detects_tampering_and_scope_expansion() -> None:
    pdp = RBACABACPolicyEngine()
    c0 = _sample_claims(scopes=frozenset({"s1", "s2"}), exp=NOW + 120.0)
    c1 = _sample_claims(
        scopes=frozenset({"s1", "s2", "s3_escalated"}),
        exp=NOW + 200.0,
        act=ActorClaim("spiffe://saffron.internal/ns/gw/sa/gw", "gw", NOW),
    )
    dummy_dec = pdp.evaluate_model(
        c0,
        ModelResource("m1", "self_hosted_gpu", "IN", "CONFIDENTIAL", frozenset({"tax_notice_triage"}), frozenset(), ""),
    )
    trace = IdentityTrace("req-bad-1")
    trace.append_hop("h0", "spiffe://a", "spiffe://b", c0, True, dummy_dec, NOW, 10.0)
    trace.append_hop("h1", "spiffe://b", "spiffe://c", c1, False, dummy_dec, NOW + 1, 10.0)

    auditor = IdentityTraceAuditor()
    rep = auditor.audit(trace)
    assert not rep.valid
    assert not rep.scopes_monotonic
    assert not rep.ttl_monotonic
    assert not rep.mtls_cnf_all_verified


def test_19_confused_deputy_detector_catches_all_six_vectors() -> None:
    detector = ConfusedDeputyDetector()
    origin = _sample_claims()
    hops = [
        HopTelemetryEvent(
            "h1", origin.aud, "wrong-aud", "sa:god", "tenant:other", "PUBLIC",
            origin.purpose, origin.scopes | {"admin:all"}, ("spiffe://saffron.internal/ns/ag/sa/a1",),
            "thumb-a", "thumb-b", used_shared_service_account=True,
            mcp_tool_side_effect="state_mutating", mcp_tool_requires_hitl=True,
            human_confirmed=False, header_spoofing_detected=True,
        )
    ]
    codes = {f.code for f in detector.inspect_chain(origin, hops)}
    expected = {
        "HEADER_SPOOFING",
        "SHARED_SA_IMPERSONATION",
        "TENANT_SUBSTITUTION",
        "SCOPE_ESCALATION",
        "CLASSIFICATION_DOWNGRADE",
        "AUDIENCE_CONFUSION_REPLAY",
        "UNBOUND_BEARER_REPLAY",
        "INDIRECT_PROMPT_INJECTION_TOOL_ESCALATION",
    }
    assert expected.issubset(codes)


def test_20_lab_o_runner_cli_and_summary_schema() -> None:
    lab_script = CODE_ROOT / "labs" / "ch83" / "run_ch83.py"
    summary_path = CODE_ROOT / "runs" / "ch83" / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(lab_script)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 83
    assert data["section_a_obo_chain"]["audit_report"]["valid"] is True
    assert data["section_b_policy_matrix"]["total_scenarios"] == 14
    assert data["section_c_confused_deputy"]["runtime_blocks"]["scope_escalation_blocked_by_sts"] is True
    assert data["section_c_confused_deputy"]["runtime_blocks"]["unbound_bearer_cnf_replay_blocked"] is True
    assert data["section_d_rag_acl"]["synthetic_corpus_alpha_0_05"]["pre_filter_top10_returned"] == 10
    assert data["section_d_rag_acl"]["synthetic_corpus_alpha_0_05"]["post_filter_top10_returned"] < 10
    assert len(data["section_e_latency_and_revocation"]["latency_profiles"]) == 4
