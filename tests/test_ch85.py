"""Unit 85 (Developer experience on the platform) — rigorous pytest verification suite."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.devexp.adoption import (
    AdoptionSnapshot,
    FunnelStage,
    TaskRecord,
    analyse_onboarding_funnel,
    build_latency_acceptance_curve,
    compute_adoption_metrics,
    compute_cost_per_completed_task,
    compute_latency_adjusted_acceptance,
    evaluate_vanity_seat_trap,
    saffron_after_self_service_snapshot,
    saffron_before_self_service_snapshot,
    saffron_funnels_comparison,
)
from shlh.devexp.catalogue import (
    CataloguePolicy,
    DataClassification,
    LifecycleState,
    ModelSLO,
    TokenPricing,
    aldermoor_catalogue,
    evaluate_playground_prompt,
    nilgiri_labs_catalogue,
    saffron_ledger_catalogue,
    validate_catalogue,
)
from shlh.devexp.sdk_parity import (
    ClientConfig,
    RuntimeTarget,
    SDKLanguage,
    SelfServiceKeyProvisioner,
    VirtualKeyRequest,
    apply_model_codemod,
    check_local_to_prod_parity,
    generate_env_swap_profiles,
    generate_sunset_notice,
    render_sdk_quickstart,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Catalogue & Deprecation Policy Validation Tests
# ---------------------------------------------------------------------------


def test_saffron_nilgiri_aldermoor_catalogues_pass_policies() -> None:
    as_of = date(2027, 3, 15)
    saffron_rep = validate_catalogue(saffron_ledger_catalogue(), CataloguePolicy(), as_of)
    assert saffron_rep.passed
    assert saffron_rep.total_entries == 6
    assert saffron_rep.active_count == 5
    assert saffron_rep.deprecated_count == 1
    assert saffron_rep.error_count == 0

    nilgiri_rep = validate_catalogue(nilgiri_labs_catalogue(), CataloguePolicy(), as_of)
    assert nilgiri_rep.passed

    aldermoor_pol = CataloguePolicy(
        require_osi_strict_everywhere=True,
        allowed_egress_zones=("airgap_leipzig",),
    )
    aldermoor_rep = validate_catalogue(aldermoor_catalogue(), aldermoor_pol, as_of)
    assert aldermoor_rep.passed


def test_catalogue_rejects_unpinned_digests_and_mutable_alias() -> None:
    cat = saffron_ledger_catalogue()
    bad = replace(
        cat[0],
        model_id="sl-mutable",
        logical_alias="saffron/triage:latest",
        weights_sha256="not-a-sha256",
    )
    rep = validate_catalogue(cat + [bad], CataloguePolicy(), date(2027, 3, 15))
    codes = {i.code for i in rep.issues if i.severity == "ERROR"}
    assert not rep.passed
    assert "UNVERSIONED_ALIAS" in codes
    assert "UNPINNED_DIGEST" in codes


def test_catalogue_enforces_deprecation_notice_window_and_replacement() -> None:
    cat = saffron_ledger_catalogue()
    # High-impact deprecated entry with only 30 days notice (< 90d required) & missing replacement
    bad_dep = replace(
        cat[1],
        model_id="sl-short-notice",
        logical_alias="saffron/triage-old:v0",
        deprecated_date=date(2027, 3, 1),
        sunset_date=date(2027, 3, 31),
        replacement_alias="saffron/missing:v9",
        high_impact_tier=True,
    )
    rep = validate_catalogue(cat + [bad_dep], CataloguePolicy(), date(2027, 3, 15))
    codes = {i.code for i in rep.issues if i.severity == "ERROR"}
    assert "INSUFFICIENT_NOTICE_WINDOW" in codes
    assert "INVALID_REPLACEMENT_ALIAS" in codes


def test_catalogue_flags_past_sunset_and_imminent_sunset_warning() -> None:
    cat = saffron_ledger_catalogue()
    # saffron/triage:v1 sunsets 2027-04-20; check 10 days before -> WARNING
    imminent = validate_catalogue(cat, CataloguePolicy(), date(2027, 4, 10))
    assert imminent.passed
    assert any(i.code == "IMMINENT_SUNSET" and i.severity == "WARNING" for i in imminent.issues)

    # Check 5 days after sunset while still marked DEPRECATED -> ERROR
    expired = validate_catalogue(cat, CataloguePolicy(), date(2027, 4, 25))
    assert not expired.passed
    assert any(i.code == "PAST_SUNSET_STILL_DEPRECATED" for i in expired.issues)


def test_catalogue_rejects_inverted_slo_and_cached_price_gt_uncached() -> None:
    cat = saffron_ledger_catalogue()
    bad = replace(
        cat[0],
        model_id="sl-bad-math",
        logical_alias="saffron/badmath:v1",
        slo=ModelSLO(ttft_p50_ms=800.0, ttft_p95_ms=400.0, tpot_p50_ms=20.0, tpot_p95_ms=10.0, availability_pct=105.0),
        pricing=TokenPricing(input_per_mtok_usd=0.20, cached_input_per_mtok_usd=0.30, output_per_mtok_usd=-1.0),
    )
    rep = validate_catalogue(cat + [bad], CataloguePolicy(), date(2027, 3, 15))
    codes = {i.code for i in rep.issues if i.severity == "ERROR"}
    assert {"INVALID_TTFT_SLO", "INVALID_TPOT_SLO", "INVALID_AVAILABILITY_SLO", "CACHED_PRICE_EXCEEDS_UNCACHED", "NEGATIVE_PRICING"} <= codes


def test_aldermoor_strict_osi_blocks_commercial_and_external_egress() -> None:
    aldermoor_pol = CataloguePolicy(
        require_osi_strict_everywhere=True,
        allowed_egress_zones=("airgap_leipzig",),
    )
    # Feed Saffron's EU commercial contract route into Aldermoor strict policy
    saffron_eu = [e for e in saffron_ledger_catalogue() if e.logical_alias == "saffron/contracts-eu:v1"]
    rep = validate_catalogue(saffron_eu, aldermoor_pol, date(2027, 3, 15))
    codes = {i.code for i in rep.issues if i.severity == "ERROR"}
    assert "OSI_LICENCE_REQUIRED" in codes
    assert "DISALLOWED_EGRESS_ZONE" in codes


# ---------------------------------------------------------------------------
# 2. Interactive Playground Cost & Latency Feedback Tests
# ---------------------------------------------------------------------------


def test_playground_prefix_caching_reduces_cost_and_ttft_exact_math() -> None:
    cat = saffron_ledger_catalogue()
    drafter = {e.logical_alias: e for e in cat}["saffron/drafter:v2"]

    cold = evaluate_playground_prompt(drafter, 6_000, 120, 350, cached_prefix_fraction=0.0, catalogue_peers=cat)
    warm = evaluate_playground_prompt(drafter, 6_000, 120, 350, cached_prefix_fraction=0.85, catalogue_peers=cat)

    # Exact manual cost verification:
    # Cold: (6120 * 0.14 + 350 * 0.45) / 1e6 = (856.8 + 157.5) / 1e6 = 0.0010143 -> 0.001014
    assert cold.cost_per_request_usd == pytest.approx(0.001014, abs=1e-6)
    # Warm: 5100 cached * 0.02 + 1020 uncached * 0.14 + 350 * 0.45 = (102 + 142.8 + 157.5) / 1e6 = 0.0004023
    assert warm.cost_per_request_usd == pytest.approx(0.000402, abs=1e-6)
    assert warm.estimated_ttft_ms < cold.estimated_ttft_ms
    assert not cold.meets_ttft_p95_slo
    assert warm.meets_ttft_p95_slo
    assert any("0% prefix caching" in a for a in cold.advisories)


def test_playground_detects_context_and_output_overflow_and_input_validation() -> None:
    drafter = {e.logical_alias: e for e in saffron_ledger_catalogue()}["saffron/drafter:v2"]
    overflow = evaluate_playground_prompt(drafter, 28_000, 4_000, 3_000)
    assert overflow.context_overflow
    assert overflow.output_limit_overflow
    assert overflow.context_occupancy_pct > 100.0

    with pytest.raises(ValueError):
        evaluate_playground_prompt(drafter, -10, 100, 100)
    with pytest.raises(ValueError):
        evaluate_playground_prompt(drafter, 100, 100, 100, cached_prefix_fraction=1.5)
    with pytest.raises(ValueError):
        evaluate_playground_prompt(drafter, 100, 100, 100, concurrency_factor=0.5)


# ---------------------------------------------------------------------------
# 3. Drop-In SDK Parity, Provisioning, Codemod & Sunset Notice Tests
# ---------------------------------------------------------------------------


def test_sdk_parity_passes_clean_python_and_typescript_env_only_swap() -> None:
    cat_map = {e.logical_alias: e for e in saffron_ledger_catalogue()}
    for lang, runtime, url, alias in (
        (SDKLanguage.PYTHON, RuntimeTarget.LOCAL_LLAMACPP, "http://127.0.0.1:9931/v1", "saffron/triage:v2"),
        (SDKLanguage.TYPESCRIPT, RuntimeTarget.LOCAL_OLLAMA, "http://127.0.0.1:11434/v1", "saffron/drafter:v2"),
    ):
        local_cfg = ClientConfig(
            app_name="parity-app",
            language=lang,
            runtime_target=runtime,
            base_url=url,
            api_key_env_var="OPENAI_API_KEY",
            model_alias=alias,
            uses_structured_outputs=True,
            raw_source_snippet=render_sdk_quickstart(lang),
        )
        prod_cfg = ClientConfig(
            app_name="parity-app",
            language=lang,
            runtime_target=RuntimeTarget.PLATFORM_ENVOY_K8S,
            base_url="https://ai.internal.saffronledger.example/v1",
            api_key_env_var="OPENAI_API_KEY",
            model_alias=alias,
            uses_structured_outputs=True,
            raw_source_snippet=render_sdk_quickstart(lang),
        )
        res = check_local_to_prod_parity(local_cfg, prod_cfg, cat_map)
        assert res.is_drop_in_compatible
        assert res.portability_score == 100.0
        assert not res.blocking_errors


def test_sdk_parity_catches_missing_v1_hardcoded_secret_and_vendor_bypass() -> None:
    cat_map = {e.logical_alias: e for e in saffron_ledger_catalogue()}
    local_bad = ClientConfig(
        app_name="bad-go",
        language=SDKLanguage.GO,
        runtime_target=RuntimeTarget.LOCAL_OLLAMA,
        base_url="http://127.0.0.1:11434",
        api_key_env_var="LOCAL_KEY",
        model_alias="saffron/triage:v1",
        uses_reasoning_effort=True,
        raw_source_snippet='const k = "sk-live-SUPERSECRET1234567890"',
        custom_non_openai_params=("repeat_penalty",),
    )
    prod_bad = ClientConfig(
        app_name="bad-go",
        language=SDKLanguage.GO,
        runtime_target=RuntimeTarget.PLATFORM_ENVOY_K8S,
        base_url="https://api.openai.com/v1",
        api_key_env_var="OPENAI_API_KEY",
        model_alias="gpt-4o-mini",
        uses_reasoning_effort=True,
    )
    res = check_local_to_prod_parity(local_bad, prod_bad, cat_map)
    assert not res.is_drop_in_compatible
    assert res.portability_score == 0.0
    assert len(res.blocking_errors) >= 5
    assert len(res.dialect_gaps) == 1


def test_sdk_parity_airgap_requires_offline_flag() -> None:
    alder_map = {e.logical_alias: e for e in aldermoor_catalogue()}
    local_cfg = ClientConfig(
        app_name="clinical-summariser",
        language=SDKLanguage.PYTHON,
        runtime_target=RuntimeTarget.LOCAL_LLAMACPP,
        base_url="http://127.0.0.1:8080/v1",
        api_key_env_var="OPENAI_API_KEY",
        model_alias="aldermoor/records-summary:v1",
        offline_mode_enforced=False,
    )
    prod_cfg = replace(
        local_cfg,
        runtime_target=RuntimeTarget.AIRGAP_VLLM,
        base_url="https://llm.airgap.aldermoor.internal/v1",
        offline_mode_enforced=True,
    )
    res = check_local_to_prod_parity(local_cfg, prod_cfg, alder_map, require_airgap_offline=True)
    assert not res.is_drop_in_compatible
    assert any("HF_HUB_OFFLINE=1" in e for e in res.blocking_errors)


def test_self_service_key_provisioner_guardrails_and_auto_approval() -> None:
    prov = SelfServiceKeyProvisioner(saffron_ledger_catalogue())

    # Auto-approved dev key
    k_dev = prov.provision(
        VirtualKeyRequest(
            requester_email="kavya@saffronledger.example",
            team="tax",
            app_name="triage-dev",
            environment="dev",
            requested_aliases=("saffron/triage:v2",),
            monthly_budget_usd=100.0,
            rpm_limit=60,
            tpm_limit=100_000,
            ttl_days=14,
            data_classification=DataClassification.CONFIDENTIAL_IN,
            cost_centre="CC-100",
        ),
        as_of_date=date(2027, 3, 15),
    )
    assert k_dev.auto_approved
    assert k_dev.expires_date == date(2027, 3, 29)
    assert k_dev.allowed_egress_zones == ("internal_pune",)

    # Exceeding TTL for dev must raise ValueError
    with pytest.raises(ValueError, match="TTL"):
        prov.provision(
            VirtualKeyRequest(
                requester_email="x@saffronledger.example",
                team="tax",
                app_name="triage-dev",
                environment="dev",
                requested_aliases=("saffron/triage:v2",),
                monthly_budget_usd=100.0,
                rpm_limit=60,
                tpm_limit=100_000,
                ttl_days=60,
                data_classification=DataClassification.INTERNAL,
                cost_centre="CC-100",
            )
        )

    # Requesting EU restricted data on India-only Pune route must fail clearance check
    with pytest.raises(ValueError, match="exceeds clearance"):
        prov.provision(
            VirtualKeyRequest(
                requester_email="x@saffronledger.example",
                team="legal",
                app_name="bad-eu",
                environment="prod",
                requested_aliases=("saffron/triage:v2",),
                monthly_budget_usd=500.0,
                rpm_limit=30,
                tpm_limit=100_000,
                ttl_days=30,
                data_classification=DataClassification.RESTRICTED_EU,
                cost_centre="CC-702",
            )
        )


def test_codemod_rewrites_literals_and_flags_dynamic_expressions() -> None:
    src = (
        'const a = client.chat.completions.create({ model: "saffron/triage:v1", max_tokens: 300 });\n'
        "const b = client.chat.completions.create({ model: cfg.runtimeModel, max_tokens: 400 });\n"
    )
    rep = apply_model_codemod(
        src,
        old_alias="saffron/triage:v1",
        new_alias="saffron/triage:v2",
        language=SDKLanguage.TYPESCRIPT,
        param_renames={"max_tokens": "max_completion_tokens"},
    )
    assert rep.alias_replacements == 1
    assert rep.param_replacements == 2
    assert rep.manual_review_lines == (2,)
    assert '"saffron/triage:v2"' in rep.transformed_source
    assert "max_completion_tokens: 300" in rep.transformed_source


def test_sunset_notice_rfc8594_and_severity_tiers() -> None:
    triage_v1 = {e.logical_alias: e for e in saffron_ledger_catalogue()}["saffron/triage:v1"]
    notice_info = generate_sunset_notice(triage_v1, ("app-a",), as_of_date=date(2027, 3, 15))
    assert notice_info.days_remaining == 36
    assert notice_info.severity == "INFO"
    assert notice_info.http_headers["Sunset"] == "Tue, 20 Apr 2027 23:59:59 GMT"
    assert notice_info.http_headers["Deprecation"].startswith("@")

    notice_crit = generate_sunset_notice(triage_v1, ("app-a",), as_of_date=date(2027, 4, 12))
    assert notice_crit.days_remaining == 8
    assert notice_crit.severity == "CRITICAL"

    notice_exp = generate_sunset_notice(triage_v1, ("app-a",), as_of_date=date(2027, 4, 25))
    assert notice_exp.days_remaining == -5
    assert notice_exp.severity == "EXPIRED"


def test_env_swap_profiles_and_quickstart_languages() -> None:
    profiles = generate_env_swap_profiles(
        "http://127.0.0.1:11434/v1",
        "https://ai.internal.saffronledger.example/v1",
        "saffron/drafter:v2",
        "saffron/drafter:v2",
    )
    assert "OPENAI_BASE_URL=http://127.0.0.1:11434/v1" in profiles[".env.local"]
    assert "OPENAI_BASE_URL=https://ai.internal.saffronledger.example/v1" in profiles[".env.platform"]
    for lang in SDKLanguage:
        snippet = render_sdk_quickstart(lang)
        assert "OPENAI_BASE_URL" in snippet
        assert "OPENAI_API_KEY" in snippet


# ---------------------------------------------------------------------------
# 4. Value-Delivered Adoption & Onboarding Funnel Analytics Tests
# ---------------------------------------------------------------------------


def test_cost_per_completed_task_and_error_cases() -> None:
    cpct = compute_cost_per_completed_task(10.0, 4.0, 6.0, completed_tasks=500)
    assert cpct == pytest.approx(0.04, rel=1e-9)

    with pytest.raises(ValueError):
        compute_cost_per_completed_task(10.0, 0.0, 0.0, completed_tasks=0)
    with pytest.raises(ValueError):
        compute_cost_per_completed_task(-1.0, 0.0, 0.0, completed_tasks=10)


def test_latency_adjusted_acceptance_monotonic_exponential_decay() -> None:
    # At or below 1,200 ms patience threshold, acceptance stays at base_acceptance (0.88)
    assert compute_latency_adjusted_acceptance(300.0) == pytest.approx(0.88)
    assert compute_latency_adjusted_acceptance(1_200.0) == pytest.approx(0.88)

    # At 3,200 ms (2.0 s past threshold): 0.88 * exp(-0.28 * 2.0)
    expected = 0.88 * math.exp(-0.56)
    assert compute_latency_adjusted_acceptance(3_200.0) == pytest.approx(expected, rel=1e-9)
    assert compute_latency_adjusted_acceptance(5_000.0) < compute_latency_adjusted_acceptance(3_200.0)

    with pytest.raises(ValueError):
        compute_latency_adjusted_acceptance(-50.0)


def test_vanity_seat_trap_exposes_dabblers_vs_value_active() -> None:
    before = saffron_before_self_service_snapshot()
    after = saffron_after_self_service_snapshot()

    v_before = evaluate_vanity_seat_trap(before.tasks)
    v_after = evaluate_vanity_seat_trap(after.tasks)

    assert v_before.mau_users == 41
    assert v_before.value_active_users == 15
    assert v_before.dabblers_count == 26
    assert v_before.vanity_gap_pct == pytest.approx(63.41, abs=0.02)
    assert "SEVERE_VANITY_TRAP" in v_before.verdict

    assert v_after.mau_users == 42
    assert v_after.value_active_users == 37
    assert v_after.dabblers_count == 5
    assert "HEALTHY_VALUE_CONVERSION" in v_after.verdict


def test_adoption_metrics_before_vs_after_improvements() -> None:
    m_before = compute_adoption_metrics(saffron_before_self_service_snapshot())
    m_after = compute_adoption_metrics(saffron_after_self_service_snapshot())

    # Self-service overhaul cuts CPCT by >65%, cuts latency tax, and lifts shadow displacement >85%
    assert m_after.workflow_completion_rate > m_before.workflow_completion_rate
    assert m_after.cost_per_completed_task_usd < m_before.cost_per_completed_task_usd * 0.4
    assert m_after.latency_tax_pct < 5.0
    assert m_before.latency_tax_pct > 25.0
    assert m_after.shadow_displacement_ratio > 0.85
    assert m_after.governed_spend_share_pct > 94.0

    # Empty snapshot raises ValueError
    with pytest.raises(ValueError):
        compute_adoption_metrics(
            AdoptionSnapshot("empty", 10, (), 1000.0, 500.0, 1000.0)
        )


def test_onboarding_funnel_ttftc_speedup_and_bottleneck() -> None:
    f_before, f_after = saffron_funnels_comparison()
    assert f_before.initial_cohort == 45
    assert f_before.final_shipped == 15
    assert f_before.total_median_minutes == pytest.approx(3_270.0)
    assert f_before.bottleneck_stage == "3. Local-to-platform SDK wiring"

    assert f_after.final_shipped == 37
    assert f_after.total_median_minutes == pytest.approx(11.5)
    assert f_after.end_to_end_conversion_pct == pytest.approx(82.22, abs=0.02)
    assert f_before.total_median_minutes / f_after.total_median_minutes > 250.0

    # Empty funnel rejected
    with pytest.raises(ValueError):
        analyse_onboarding_funnel("empty", ())

    # Latency curve buckets sum to completed tasks
    snap_after = saffron_after_self_service_snapshot()
    buckets = build_latency_acceptance_curve(snap_after.tasks)
    assert sum(b.requests for b in buckets) == sum(1 for r in snap_after.tasks if r.completed)


# ---------------------------------------------------------------------------
# 5. End-to-End Lab Runner CLI & Artifact Verification Test
# ---------------------------------------------------------------------------


def test_lab_n_runner_executes_cleanly_and_writes_valid_summary_json() -> None:
    runner = CODE_ROOT / "labs" / "ch85" / "run_ch85.py"
    summary_path = CODE_ROOT / "runs" / "ch85" / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Lab N (Unit 85) PASS" in proc.stdout
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert data["section_a_catalogue_validation"]["saffron_passed"] is True
    assert data["section_a_catalogue_validation"]["broken_catalogue_passed"] is False
    assert data["section_c_sdk_parity"]["python_triage_clean"]["portability_score"] == 100.0
    assert data["section_c_sdk_parity"]["go_legacy_broken"]["is_drop_in_compatible"] is False
    assert data["section_f_adoption_and_funnels"]["before_self_service"]["value_active_users"] == 15
    assert data["section_f_adoption_and_funnels"]["after_self_service"]["value_active_users"] == 37
    assert data["section_f_adoption_and_funnels"]["ttftc_median_speedup_x"] == pytest.approx(284.3, abs=0.2)
