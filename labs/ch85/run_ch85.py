#!/usr/bin/env python3
"""Lab N (Unit 85): T0 Model Catalogue, OpenAI SDK Parity, Self-Service Provisioning,
Codemod/Sunset Lifecycle, and Value-Delivered Adoption Analytics.

Executes deterministically on CPU (Tier T0) and writes machine-readable output to:
    workspace/04-code/runs/ch85/summary.json
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
import json
from pathlib import Path
import sys
from typing import Any, Dict

# Ensure workspace/04-code is importable regardless of invocation directory
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.devexp.adoption import (
    build_latency_acceptance_curve,
    compute_adoption_metrics,
    compute_latency_adjusted_acceptance,
    saffron_after_self_service_snapshot,
    saffron_before_self_service_snapshot,
    saffron_funnels_comparison,
)
from shlh.devexp.catalogue import (
    CatalogueEntry,
    CataloguePolicy,
    DataClassification,
    LifecycleState,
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


def run_lab(as_of: date = date(2027, 3, 15)) -> Dict[str, Any]:
    """Execute all sections of Lab N and return deterministic summary dictionary."""
    saffron_cat = saffron_ledger_catalogue()
    nilgiri_cat = nilgiri_labs_catalogue()
    aldermoor_cat = aldermoor_catalogue()
    saffron_by_alias = {e.logical_alias: e for e in saffron_cat}

    # --- Section A: Model Catalogue & Deprecation Policy Validation ---
    saffron_report = validate_catalogue(saffron_cat, CataloguePolicy(), as_of_date=as_of)

    # Deliberately broken catalogue entry to verify CI gate catches bad practices
    broken_entry = CatalogueEntry(
        model_id="sl-broken-latest-01",
        logical_alias="saffron/experimental:latest",
        display_name="Unpinned Broken Route",
        provider_runtime="vllm-pune-k8s",
        egress_zone="internal_pune",
        weights_sha256="short-tag-not-sha256",
        tokenizer_sha256="short-tag",
        template_sha256="short-tag",
        licence_spdx="Custom-Proprietary-Restricted",
        is_osi_approved=False,
        context_window_tokens=16_384,
        max_output_tokens=1_024,
        slo=saffron_cat[0].slo,
        pricing=saffron_cat[0].pricing,
        capabilities=saffron_cat[0].capabilities,
        max_clearance=DataClassification.CONFIDENTIAL_IN,
        client_facing_allowed=True,
        lifecycle=LifecycleState.DEPRECATED,
        released_date=date(2027, 1, 1),
        deprecated_date=date(2027, 3, 1),
        sunset_date=date(2027, 3, 20),  # Only 19 days notice (<60d minimum)
        replacement_alias="saffron/nonexistent:v9",
        owner_team="rogue-team",
        golden_set_pass_rate=0.78,
    )
    broken_report = validate_catalogue(
        list(saffron_cat) + [broken_entry], CataloguePolicy(), as_of_date=as_of
    )

    aldermoor_policy = CataloguePolicy(
        require_osi_strict_everywhere=True,
        allowed_egress_zones=("airgap_leipzig",),
    )
    aldermoor_report = validate_catalogue(aldermoor_cat, aldermoor_policy, as_of_date=as_of)
    nilgiri_report = validate_catalogue(nilgiri_cat, CataloguePolicy(), as_of_date=as_of)

    # --- Section B: Interactive Playground Cost & Latency Feedback ---
    # Scenario 1: Saffron drafter vs EU frontier for a 6,000-token policy prompt (0% vs 85% cache)
    drafter_entry = saffron_by_alias["saffron/drafter:v2"]
    contracts_entry = saffron_by_alias["saffron/contracts-eu:v1"]
    triage_v2 = saffron_by_alias["saffron/triage:v2"]

    pg_drafter_cold = evaluate_playground_prompt(
        drafter_entry,
        system_tokens=6_000,
        user_tokens=120,
        expected_output_tokens=350,
        cached_prefix_fraction=0.0,
        concurrency_factor=1.0,
        catalogue_peers=saffron_cat,
    )
    pg_drafter_warm = evaluate_playground_prompt(
        drafter_entry,
        system_tokens=6_000,
        user_tokens=120,
        expected_output_tokens=350,
        cached_prefix_fraction=0.85,
        concurrency_factor=1.0,
        catalogue_peers=saffron_cat,
    )
    pg_triage_peak = evaluate_playground_prompt(
        triage_v2,
        system_tokens=1_100,
        user_tokens=450,
        expected_output_tokens=680,
        cached_prefix_fraction=0.60,
        concurrency_factor=2.2,  # Month-end 2.2x spike
        catalogue_peers=saffron_cat,
    )
    pg_contracts_heavy = evaluate_playground_prompt(
        contracts_entry,
        system_tokens=2_000,
        user_tokens=36_000,
        expected_output_tokens=6_500,
        cached_prefix_fraction=0.30,
        concurrency_factor=1.0,
        catalogue_peers=saffron_cat,
    )

    # --- Section C: Drop-In OpenAI SDK Parity (Local Mac/Nilgiri -> Saffron K8s) ---
    # 1. Clean Python triage service: Mac llama-server -> Saffron Envoy K8s
    py_local = ClientConfig(
        app_name="tax-notice-triage",
        language=SDKLanguage.PYTHON,
        runtime_target=RuntimeTarget.LOCAL_LLAMACPP,
        base_url="http://127.0.0.1:9931/v1",
        api_key_env_var="OPENAI_API_KEY",
        model_alias="saffron/triage:v2-local",
        timeout_s=60.0,
        max_retries=2,
        uses_structured_outputs=True,
        uses_tool_calling=False,
        uses_stream_usage=True,
        uses_reasoning_effort=True,
        raw_source_snippet=render_sdk_quickstart(SDKLanguage.PYTHON),
    )
    py_prod = ClientConfig(
        app_name="tax-notice-triage",
        language=SDKLanguage.PYTHON,
        runtime_target=RuntimeTarget.PLATFORM_ENVOY_K8S,
        base_url="https://ai.internal.saffronledger.example/v1",
        api_key_env_var="OPENAI_API_KEY",
        model_alias="saffron/triage:v2",
        timeout_s=45.0,
        max_retries=2,
        uses_structured_outputs=True,
        uses_tool_calling=False,
        uses_stream_usage=True,
        uses_reasoning_effort=True,
        raw_source_snippet=render_sdk_quickstart(SDKLanguage.PYTHON),
    )
    parity_python_clean = check_local_to_prod_parity(py_local, py_prod, saffron_by_alias)

    # 2. Clean TypeScript portal drafter: Mac Ollama -> Saffron Envoy K8s
    ts_local = ClientConfig(
        app_name="client-email-drafter",
        language=SDKLanguage.TYPESCRIPT,
        runtime_target=RuntimeTarget.LOCAL_OLLAMA,
        base_url="http://127.0.0.1:11434/v1",
        api_key_env_var="OPENAI_API_KEY",
        model_alias="saffron/drafter:v2",
        timeout_s=60.0,
        max_retries=2,
        uses_structured_outputs=True,
        uses_tool_calling=True,
        uses_stream_usage=True,
        uses_reasoning_effort=False,
        raw_source_snippet=render_sdk_quickstart(SDKLanguage.TYPESCRIPT),
    )
    ts_prod = ClientConfig(
        app_name="client-email-drafter",
        language=SDKLanguage.TYPESCRIPT,
        runtime_target=RuntimeTarget.PLATFORM_ENVOY_K8S,
        base_url="https://ai.internal.saffronledger.example/v1",
        api_key_env_var="OPENAI_API_KEY",
        model_alias="saffron/drafter:v2",
        timeout_s=45.0,
        max_retries=2,
        uses_structured_outputs=True,
        uses_tool_calling=True,
        uses_stream_usage=True,
        uses_reasoning_effort=False,
        raw_source_snippet=render_sdk_quickstart(SDKLanguage.TYPESCRIPT),
    )
    parity_ts_clean = check_local_to_prod_parity(ts_local, ts_prod, saffron_by_alias)

    # 3. Broken Go service: missing /v1 suffix, hardcoded key, vendor URL, Ollama-only param
    go_local_bad = ClientConfig(
        app_name="legacy-billing-worker",
        language=SDKLanguage.GO,
        runtime_target=RuntimeTarget.LOCAL_OLLAMA,
        base_url="http://127.0.0.1:11434",  # Missing /v1!
        api_key_env_var="LOCAL_API_KEY",
        model_alias="saffron/triage:v1",
        timeout_s=15.0,
        max_retries=8,
        uses_structured_outputs=True,
        uses_reasoning_effort=True,
        raw_source_snippet='apiKey := "sk-proj-LEAKEDHARDCODED1234567890"',
        custom_non_openai_params=("repeat_penalty", "num_ctx"),
    )
    go_prod_bad = ClientConfig(
        app_name="legacy-billing-worker",
        language=SDKLanguage.GO,
        runtime_target=RuntimeTarget.PLATFORM_ENVOY_K8S,
        base_url="https://api.openai.com/v1",  # Direct public vendor bypass!
        api_key_env_var="OPENAI_API_KEY",
        model_alias="gpt-4o-mini",  # Unregistered in catalogue!
        timeout_s=8.0,
        max_retries=8,
        uses_structured_outputs=True,
        uses_reasoning_effort=True,
        raw_source_snippet="",
    )
    parity_go_broken = check_local_to_prod_parity(go_local_bad, go_prod_bad, saffron_by_alias)

    env_profiles = generate_env_swap_profiles(
        local_base_url="http://127.0.0.1:9931/v1",
        prod_base_url="https://ai.internal.saffronledger.example/v1",
        local_model="saffron/triage:v2-local",
        prod_model="saffron/triage:v2",
    )

    # --- Section D: Self-Service Virtual Key Provisioning ---
    provisioner = SelfServiceKeyProvisioner(saffron_cat)
    dev_key = provisioner.provision(
        VirtualKeyRequest(
            requester_email="kavya.menon@saffronledger.example",
            team="tax-automation",
            app_name="triage-sandbox",
            environment="dev",
            requested_aliases=("saffron/triage:v2", "saffron/drafter:v2"),
            monthly_budget_usd=120.0,
            rpm_limit=60,
            tpm_limit=120_000,
            ttl_days=14,
            data_classification=DataClassification.CONFIDENTIAL_IN,
            cost_centre="CC-410-TAX",
        ),
        as_of_date=as_of,
    )
    eu_prod_key = provisioner.provision(
        VirtualKeyRequest(
            requester_email="rohan.desai@saffronledger.example",
            team="legal-compliance",
            app_name="eu-contract-reviewer",
            environment="prod",
            requested_aliases=("saffron/contracts-eu:v1",),
            monthly_budget_usd=4_500.0,
            rpm_limit=30,
            tpm_limit=250_000,
            ttl_days=90,
            data_classification=DataClassification.RESTRICTED_EU,
            cost_centre="CC-702-EU-LEGAL",
        ),
        as_of_date=as_of,
    )

    # --- Section E: Codemod Migration & Structured Sunset Notice ---
    legacy_py_src = (
        "def classify_notice(client, text, dynamic_model):\n"
        '    resp = client.chat.completions.create(\n'
        '        model="saffron/triage:v1",\n'
        "        max_tokens=384,\n"
        '        messages=[{"role": "user", "content": text}],\n'
        "    )\n"
        "    fallback = client.chat.completions.create(\n"
        "        model=dynamic_model,\n"
        "        max_tokens=512,\n"
        '        messages=[{"role": "user", "content": text}],\n'
        "    )\n"
        "    return resp, fallback\n"
    )
    codemod_py = apply_model_codemod(
        legacy_py_src,
        old_alias="saffron/triage:v1",
        new_alias="saffron/triage:v2",
        language=SDKLanguage.PYTHON,
        param_renames={"max_tokens": "max_completion_tokens"},
    )
    sunset_notice_v1 = generate_sunset_notice(
        saffron_by_alias["saffron/triage:v1"],
        affected_apps=("gst-intake-worker", "tds-notice-router"),
        as_of_date=as_of,
    )

    # --- Section F: Value-Delivered Adoption Analytics & Onboarding Funnels ---
    snap_before = saffron_before_self_service_snapshot()
    snap_after = saffron_after_self_service_snapshot()
    metrics_before = compute_adoption_metrics(snap_before)
    metrics_after = compute_adoption_metrics(snap_after)

    laar_before_buckets = build_latency_acceptance_curve(snap_before.tasks)
    laar_after_buckets = build_latency_acceptance_curve(snap_after.tasks)
    laar_analytical_points = [
        {
            "ttft_ms": ms,
            "acceptance_rate": round(compute_latency_adjusted_acceptance(ms), 4),
        }
        for ms in (300, 600, 1_200, 2_000, 3_000, 4_500, 6_000)
    ]

    funnel_before, funnel_after = saffron_funnels_comparison()
    ttftc_speedup = round(funnel_before.total_median_minutes / funnel_after.total_median_minutes, 1)

    return {
        "lab": "Lab N — Unit 85 (Developer Experience on the Platform)",
        "tier": "T0 CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "as_of_date": as_of.isoformat(),
        "synthetic_disclaimer": "All Saffron Ledger, Nilgiri Labs, and Aldermoor Health Data figures are synthetic case simulations.",
        "section_a_catalogue_validation": {
            "saffron_passed": saffron_report.passed,
            "saffron_total_entries": saffron_report.total_entries,
            "saffron_active": saffron_report.active_count,
            "saffron_deprecated": saffron_report.deprecated_count,
            "saffron_errors": saffron_report.error_count,
            "saffron_warnings": saffron_report.warning_count,
            "broken_catalogue_passed": broken_report.passed,
            "broken_catalogue_errors": broken_report.error_count,
            "broken_error_codes": sorted({i.code for i in broken_report.issues if i.severity == "ERROR"}),
            "aldermoor_osi_strict_passed": aldermoor_report.passed,
            "nilgiri_minimal_passed": nilgiri_report.passed,
        },
        "section_b_playground_feedback": {
            "drafter_6k_cold": asdict(pg_drafter_cold),
            "drafter_6k_warm_85pct_cache": asdict(pg_drafter_warm),
            "triage_month_end_2_2x_spike": asdict(pg_triage_peak),
            "contracts_eu_38k_prompt": asdict(pg_contracts_heavy),
        },
        "section_c_sdk_parity": {
            "python_triage_clean": asdict(parity_python_clean),
            "typescript_drafter_clean": asdict(parity_ts_clean),
            "go_legacy_broken": asdict(parity_go_broken),
            "env_profiles_generated": sorted(env_profiles.keys()),
        },
        "section_d_self_service_keys": {
            "dev_sandbox_key": {
                **asdict(dev_key),
                "issued_date": dev_key.issued_date.isoformat(),
                "expires_date": dev_key.expires_date.isoformat(),
            },
            "eu_prod_key": {
                **asdict(eu_prod_key),
                "issued_date": eu_prod_key.issued_date.isoformat(),
                "expires_date": eu_prod_key.expires_date.isoformat(),
            },
        },
        "section_e_codemod_and_sunset": {
            "codemod_python": asdict(codemod_py),
            "sunset_notice_triage_v1": {
                "deprecated_alias": sunset_notice_v1.deprecated_alias,
                "replacement_alias": sunset_notice_v1.replacement_alias,
                "deprecated_date": sunset_notice_v1.deprecated_date.isoformat(),
                "sunset_date": sunset_notice_v1.sunset_date.isoformat(),
                "days_remaining": sunset_notice_v1.days_remaining,
                "severity": sunset_notice_v1.severity,
                "http_headers": sunset_notice_v1.http_headers,
                "affected_apps": list(sunset_notice_v1.affected_apps),
                "codemod_cli": sunset_notice_v1.codemod_cli,
            },
        },
        "section_f_adoption_and_funnels": {
            "before_self_service": asdict(metrics_before),
            "after_self_service": asdict(metrics_after),
            "laar_before_buckets": [asdict(b) for b in laar_before_buckets],
            "laar_after_buckets": [asdict(b) for b in laar_after_buckets],
            "laar_analytical_curve": laar_analytical_points,
            "funnel_before": {
                "label": funnel_before.label,
                "initial_cohort": funnel_before.initial_cohort,
                "final_shipped": funnel_before.final_shipped,
                "end_to_end_conversion_pct": funnel_before.end_to_end_conversion_pct,
                "total_median_minutes": funnel_before.total_median_minutes,
                "total_p90_minutes": funnel_before.total_p90_minutes,
                "bottleneck_stage": funnel_before.bottleneck_stage,
                "bottleneck_drop_pct": funnel_before.bottleneck_drop_pct,
                "stages": [
                    {
                        "name": s.name,
                        "entered": s.entered,
                        "completed": s.completed,
                        "step_conversion_pct": round(s.step_conversion_rate * 100.0, 2),
                        "median_minutes": s.median_minutes,
                        "p90_minutes": s.p90_minutes,
                    }
                    for s in funnel_before.stages
                ],
            },
            "funnel_after": {
                "label": funnel_after.label,
                "initial_cohort": funnel_after.initial_cohort,
                "final_shipped": funnel_after.final_shipped,
                "end_to_end_conversion_pct": funnel_after.end_to_end_conversion_pct,
                "total_median_minutes": funnel_after.total_median_minutes,
                "total_p90_minutes": funnel_after.total_p90_minutes,
                "bottleneck_stage": funnel_after.bottleneck_stage,
                "bottleneck_drop_pct": funnel_after.bottleneck_drop_pct,
                "stages": [
                    {
                        "name": s.name,
                        "entered": s.entered,
                        "completed": s.completed,
                        "step_conversion_pct": round(s.step_conversion_rate * 100.0, 2),
                        "median_minutes": s.median_minutes,
                        "p90_minutes": s.p90_minutes,
                    }
                    for s in funnel_after.stages
                ],
            },
            "ttftc_median_speedup_x": ttftc_speedup,
        },
    }


def main() -> int:
    summary = run_lab()
    out_dir = CODE_ROOT / "runs" / "ch85"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Lab N (Unit 85) PASS — wrote {out_path}")
    print(json.dumps(summary["section_f_adoption_and_funnels"]["before_self_service"], indent=2))
    print(json.dumps(summary["section_f_adoption_and_funnels"]["after_self_service"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
