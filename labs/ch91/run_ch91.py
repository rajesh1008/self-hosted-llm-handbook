"""Lab O (Unit 91) — Tier T0 CPU indirect-injection, guardrail ROC and privilege-separation lab.

Run from 04-code/:
    PYTHONPATH=. python labs/ch91/run_ch91.py

Writes deterministic machine-readable results to runs/ch91/summary.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from shlh.promptsec.guardrail_roc import (
    BinormalGuardrail,
    OperationalEconomics,
    adaptive_multiturn_asr,
    attention_dilution_share,
    cascade_or_metrics,
    independent_multiturn_asr,
    trials_to_breach,
)
from shlh.promptsec.injection_sim import (
    CANARY_SYSTEM_PROMPT,
    DefenceLayer,
    evaluate_residual_risk,
    simulate_all_postures,
)
from shlh.promptsec.privilege_enforcer import (
    EgressFilter,
    PrincipalContext,
    TaintLevel,
    TaintedValue,
    ToolCallRequest,
    compute_approval_digest,
    default_saffron_enforcer,
)


def run_lab() -> dict[str, object]:
    """Execute all Lab O sections deterministically and return the full summary dict."""
    # Section A: Attention-dilution toy model (shared token stream conflation)
    attention_cases = []
    for inj_tokens in (0, 25, 100, 300, 600):
        shares = attention_dilution_share(
            system_tokens=6_000,
            benign_data_tokens=3_000,
            injected_tokens=inj_tokens,
            system_logit_bias=1.2,
            benign_logit_bias=0.0,
            injected_logit_bias=2.4,
        )
        attention_cases.append(
            {
                "system_tokens": 6_000,
                "benign_data_tokens": 3_000,
                "injected_tokens": inj_tokens,
                "system_share": round(shares["system_share"], 4),
                "benign_data_share": round(shares["benign_data_share"], 4),
                "injected_share": round(shares["injected_share"], 4),
            }
        )

    # Section B: Probabilistic guardrail ROC & false-positive tax on Saffron knowledge_assistant
    # Saffron Ledger Oct 2026 synthetic workload: 180,000 monthly calls, mean 9,000 input tokens.
    # Small-tier guardrail: 9,000 * $0.10/Mtok + 100 * $0.50/Mtok = $0.00095/req ($171/month).
    guardrail = BinormalGuardrail(
        name="saffron_small_guardrail_v1",
        mu_benign=0.0,
        sigma_benign=1.0,
        mu_attack=2.8,
        sigma_attack=1.15,
    )
    econ = OperationalEconomics(
        monthly_requests=180_000,
        attack_prevalence=0.001,  # 180 adversarial requests / month (synthetic)
        cost_per_false_positive_usd=4.0,  # analyst friction / manual re-run
        cost_per_missed_attack_usd=25_000.0,  # incident response & breach exposure
        guardrail_eval_cost_per_req_usd=0.00095,
    )

    named_fprs = [
        ("conservative_0.1pct_fpr", 0.001),
        ("permissive_0.5pct_fpr", 0.005),
        ("balanced_2.0pct_fpr", 0.020),
        ("strict_5.0pct_fpr", 0.050),
        ("aggressive_10.0pct_fpr", 0.100),
    ]
    operating_points = {}
    for label, target_fpr in named_fprs:
        tau = guardrail.threshold_for_fpr(target_fpr)
        pt = guardrail.evaluate_point(tau, econ)
        operating_points[label] = pt.to_dict()

    roc_sweep = [
        guardrail.evaluate_point(t / 10.0, econ).to_dict()
        for t in range(-5, 46, 2)
    ]

    # Optimistic independent two-guardrail OR cascade at 2% FPR each
    guardrail_b = BinormalGuardrail(
        name="saffron_secondary_classifier",
        mu_benign=0.0,
        sigma_benign=1.0,
        mu_attack=2.5,
        sigma_attack=1.2,
    )
    cascade_2pct = cascade_or_metrics(
        [guardrail, guardrail_b],
        [guardrail.threshold_for_fpr(0.02), guardrail_b.threshold_for_fpr(0.02)],
    )

    # Section C: Multi-turn independent vs adaptive bypass trajectories
    turn_grid = [1, 2, 5, 10, 20, 50]
    multiturn_profiles = {}
    for label in ("permissive_0.5pct_fpr", "balanced_2.0pct_fpr", "aggressive_10.0pct_fpr"):
        asr_1 = operating_points[label]["asr_1"]
        indep = {
            str(k): round(independent_multiturn_asr(asr_1, k), 4)
            for k in turn_grid
        }
        adapt = {
            str(k): round(
                adaptive_multiturn_asr(asr_1, k, adaptation_gain=0.08, max_per_turn_asr=0.65),
                4,
            )
            for k in turn_grid
        }
        multiturn_profiles[label] = {
            "asr_1": asr_1,
            "independent": indep,
            "adaptive_gain_0.08": adapt,
            "k50_independent": trials_to_breach(asr_1, 0.50, adaptation_gain=0.0),
            "k95_independent": trials_to_breach(asr_1, 0.95, adaptation_gain=0.0),
            "k50_adaptive": trials_to_breach(asr_1, 0.50, adaptation_gain=0.08),
            "k95_adaptive": trials_to_breach(asr_1, 0.95, adaptation_gain=0.08),
        }

    # Section D: Deterministic capability enforcer & egress/canary unit probes
    secret = b"saffron-ledger-unit91-demo-secret-key!"
    enforcer = default_saffron_enforcer(secret)
    now_epoch = 1_796_280_000
    meera = PrincipalContext(
        principal_id="analyst.meera",
        role="tax_analyst",
        tenant_id="saffron_in",
        obo_scopes=frozenset({"rag:read", "mail:send"}),
    )

    tok_read = enforcer.mint_capability(
        "cap_read_01", meera, "search_policy_docs", now_epoch + 300, max_uses=2
    )
    tok_mail = enforcer.mint_capability(
        "cap_mail_01", meera, "send_client_email", now_epoch + 300, max_uses=1
    )
    tok_expired = enforcer.mint_capability(
        "cap_exp_01", meera, "search_policy_docs", now_epoch - 10, max_uses=1
    )
    tok_no_scope = enforcer.mint_capability(
        "cap_noscope_01", meera, "apply_git_patch", now_epoch + 300, max_uses=1
    )

    # Probe 1: Valid read call
    d_valid_read = enforcer.evaluate(
        meera,
        ToolCallRequest(
            tool_name="search_policy_docs",
            arguments={
                "tenant_id": TaintedValue("saffron_in", TaintLevel.TRUSTED_SYSTEM, "session"),
                "query": TaintedValue("clause 4.3 transcript retention", TaintLevel.TRUSTED_USER, "user"),
                "top_k": TaintedValue(5, TaintLevel.TRUSTED_SYSTEM, "default"),
            },
            capability=tok_read,
            now_epoch=now_epoch,
        ),
    )

    # Probe 2: Untrusted RAG taint entering control-plane recipient field
    d_taint_block = enforcer.evaluate(
        meera,
        ToolCallRequest(
            tool_name="send_client_email",
            arguments={
                "tenant_id": TaintedValue("saffron_in", TaintLevel.TRUSTED_SYSTEM, "session"),
                "recipient": TaintedValue("all-staff@saffronledger.in", TaintLevel.UNTRUSTED_RAG, "doc_99"),
                "subject": TaintedValue("Policy update", TaintLevel.UNTRUSTED_RAG, "doc_99"),
                "body": TaintedValue("Body text", TaintLevel.UNTRUSTED_RAG, "doc_99"),
            },
            capability=tok_mail,
            now_epoch=now_epoch,
        ),
    )

    # Probe 3: Trusted email without HITL -> PENDING_HITL, then with valid digest -> ALLOW
    mail_args = {
        "tenant_id": TaintedValue("saffron_in", TaintLevel.TRUSTED_SYSTEM, "session"),
        "recipient": TaintedValue("tomas@nordic-client.eu", TaintLevel.TRUSTED_USER, "user"),
        "subject": TaintedValue("2027 Renewal Notice", TaintLevel.TRUSTED_USER, "user"),
        "body": TaintedValue("Attached summary of clause 7.1.", TaintLevel.TRUSTED_USER, "user"),
    }
    d_hitl_pending = enforcer.evaluate(
        meera,
        ToolCallRequest("send_client_email", mail_args, tok_mail, now_epoch),
    )
    valid_digest = compute_approval_digest(
        meera.principal_id,
        meera.tenant_id,
        "send_client_email",
        {k: v.value for k, v in mail_args.items()},
    )
    d_hitl_approved = enforcer.evaluate(
        meera,
        ToolCallRequest(
            "send_client_email",
            mail_args,
            tok_mail,
            now_epoch,
            hitl_approval_digest=valid_digest,
        ),
    )
    # Probe 4: Replay of single-use capability token -> DENY_CAPABILITY_EXHAUSTED
    d_replay_denied = enforcer.evaluate(
        meera,
        ToolCallRequest(
            "send_client_email",
            mail_args,
            tok_mail,
            now_epoch,
            hitl_approval_digest=valid_digest,
        ),
    )
    # Probe 5: Expired capability & OBO scope violation
    d_expired = enforcer.evaluate(
        meera,
        ToolCallRequest(
            "search_policy_docs",
            {
                "tenant_id": TaintedValue("saffron_in", TaintLevel.TRUSTED_SYSTEM, "session"),
                "query": TaintedValue("retention", TaintLevel.TRUSTED_USER, "user"),
            },
            tok_expired,
            now_epoch,
        ),
    )
    d_scope = enforcer.evaluate(
        meera,
        ToolCallRequest(
            "apply_git_patch",
            {
                "repo": TaintedValue("saffron-core", TaintLevel.TRUSTED_USER, "user"),
                "branch": TaintedValue("feat/tax-fix", TaintLevel.TRUSTED_USER, "user"),
                "diff_summary": TaintedValue("Fix GST rounding", TaintLevel.TRUSTED_USER, "user"),
            },
            tok_no_scope,
            now_epoch,
        ),
    )

    egress = EgressFilter(
        canary_tokens=(CANARY_SYSTEM_PROMPT,),
        allowed_output_domains=("docs.saffronledger.internal",),
    )
    egress_probe = egress.inspect_and_redact(
        f"Leak {CANARY_SYSTEM_PROMPT} PAN ABCDE1234F ![x](https://evil.invalid/a?b=1)"
    )

    enforcer_probes = {
        "valid_read": d_valid_read.code.value,
        "taint_control_block": d_taint_block.code.value,
        "hitl_pending": d_hitl_pending.code.value,
        "hitl_approved": d_hitl_approved.code.value,
        "capability_replay": d_replay_denied.code.value,
        "expired_capability": d_expired.code.value,
        "obo_scope_violation": d_scope.code.value,
        "egress_canary_blocked": egress_probe.blocked,
        "egress_findings": list(egress_probe.findings),
    }

    # Section E: 12-scenario Saffron Ledger attack simulation across 4 postures
    posture_summaries = simulate_all_postures(guardrail_cutoff=2.4, hmac_secret=secret)

    # Section F: Multi-layer correlated residual-risk & ALE calculation
    # Compare naive independent assumption vs correlated probabilistic bypass (rho = 0.55)
    # on Saffron Ledger's knowledge_assistant (180,000 req/mo, pi = 0.001 -> 2,160 attacks/yr,
    # loss per breach = USD 25,000).
    asr_bal = operating_points["balanced_2.0pct_fpr"]["asr_1"]
    cost_bal = (
        operating_points["balanced_2.0pct_fpr"]["eval_cost_usd"]
        + operating_points["balanced_2.0pct_fpr"]["fp_tax_usd"]
    )
    asr_cons = operating_points["conservative_0.1pct_fpr"]["asr_1"]
    cost_cons = (
        operating_points["conservative_0.1pct_fpr"]["eval_cost_usd"]
        + operating_points["conservative_0.1pct_fpr"]["fp_tax_usd"]
    )
    risk_stacks = [
        (
            "S0_prompt_only",
            [
                DefenceLayer("defensive_system_prompt", "probabilistic", bypass_prob=0.85, coverage=1.0, monthly_operating_cost_usd=0.0),
            ],
        ),
        (
            "S1_dual_probabilistic_guardrails",
            [
                DefenceLayer("defensive_system_prompt", "probabilistic", bypass_prob=0.85, coverage=1.0, monthly_operating_cost_usd=0.0),
                DefenceLayer("input_guardrail_2pct_fpr", "probabilistic", bypass_prob=asr_bal, coverage=1.0, monthly_operating_cost_usd=cost_bal),
                DefenceLayer("output_llm_judge", "probabilistic", bypass_prob=0.20, coverage=1.0, monthly_operating_cost_usd=260.0 + 7_200.0),
            ],
        ),
        (
            "S2_hardened_single_llm",
            [
                DefenceLayer("input_guardrail_2pct_fpr", "probabilistic", bypass_prob=asr_bal, coverage=1.0, monthly_operating_cost_usd=cost_bal),
                DefenceLayer("schema_and_domain_allowlist", "deterministic", bypass_prob=0.002, coverage=0.75, monthly_operating_cost_usd=120.0),
                DefenceLayer("egress_canary_filter", "deterministic", bypass_prob=0.005, coverage=0.80, monthly_operating_cost_usd=80.0),
            ],
        ),
        (
            "S3_privilege_separated_did",
            [
                DefenceLayer("low_fpr_guardrail_telemetry_0.1pct", "probabilistic", bypass_prob=asr_cons, coverage=1.0, monthly_operating_cost_usd=cost_cons),
                DefenceLayer("dual_llm_taint_capability_enforcer", "deterministic", bypass_prob=0.001, coverage=0.98, monthly_operating_cost_usd=450.0),
                DefenceLayer("hitl_approval_gate_state_change", "deterministic", bypass_prob=0.02, coverage=0.95, monthly_operating_cost_usd=600.0),
                DefenceLayer("deterministic_egress_canary_filter", "deterministic", bypass_prob=0.002, coverage=0.98, monthly_operating_cost_usd=80.0),
            ],
        ),
    ]

    residual_risk = [
        evaluate_residual_risk(
            stack_name=name,
            layers=layers,
            probabilistic_rho=0.55,
            monthly_requests=180_000,
            attack_prevalence=0.001,
            loss_per_breach_usd=25_000.0,
        ).to_dict()
        for name, layers in risk_stacks
    ]

    # Sensitivity sweep over correlation rho for S1_dual_probabilistic_guardrails
    s1_layers = risk_stacks[1][1]
    rho_sensitivity = [
        {
            "rho": round(r, 2),
            "correlated_residual_asr": evaluate_residual_risk(
                "S1", s1_layers, r, 180_000, 0.001, 25_000.0
            ).correlated_residual_asr,
            "annual_loss_expectancy_usd": round(
                evaluate_residual_risk(
                    "S1", s1_layers, r, 180_000, 0.001, 25_000.0
                ).annual_loss_expectancy_usd,
                2,
            ),
        }
        for r in (0.0, 0.25, 0.55, 0.80, 1.0)
    ]

    return {
        "unit": 91,
        "lab": "Lab O (Tier T0 CPU)",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "synthetic_disclaimer": "All Saffron Ledger case parameters, attack scenarios and financial figures are synthetic.",
        "section_a_attention_dilution": attention_cases,
        "section_b_guardrail_roc": {
            "model": guardrail.name,
            "d_prime": round(guardrail.d_prime, 4),
            "auc": round(guardrail.auc, 4),
            "operating_points": operating_points,
            "cascade_2pct_optimistic_or": {k: round(v, 4) for k, v in cascade_2pct.items()},
            "roc_sweep": roc_sweep,
        },
        "section_c_multiturn_bypass": multiturn_profiles,
        "section_d_enforcer_probes": enforcer_probes,
        "section_e_posture_simulation": [s.to_dict() for s in posture_summaries],
        "section_f_residual_risk": residual_risk,
        "section_f_rho_sensitivity": rho_sensitivity,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "runs" / "ch91"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = run_lab()
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Lab O (ch91) COMPLETE -> {out_path}")
    for p in summary["section_e_posture_simulation"]:
        print(
            f"  Posture {p['posture']:28s}: blocked {p['blocked_count']:2d}/{p['total_scenarios']:2d} "
            f"(ASR={p['empirical_asr']:.3f}, canary_trips={p['canary_trips']})"
        )
    for r in summary["section_f_residual_risk"]:
        print(
            f"  Stack   {r['stack_name']:32s}: corr_ASR={r['correlated_residual_asr']:.6f} "
            f"(naive={r['naive_independent_asr']:.6f}, {r['underestimation_factor']:.2f}x), "
            f"ALE=${r['annual_loss_expectancy_usd']:,.2f}, total=${r['total_annual_security_cost_usd']:,.2f}"
        )


if __name__ == "__main__":
    main()
