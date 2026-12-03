"""Rigorous verification test suite for Unit 86: Serving agents at platform scale.

Covers:
- Closed-form multi-turn token accumulation, prefix-reuse ceilings, and GB vs GiB KV geometry.
- Runaway loop heavy-tail amplification and hard-cap mitigation.
- KV-cache eviction fixed-point phase transition and Tier-2 host-DRAM offload savings.
- Multi-replica routing invariants (round-robin vs sticky vs prefix-aware bounded-load).
- Hierarchical timeout invariants, effective clipped deadlines, and precedence.
- Cooperative cancellation tree propagation and post-cancel admission rejection.
- Hard per-run budget enforcement across all six resource axes plus loop detection.
- MCP-behind-AI-Gateway OIDC/OBO attenuation, audience binding, schema, allow-list, and egress.
- OpenTelemetry GenAI multi-step trace structural, token-conservation, and privacy validation.
- End-to-end lab runner execution and summary.json schema verification.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.platformagents import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    CancellationToken,
    EgressBoundary,
    HierarchicalTimeoutPolicy,
    McpToolSpec,
    ModelKvSpec,
    OtelGenAISpan,
    RiskTier,
    RoutingSimConfig,
    RunBudgetSpec,
    RunLedger,
    SandboxProfile,
    TerminationReason,
    UserOidcToken,
    build_saffron_mcp_gateway,
    compute_multiturn_session_math,
    compute_runaway_tail_impact,
    make_w3c_id,
    saffron_coding_model_spec,
    simulate_agentic_routing,
    solve_kv_eviction_fixed_point,
    validate_genai_trace,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Multi-Turn Session Math & KV Geometry Tests
# ---------------------------------------------------------------------------


def test_multiturn_session_closed_form_saffron_18_steps() -> None:
    m = compute_multiturn_session_math(
        steps=18,
        base_prompt_tokens=12_000,
        delta_tokens_per_step=1_000,
        shared_system_tokens=8_000,
        visible_output_per_step=300,
        reasoning_output_per_step=500,
    )
    assert m.total_prompt_tokens == 369_000
    assert m.final_context_tokens == 29_000
    assert m.within_session_shareable_tokens == 340_000
    assert m.total_output_tokens == 14_400
    assert pytest.approx(m.within_session_max_hit_rate, abs=1e-5) == 340_000 / 369_000
    assert pytest.approx(m.cross_session_max_hit_rate, abs=1e-5) == 348_000 / 369_000
    assert m.within_session_max_hit_rate > 0.92


def test_multiturn_session_validation_bounds() -> None:
    with pytest.raises(ValueError):
        compute_multiturn_session_math(steps=0)
    with pytest.raises(ValueError):
        compute_multiturn_session_math(base_prompt_tokens=1_000, shared_system_tokens=2_000)


def test_kv_geometry_binary_gib_vs_decimal_gb() -> None:
    spec = saffron_coding_model_spec(dram_offload_gib=128.0)
    # 2 * 40 * 8 * 128 * 2 = 163,840 bytes/token = 160 KiB/token
    assert spec.kv_bytes_per_token == 163_840
    assert spec.hbm_capacity_tokens == int((36.0 * BYTES_PER_GIB) // 163_840)
    assert spec.hbm_capacity_tokens == 235_929
    # 20,000 tokens = 3.2768 decimal GB -> at 40 GB/s = 81.92 ms
    assert pytest.approx(spec.dram_restore_ms(20_000), abs=1e-3) == (
        (20_000 * 163_840) / (40.0 * BYTES_PER_GB) * 1000.0
    )
    assert spec.dram_restore_ms(20_000) < spec.prefill_ms(20_000) / 10.0


def test_runaway_tail_amplification_and_cap_savings() -> None:
    uncapped = compute_runaway_tail_impact(normal_steps=18, runaway_steps=100, runaway_fraction=0.03)
    capped = compute_runaway_tail_impact(normal_steps=18, runaway_steps=25, runaway_fraction=0.03)
    assert uncapped.runaway_session_prompt_tokens == 6_150_000
    assert uncapped.per_run_amplification == pytest.approx(6_150_000 / 369_000, rel=1e-3)
    assert uncapped.runaway_share_of_fleet_prompts > 0.34
    assert capped.runaway_share_of_fleet_prompts < 0.05
    assert capped.inflated_monthly_cost_usd < uncapped.inflated_monthly_cost_usd - 6_000.0


# ---------------------------------------------------------------------------
# 2. KV-Eviction Fixed Point & Multi-Replica Routing Simulator Tests
# ---------------------------------------------------------------------------


def test_kv_eviction_phase_transition_and_dram_mitigation() -> None:
    spec_hbm = saffron_coding_model_spec(dram_offload_gib=0.0)
    spec_dram = saffron_coding_model_spec(dram_offload_gib=128.0)

    fast = solve_kv_eviction_fixed_point(spec_hbm, tool_wait_s=1.0)
    slow_hbm = solve_kv_eviction_fixed_point(spec_hbm, tool_wait_s=14.0)
    slow_dram = solve_kv_eviction_fixed_point(spec_dram, tool_wait_s=14.0)

    assert fast.hbm_hit_prob > 0.99
    assert not fast.thrashing
    assert slow_hbm.thrashing
    assert slow_hbm.hbm_eviction_lifetime_s < 5.0
    assert slow_hbm.expected_ttft_ms > 900.0
    # DRAM offload rescues the 14s tool wait from cold prefill
    assert slow_dram.dram_hit_prob > 0.75
    assert slow_dram.expected_ttft_ms < slow_hbm.expected_ttft_ms * 0.40


def test_routing_steady_dram_sticky_beats_round_robin_on_prefix_and_ttft() -> None:
    spec = saffron_coding_model_spec(dram_offload_gib=128.0)
    cfg = RoutingSimConfig(num_replicas=4, num_sessions=40, fanout_burst_multiplier=1.0, seed=42)
    rr = simulate_agentic_routing("round_robin", spec, cfg)
    sticky = simulate_agentic_routing("sticky_affinity", spec, cfg)
    pabl = simulate_agentic_routing("prefix_bounded_load", spec, cfg)

    assert sticky.prefix_hit_rate > rr.prefix_hit_rate + 0.12
    assert pabl.prefix_hit_rate > rr.prefix_hit_rate + 0.08
    assert pabl.p50_ttft_ms < rr.p50_ttft_ms
    assert pabl.max_to_mean_replica_load <= sticky.max_to_mean_replica_load


def test_routing_fanout_burst_pabl_prevents_sticky_collapse() -> None:
    spec = saffron_coding_model_spec(dram_offload_gib=128.0)
    cfg = RoutingSimConfig(num_replicas=4, num_sessions=64, fanout_burst_multiplier=3.0, seed=20261203)
    rr = simulate_agentic_routing("round_robin", spec, cfg)
    sticky = simulate_agentic_routing("sticky_affinity", spec, cfg)
    pabl = simulate_agentic_routing("prefix_bounded_load", spec, cfg)

    # Pure sticky collapses under subagent fan-out burst
    assert sticky.max_to_mean_replica_load > 2.0
    assert sticky.p99_ttft_ms > 20_000.0
    # Prefix-aware bounded-load keeps balance tight and beats both sticky and round-robin on P99!
    assert pabl.max_to_mean_replica_load < 1.25
    assert pabl.p99_ttft_ms < sticky.p99_ttft_ms / 10.0
    assert pabl.p99_ttft_ms < rr.p99_ttft_ms / 2.0
    assert pabl.jains_fairness_index > 0.99


def test_routing_invalid_policy_rejected() -> None:
    spec = saffron_coding_model_spec()
    cfg = RoutingSimConfig()
    with pytest.raises(ValueError):
        simulate_agentic_routing("random_chaos", spec, cfg)


# ---------------------------------------------------------------------------
# 3. Hierarchical Timeouts, Cooperative Cancellation & Run Budgets
# ---------------------------------------------------------------------------


def test_hierarchical_timeout_invariants_and_monotonic_clipping() -> None:
    with pytest.raises(ValueError):
        HierarchicalTimeoutPolicy(per_token_s=60.0, per_turn_s=60.0)
    with pytest.raises(ValueError):
        HierarchicalTimeoutPolicy(per_turn_s=400.0, per_run_s=300.0)
    with pytest.raises(ValueError):
        HierarchicalTimeoutPolicy(per_run_s=300.0, tool_overrides_s={"bad_tool": 450.0})

    pol = HierarchicalTimeoutPolicy(
        per_token_s=10.0, per_turn_s=60.0, per_tool_s=30.0, per_run_s=300.0,
        tool_overrides_s={"run_pytest": 45.0},
    )
    assert pol.effective_turn_timeout(elapsed_run_s=280.0) == 20.0
    assert pol.effective_tool_timeout("run_pytest", elapsed_run_s=285.0) == 15.0
    assert pol.effective_token_timeout(elapsed_run_s=296.0, elapsed_turn_s=58.0) == 2.0


def test_cooperative_cancellation_propagates_to_entire_subtree() -> None:
    root = CancellationToken("run:root")
    stream = root.spawn_child("stream:vllm-1")
    tool = root.spawn_child("tool:pytest")
    sub = root.spawn_child("subagent:1")
    sub_stream = sub.spawn_child("stream:vllm-2")

    aborted = []
    for node in (root, stream, tool, sub, sub_stream):
        node.on_cancel(lambda n, r, ts: aborted.append((n, r, ts)))

    count = root.cancel(TerminationReason.CANCELLED_CLIENT, 12.5)
    assert count == 5
    assert all(n.is_cancelled for n in (root, stream, tool, sub, sub_stream))
    assert root.reason == TerminationReason.CANCELLED_CLIENT
    assert sub.reason == TerminationReason.CANCELLED_PARENT
    assert len(aborted) == 5
    # Idempotent second cancel returns 0
    assert root.cancel(TerminationReason.TIMEOUT_RUN, 13.0) == 0
    # Late-spawned child under already-cancelled parent starts cancelled
    late_child = root.spawn_child("late")
    assert late_child.is_cancelled


def test_run_ledger_enforces_all_six_budget_axes() -> None:
    to = HierarchicalTimeoutPolicy(per_token_s=10.0, per_turn_s=60.0, per_tool_s=30.0, per_run_s=300.0)

    # 1. max_steps
    l_steps = RunLedger("r-steps", RunBudgetSpec(max_steps=1), to)
    assert l_steps.admit_llm_turn(0.0, 1000)[0]
    assert l_steps.record_llm_turn(2.0, 2.0, 0.1, 1000, 0, 100)[0]
    assert l_steps.admit_llm_turn(3.0, 1000) == (False, TerminationReason.BUDGET_STEPS)

    # 2. max_wall_clock_s (strictly below per_run_s)
    l_wall = RunLedger("r-wall", RunBudgetSpec(max_wall_clock_s=100.0), to)
    assert l_wall.admit_llm_turn(105.0, 1000) == (False, TerminationReason.BUDGET_WALL_CLOCK)

    # 3. max_input_tokens
    l_in = RunLedger("r-in", RunBudgetSpec(max_input_tokens=5_000), to)
    assert l_in.admit_llm_turn(0.0, 6_000) == (False, TerminationReason.BUDGET_INPUT_TOKENS)

    # 4. max_output_tokens
    l_out = RunLedger("r-out", RunBudgetSpec(max_output_tokens=500), to)
    l_out.admit_llm_turn(0.0, 1000)
    assert l_out.record_llm_turn(3.0, 3.0, 0.1, 1000, 0, 600) == (False, TerminationReason.BUDGET_OUTPUT_TOKENS)

    # 5. max_tool_invocations
    l_tool = RunLedger("r-tool", RunBudgetSpec(max_tool_invocations=1), to)
    assert l_tool.admit_and_record_tool(2.0, "read_file", {"path": "a.py"}, 0.5)[0]
    assert l_tool.admit_and_record_tool(3.0, "read_file", {"path": "b.py"}, 0.5) == (
        False,
        TerminationReason.BUDGET_TOOL_CALLS,
    )

    # 6. max_cost_usd
    l_cost = RunLedger("r-cost", RunBudgetSpec(max_cost_usd=0.01), to)
    assert l_cost.admit_llm_turn(0.0, 10_000, 0) == (False, TerminationReason.BUDGET_COST_USD)


def test_run_ledger_timeout_precedence_and_loop_detection() -> None:
    to = HierarchicalTimeoutPolicy(per_token_s=5.0, per_turn_s=30.0, per_tool_s=15.0, per_run_s=120.0)
    budget = RunBudgetSpec()

    # Inter-token stall
    l1 = RunLedger("r-tok", budget, to)
    l1.admit_llm_turn(0.0, 1000)
    assert l1.record_llm_turn(8.0, 8.0, 6.2, 1000, 0, 50) == (False, TerminationReason.TIMEOUT_TOKEN)

    # Turn timeout
    l2 = RunLedger("r-turn", budget, to)
    l2.admit_llm_turn(0.0, 1000)
    assert l2.record_llm_turn(35.0, 35.0, 0.2, 1000, 0, 50) == (False, TerminationReason.TIMEOUT_TURN)

    # Identical tool call loop detection
    l3 = RunLedger("r-loop", budget, to)
    assert l3.admit_and_record_tool(2.0, "run_pytest", {"target": "t.py"}, 1.0)[0]
    assert l3.admit_and_record_tool(4.0, "run_pytest", {"target": "t.py"}, 1.0)[0]
    assert l3.admit_and_record_tool(6.0, "run_pytest", {"target": "t.py"}, 1.0) == (
        False,
        TerminationReason.LOOP_DETECTED,
    )

    # Oscillating identical error signature loop detection
    l4 = RunLedger("r-errloop", budget, to)
    assert l4.admit_and_record_tool(2.0, "run_pytest", {"target": "t1.py"}, 1.0, error_signature="E:42")[0]
    assert l4.admit_and_record_tool(4.0, "run_pytest", {"target": "t2.py"}, 1.0, error_signature="E:42")[0]
    assert l4.admit_and_record_tool(6.0, "run_pytest", {"target": "t3.py"}, 1.0, error_signature="E:42") == (
        False,
        TerminationReason.LOOP_DETECTED,
    )


# ---------------------------------------------------------------------------
# 4. MCP Behind AI Gateway Policy & OIDC/OBO Tests
# ---------------------------------------------------------------------------


def _make_user(scopes: set[str], exp_offset: int = 3600) -> UserOidcToken:
    now = 1_800_000_000
    return UserOidcToken(
        subject="kavya.menon@saffronledger.example",
        audience="https://ai.internal.saffronledger.example",
        scopes=frozenset(scopes),
        groups=frozenset({"eng-bengaluru"}),
        issued_at_s=now - 60,
        expires_at_s=now + exp_offset,
    )


def test_mcp_obo_attenuation_and_audience_binding() -> None:
    gw = build_saffron_mcp_gateway(air_gapped=False)
    now = 1_800_000_000
    user = _make_user({"repo:read", "repo:test", "pr:draft", "billing:admin"})
    dec = gw.authorize_tool_call(
        user, "saffron/coder:v2", "run-1", "read_file", {"path": "src/main.py"}, now
    )
    assert dec.allowed and dec.http_status == 200
    assert dec.delegated_token is not None
    # Narrowed strictly to single required scope; never carries billing:admin or pr:draft!
    assert dec.delegated_token.scopes == frozenset({"repo:read"})
    assert dec.delegated_token.subject == "kavya.menon@saffronledger.example"
    assert dec.delegated_token.actor_agent == "saffron/coder:v2"
    assert gw.verify_obo_token(dec.delegated_token, "mcp://repo-fs.saffron.local", now + 30)
    # Rejects replay to another MCP server or after 60s expiry
    assert not gw.verify_obo_token(dec.delegated_token, "mcp://git-internal.saffron.local", now + 30)
    assert not gw.verify_obo_token(dec.delegated_token, "mcp://repo-fs.saffron.local", now + 61)


def test_mcp_denies_privilege_escalation_and_expired_user_token() -> None:
    gw = build_saffron_mcp_gateway(air_gapped=False)
    now = 1_800_000_000
    low_priv = _make_user({"repo:read"})
    dec = gw.authorize_tool_call(
        low_priv, "saffron/coder:v2", "run-2", "run_pytest", {"target": "tests/"}, now
    )
    assert not dec.allowed and dec.http_status == 403 and dec.code == "insufficient_attenuated_scope"

    expired = _make_user({"repo:read"}, exp_offset=-10)
    dec_exp = gw.authorize_tool_call(
        expired, "saffron/coder:v2", "run-3", "read_file", {"path": "a.py"}, now
    )
    assert not dec_exp.allowed and dec_exp.code == "user_token_expired"


def test_mcp_schema_validation_rejects_smuggling_and_bad_types() -> None:
    gw = build_saffron_mcp_gateway(air_gapped=False)
    now = 1_800_000_000
    user = _make_user({"repo:read"})

    # Extra parameter smuggling
    d1 = gw.authorize_tool_call(
        user, "saffron/coder:v2", "run-4", "read_file", {"path": "a.py", "cmd": "rm -rf"}, now
    )
    assert not d1.allowed and d1.http_status == 422 and d1.code == "tool_schema_violation"

    # Bool masquerading as int
    d2 = gw.authorize_tool_call(
        user, "saffron/coder:v2", "run-4", "read_file", {"path": "a.py", "max_lines": True}, now
    )
    assert not d2.allowed and d2.http_status == 422

    # Regex mismatch (spaces / shell metacharacters)
    d3 = gw.authorize_tool_call(
        user, "saffron/coder:v2", "run-4", "read_file", {"path": "a.py; cat /etc/shadow"}, now
    )
    assert not d3.allowed and d3.http_status == 422


def test_mcp_human_approval_subagent_and_airgap_egress_boundaries() -> None:
    gw_saffron = build_saffron_mcp_gateway(air_gapped=False)
    gw_aldermoor = build_saffron_mcp_gateway(air_gapped=True)
    now = 1_800_000_000
    user = _make_user({"repo:read", "repo:test", "pr:draft"})

    # Requires human approval
    d_no = gw_saffron.authorize_tool_call(
        user, "saffron/coder:v2", "run-5", "create_draft_pr",
        {"branch": "fix/tax-1", "title": "Fix"}, now, human_approved=False,
    )
    assert not d_no.allowed and d_no.code == "human_approval_required"

    # Subagent blocked even if tool were allow-listed for profile
    d_sub = gw_saffron.authorize_tool_call(
        user, "saffron/coder:v2", "run-5-sub", "create_draft_pr",
        {"branch": "fix/tax-1", "title": "Fix"}, now, human_approved=True, is_subagent=True,
    )
    assert not d_sub.allowed and d_sub.code == "subagent_privileged_tool_denied"

    # Aldermoor air-gapped cluster blocks internal-service egress tool
    d_air = gw_aldermoor.authorize_tool_call(
        user, "saffron/coder:v2", "run-6", "create_draft_pr",
        {"branch": "fix/ehr-1", "title": "Fix"}, now, human_approved=True,
    )
    assert not d_air.allowed and d_air.code == "egress_boundary_violation"


def test_mcp_rejects_unsafe_sandbox_with_host_sockets() -> None:
    gw = build_saffron_mcp_gateway(air_gapped=False)
    gw.agent_tool_allowlists["saffron/coder:v2"] = gw.agent_tool_allowlists["saffron/coder:v2"] | {"docker_exec"}
    gw.register_tool(
        McpToolSpec(
            name="docker_exec",
            mcp_server="mcp://bad.local",
            required_scope="repo:test",
            risk_tier=RiskTier.MUTATING_LOCAL,
            allowed_egress=frozenset({EgressBoundary.AIR_GAPPED_NONE}),
            sandbox=SandboxProfile(
                name="unsafe", runtime="runc", vcpus=1.0, memory_mib=512, max_pids=32,
                egress=EgressBoundary.AIR_GAPPED_NONE, allow_host_sockets=True,
            ),
            required_args=(),
            arg_types={},
        )
    )
    dec = gw.authorize_tool_call(_make_user({"repo:test"}), "saffron/coder:v2", "r", "docker_exec", {}, 1_800_000_000)
    assert not dec.allowed and dec.code == "unsafe_sandbox_profile"


# ---------------------------------------------------------------------------
# 5. OpenTelemetry GenAI Multi-Step Trace Validator Tests
# ---------------------------------------------------------------------------


def _valid_sample_spans() -> list[OtelGenAISpan]:
    tid = make_w3c_id("test-trace", 32)
    r_id = make_w3c_id("root", 16)
    c_id = make_w3c_id("chat", 16)
    t_id = make_w3c_id("tool", 16)
    return [
        OtelGenAISpan(
            trace_id=tid, span_id=r_id, parent_span_id=None, name="invoke_agent coder",
            start_ms=0.0, end_ms=5000.0,
            attributes={
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "saffron/coder:v2",
                "gen_ai.conversation.id": "conv-1",
                "shlh.run.id": "run-1",
                "shlh.run.total_input_tokens": 12_000,
                "shlh.run.total_cached_tokens": 8_000,
                "shlh.run.total_output_tokens": 500,
            },
        ),
        OtelGenAISpan(
            trace_id=tid, span_id=c_id, parent_span_id=r_id, name="chat coder",
            start_ms=10.0, end_ms=2000.0,
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "vllm",
                "gen_ai.request.model": "saffron/coder-35b-fp8",
                "gen_ai.usage.input_tokens": 12_000,
                "gen_ai.usage.cache_read.input_tokens": 8_000,
                "gen_ai.usage.output_tokens": 500,
                "shlh.replica.id": "vllm-0",
            },
        ),
        OtelGenAISpan(
            trace_id=tid, span_id=t_id, parent_span_id=r_id, name="execute_tool read_file",
            start_ms=2010.0, end_ms=2500.0,
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "read_file",
                "gen_ai.tool.call.id": "call-1",
                "shlh.mcp.server": "mcp://repo-fs.saffron.local",
                "shlh.obo.actor": "agent:saffron/coder:v2",
            },
        ),
    ]


def test_otel_trace_validator_accepts_valid_trace() -> None:
    rep = validate_genai_trace(_valid_sample_spans())
    assert rep.valid
    assert rep.chat_span_count == 1
    assert rep.tool_span_count == 1
    assert rep.total_input_tokens == 12_000
    assert rep.errors == ()


def test_otel_trace_validator_detects_timing_orphan_and_token_mismatch() -> None:
    spans = _valid_sample_spans()
    # Child extends past parent end_ms
    spans[1].end_ms = 6500.0
    # Token mismatch on root
    spans[0].attributes["shlh.run.total_output_tokens"] = 999
    # Orphan span
    spans.append(
        OtelGenAISpan(
            trace_id=spans[0].trace_id,
            span_id=make_w3c_id("orphan", 16),
            parent_span_id=make_w3c_id("missing", 16),
            name="execute_tool x",
            start_ms=100.0,
            end_ms=200.0,
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "read_file",
                "gen_ai.tool.call.id": "call-2",
                "shlh.mcp.server": "mcp://x",
                "shlh.obo.actor": "agent:x",
            },
        )
    )
    rep = validate_genai_trace(spans)
    assert not rep.valid
    joined = " ".join(rep.errors)
    assert "timing_outside_parent" in joined
    assert "root_output_token_mismatch" in joined
    assert "orphan_span" in joined


def test_otel_trace_validator_blocks_raw_prompts_and_secrets() -> None:
    spans = _valid_sample_spans()
    spans[1].attributes["shlh.debug_note"] = "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abcdef123456"
    spans[1].attributes["gen_ai.prompt"] = "taxpayer PAN ABCDE1234F"
    rep = validate_genai_trace(spans)
    assert not rep.valid
    assert any("raw_content_logged_by_default" in e for e in rep.errors)
    assert any("secret_or_pii_leak" in e for e in rep.errors)


# ---------------------------------------------------------------------------
# 6. End-to-End Lab Runner & Summary JSON Schema Verification
# ---------------------------------------------------------------------------


def test_lab_runner_cli_executes_and_writes_valid_summary_json() -> None:
    proc = subprocess.run(
        [sys.executable, str(CODE_ROOT / "labs" / "ch86" / "run_ch86.py")],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary_path = CODE_ROOT / "runs" / "ch86" / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 86
    assert data["session_math"]["saffron_monthly_sessions"] == 11_340
    assert data["session_math"]["session_18_steps"]["total_prompt_tokens"] == 369_000
    assert data["otel_trace"]["valid_trace_report"]["valid"] is True
    assert data["otel_trace"]["leaky_trace_detected"] is True
    assert data["mcp_gateway"]["obo_audience_binding_verified"] is True
    assert data["governance"]["normal_18_step_run"]["status"] == "COMPLETED"
    assert data["governance"]["runaway_loop_halt"]["status"] == "LOOP_DETECTED"
    assert data["governance"]["cooperative_cancellation"]["propagated_tokens"] == 6
    # Verify Lab O burst improvement invariant
    burst = data["routing_lab_o"]["fanout_burst_3x_hbm_plus_dram128"]
    assert burst["prefix_bounded_load"]["p99_ttft_ms"] < burst["sticky_affinity"]["p99_ttft_ms"] / 10.0
    assert burst["prefix_bounded_load"]["max_to_mean_replica_load"] < 1.25
