"""Server-side structured outputs, tool calling, and reasoning reference engine.

Unit 38 (Consolidated Chapter 13.5) of *The Self-Hosted LLM Handbook*.
Provides deterministic CPU (Tier T0) reference implementations for:
- Finite-state token-masking constrained decoding, bitmask memory accounting,
  CPU-GPU mask-overlap latency modelling, and jump-forward token compression
  (``fsm_engine``).
- Reasoning-token parser separation, log-normal truncation risk modelling,
  Saffron Ledger retry-collapse economics, and semantic-validity auditing
  (``reasoning_budget``).
- Cross-family tool-call parser drift diagnostics (Nilgiri Labs), deterministic
  schema-version manifest pinning (Aldermoor Health Data GmbH), and Framework 6
  contract compliance verification (``tool_compliance``).
"""

from shlh.structured.fsm_engine import (
    BitmaskFootprint,
    CompilationProfile,
    ConstrainedDecodeResult,
    DFAState,
    FSMConstrainedDecoder,
    JumpForwardStats,
    OverlapLatencyResult,
    TokenBoundaryCase,
    ToyVocabulary,
    analyze_token_boundary_hazards,
    build_invoice_fsm,
    build_invoice_vocabulary,
    compute_bitmask_footprint,
    estimate_overlap_latency,
    simulate_compilation_ttft,
)
from shlh.structured.reasoning_budget import (
    ReasoningBudgetPlan,
    ReasoningParseResult,
    RetryCollapseReport,
    SemanticAuditResult,
    audit_invoice_semantics,
    compute_retry_collapse,
    parse_reasoning_stream,
    plan_reasoning_budget,
    truncation_probability_lognormal,
)
from shlh.structured.tool_compliance import (
    ContractComplianceReport,
    PinnedSchemaManifest,
    ToolCallParseOutcome,
    build_pinned_schema_manifest,
    evaluate_framework6_contract,
    parse_tool_calls,
    run_parser_drift_matrix,
    verify_pinned_schema_manifest,
)

__all__ = [
    "BitmaskFootprint",
    "CompilationProfile",
    "ConstrainedDecodeResult",
    "ContractComplianceReport",
    "DFAState",
    "FSMConstrainedDecoder",
    "JumpForwardStats",
    "OverlapLatencyResult",
    "PinnedSchemaManifest",
    "ReasoningBudgetPlan",
    "ReasoningParseResult",
    "RetryCollapseReport",
    "SemanticAuditResult",
    "TokenBoundaryCase",
    "ToolCallParseOutcome",
    "ToyVocabulary",
    "analyze_token_boundary_hazards",
    "audit_invoice_semantics",
    "build_invoice_fsm",
    "build_invoice_vocabulary",
    "build_pinned_schema_manifest",
    "compute_bitmask_footprint",
    "compute_retry_collapse",
    "estimate_overlap_latency",
    "evaluate_framework6_contract",
    "parse_reasoning_stream",
    "parse_tool_calls",
    "plan_reasoning_budget",
    "run_parser_drift_matrix",
    "simulate_compilation_ttft",
    "truncation_probability_lognormal",
    "verify_pinned_schema_manifest",
]
