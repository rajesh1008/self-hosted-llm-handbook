"""MCP-behind-AI-Gateway mediation (OIDC/OBO identity attenuation, strict tool schema
and allow-list enforcement, egress boundaries, sandboxed tool workers) and
OpenTelemetry GenAI multi-step trace builder & validator.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple


class RiskTier(str, Enum):
    READ_ONLY = "read_only"
    MUTATING_LOCAL = "mutating_local"
    MUTATING_EXTERNAL = "mutating_external"
    PRIVILEGED = "privileged"


class EgressBoundary(str, Enum):
    AIR_GAPPED_NONE = "none"
    INTERNAL_CLUSTER_ONLY = "internal_cluster_only"
    APPROVED_INTERNAL_SERVICES = "approved_internal_services"
    PUBLIC_INTERNET = "public_internet"


@dataclass(frozen=True)
class SandboxProfile:
    """Resource and network isolation profile for an ephemeral MCP tool worker."""

    name: str
    runtime: str  # e.g. "gvisor", "kata-microvm", "firecracker"
    vcpus: float
    memory_mib: int
    max_pids: int
    egress: EgressBoundary
    readonly_rootfs: bool = True
    workspace_mount_mode: str = "ephemeral_rw"
    allow_host_sockets: bool = False


@dataclass(frozen=True)
class UserOidcToken:
    """Verified caller identity presented to the AI Gateway."""

    subject: str
    audience: str
    scopes: FrozenSet[str]
    groups: FrozenSet[str]
    issued_at_s: int
    expires_at_s: int


@dataclass(frozen=True)
class DelegatedOboToken:
    """RFC 8693 On-Behalf-Of downscoped token minted by the AI Gateway for one MCP server."""

    subject: str
    actor_agent: str
    run_id: str
    audience: str
    scopes: FrozenSet[str]
    issued_at_s: int
    expires_at_s: int
    signature: str


@dataclass(frozen=True)
class McpToolSpec:
    """Signed schema, privilege, and sandbox contract for a gateway-mediated MCP tool."""

    name: str
    mcp_server: str
    required_scope: str
    risk_tier: RiskTier
    allowed_egress: FrozenSet[EgressBoundary]
    sandbox: SandboxProfile
    required_args: Tuple[str, ...]
    arg_types: Dict[str, str]  # "str", "int", "bool", "list"
    max_str_len: int = 512
    arg_patterns: Dict[str, str] = field(default_factory=dict)
    allow_additional_properties: bool = False
    requires_human_approval: bool = False


@dataclass(frozen=True)
class McpPolicyDecision:
    """Auditable verdict returned by the MCP Gateway Policy Engine."""

    allowed: bool
    http_status: int
    code: str
    reason: str
    delegated_token: Optional[DelegatedOboToken] = None
    sandbox_profile: Optional[str] = None


class McpGatewayMediator:
    """AI Gateway mediation layer enforcing OBO identity, allow-lists, schemas, and egress."""

    def __init__(
        self,
        gateway_audience: str,
        signing_secret: str,
        agent_profile_scopes: Dict[str, FrozenSet[str]],
        agent_tool_allowlists: Dict[str, FrozenSet[str]],
        allowed_cluster_egress: FrozenSet[EgressBoundary],
        obo_ttl_s: int = 60,
    ) -> None:
        self.gateway_audience = gateway_audience
        self._signing_secret = signing_secret.encode("utf-8")
        self.agent_profile_scopes = agent_profile_scopes
        self.agent_tool_allowlists = agent_tool_allowlists
        self.allowed_cluster_egress = allowed_cluster_egress
        self.obo_ttl_s = obo_ttl_s
        self._tools: Dict[str, McpToolSpec] = {}

    def register_tool(self, spec: McpToolSpec) -> None:
        self._tools[spec.name] = spec

    def mint_obo_token(
        self,
        user_token: UserOidcToken,
        agent_profile: str,
        run_id: str,
        target_mcp_server: str,
        required_scope: str,
        now_s: int,
    ) -> Tuple[Optional[DelegatedOboToken], Optional[str]]:
        """Perform RFC 8693-style On-Behalf-Of attenuation with strict scope intersection."""
        if user_token.audience != self.gateway_audience:
            return (None, "invalid_gateway_audience")
        if now_s >= user_token.expires_at_s or now_s < user_token.issued_at_s:
            return (None, "user_token_expired")

        profile_scopes = self.agent_profile_scopes.get(agent_profile, frozenset())
        # Monotone privilege attenuation: user ∩ agent_profile ∩ {required_scope}
        attenuated = user_token.scopes & profile_scopes & frozenset({required_scope})
        if required_scope not in attenuated:
            return (None, "insufficient_attenuated_scope")

        exp = min(user_token.expires_at_s, now_s + self.obo_ttl_s)
        payload = f"{user_token.subject}|{agent_profile}|{run_id}|{target_mcp_server}|{','.join(sorted(attenuated))}|{now_s}|{exp}"
        sig = hmac.new(self._signing_secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
        return (
            DelegatedOboToken(
                subject=user_token.subject,
                actor_agent=agent_profile,
                run_id=run_id,
                audience=target_mcp_server,
                scopes=attenuated,
                issued_at_s=now_s,
                expires_at_s=exp,
                signature=sig,
            ),
            None,
        )

    def verify_obo_token(self, token: DelegatedOboToken, expected_audience: str, now_s: int) -> bool:
        """Verify delegated token signature, audience binding, and short-lived expiry."""
        if token.audience != expected_audience:
            return False
        if now_s >= token.expires_at_s or now_s < token.issued_at_s:
            return False
        payload = f"{token.subject}|{token.actor_agent}|{token.run_id}|{token.audience}|{','.join(sorted(token.scopes))}|{token.issued_at_s}|{token.expires_at_s}"
        expected_sig = hmac.new(
            self._signing_secret, payload.encode("utf-8"), hashlib.sha256
        ).hexdigest()[:32]
        return hmac.compare_digest(token.signature, expected_sig)

    def _validate_arguments(self, spec: McpToolSpec, args: Dict[str, Any]) -> Optional[str]:
        for req in spec.required_args:
            if req not in args:
                return f"missing_required_arg:{req}"
        if not spec.allow_additional_properties:
            extra = set(args.keys()) - set(spec.arg_types.keys())
            if extra:
                return f"unexpected_arg:{sorted(extra)[0]}"
        type_map = {"str": str, "int": int, "bool": bool, "list": list}
        for key, val in args.items():
            expected_name = spec.arg_types.get(key)
            if expected_name is None:
                continue
            py_type = type_map[expected_name]
            # In Python bool is a subclass of int; distinguish them strictly
            if expected_name == "int" and isinstance(val, bool):
                return f"invalid_type:{key}"
            if not isinstance(val, py_type):
                return f"invalid_type:{key}"
            if isinstance(val, str):
                if len(val) > spec.max_str_len:
                    return f"arg_too_long:{key}"
                pat = spec.arg_patterns.get(key)
                if pat and not re.fullmatch(pat, val):
                    return f"pattern_mismatch:{key}"
        return None

    def authorize_tool_call(
        self,
        user_token: UserOidcToken,
        agent_profile: str,
        run_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        now_s: int,
        human_approved: bool = False,
        is_subagent: bool = False,
    ) -> McpPolicyDecision:
        """Evaluate allow-list, risk tier, schema, sandbox/egress boundary, and OBO exchange."""
        allowlist = self.agent_tool_allowlists.get(agent_profile, frozenset())
        if tool_name not in allowlist:
            return McpPolicyDecision(
                allowed=False,
                http_status=403,
                code="tool_not_in_allowlist",
                reason=f"Tool {tool_name!r} is not allow-listed for profile {agent_profile!r}",
            )

        spec = self._tools.get(tool_name)
        if spec is None:
            return McpPolicyDecision(
                allowed=False,
                http_status=404,
                code="tool_unregistered",
                reason=f"Tool {tool_name!r} is not registered in the MCP gateway",
            )

        # Subagents cannot invoke external-mutating or privileged tools autonomously
        if is_subagent and spec.risk_tier in (RiskTier.MUTATING_EXTERNAL, RiskTier.PRIVILEGED):
            return McpPolicyDecision(
                allowed=False,
                http_status=403,
                code="subagent_privileged_tool_denied",
                reason=f"Subagent cannot invoke {spec.risk_tier.value} tool {tool_name!r}",
            )

        if spec.requires_human_approval and not human_approved:
            return McpPolicyDecision(
                allowed=False,
                http_status=403,
                code="human_approval_required",
                reason=f"Tool {tool_name!r} requires explicit human approval token",
            )

        # Sandbox & egress boundary enforcement
        if spec.sandbox.allow_host_sockets or not spec.sandbox.readonly_rootfs:
            return McpPolicyDecision(
                allowed=False,
                http_status=500,
                code="unsafe_sandbox_profile",
                reason=f"Sandbox {spec.sandbox.name!r} violates host-isolation invariant",
            )
        if spec.sandbox.egress not in self.allowed_cluster_egress or spec.sandbox.egress not in spec.allowed_egress:
            return McpPolicyDecision(
                allowed=False,
                http_status=403,
                code="egress_boundary_violation",
                reason=f"Sandbox egress {spec.sandbox.egress.value!r} disallowed by cluster policy",
            )

        # Schema validation
        schema_err = self._validate_arguments(spec, arguments)
        if schema_err is not None:
            return McpPolicyDecision(
                allowed=False,
                http_status=422,
                code="tool_schema_violation",
                reason=schema_err,
            )

        # OIDC/OBO token exchange
        obo, obo_err = self.mint_obo_token(
            user_token=user_token,
            agent_profile=agent_profile,
            run_id=run_id,
            target_mcp_server=spec.mcp_server,
            required_scope=spec.required_scope,
            now_s=now_s,
        )
        if obo is None:
            return McpPolicyDecision(
                allowed=False,
                http_status=403,
                code=obo_err or "obo_exchange_failed",
                reason=f"OBO identity attenuation denied ({obo_err})",
            )

        return McpPolicyDecision(
            allowed=True,
            http_status=200,
            code="allowed",
            reason="Authorised with downscoped OBO token and sandbox isolation",
            delegated_token=obo,
            sandbox_profile=spec.sandbox.name,
        )


def build_saffron_mcp_gateway(air_gapped: bool = False) -> McpGatewayMediator:
    """Construct Saffron Ledger's (or Aldermoor's air-gapped) MCP gateway registry."""
    allowed_egress = (
        frozenset({EgressBoundary.AIR_GAPPED_NONE})
        if air_gapped
        else frozenset({EgressBoundary.AIR_GAPPED_NONE, EgressBoundary.INTERNAL_CLUSTER_ONLY})
    )
    gw = McpGatewayMediator(
        gateway_audience="https://ai.internal.saffronledger.example",
        signing_secret="saffron-synthetic-obo-hmac-key-2027",
        agent_profile_scopes={
            "saffron/coder:v2": frozenset({"repo:read", "repo:test", "git:diff", "pr:draft"}),
            "saffron/subagent-readonly:v1": frozenset({"repo:read", "git:diff"}),
        },
        agent_tool_allowlists={
            "saffron/coder:v2": frozenset({"read_file", "ripgrep", "run_pytest", "create_draft_pr"}),
            "saffron/subagent-readonly:v1": frozenset({"read_file", "ripgrep"}),
        },
        allowed_cluster_egress=allowed_egress,
        obo_ttl_s=60,
    )

    sandbox_none = SandboxProfile(
        name="gvisor-airgap-2vcpu",
        runtime="gvisor",
        vcpus=2.0,
        memory_mib=2048,
        max_pids=64,
        egress=EgressBoundary.AIR_GAPPED_NONE,
    )
    sandbox_internal = SandboxProfile(
        name="gvisor-internal-git",
        runtime="gvisor",
        vcpus=1.0,
        memory_mib=1024,
        max_pids=32,
        egress=EgressBoundary.INTERNAL_CLUSTER_ONLY,
    )

    gw.register_tool(
        McpToolSpec(
            name="read_file",
            mcp_server="mcp://repo-fs.saffron.local",
            required_scope="repo:read",
            risk_tier=RiskTier.READ_ONLY,
            allowed_egress=frozenset({EgressBoundary.AIR_GAPPED_NONE}),
            sandbox=sandbox_none,
            required_args=("path",),
            arg_types={"path": "str", "max_lines": "int"},
            arg_patterns={"path": r"^[A-Za-z0-9_./-]{1,240}$"},
        )
    )
    gw.register_tool(
        McpToolSpec(
            name="ripgrep",
            mcp_server="mcp://repo-fs.saffron.local",
            required_scope="repo:read",
            risk_tier=RiskTier.READ_ONLY,
            allowed_egress=frozenset({EgressBoundary.AIR_GAPPED_NONE}),
            sandbox=sandbox_none,
            required_args=("pattern",),
            arg_types={"pattern": "str", "glob": "str"},
        )
    )
    gw.register_tool(
        McpToolSpec(
            name="run_pytest",
            mcp_server="mcp://test-runner.saffron.local",
            required_scope="repo:test",
            risk_tier=RiskTier.MUTATING_LOCAL,
            allowed_egress=frozenset({EgressBoundary.AIR_GAPPED_NONE}),
            sandbox=sandbox_none,
            required_args=("target",),
            arg_types={"target": "str"},
            arg_patterns={"target": r"^[A-Za-z0-9_./:-]{1,200}$"},
        )
    )
    gw.register_tool(
        McpToolSpec(
            name="create_draft_pr",
            mcp_server="mcp://git-internal.saffron.local",
            required_scope="pr:draft",
            risk_tier=RiskTier.MUTATING_EXTERNAL,
            allowed_egress=frozenset({EgressBoundary.INTERNAL_CLUSTER_ONLY}),
            sandbox=sandbox_internal,
            required_args=("branch", "title"),
            arg_types={"branch": "str", "title": "str"},
            arg_patterns={"branch": r"^[a-z0-9/_-]{3,80}$"},
            requires_human_approval=True,
        )
    )
    return gw


# ---------------------------------------------------------------------------
# OpenTelemetry GenAI Multi-Step Trace Builder & Validator
# ---------------------------------------------------------------------------

_SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),  # Indian PAN pattern
)


@dataclass
class OtelGenAISpan:
    """Single OpenTelemetry span adhering to GenAI semantic conventions."""

    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    start_ms: float
    end_ms: float
    attributes: Dict[str, Any]
    status: str = "OK"


@dataclass(frozen=True)
class TraceValidationReport:
    """Result of structural, semantic, token-conservation, and privacy checks."""

    valid: bool
    span_count: int
    chat_span_count: int
    tool_span_count: int
    subagent_span_count: int
    total_input_tokens: int
    total_cached_tokens: int
    total_output_tokens: int
    errors: Tuple[str, ...]


def make_w3c_id(seed_text: str, length: int) -> str:
    return hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:length]


def validate_genai_trace(spans: Sequence[OtelGenAISpan]) -> TraceValidationReport:
    """Validate an OpenTelemetry GenAI multi-step agent trace against all platform invariants."""
    errors: List[str] = []
    if not spans:
        return TraceValidationReport(
            valid=False,
            span_count=0,
            chat_span_count=0,
            tool_span_count=0,
            subagent_span_count=0,
            total_input_tokens=0,
            total_cached_tokens=0,
            total_output_tokens=0,
            errors=("empty_trace",),
        )

    trace_ids = {s.trace_id for s in spans}
    if len(trace_ids) != 1:
        errors.append("multiple_trace_ids")
    trace_id = next(iter(trace_ids))
    if not re.fullmatch(r"[0-9a-f]{32}", trace_id):
        errors.append("invalid_w3c_trace_id")

    by_id: Dict[str, OtelGenAISpan] = {}
    roots: List[OtelGenAISpan] = []
    for sp in spans:
        if not re.fullmatch(r"[0-9a-f]{16}", sp.span_id):
            errors.append(f"invalid_span_id:{sp.span_id}")
        if sp.span_id in by_id:
            errors.append(f"duplicate_span_id:{sp.span_id}")
        by_id[sp.span_id] = sp
        if sp.parent_span_id is None:
            roots.append(sp)
        if sp.end_ms < sp.start_ms:
            errors.append(f"negative_duration:{sp.span_id}")

    if len(roots) != 1:
        errors.append(f"expected_single_root_got_{len(roots)}")

    chat_count = 0
    tool_count = 0
    subagent_count = 0
    sum_in = 0
    sum_cached = 0
    sum_out = 0

    for sp in spans:
        # Check parent linkage and monotonic containment
        if sp.parent_span_id is not None:
            parent = by_id.get(sp.parent_span_id)
            if parent is None:
                errors.append(f"orphan_span:{sp.span_id}")
            else:
                if sp.start_ms < parent.start_ms - 1e-6 or sp.end_ms > parent.end_ms + 1e-6:
                    errors.append(f"timing_outside_parent:{sp.span_id}")

        # Secret / PII hygiene scan on all string attribute values
        for k, v in sp.attributes.items():
            if k in ("gen_ai.prompt", "gen_ai.completion", "gen_ai.input.messages", "gen_ai.output.messages"):
                errors.append(f"raw_content_logged_by_default:{k}")
            if isinstance(v, str):
                for pat in _SECRET_PATTERNS:
                    if pat.search(v):
                        errors.append(f"secret_or_pii_leak:{sp.span_id}:{k}")

        op = sp.attributes.get("gen_ai.operation.name")
        if op == "invoke_agent":
            if sp.parent_span_id is not None:
                subagent_count += 1
            for req in ("gen_ai.agent.name", "gen_ai.conversation.id", "shlh.run.id"):
                if req not in sp.attributes:
                    errors.append(f"missing_attr:{sp.span_id}:{req}")
        elif op == "chat":
            chat_count += 1
            for req in (
                "gen_ai.provider.name",
                "gen_ai.request.model",
                "gen_ai.usage.input_tokens",
                "gen_ai.usage.output_tokens",
                "gen_ai.usage.cache_read.input_tokens",
                "shlh.replica.id",
            ):
                if req not in sp.attributes:
                    errors.append(f"missing_attr:{sp.span_id}:{req}")
            sum_in += int(sp.attributes.get("gen_ai.usage.input_tokens", 0))
            sum_cached += int(sp.attributes.get("gen_ai.usage.cache_read.input_tokens", 0))
            sum_out += int(sp.attributes.get("gen_ai.usage.output_tokens", 0))
        elif op == "execute_tool":
            tool_count += 1
            for req in ("gen_ai.tool.name", "gen_ai.tool.call.id", "shlh.mcp.server", "shlh.obo.actor"):
                if req not in sp.attributes:
                    errors.append(f"missing_attr:{sp.span_id}:{req}")
        else:
            errors.append(f"unknown_gen_ai_operation:{sp.span_id}:{op}")

    # Root token-conservation check
    if len(roots) == 1:
        root = roots[0]
        if root.attributes.get("gen_ai.operation.name") != "invoke_agent":
            errors.append("root_not_invoke_agent")
        if int(root.attributes.get("shlh.run.total_input_tokens", -1)) != sum_in:
            errors.append("root_input_token_mismatch")
        if int(root.attributes.get("shlh.run.total_output_tokens", -1)) != sum_out:
            errors.append("root_output_token_mismatch")
        if int(root.attributes.get("shlh.run.total_cached_tokens", -1)) != sum_cached:
            errors.append("root_cached_token_mismatch")

    return TraceValidationReport(
        valid=(len(errors) == 0),
        span_count=len(spans),
        chat_span_count=chat_count,
        tool_span_count=tool_count,
        subagent_span_count=subagent_count,
        total_input_tokens=sum_in,
        total_cached_tokens=sum_cached,
        total_output_tokens=sum_out,
        errors=tuple(errors),
    )
