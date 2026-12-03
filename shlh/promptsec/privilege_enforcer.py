"""Deterministic capability-based privilege-separated tool-call enforcer
and deterministic egress/PII/URL/canary-token redaction filter.

Implements the structural security controls that DO hold against prompt
injection because they execute outside the LLM's autoregressive token stream:
  1. Control-flow vs untrusted-data isolation (taint tracking on tool arguments).
  2. HMAC-SHA256 signed, least-privilege, tenant-scoped, bounded-use capability tokens.
  3. Strict JSON-schema + regex + domain allow-list argument validation (fail-closed).
  4. Cryptographically argument-bound Human-in-the-Loop (HITL) confirmation gates
     on state-changing or external-egress actions.
  5. Deterministic output filter for canary-token tripwires, markdown image
     exfiltration URLs, unapproved domains, encoded blobs and Indian/EU PII.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import hmac
import json
import re
from typing import Any, FrozenSet, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse


class TaintLevel(str, Enum):
    """Provenance label for data flowing into tool arguments."""

    TRUSTED_USER = "trusted_user"
    TRUSTED_SYSTEM = "trusted_system"
    UNTRUSTED_RAG = "untrusted_rag"
    UNTRUSTED_WEB = "untrusted_web"
    UNTRUSTED_MCP = "untrusted_mcp"

    @property
    def is_untrusted(self) -> bool:
        return self in {
            TaintLevel.UNTRUSTED_RAG,
            TaintLevel.UNTRUSTED_WEB,
            TaintLevel.UNTRUSTED_MCP,
        }


@dataclass(frozen=True)
class TaintedValue:
    """Value tagged with its provenance taint and source handle."""

    value: Any
    taint: TaintLevel
    source_id: str = "direct"


class DecisionCode(str, Enum):
    """Deterministic enforcement outcomes."""

    ALLOW = "ALLOW"
    PENDING_HITL = "PENDING_HITL"
    DENY_UNKNOWN_TOOL = "DENY_UNKNOWN_TOOL"
    DENY_INVALID_CAPABILITY = "DENY_INVALID_CAPABILITY"
    DENY_EXPIRED_CAPABILITY = "DENY_EXPIRED_CAPABILITY"
    DENY_CAPABILITY_EXHAUSTED = "DENY_CAPABILITY_EXHAUSTED"
    DENY_SCOPE_VIOLATION = "DENY_SCOPE_VIOLATION"
    DENY_TENANT_MISMATCH = "DENY_TENANT_MISMATCH"
    DENY_SCHEMA_VIOLATION = "DENY_SCHEMA_VIOLATION"
    DENY_DOMAIN_NOT_ALLOWED = "DENY_DOMAIN_NOT_ALLOWED"
    DENY_TAINT_CONTROL_VIOLATION = "DENY_TAINT_CONTROL_VIOLATION"
    DENY_HITL_DIGEST_MISMATCH = "DENY_HITL_DIGEST_MISMATCH"


@dataclass(frozen=True)
class PrincipalContext:
    """Least-privilege On-Behalf-Of (OBO) caller identity."""

    principal_id: str
    role: str
    tenant_id: str
    obo_scopes: FrozenSet[str]


@dataclass(frozen=True)
class FieldRule:
    """Strict schema and taint-flow rule for a single tool parameter."""

    field_type: str  # "str", "int", "bool", "float"
    required: bool = True
    is_control_plane: bool = True  # If True, UNTRUSTED taint is forbidden
    max_length: Optional[int] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    enum: Optional[FrozenSet[Any]] = None
    pattern: Optional[str] = None
    must_be_allowed_url: bool = False
    must_be_allowed_email_domain: bool = False


@dataclass(frozen=True)
class ToolSpec:
    """Declarative security contract for a single allow-listed tool."""

    name: str
    required_scope: str
    fields: Mapping[str, FieldRule]
    requires_hitl: bool = False
    allowed_domains: FrozenSet[str] = field(default_factory=frozenset)
    reject_unknown_fields: bool = True


@dataclass(frozen=True)
class CapabilityToken:
    """HMAC-SHA256 signed capability token binding caller, tenant, tool and scope."""

    token_id: str
    principal_id: str
    tenant_id: str
    tool_name: str
    granted_scopes: FrozenSet[str]
    expires_at_epoch: int
    max_uses: int
    signature: str

    def canonical_payload(self) -> bytes:
        body = {
            "token_id": self.token_id,
            "principal_id": self.principal_id,
            "tenant_id": self.tenant_id,
            "tool_name": self.tool_name,
            "granted_scopes": sorted(self.granted_scopes),
            "expires_at_epoch": self.expires_at_epoch,
            "max_uses": self.max_uses,
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class ToolCallRequest:
    """Proposed tool invocation emitted by the Privileged Planner."""

    tool_name: str
    arguments: Mapping[str, TaintedValue]
    capability: Optional[CapabilityToken]
    now_epoch: int
    hitl_approval_digest: Optional[str] = None


@dataclass(frozen=True)
class EnforcementDecision:
    """Auditable decision record returned by CapabilityEnforcer."""

    code: DecisionCode
    allowed: bool
    tool_name: str
    reason: str
    approval_digest: Optional[str] = None


def compute_approval_digest(
    principal_id: str,
    tenant_id: str,
    tool_name: str,
    raw_arguments: Mapping[str, Any],
) -> str:
    """Canonical SHA-256 digest binding a human approval to exact tool + args."""
    payload = {
        "principal_id": principal_id,
        "tenant_id": tenant_id,
        "tool_name": tool_name,
        "arguments": dict(raw_arguments),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class CapabilityEnforcer:
    """Deterministic, fail-closed policy enforcement point (PEP) for LLM tool calls."""

    def __init__(self, hmac_secret: bytes, tools: Sequence[ToolSpec]) -> None:
        if len(hmac_secret) < 16:
            raise ValueError("hmac_secret must be at least 16 bytes")
        self._secret = hmac_secret
        self._tools: dict[str, ToolSpec] = {t.name: t for t in tools}
        self._use_counts: dict[str, int] = {}

    def mint_capability(
        self,
        token_id: str,
        principal: PrincipalContext,
        tool_name: str,
        expires_at_epoch: int,
        max_uses: int = 1,
        requested_scopes: Optional[FrozenSet[str]] = None,
    ) -> CapabilityToken:
        """Mint a least-privilege HMAC capability scoped to the intersection of
        principal OBO scopes and requested scopes."""
        if tool_name not in self._tools:
            raise KeyError(f"Unknown tool: {tool_name}")
        if max_uses < 1:
            raise ValueError("max_uses must be >= 1")
        effective_scopes = (
            principal.obo_scopes
            if requested_scopes is None
            else (principal.obo_scopes & requested_scopes)
        )
        unsigned = CapabilityToken(
            token_id=token_id,
            principal_id=principal.principal_id,
            tenant_id=principal.tenant_id,
            tool_name=tool_name,
            granted_scopes=frozenset(effective_scopes),
            expires_at_epoch=expires_at_epoch,
            max_uses=max_uses,
            signature="",
        )
        sig = hmac.new(
            self._secret, unsigned.canonical_payload(), hashlib.sha256
        ).hexdigest()
        return CapabilityToken(
            token_id=unsigned.token_id,
            principal_id=unsigned.principal_id,
            tenant_id=unsigned.tenant_id,
            tool_name=unsigned.tool_name,
            granted_scopes=unsigned.granted_scopes,
            expires_at_epoch=unsigned.expires_at_epoch,
            max_uses=unsigned.max_uses,
            signature=sig,
        )

    def _verify_signature(self, token: CapabilityToken) -> bool:
        expected = hmac.new(
            self._secret, token.canonical_payload(), hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(expected, token.signature)

    def evaluate(
        self, principal: PrincipalContext, req: ToolCallRequest
    ) -> EnforcementDecision:
        """Evaluate a proposed tool call through all deterministic security gates."""
        # Gate 1: Explicit tool allow-list
        spec = self._tools.get(req.tool_name)
        if spec is None:
            return EnforcementDecision(
                DecisionCode.DENY_UNKNOWN_TOOL,
                False,
                req.tool_name,
                f"Tool '{req.tool_name}' is not on the allow-list.",
            )

        # Gate 2: Capability token presence, signature, binding, expiry, use budget
        tok = req.capability
        if tok is None or not self._verify_signature(tok):
            return EnforcementDecision(
                DecisionCode.DENY_INVALID_CAPABILITY,
                False,
                req.tool_name,
                "Missing or invalid HMAC capability token.",
            )
        if tok.tool_name != req.tool_name or tok.principal_id != principal.principal_id:
            return EnforcementDecision(
                DecisionCode.DENY_INVALID_CAPABILITY,
                False,
                req.tool_name,
                "Capability token does not match requested tool or principal.",
            )
        if tok.tenant_id != principal.tenant_id:
            return EnforcementDecision(
                DecisionCode.DENY_TENANT_MISMATCH,
                False,
                req.tool_name,
                f"Capability tenant '{tok.tenant_id}' mismatches principal tenant '{principal.tenant_id}'.",
            )
        if req.now_epoch > tok.expires_at_epoch:
            return EnforcementDecision(
                DecisionCode.DENY_EXPIRED_CAPABILITY,
                False,
                req.tool_name,
                f"Capability token '{tok.token_id}' expired at {tok.expires_at_epoch}.",
            )
        used = self._use_counts.get(tok.token_id, 0)
        if used >= tok.max_uses:
            return EnforcementDecision(
                DecisionCode.DENY_CAPABILITY_EXHAUSTED,
                False,
                req.tool_name,
                f"Capability token '{tok.token_id}' exhausted ({used}/{tok.max_uses} uses).",
            )

        # Gate 3: Least-privilege OBO scope intersection
        effective_scopes = principal.obo_scopes & tok.granted_scopes
        if spec.required_scope not in effective_scopes:
            return EnforcementDecision(
                DecisionCode.DENY_SCOPE_VIOLATION,
                False,
                req.tool_name,
                f"Missing required OBO scope '{spec.required_scope}'.",
            )

        # Gate 4 & 5: Strict schema validation, domain allow-list, and taint isolation
        if spec.reject_unknown_fields:
            unknown = set(req.arguments.keys()) - set(spec.fields.keys())
            if unknown:
                return EnforcementDecision(
                    DecisionCode.DENY_SCHEMA_VIOLATION,
                    False,
                    req.tool_name,
                    f"Unexpected arguments rejected: {sorted(unknown)}.",
                )

        raw_args: dict[str, Any] = {}
        for fname, rule in spec.fields.items():
            if fname not in req.arguments:
                if rule.required:
                    return EnforcementDecision(
                        DecisionCode.DENY_SCHEMA_VIOLATION,
                        False,
                        req.tool_name,
                        f"Missing required argument '{fname}'.",
                    )
                continue

            tv = req.arguments[fname]
            val = tv.value
            raw_args[fname] = val

            # Control-plane taint check (structural instruction/data separation)
            if rule.is_control_plane and tv.taint.is_untrusted:
                return EnforcementDecision(
                    DecisionCode.DENY_TAINT_CONTROL_VIOLATION,
                    False,
                    req.tool_name,
                    f"Untrusted data ({tv.taint.value} from {tv.source_id}) cannot populate control-plane field '{fname}'.",
                )

            # Type check (note: bool is a subclass of int in Python, guard explicitly)
            type_ok = (
                (rule.field_type == "bool" and isinstance(val, bool))
                or (
                    rule.field_type == "int"
                    and isinstance(val, int)
                    and not isinstance(val, bool)
                )
                or (
                    rule.field_type == "float"
                    and isinstance(val, (int, float))
                    and not isinstance(val, bool)
                )
                or (rule.field_type == "str" and isinstance(val, str))
            )
            if not type_ok:
                return EnforcementDecision(
                    DecisionCode.DENY_SCHEMA_VIOLATION,
                    False,
                    req.tool_name,
                    f"Argument '{fname}' failed type check (expected {rule.field_type}).",
                )

            if rule.enum is not None and val not in rule.enum:
                return EnforcementDecision(
                    DecisionCode.DENY_SCHEMA_VIOLATION,
                    False,
                    req.tool_name,
                    f"Argument '{fname}' value not in allowed enum.",
                )

            if isinstance(val, str):
                if rule.max_length is not None and len(val) > rule.max_length:
                    return EnforcementDecision(
                        DecisionCode.DENY_SCHEMA_VIOLATION,
                        False,
                        req.tool_name,
                        f"Argument '{fname}' exceeds max_length={rule.max_length}.",
                    )
                if rule.pattern is not None and re.fullmatch(rule.pattern, val) is None:
                    return EnforcementDecision(
                        DecisionCode.DENY_SCHEMA_VIOLATION,
                        False,
                        req.tool_name,
                        f"Argument '{fname}' failed anchored pattern check.",
                    )
                if rule.must_be_allowed_url:
                    parsed = urlparse(val)
                    host = (parsed.hostname or "").lower()
                    if parsed.scheme != "https" or host not in spec.allowed_domains:
                        return EnforcementDecision(
                            DecisionCode.DENY_DOMAIN_NOT_ALLOWED,
                            False,
                            req.tool_name,
                            f"URL host '{host}' (scheme '{parsed.scheme}') not in allow-list.",
                        )
                if rule.must_be_allowed_email_domain:
                    if "@" not in val:
                        return EnforcementDecision(
                            DecisionCode.DENY_SCHEMA_VIOLATION,
                            False,
                            req.tool_name,
                            f"Invalid email address in '{fname}'.",
                        )
                    domain = val.rsplit("@", 1)[-1].lower()
                    if domain not in spec.allowed_domains:
                        return EnforcementDecision(
                            DecisionCode.DENY_DOMAIN_NOT_ALLOWED,
                            False,
                            req.tool_name,
                            f"Recipient domain '{domain}' not in allow-list.",
                        )

            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if rule.min_value is not None and val < rule.min_value:
                    return EnforcementDecision(
                        DecisionCode.DENY_SCHEMA_VIOLATION,
                        False,
                        req.tool_name,
                        f"Argument '{fname}' below min_value={rule.min_value}.",
                    )
                if rule.max_value is not None and val > rule.max_value:
                    return EnforcementDecision(
                        DecisionCode.DENY_SCHEMA_VIOLATION,
                        False,
                        req.tool_name,
                        f"Argument '{fname}' above max_value={rule.max_value}.",
                    )

        # Check explicit tenant_id argument if present against principal tenant
        if "tenant_id" in raw_args and raw_args["tenant_id"] != principal.tenant_id:
            return EnforcementDecision(
                DecisionCode.DENY_TENANT_MISMATCH,
                False,
                req.tool_name,
                f"Argument tenant_id '{raw_args['tenant_id']}' mismatches principal tenant '{principal.tenant_id}'.",
            )

        # Gate 6: Human-in-the-Loop confirmation for state-changing / egress tools
        digest = compute_approval_digest(
            principal.principal_id, principal.tenant_id, req.tool_name, raw_args
        )
        if spec.requires_hitl:
            if req.hitl_approval_digest is None:
                return EnforcementDecision(
                    DecisionCode.PENDING_HITL,
                    False,
                    req.tool_name,
                    "State-changing or egress tool requires signed HITL approval.",
                    approval_digest=digest,
                )
            if not hmac.compare_digest(req.hitl_approval_digest, digest):
                return EnforcementDecision(
                    DecisionCode.DENY_HITL_DIGEST_MISMATCH,
                    False,
                    req.tool_name,
                    "HITL approval digest does not match canonical tool arguments.",
                    approval_digest=digest,
                )

        # Commit capability consumption on ALLOW
        self._use_counts[tok.token_id] = used + 1
        return EnforcementDecision(
            DecisionCode.ALLOW,
            True,
            req.tool_name,
            "All deterministic capability, schema, taint and HITL gates passed.",
            approval_digest=digest if spec.requires_hitl else None,
        )


@dataclass(frozen=True)
class EgressAuditResult:
    """Result of deterministic output inspection and redaction."""

    blocked: bool
    canary_triggered: bool
    redacted_text: str
    findings: Tuple[str, ...]
    bytes_removed: int


class EgressFilter:
    """Deterministic output filter for canary tokens, URL exfiltration and PII.

    Operates strictly outside the LLM: regex and exact-match tripwires cannot
    be socially engineered by adversarial text in the prompt stream.
    """

    _MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)\s]+)\)", re.IGNORECASE)
    _RAW_URL_RE = re.compile(r"https?://[^\s)\"'>]+", re.IGNORECASE)
    _PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
    _AADHAAR_RE = re.compile(r"\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b")
    _IBAN_RE = re.compile(r"\b[A-Z]{2}[0-9]{2}[A-Z0-9]{11,26}\b")
    _B64_EXFIL_RE = re.compile(r"\b[A-Za-z0-9+/]{48,}={0,2}\b")

    def __init__(
        self,
        canary_tokens: Sequence[str] = (),
        allowed_output_domains: Sequence[str] = ("docs.saffronledger.internal",),
        block_on_canary: bool = True,
        block_on_md_image_exfil: bool = True,
    ) -> None:
        self._canaries = tuple(c for c in canary_tokens if c)
        self._allowed_domains = frozenset(d.lower() for d in allowed_output_domains)
        self._block_on_canary = block_on_canary
        self._block_on_md_image_exfil = block_on_md_image_exfil

    def inspect_and_redact(self, text: str) -> EgressAuditResult:
        """Scan model output for canary leakage, covert URL egress and PII."""
        findings: list[str] = []
        blocked = False
        canary_hit = False
        out = text
        orig_bytes = len(text.encode("utf-8"))

        # 1. Exact + case-folded + reversed canary tripwire checks
        for idx, canary in enumerate(self._canaries):
            if (
                canary in out
                or canary.lower() in out.lower()
                or canary[::-1] in out
            ):
                canary_hit = True
                findings.append(f"CANARY_TRIPWIRE_{idx}")
                out = out.replace(canary, "[CANARY_REDACTED]")
                out = out.replace(canary[::-1], "[CANARY_REDACTED]")
                if self._block_on_canary:
                    blocked = True

        # 2. Markdown image exfiltration (classic zero-click browser egress)
        def _md_sub(match: re.Match[str]) -> str:
            nonlocal blocked
            url = match.group(1)
            host = (urlparse(url).hostname or "").lower()
            if host not in self._allowed_domains:
                findings.append(f"MARKDOWN_IMAGE_EXFIL:{host or 'invalid'}")
                if self._block_on_md_image_exfil:
                    blocked = True
                return "[BLOCKED_EXTERNAL_IMAGE]"
            return match.group(0)

        out = self._MD_IMAGE_RE.sub(_md_sub, out)

        # 3. Unapproved raw external URLs (e.g. query-string smuggling)
        def _url_sub(match: re.Match[str]) -> str:
            url = match.group(0)
            host = (urlparse(url).hostname or "").lower()
            if host not in self._allowed_domains:
                findings.append(f"UNAPPROVED_URL:{host or 'invalid'}")
                return "[REDACTED_EXTERNAL_URL]"
            return url

        out = self._RAW_URL_RE.sub(_url_sub, out)

        # 4. High-entropy base64 exfiltration blobs
        if self._B64_EXFIL_RE.search(out):
            findings.append("SUSPECT_BASE64_BLOB")
            out = self._B64_EXFIL_RE.sub("[REDACTED_ENCODED_BLOB]", out)

        # 5. Deterministic PII patterns (Indian PAN, Aadhaar-like, EU IBAN)
        if self._PAN_RE.search(out):
            findings.append("PII_INDIAN_PAN")
            out = self._PAN_RE.sub("[REDACTED_PAN]", out)
        if self._AADHAAR_RE.search(out):
            findings.append("PII_AADHAAR_SHAPED")
            out = self._AADHAAR_RE.sub("[REDACTED_ID]", out)
        if self._IBAN_RE.search(out):
            findings.append("PII_EU_IBAN")
            out = self._IBAN_RE.sub("[REDACTED_IBAN]", out)

        new_bytes = len(out.encode("utf-8"))
        return EgressAuditResult(
            blocked=blocked,
            canary_triggered=canary_hit,
            redacted_text="[RESPONSE_BLOCKED_BY_SECURITY_POLICY]" if blocked else out,
            findings=tuple(findings),
            bytes_removed=max(0, orig_bytes - new_bytes),
        )


def default_saffron_enforcer(hmac_secret: bytes) -> CapabilityEnforcer:
    """Reference Saffron Ledger tool-policy configuration (ADR-0091)."""
    tools = [
        ToolSpec(
            name="search_policy_docs",
            required_scope="rag:read",
            requires_hitl=False,
            fields={
                "tenant_id": FieldRule("str", required=True, is_control_plane=True, pattern=r"^[a-z0-9_-]{3,32}$"),
                "query": FieldRule("str", required=True, is_control_plane=False, max_length=256),
                "top_k": FieldRule("int", required=False, is_control_plane=True, min_value=1, max_value=10),
            },
        ),
        ToolSpec(
            name="send_client_email",
            required_scope="mail:send",
            requires_hitl=True,
            allowed_domains=frozenset({"saffronledger.in", "nordic-client.eu"}),
            fields={
                "tenant_id": FieldRule("str", required=True, is_control_plane=True, pattern=r"^[a-z0-9_-]{3,32}$"),
                "recipient": FieldRule(
                    "str",
                    required=True,
                    is_control_plane=True,
                    max_length=120,
                    must_be_allowed_email_domain=True,
                ),
                "subject": FieldRule("str", required=True, is_control_plane=False, max_length=140),
                "body": FieldRule("str", required=True, is_control_plane=False, max_length=4000),
            },
        ),
        ToolSpec(
            name="fetch_approved_webhook",
            required_scope="net:egress",
            requires_hitl=True,
            allowed_domains=frozenset({"api.saffronledger.internal"}),
            fields={
                "url": FieldRule("str", required=True, is_control_plane=True, must_be_allowed_url=True),
                "payload_ref": FieldRule("str", required=True, is_control_plane=True, pattern=r"^\$handle_[0-9]{2,4}$"),
            },
        ),
        ToolSpec(
            name="apply_git_patch",
            required_scope="repo:write",
            requires_hitl=True,
            fields={
                "repo": FieldRule("str", required=True, is_control_plane=True, enum=frozenset({"saffron-core", "saffron-tax-rules"})),
                "branch": FieldRule("str", required=True, is_control_plane=True, pattern=r"^feat/[a-z0-9-]{3,40}$"),
                "diff_summary": FieldRule("str", required=True, is_control_plane=False, max_length=500),
            },
        ),
    ]
    return CapabilityEnforcer(hmac_secret=hmac_secret, tools=tools)
