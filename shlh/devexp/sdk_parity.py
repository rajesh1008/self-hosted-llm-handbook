"""OpenAI-compatible SDK configuration parity checker, self-service virtual key
provisioner, migration codemod engine, and RFC 8594/9745 sunset notice generator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
import hashlib
import json
import re
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

from shlh.devexp.catalogue import (
    CLEARANCE_RANK,
    CatalogueEntry,
    DataClassification,
    LifecycleState,
)


VENDOR_PUBLIC_HOSTS = (
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "api.mistral.ai",
)

SECRET_PREFIX_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")


class SDKLanguage(str, Enum):
    PYTHON = "python"
    TYPESCRIPT = "typescript"
    GO = "go"


class RuntimeTarget(str, Enum):
    LOCAL_OLLAMA = "local_ollama"
    LOCAL_LLAMACPP = "local_llamacpp"
    LOCAL_MLX = "local_mlx"
    DESKSIDE_BIFROST = "deskside_bifrost"
    PLATFORM_ENVOY_K8S = "platform_envoy_k8s"
    AIRGAP_VLLM = "airgap_vllm"


# Capability matrix for drop-in OpenAI compatibility by runtime target.
RUNTIME_DIALECT_MATRIX: Dict[RuntimeTarget, Dict[str, bool]] = {
    RuntimeTarget.LOCAL_OLLAMA: {
        "chat_completions": True,
        "structured_json_schema": True,
        "tool_calling": True,
        "stream_include_usage": True,
        "reasoning_effort_param": False,  # Ollama uses non-standard `think` unless normalised
        "responses_api": False,
        "requires_v1_suffix": True,
    },
    RuntimeTarget.LOCAL_LLAMACPP: {
        "chat_completions": True,
        "structured_json_schema": True,
        "tool_calling": True,
        "stream_include_usage": True,
        "reasoning_effort_param": True,
        "responses_api": False,
        "requires_v1_suffix": True,
    },
    RuntimeTarget.LOCAL_MLX: {
        "chat_completions": True,
        "structured_json_schema": False,
        "tool_calling": False,
        "stream_include_usage": False,
        "reasoning_effort_param": False,
        "responses_api": False,
        "requires_v1_suffix": True,
    },
    RuntimeTarget.DESKSIDE_BIFROST: {
        "chat_completions": True,
        "structured_json_schema": True,
        "tool_calling": True,
        "stream_include_usage": True,
        "reasoning_effort_param": True,
        "responses_api": False,
        "requires_v1_suffix": True,
    },
    RuntimeTarget.PLATFORM_ENVOY_K8S: {
        "chat_completions": True,
        "structured_json_schema": True,
        "tool_calling": True,
        "stream_include_usage": True,
        "reasoning_effort_param": True,
        "responses_api": True,
        "requires_v1_suffix": True,
    },
    RuntimeTarget.AIRGAP_VLLM: {
        "chat_completions": True,
        "structured_json_schema": True,
        "tool_calling": True,
        "stream_include_usage": True,
        "reasoning_effort_param": True,
        "responses_api": False,
        "requires_v1_suffix": True,
    },
}


@dataclass(frozen=True)
class ClientConfig:
    """Declarative representation of an application's OpenAI SDK configuration."""

    app_name: str
    language: SDKLanguage
    runtime_target: RuntimeTarget
    base_url: str
    api_key_env_var: str
    model_alias: str
    timeout_s: float = 45.0
    max_retries: int = 2
    uses_structured_outputs: bool = False
    uses_tool_calling: bool = False
    uses_stream_usage: bool = True
    uses_reasoning_effort: bool = False
    uses_responses_api: bool = False
    raw_source_snippet: str = ""
    offline_mode_enforced: bool = False
    custom_non_openai_params: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ParityCheckResult:
    """Result of comparing local development and platform production SDK configs."""

    app_name: str
    language: SDKLanguage
    portability_score: float
    is_drop_in_compatible: bool
    blocking_errors: Tuple[str, ...]
    warnings: Tuple[str, ...]
    dialect_gaps: Tuple[str, ...]
    env_only_diff: Dict[str, Tuple[str, str]]


def _has_v1_path(url: str) -> bool:
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    return path.endswith("/v1")


def _extract_host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def check_local_to_prod_parity(
    local_cfg: ClientConfig,
    prod_cfg: ClientConfig,
    catalogue_by_alias: Mapping[str, CatalogueEntry],
    require_airgap_offline: bool = False,
) -> ParityCheckResult:
    """Verify zero-code-change OpenAI SDK portability from local Mac/desk-side to platform K8s."""
    errors: List[str] = []
    warnings: List[str] = []
    dialect_gaps: List[str] = []
    score = 100.0

    # 1. Language and env-var contract identity
    if local_cfg.language != prod_cfg.language:
        errors.append("Local and production configs declare different SDK languages.")
        score -= 30.0

    if local_cfg.api_key_env_var != prod_cfg.api_key_env_var:
        errors.append(
            f"API key env var mismatch: local uses '{local_cfg.api_key_env_var}' vs prod '{prod_cfg.api_key_env_var}'."
        )
        score -= 15.0

    # 2. Check /v1 path suffix discipline (classic Python/TS/Go OpenAI SDK footgun)
    for label, cfg in (("local", local_cfg), ("prod", prod_cfg)):
        if not _has_v1_path(cfg.base_url):
            errors.append(
                f"{label} base_url '{cfg.base_url}' omits '/v1'; Go/TS/Python OpenAI SDKs will hit 404 on /chat/completions."
            )
            score -= 15.0
        host = _extract_host(cfg.base_url)
        if host in VENDOR_PUBLIC_HOSTS:
            errors.append(
                f"{label} base_url points directly to public vendor host '{host}', bypassing platform gateway."
            )
            score -= 25.0
        if SECRET_PREFIX_RE.search(cfg.raw_source_snippet):
            errors.append(
                f"{label} source snippet contains a hardcoded 'sk-...' secret literal."
            )
            score -= 25.0
        if cfg.custom_non_openai_params:
            errors.append(
                f"{label} passes engine-specific parameters {list(cfg.custom_non_openai_params)} outside standard OpenAI schema."
            )
            score -= 15.0

    # 3. TLS check for non-loopback production endpoints
    prod_host = _extract_host(prod_cfg.base_url)
    if prod_host not in ("127.0.0.1", "localhost") and not prod_cfg.base_url.startswith("https://"):
        if prod_cfg.runtime_target != RuntimeTarget.DESKSIDE_BIFROST:
            errors.append(
                f"Production endpoint '{prod_cfg.base_url}' must use HTTPS."
            )
            score -= 15.0
        else:
            warnings.append(
                "Desk-side gateway uses HTTP over encrypted Tailnet; enable internal TLS when moving to shared K8s."
            )
            score -= 3.0

    # 4. Catalogue resolution & alias parity
    prod_entry = catalogue_by_alias.get(prod_cfg.model_alias)
    if prod_entry is None:
        errors.append(
            f"Production model alias '{prod_cfg.model_alias}' is not registered in the internal model catalogue."
        )
        score -= 20.0
    else:
        if prod_entry.lifecycle in (LifecycleState.SUNSET, LifecycleState.RETIRED):
            errors.append(
                f"Production model alias '{prod_cfg.model_alias}' is {prod_entry.lifecycle.value}; cannot deploy."
            )
            score -= 20.0
        elif prod_entry.lifecycle == LifecycleState.DEPRECATED:
            warnings.append(
                f"Production alias '{prod_cfg.model_alias}' is DEPRECATED; migrate to '{prod_entry.replacement_alias}'."
            )
            score -= 5.0

        expected_local = prod_entry.local_parity_alias or prod_entry.logical_alias
        if local_cfg.model_alias != expected_local and local_cfg.model_alias != prod_cfg.model_alias:
            warnings.append(
                f"Local alias '{local_cfg.model_alias}' diverges from catalogue local_parity_alias '{expected_local}'."
            )
            score -= 5.0

        # Check capability parity against catalogue
        if prod_cfg.uses_structured_outputs and not prod_entry.capabilities.structured_json:
            errors.append(f"Catalogue route '{prod_cfg.model_alias}' does not guarantee structured JSON outputs.")
            score -= 15.0
        if prod_cfg.uses_tool_calling and not prod_entry.capabilities.tool_calling:
            errors.append(f"Catalogue route '{prod_cfg.model_alias}' does not support tool calling.")
            score -= 15.0

    # 5. Runtime dialect parity between local and prod
    local_matrix = RUNTIME_DIALECT_MATRIX[local_cfg.runtime_target]
    prod_matrix = RUNTIME_DIALECT_MATRIX[prod_cfg.runtime_target]
    feature_checks = (
        ("uses_structured_outputs", "structured_json_schema", "Strict JSON schema response_format"),
        ("uses_tool_calling", "tool_calling", "OpenAI tool calling"),
        ("uses_stream_usage", "stream_include_usage", "stream_options.include_usage"),
        ("uses_reasoning_effort", "reasoning_effort_param", "reasoning_effort parameter"),
        ("uses_responses_api", "responses_api", "/v1/responses API"),
    )
    for cfg_flag, mat_key, human_name in feature_checks:
        if getattr(local_cfg, cfg_flag) != getattr(prod_cfg, cfg_flag):
            errors.append(
                f"Feature flag '{cfg_flag}' differs between local and prod (breaks zero-code-change parity)."
            )
            score -= 12.0
        elif getattr(prod_cfg, cfg_flag):
            l_ok = local_matrix[mat_key]
            p_ok = prod_matrix[mat_key]
            if not p_ok:
                errors.append(
                    f"Production runtime '{prod_cfg.runtime_target.value}' does not support {human_name}."
                )
                score -= 15.0
            if not l_ok:
                dialect_gaps.append(
                    f"Local runtime '{local_cfg.runtime_target.value}' lacks native {human_name}; use local llama-server or gateway shim for full parity."
                )
                score -= 6.0

    # 6. Timeout and retry sanity
    if prod_cfg.timeout_s < 10.0:
        warnings.append(
            f"Production timeout ({prod_cfg.timeout_s}s) is dangerously tight for streaming/reasoning models."
        )
        score -= 4.0
    if prod_cfg.max_retries > 5:
        warnings.append(
            f"max_retries={prod_cfg.max_retries} risks retry storms during GPU pool saturation; cap at 2-3."
        )
        score -= 4.0

    # 7. Air-gap offline enforcement (Aldermoor)
    if require_airgap_offline and (not local_cfg.offline_mode_enforced or not prod_cfg.offline_mode_enforced):
        errors.append(
            "Air-gap policy requires HF_HUB_OFFLINE=1 and offline_mode_enforced=True in both local and enclave profiles."
        )
        score -= 20.0

    score = max(0.0, round(score, 1))
    env_diff = {
        "OPENAI_BASE_URL": (local_cfg.base_url, prod_cfg.base_url),
        "OPENAI_MODEL": (local_cfg.model_alias, prod_cfg.model_alias),
        local_cfg.api_key_env_var: ("local-dev-placeholder", "<vault:saffron-virtual-key>"),
    }

    return ParityCheckResult(
        app_name=prod_cfg.app_name,
        language=prod_cfg.language,
        portability_score=score,
        is_drop_in_compatible=(len(errors) == 0),
        blocking_errors=tuple(errors),
        warnings=tuple(warnings),
        dialect_gaps=tuple(dialect_gaps),
        env_only_diff=env_diff,
    )


def generate_env_swap_profiles(
    local_base_url: str,
    prod_base_url: str,
    local_model: str,
    prod_model: str,
    api_key_env: str = "OPENAI_API_KEY",
) -> Dict[str, str]:
    """Produce paired `.env.local` and `.env.platform` profiles requiring zero code changes."""
    return {
        ".env.local": (
            f"OPENAI_BASE_URL={local_base_url}\n"
            f"OPENAI_MODEL={local_model}\n"
            f"{api_key_env}=ollama-local-dev\n"
            "OPENAI_TIMEOUT_SECONDS=60\n"
            "OPENAI_MAX_RETRIES=2\n"
        ),
        ".env.platform": (
            f"OPENAI_BASE_URL={prod_base_url}\n"
            f"OPENAI_MODEL={prod_model}\n"
            f"{api_key_env}=${{VAULT_SAFFRON_VIRTUAL_KEY}}\n"
            "OPENAI_TIMEOUT_SECONDS=45\n"
            "OPENAI_MAX_RETRIES=2\n"
        ),
    }


def render_sdk_quickstart(language: SDKLanguage) -> str:
    """Return canonical zero-code-change OpenAI SDK client snippet for Python, TypeScript, or Go."""
    if language == SDKLanguage.PYTHON:
        return (
            "import os\n"
            "from openai import OpenAI\n\n"
            "client = OpenAI(\n"
            '    base_url=os.environ["OPENAI_BASE_URL"],\n'
            '    api_key=os.environ["OPENAI_API_KEY"],\n'
            '    timeout=float(os.getenv("OPENAI_TIMEOUT_SECONDS", "45")),\n'
            '    max_retries=int(os.getenv("OPENAI_MAX_RETRIES", "2")),\n'
            ")\n"
            "stream = client.chat.completions.create(\n"
            '    model=os.environ["OPENAI_MODEL"],\n'
            '    messages=[{"role": "user", "content": "Classify GST notice."}],\n'
            "    stream=True,\n"
            '    stream_options={"include_usage": True},\n'
            ")\n"
        )
    if language == SDKLanguage.TYPESCRIPT:
        return (
            'import OpenAI from "openai";\n\n'
            "const client = new OpenAI({\n"
            "  baseURL: process.env.OPENAI_BASE_URL!,\n"
            "  apiKey: process.env.OPENAI_API_KEY!,\n"
            "  timeout: Number(process.env.OPENAI_TIMEOUT_SECONDS ?? 45) * 1000,\n"
            "  maxRetries: Number(process.env.OPENAI_MAX_RETRIES ?? 2),\n"
            "});\n"
            "const stream = await client.chat.completions.create({\n"
            "  model: process.env.OPENAI_MODEL!,\n"
            '  messages: [{ role: "user", content: "Classify GST notice." }],\n'
            "  stream: true,\n"
            "  stream_options: { include_usage: true },\n"
            "});\n"
        )
    return (
        "package main\n\n"
        'import (\n\t"context"\n\t"os"\n\t"github.com/openai/openai-go"\n\t"github.com/openai/openai-go/option"\n)\n\n'
        "func newClient() openai.Client {\n"
        "\treturn openai.NewClient(\n"
        '\t\toption.WithBaseURL(os.Getenv("OPENAI_BASE_URL")),\n'
        '\t\toption.WithAPIKey(os.Getenv("OPENAI_API_KEY")),\n'
        "\t\toption.WithMaxRetries(2),\n"
        "\t)\n"
        "}\n"
        "var _ = context.Background\n"
    )


@dataclass(frozen=True)
class VirtualKeyRequest:
    """Self-service developer request for a scoped platform virtual key."""

    requester_email: str
    team: str
    app_name: str
    environment: str  # "dev", "staging", "prod"
    requested_aliases: Tuple[str, ...]
    monthly_budget_usd: float
    rpm_limit: int
    tpm_limit: int
    ttl_days: int
    data_classification: DataClassification
    cost_centre: str


@dataclass(frozen=True)
class ProvisionedVirtualKey:
    """Approved self-service virtual key specification ready for Envoy AI Gateway."""

    key_id: str
    key_prefix: str
    owner_team: str
    app_name: str
    environment: str
    allowed_aliases: Tuple[str, ...]
    allowed_egress_zones: Tuple[str, ...]
    monthly_budget_usd: float
    rpm_limit: int
    tpm_limit: int
    issued_date: date
    expires_date: date
    auto_approved: bool
    approval_reason: str


class SelfServiceKeyProvisioner:
    """Automated virtual-key and quota provisioner enforcing platform guardrails."""

    def __init__(
        self,
        catalogue: Sequence[CatalogueEntry],
        max_auto_budget_by_env: Optional[Dict[str, float]] = None,
        max_ttl_by_env: Optional[Dict[str, int]] = None,
    ) -> None:
        self.catalogue_map = {e.logical_alias: e for e in catalogue}
        self.max_auto_budget_by_env = max_auto_budget_by_env or {
            "dev": 150.0,
            "staging": 500.0,
            "prod": 2_500.0,
        }
        self.max_ttl_by_env = max_ttl_by_env or {
            "dev": 14,
            "staging": 30,
            "prod": 90,
        }

    def provision(
        self,
        req: VirtualKeyRequest,
        as_of_date: date = date(2027, 3, 15),
    ) -> ProvisionedVirtualKey:
        if req.environment not in self.max_auto_budget_by_env:
            raise ValueError(f"Unsupported environment '{req.environment}'.")
        if not req.requested_aliases:
            raise ValueError("At least one model alias must be requested.")
        if req.monthly_budget_usd <= 0 or req.rpm_limit <= 0 or req.tpm_limit <= 0:
            raise ValueError("Budget, RPM, and TPM limits must be strictly positive.")

        max_ttl = self.max_ttl_by_env[req.environment]
        if req.ttl_days <= 0 or req.ttl_days > max_ttl:
            raise ValueError(
                f"Requested TTL {req.ttl_days}d exceeds policy ceiling {max_ttl}d for '{req.environment}'."
            )

        egress_zones: List[str] = []
        for alias in req.requested_aliases:
            entry = self.catalogue_map.get(alias)
            if entry is None:
                raise ValueError(f"Requested alias '{alias}' does not exist in catalogue.")
            if entry.lifecycle in (LifecycleState.SUNSET, LifecycleState.RETIRED):
                raise ValueError(f"Cannot issue new key for {entry.lifecycle.value} alias '{alias}'.")
            if CLEARANCE_RANK[req.data_classification] > CLEARANCE_RANK[entry.max_clearance]:
                raise ValueError(
                    f"Data classification '{req.data_classification.value}' exceeds clearance '{entry.max_clearance.value}' of '{alias}'."
                )
            if entry.egress_zone not in egress_zones:
                egress_zones.append(entry.egress_zone)

        auto_cap = self.max_auto_budget_by_env[req.environment]
        auto_approved = req.monthly_budget_usd <= auto_cap and req.data_classification not in (
            DataClassification.RESTRICTED_EU,
            DataClassification.AIR_GAPPED_PHI,
        )
        reason = (
            "Auto-approved within self-service environment budget and clearance guardrails."
            if auto_approved
            else "Queued for FinOps/DPO sign-off (exceeds auto-approval budget or restricted residency tier)."
        )

        seed = f"{req.team}:{req.app_name}:{req.environment}:{as_of_date.isoformat()}:{','.join(req.requested_aliases)}"
        short_hash = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
        key_id = f"vk-{req.environment}-{req.team}-{short_hash}"
        key_prefix = f"sk-sl-{req.environment[:3]}-{short_hash}"

        return ProvisionedVirtualKey(
            key_id=key_id,
            key_prefix=key_prefix,
            owner_team=req.team,
            app_name=req.app_name,
            environment=req.environment,
            allowed_aliases=tuple(req.requested_aliases),
            allowed_egress_zones=tuple(egress_zones),
            monthly_budget_usd=round(req.monthly_budget_usd, 2),
            rpm_limit=req.rpm_limit,
            tpm_limit=req.tpm_limit,
            issued_date=as_of_date,
            expires_date=as_of_date + timedelta(days=req.ttl_days),
            auto_approved=auto_approved,
            approval_reason=reason,
        )


@dataclass(frozen=True)
class CodemodReport:
    """Deterministic result from running a model/parameter migration codemod."""

    language: SDKLanguage
    old_alias: str
    new_alias: str
    alias_replacements: int
    param_replacements: int
    manual_review_lines: Tuple[int, ...]
    transformed_source: str


def apply_model_codemod(
    source_code: str,
    old_alias: str,
    new_alias: str,
    language: SDKLanguage,
    param_renames: Optional[Mapping[str, str]] = None,
) -> CodemodReport:
    """Migrate quoted model aliases and renamed SDK parameters cleanly across Python/TS/Go.

    Also flags dynamic model expressions (e.g. `model=get_model(...)` or `model: cfg.model`)
    that cannot be migrated statically and require human verification.
    """
    renames = dict(param_renames or {})
    lines = source_code.splitlines(keepends=True)
    out_lines: List[str] = []
    alias_count = 0
    param_count = 0
    manual_lines: List[int] = []

    quoted_double = f'"{old_alias}"'
    quoted_single = f"'{old_alias}'"
    dynamic_re = re.compile(r"\bmodel\s*[:=]\s*(?!['\"])([A-Za-z_][A-Za-z0-9_.\(\)\[\]]*)")

    for idx, line in enumerate(lines, start=1):
        updated = line
        if quoted_double in updated:
            c = updated.count(quoted_double)
            updated = updated.replace(quoted_double, f'"{new_alias}"')
            alias_count += c
        if quoted_single in updated:
            c = updated.count(quoted_single)
            updated = updated.replace(quoted_single, f"'{new_alias}'")
            alias_count += c

        for old_param, new_param in renames.items():
            pattern = re.compile(rf"\b{re.escape(old_param)}(\s*[:=])")
            updated, n_sub = pattern.subn(rf"{new_param}\1", updated)
            param_count += n_sub

        # Flag dynamic model bindings only when line didn't contain literal old_alias or OPENAI_MODEL env
        if dynamic_re.search(updated) and "OPENAI_MODEL" not in updated and new_alias not in updated:
            manual_lines.append(idx)

        out_lines.append(updated)

    return CodemodReport(
        language=language,
        old_alias=old_alias,
        new_alias=new_alias,
        alias_replacements=alias_count,
        param_replacements=param_count,
        manual_review_lines=tuple(manual_lines),
        transformed_source="".join(out_lines),
    )


@dataclass(frozen=True)
class SunsetNotice:
    """Structured deprecation notice with RFC 8594/9745 headers and codemod instructions."""

    deprecated_alias: str
    replacement_alias: str
    deprecated_date: date
    sunset_date: date
    days_remaining: int
    severity: str  # "INFO", "WARNING", "CRITICAL", "EXPIRED"
    http_headers: Dict[str, str]
    affected_apps: Tuple[str, ...]
    codemod_cli: str
    json_payload: str


def generate_sunset_notice(
    entry: CatalogueEntry,
    affected_apps: Sequence[str],
    as_of_date: date = date(2027, 3, 15),
    docs_base_url: str = "https://platform.internal.saffronledger.example/catalogue/migrations",
) -> SunsetNotice:
    """Build machine-readable RFC 8594/9745 headers and structured advisory for a retiring model."""
    if entry.sunset_date is None or entry.deprecated_date is None or not entry.replacement_alias:
        raise ValueError(
            f"Entry '{entry.logical_alias}' must have deprecated_date, sunset_date, and replacement_alias."
        )

    days_remaining = (entry.sunset_date - as_of_date).days
    if days_remaining < 0:
        severity = "EXPIRED"
    elif days_remaining <= 14:
        severity = "CRITICAL"
    elif days_remaining <= 30:
        severity = "WARNING"
    else:
        severity = "INFO"

    # RFC 8594 uses HTTP-date (IMF-fixdate) for Sunset; RFC 9745 uses @unix-timestamp for Deprecation
    sunset_http_date = entry.sunset_date.strftime("%a, %d %b %Y 23:59:59 GMT")
    dep_epoch = int((entry.deprecated_date - date(1970, 1, 1)).total_seconds())
    slug = entry.logical_alias.replace("/", "-").replace(":", "-")

    headers = {
        "Deprecation": f"@{dep_epoch}",
        "Sunset": sunset_http_date,
        "Link": f'<{docs_base_url}/{slug}>; rel="sunset"',
        "X-Platform-Replacement-Model": entry.replacement_alias,
    }
    codemod_cli = (
        f"shlh-codemod migrate --from {entry.logical_alias} "
        f"--to {entry.replacement_alias} --verify-golden"
    )

    payload_obj = {
        "event": "model_deprecation_notice",
        "severity": severity,
        "deprecated_alias": entry.logical_alias,
        "replacement_alias": entry.replacement_alias,
        "deprecated_date": entry.deprecated_date.isoformat(),
        "sunset_date": entry.sunset_date.isoformat(),
        "days_remaining": days_remaining,
        "owner_team": entry.owner_team,
        "affected_apps": list(affected_apps),
        "codemod_command": codemod_cli,
        "http_headers": headers,
    }

    return SunsetNotice(
        deprecated_alias=entry.logical_alias,
        replacement_alias=entry.replacement_alias,
        deprecated_date=entry.deprecated_date,
        sunset_date=entry.sunset_date,
        days_remaining=days_remaining,
        severity=severity,
        http_headers=headers,
        affected_apps=tuple(affected_apps),
        codemod_cli=codemod_cli,
        json_payload=json.dumps(payload_obj, indent=2, sort_keys=True),
    )
