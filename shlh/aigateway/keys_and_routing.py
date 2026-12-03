"""Virtual API keys, egress classes, model-alias routing, and error normalisation.

Implements the identity, route-resolution, canary/shadow traffic-splitting,
deprecation redirect, and canonical OpenAI error-envelope layer for Unit 81
(The AI gateway).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import hmac
import time
from typing import Any


class EgressClass(str, Enum):
    """Jurisdictional and network boundary of an upstream inference backend."""

    INTERNAL_SELF_HOSTED = "internal_self_hosted"
    EU_SOVEREIGN = "eu_sovereign"
    US_APPROVED_ZERO_RETENTION = "us_approved_zero_retention"


class BackendKind(str, Enum):
    """Supported heterogeneous inference engines and commercial endpoints."""

    VLLM = "vllm"
    SGLANG = "sglang"
    LLAMACPP = "llamacpp"
    MLX = "mlx"
    COMMERCIAL_EU = "commercial_eu"
    COMMERCIAL_US = "commercial_us"


@dataclass(frozen=True)
class PricingModel:
    """Per-million-token pricing in USD (reasoning tokens bill as output)."""

    input_usd_per_mtok: float
    cached_input_usd_per_mtok: float
    output_usd_per_mtok: float

    def compute_cost_usd(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
    ) -> float:
        """Compute exact USD cost for one request.

        ``cached_tokens`` is a subset of ``prompt_tokens``; ``reasoning_tokens``
        is billed at the output rate (either included inside ``completion_tokens``
        or supplied separately; here callers pass visible ``completion_tokens``
        plus ``reasoning_tokens`` as distinct non-negative counts).
        """
        if prompt_tokens < 0 or completion_tokens < 0 or cached_tokens < 0 or reasoning_tokens < 0:
            raise ValueError("Token counts must be non-negative.")
        cached = min(cached_tokens, prompt_tokens)
        uncached = prompt_tokens - cached
        billable_output = completion_tokens + reasoning_tokens
        return (
            (uncached * self.input_usd_per_mtok)
            + (cached * self.cached_input_usd_per_mtok)
            + (billable_output * self.output_usd_per_mtok)
        ) / 1_000_000.0


@dataclass(frozen=True)
class VirtualKey:
    """Virtual API key scoped to a tenant, application, and environment."""

    key_id: str
    key_prefix: str
    key_hash: str
    tenant_id: str
    app_id: str
    environment: str  # "prod" | "staging" | "eval"
    allowed_aliases: frozenset[str]
    allowed_egress: frozenset[EgressClass]
    rpm_limit: int
    tpm_limit: int
    max_concurrent_streams: int
    monthly_budget_usd: float
    active: bool = True
    expires_at: float | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def hash_secret(raw_key: str) -> str:
        """Return hex SHA-256 digest of a raw bearer token."""
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    @classmethod
    def create(
        cls,
        raw_key: str,
        *,
        key_id: str,
        tenant_id: str,
        app_id: str,
        environment: str,
        allowed_aliases: set[str] | frozenset[str],
        allowed_egress: set[EgressClass] | frozenset[EgressClass],
        rpm_limit: int,
        tpm_limit: int,
        max_concurrent_streams: int,
        monthly_budget_usd: float,
        active: bool = True,
        expires_at: float | None = None,
        metadata: dict[str, str] | None = None,
    ) -> "VirtualKey":
        if not raw_key or len(raw_key) < 12:
            raise ValueError("Raw virtual key must be at least 12 characters.")
        if environment not in {"prod", "staging", "eval"}:
            raise ValueError(f"Unsupported environment: {environment!r}")
        if rpm_limit <= 0 or tpm_limit <= 0 or max_concurrent_streams <= 0:
            raise ValueError("Rate limits and concurrency caps must be positive.")
        if monthly_budget_usd < 0:
            raise ValueError("Monthly budget cannot be negative.")
        prefix = raw_key[:10] + "..."
        return cls(
            key_id=key_id,
            key_prefix=prefix,
            key_hash=cls.hash_secret(raw_key),
            tenant_id=tenant_id,
            app_id=app_id,
            environment=environment,
            allowed_aliases=frozenset(allowed_aliases),
            allowed_egress=frozenset(allowed_egress),
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            max_concurrent_streams=max_concurrent_streams,
            monthly_budget_usd=monthly_budget_usd,
            active=active,
            expires_at=expires_at,
            metadata=dict(metadata or {}),
        )


class KeyStore:
    """In-memory virtual-key registry with constant-time hash lookup."""

    def __init__(self) -> None:
        self._by_id: dict[str, VirtualKey] = {}
        self._by_hash: dict[str, VirtualKey] = {}

    def register(self, key: VirtualKey) -> None:
        if key.key_id in self._by_id:
            raise ValueError(f"Duplicate key_id: {key.key_id}")
        self._by_id[key.key_id] = key
        self._by_hash[key.key_hash] = key

    def revoke(self, key_id: str) -> None:
        key = self._by_id[key_id]
        revoked = VirtualKey(
            key_id=key.key_id,
            key_prefix=key.key_prefix,
            key_hash=key.key_hash,
            tenant_id=key.tenant_id,
            app_id=key.app_id,
            environment=key.environment,
            allowed_aliases=key.allowed_aliases,
            allowed_egress=key.allowed_egress,
            rpm_limit=key.rpm_limit,
            tpm_limit=key.tpm_limit,
            max_concurrent_streams=key.max_concurrent_streams,
            monthly_budget_usd=key.monthly_budget_usd,
            active=False,
            expires_at=key.expires_at,
            metadata=key.metadata,
        )
        self._by_id[key_id] = revoked
        self._by_hash[key.key_hash] = revoked

    def authenticate(self, raw_bearer: str | None, now: float | None = None) -> tuple[VirtualKey | None, str | None]:
        """Authenticate an Authorization header value or raw key.

        Returns ``(VirtualKey, None)`` on success or ``(None, error_code)`` on failure.
        """
        if not raw_bearer:
            return None, "missing_api_key"
        token = raw_bearer.strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if not token:
            return None, "missing_api_key"
        digest = VirtualKey.hash_secret(token)
        matched: VirtualKey | None = None
        for stored_hash, candidate in self._by_hash.items():
            if hmac.compare_digest(digest, stored_hash):
                matched = candidate
        if matched is None:
            return None, "invalid_api_key"
        if not matched.active:
            return None, "revoked_api_key"
        current = time.time() if now is None else now
        if matched.expires_at is not None and current >= matched.expires_at:
            return None, "expired_api_key"
        return matched, None


@dataclass(frozen=True)
class RouteTarget:
    """One concrete backend model behind a logical gateway alias."""

    backend_id: str
    backend_kind: BackendKind
    upstream_model: str
    egress_class: EgressClass
    context_window: int
    weight: int  # relative traffic weight (0 for fallback-only targets)
    pricing: PricingModel
    supports_embeddings: bool = False
    supports_responses_api: bool = True
    healthy: bool = True
    version_tag: str = "v1"


@dataclass(frozen=True)
class ShadowTarget:
    """Asynchronous traffic-mirror destination (never blocks primary reply)."""

    target: RouteTarget
    sample_rate: float  # 0.0 to 1.0


@dataclass(frozen=True)
class ModelAliasRoute:
    """Logical model alias with weighted splits, fallbacks, shadows, and deprecation."""

    alias: str
    targets: tuple[RouteTarget, ...]
    fallback_targets: tuple[RouteTarget, ...] = ()
    shadow_targets: tuple[ShadowTarget, ...] = ()
    deprecated_to: str | None = None
    sunset_date: str | None = None  # ISO-8601 date e.g. "2027-06-30"
    osi_only_verified: bool = True


@dataclass(frozen=True)
class RouteDecision:
    """Resolved backend selection plus fallback, shadow, and deprecation metadata."""

    requested_alias: str
    effective_alias: str
    primary: RouteTarget
    fallbacks: tuple[RouteTarget, ...]
    shadows: tuple[RouteTarget, ...]
    deprecation_headers: dict[str, str]
    bucket_value: float


class RoutingError(Exception):
    """Raised when no eligible backend satisfies alias and egress rules."""

    def __init__(self, code: str, message: str, http_status: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


class AliasRouter:
    """Resolves logical model aliases with sticky canary splits and egress gating."""

    def __init__(self) -> None:
        self._routes: dict[str, ModelAliasRoute] = {}

    def register_route(self, route: ModelAliasRoute) -> None:
        if not route.targets and not route.deprecated_to:
            raise ValueError(f"Route {route.alias!r} must have at least one target or deprecation redirect.")
        self._routes[route.alias] = route

    def list_aliases_for_key(self, key: VirtualKey) -> list[dict[str, Any]]:
        """Return OpenAI /v1/models objects visible to ``key``."""
        items: list[dict[str, Any]] = []
        for alias in sorted(self._routes):
            if alias not in key.allowed_aliases and "*" not in key.allowed_aliases:
                continue
            route = self._routes[alias]
            items.append(
                {
                    "id": alias,
                    "object": "model",
                    "created": 1764720000,
                    "owned_by": "saffron-ledger-gateway",
                    "deprecated_to": route.deprecated_to,
                    "sunset_date": route.sunset_date,
                }
            )
        return items

    @staticmethod
    def _deterministic_bucket(routing_seed: str) -> float:
        """Map a routing seed deterministically to [0.0, 1.0)."""
        digest = hashlib.sha256(routing_seed.encode("utf-8")).digest()
        val = int.from_bytes(digest[:8], "big")
        return val / float(1 << 64)

    def resolve(
        self,
        requested_alias: str,
        key: VirtualKey,
        routing_seed: str,
        *,
        required_egress: frozenset[EgressClass] | None = None,
        require_embeddings: bool = False,
        unhealthy_backends: set[str] | None = None,
    ) -> RouteDecision:
        """Resolve an alias for a key under egress, health, and deprecation constraints."""
        if requested_alias not in key.allowed_aliases and "*" not in key.allowed_aliases:
            raise RoutingError(
                code="model_not_permitted",
                message=f"Virtual key {key.key_prefix} is not authorised for alias '{requested_alias}'.",
                http_status=403,
            )

        deprecation_headers: dict[str, str] = {}
        effective_alias = requested_alias
        visited: set[str] = set()
        while True:
            if effective_alias in visited:
                raise RoutingError("routing_loop", f"Alias redirect loop at '{effective_alias}'.", 500)
            visited.add(effective_alias)
            route = self._routes.get(effective_alias)
            if route is None:
                raise RoutingError(
                    code="model_not_found",
                    message=f"Model alias '{effective_alias}' is not registered.",
                    http_status=404,
                )
            if route.deprecated_to:
                deprecation_headers["Deprecation"] = "true"
                deprecation_headers["X-Gateway-Redirected-To"] = route.deprecated_to
                if route.sunset_date:
                    deprecation_headers["Sunset"] = route.sunset_date
                effective_alias = route.deprecated_to
                continue
            break

        effective_egress = key.allowed_egress
        if required_egress is not None:
            effective_egress = effective_egress.intersection(required_egress)

        down = unhealthy_backends or set()

        def is_eligible(target: RouteTarget) -> bool:
            if target.egress_class not in effective_egress:
                return False
            if require_embeddings and not target.supports_embeddings:
                return False
            return target.healthy and target.backend_id not in down

        egress_permitted_any = any(
            t.egress_class in effective_egress for t in (*route.targets, *route.fallback_targets)
        )
        if not egress_permitted_any:
            raise RoutingError(
                code="policy_egress_denied",
                message=(
                    f"No backend for alias '{effective_alias}' satisfies allowed egress "
                    f"{sorted(e.value for e in effective_egress)}."
                ),
                http_status=403,
            )

        weighted_pool = [t for t in route.targets if t.weight > 0 and is_eligible(t)]
        fallbacks = [t for t in route.fallback_targets if is_eligible(t)]

        bucket = self._deterministic_bucket(f"{effective_alias}:{routing_seed}")
        primary: RouteTarget | None = None
        if weighted_pool:
            total_weight = sum(t.weight for t in weighted_pool)
            threshold = bucket * total_weight
            cumulative = 0.0
            for candidate in weighted_pool:
                cumulative += candidate.weight
                if threshold < cumulative:
                    primary = candidate
                    break
            if primary is None:
                primary = weighted_pool[-1]
            remaining_fallbacks = tuple(
                [t for t in weighted_pool if t.backend_id != primary.backend_id] + fallbacks
            )
        elif fallbacks:
            primary = fallbacks[0]
            remaining_fallbacks = tuple(fallbacks[1:])
        else:
            raise RoutingError(
                code="backend_unavailable",
                message=f"All policy-compliant backends for alias '{effective_alias}' are unhealthy or incompatible.",
                http_status=503,
            )

        selected_shadows: list[RouteTarget] = []
        for idx, shadow in enumerate(route.shadow_targets):
            if not is_eligible(shadow.target):
                continue
            shadow_bucket = self._deterministic_bucket(f"shadow:{effective_alias}:{idx}:{routing_seed}")
            if shadow_bucket < shadow.sample_rate:
                selected_shadows.append(shadow.target)

        return RouteDecision(
            requested_alias=requested_alias,
            effective_alias=effective_alias,
            primary=primary,
            fallbacks=remaining_fallbacks,
            shadows=tuple(selected_shadows),
            deprecation_headers=deprecation_headers,
            bucket_value=bucket,
        )


def normalise_upstream_error(
    *,
    backend_kind: BackendKind,
    upstream_status: int,
    upstream_message: str,
    request_id: str,
    backend_id: str,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    """Normalise heterogeneous engine errors into a canonical OpenAI error envelope.

    Returns ``(http_status, json_body, extra_headers)``.
    """
    msg_lower = upstream_message.lower()
    headers: dict[str, str] = {"X-Gateway-Request-Id": request_id}

    if upstream_status == 400 or "context length" in msg_lower or "maximum context" in msg_lower:
        http_status = 400
        err_type = "invalid_request_error"
        code = "context_length_exceeded" if "context" in msg_lower else "invalid_request"
        retryable = False
    elif upstream_status in (401, 403):
        # Hide upstream credential details behind a gateway 502 so clients never see internal keys.
        http_status = 502
        err_type = "server_error"
        code = "upstream_auth_error"
        retryable = False
    elif upstream_status == 429 or "rate limit" in msg_lower:
        http_status = 429
        err_type = "rate_limit_error"
        code = "upstream_rate_limited"
        retryable = True
        headers["Retry-After"] = "2"
    elif (
        upstream_status in (503, 529)
        or "slot" in msg_lower
        or "queue full" in msg_lower
        or "overloaded" in msg_lower
        or "out of memory" in msg_lower
        or "oom" in msg_lower
    ):
        http_status = 503
        err_type = "server_error"
        code = "upstream_overloaded"
        retryable = True
        headers["Retry-After"] = "5"
    elif upstream_status == 504 or "timeout" in msg_lower:
        http_status = 504
        err_type = "server_error"
        code = "upstream_timeout"
        retryable = True
        headers["Retry-After"] = "3"
    else:
        http_status = 502
        err_type = "server_error"
        code = "upstream_error"
        retryable = upstream_status >= 500

    body = {
        "error": {
            "message": f"[{backend_kind.value}] {upstream_message}",
            "type": err_type,
            "param": None,
            "code": code,
            "gateway_request_id": request_id,
            "upstream_backend": backend_id,
            "retryable": retryable,
        }
    }
    return http_status, body, headers
