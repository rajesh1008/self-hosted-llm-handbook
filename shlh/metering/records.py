"""Immutable usage-record schema and gateway-versus-engine reconciliation.

All case numbers used in examples and labs are synthetic/fictional figures
for Saffron Ledger Services, Nilgiri Labs, and Aldermoor Health Data GmbH.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

VALID_STATUSES = frozenset({
    "completed",
    "client_aborted",
    "timeout",
    "engine_error",
    "budget_rejected",
})

VALID_ENVIRONMENTS = frozenset({"prod", "staging", "eval", "dev"})

VALID_MODES = frozenset({
    "self_hosted_gpu",
    "serverless_api",
    "frontier_api",
    "local_workstation",
})


def compute_vision_tokens(
    width_px: int,
    height_px: int,
    tile_size_px: int = 448,
    tokens_per_tile: int = 256,
    base_thumbnail_tokens: int = 256,
    max_tiles: int = 12,
) -> int:
    """Deterministic ViT dynamic-tiling vision token equivalent estimator.

    Models standard dynamic high-resolution tiling (e.g. InternVL / Qwen-VL /
    LLaVA-NeXT style): a grid of ``tile_size_px x tile_size_px`` crops capped at
    ``max_tiles``, plus one global thumbnail tile.
    """
    if width_px <= 0 or height_px <= 0:
        raise ValueError("Image dimensions must be positive integers.")
    if tile_size_px <= 0 or tokens_per_tile <= 0 or max_tiles <= 0:
        raise ValueError("Tile parameters must be positive integers.")
    if base_thumbnail_tokens < 0:
        raise ValueError("base_thumbnail_tokens must be non-negative.")

    cols = math.ceil(width_px / tile_size_px)
    rows = math.ceil(height_px / tile_size_px)
    tiles = min(cols * rows, max_tiles)
    return base_thumbnail_tokens + tiles * tokens_per_tile


def compute_audio_tokens(
    duration_seconds: float,
    tokens_per_second: float = 25.0,
) -> int:
    """Deterministic audio-encoder token equivalent estimator.

    For example, a 25 Hz audio tokeniser (40 ms frame stride) maps 60 s of
    speech to 1,500 audio tokens.
    """
    if duration_seconds < 0:
        raise ValueError("duration_seconds must be non-negative.")
    if tokens_per_second <= 0:
        raise ValueError("tokens_per_second must be positive.")
    return int(math.ceil(duration_seconds * tokens_per_second))


@dataclass(frozen=True)
class UsageRecord:
    """Canonical immutable metering record for one inference request.

    Separates every billable and physical token class so financial chargeback
    and GPU capacity accounting never conflate cached prefix reads, hidden
    reasoning generation, speculative drafts, or multimodal token equivalents.
    """

    record_id: str
    request_id: str
    idempotency_key: str
    timestamp_utc: str
    tenant_id: str
    cost_centre: str
    business_unit: str
    workload: str
    environment: str
    model_id: str
    deployment_mode: str
    generation_profile_fp: str
    tokenizer_fp: str
    status: str

    # Input token breakdown
    prompt_tokens_total: int
    cached_prefix_tokens: int
    vision_tile_tokens: int = 0
    audio_equivalent_tokens: int = 0

    # Output token breakdown
    output_tokens_visible: int = 0
    reasoning_tokens: int = 0
    speculative_draft_tokens: int = 0
    speculative_accepted_tokens: int = 0

    # Execution & resource telemetry (explicit physical units)
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    queue_wait_ms: float = 0.0
    gpu_count: int = 1
    kv_cache_gib_avg: float = 0.0
    replica_kv_pool_gib: float = 160.0
    effective_batch_concurrency: float = 1.0

    # Optional hash-chain link for tamper-evident append-only audit logs
    prev_hash: str = ""

    def __post_init__(self) -> None:
        if not self.record_id or not self.request_id or not self.idempotency_key:
            raise ValueError("record_id, request_id, and idempotency_key are required.")
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {self.status!r}")
        if self.environment not in VALID_ENVIRONMENTS:
            raise ValueError(f"Invalid environment: {self.environment!r}")
        if self.deployment_mode not in VALID_MODES:
            raise ValueError(f"Invalid deployment_mode: {self.deployment_mode!r}")

        int_fields = (
            self.prompt_tokens_total,
            self.cached_prefix_tokens,
            self.vision_tile_tokens,
            self.audio_equivalent_tokens,
            self.output_tokens_visible,
            self.reasoning_tokens,
            self.speculative_draft_tokens,
            self.speculative_accepted_tokens,
        )
        if any(v < 0 for v in int_fields):
            raise ValueError("All token counts must be non-negative.")

        if self.cached_prefix_tokens > self.prompt_tokens_total:
            raise ValueError("cached_prefix_tokens cannot exceed prompt_tokens_total.")
        if (self.vision_tile_tokens + self.audio_equivalent_tokens) > self.prompt_tokens_total:
            raise ValueError(
                "vision_tile_tokens + audio_equivalent_tokens cannot exceed prompt_tokens_total."
            )
        if self.speculative_accepted_tokens > self.speculative_draft_tokens:
            raise ValueError(
                "speculative_accepted_tokens cannot exceed speculative_draft_tokens."
            )
        if self.prefill_ms < 0 or self.decode_ms < 0 or self.queue_wait_ms < 0:
            raise ValueError("Timings must be non-negative.")
        if self.gpu_count <= 0:
            raise ValueError("gpu_count must be positive.")
        if self.kv_cache_gib_avg < 0 or self.replica_kv_pool_gib <= 0:
            raise ValueError("KV cache sizes must be valid (avg >= 0, pool > 0).")
        if self.effective_batch_concurrency <= 0:
            raise ValueError("effective_batch_concurrency must be positive.")

    @property
    def uncached_prompt_tokens(self) -> int:
        return self.prompt_tokens_total - self.cached_prefix_tokens

    @property
    def total_output_tokens(self) -> int:
        """All target-verified output tokens (visible + hidden reasoning)."""
        return self.output_tokens_visible + self.reasoning_tokens

    @property
    def total_billable_tokens(self) -> int:
        """Gross token volume excluding unaccepted speculative drafts."""
        return self.prompt_tokens_total + self.total_output_tokens

    @property
    def speculative_rejected_tokens(self) -> int:
        return self.speculative_draft_tokens - self.speculative_accepted_tokens

    @property
    def speculative_acceptance_rate(self) -> float:
        if self.speculative_draft_tokens == 0:
            return 0.0
        return self.speculative_accepted_tokens / self.speculative_draft_tokens

    @property
    def prefix_cache_hit_ratio(self) -> float:
        if self.prompt_tokens_total == 0:
            return 0.0
        return self.cached_prefix_tokens / self.prompt_tokens_total

    @property
    def gpu_seconds_raw(self) -> float:
        """Active execution GPU-seconds across the occupied replica."""
        return self.gpu_count * (self.prefill_ms + self.decode_ms) / 1000.0

    @property
    def kv_occupancy_share(self) -> float:
        """Fraction of the replica's usable KV HBM pool held by this request."""
        return min(1.0, self.kv_cache_gib_avg / self.replica_kv_pool_gib)

    @property
    def kv_weighted_gpu_seconds(self) -> float:
        """Dominant-resource GPU-seconds accounting for KV-cache crowding.

        Prefill is compute-bound (takes full replica during prefill_ms, or
        shared under chunked prefill). During decode, a sequence shares the
        replica with concurrent sequences, so its true GPU share is the
        dominant bottleneck: ``max(kv_occupancy_share, 1 / batch_concurrency)``.
        """
        prefill_gpu_s = self.gpu_count * (self.prefill_ms / 1000.0)
        slot_share = 1.0 / self.effective_batch_concurrency
        dominant_decode_share = max(self.kv_occupancy_share, slot_share)
        decode_gpu_s = self.gpu_count * (self.decode_ms / 1000.0) * dominant_decode_share
        return prefill_gpu_s + decode_gpu_s

    def canonical_payload(self) -> str:
        """Deterministic canonical JSON string for hashing and archival."""
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def record_hash(self) -> str:
        """SHA-256 digest of the canonical record payload."""
        return hashlib.sha256(self.canonical_payload().encode("utf-8")).hexdigest()


def verify_hash_chain(records: Sequence[UsageRecord]) -> tuple[bool, list[str]]:
    """Verify append-only hash-chain integrity across an ordered ledger slice."""
    errors: list[str] = []
    expected_prev = ""
    seen_idempotency: set[str] = set()
    for idx, rec in enumerate(records):
        if rec.prev_hash != expected_prev:
            errors.append(
                f"Index {idx} ({rec.record_id}): prev_hash mismatch "
                f"(expected {expected_prev[:12]!r}, got {rec.prev_hash[:12]!r})"
            )
        if rec.idempotency_key in seen_idempotency:
            errors.append(
                f"Index {idx} ({rec.record_id}): duplicate idempotency_key {rec.idempotency_key!r}"
            )
        seen_idempotency.add(rec.idempotency_key)
        expected_prev = rec.record_hash
    return (len(errors) == 0, errors)


@dataclass(frozen=True)
class GatewayObservation:
    """Usage record as seen at the AI Gateway edge (e.g. LiteLLM / Envoy)."""

    request_id: str
    tenant_id: str
    workload: str
    status: str
    prompt_tokens_reported: int
    cached_tokens_reported: int
    visible_output_tokens_reported: int
    reasoning_tokens_reported: int
    streamed: bool
    image_dimensions: tuple[tuple[int, int], ...] = ()
    audio_seconds: float = 0.0
    reported_usage_chunk_received: bool = True


@dataclass(frozen=True)
class EngineAccountingEvent:
    """Ground-truth accounting emitted directly by the inference engine."""

    request_id: str
    status: str
    prompt_tokens_actual: int
    cached_prefix_tokens_actual: int
    vision_tile_tokens_actual: int
    audio_equivalent_tokens_actual: int
    visible_output_tokens_actual: int
    reasoning_tokens_actual: int
    speculative_draft_tokens: int
    speculative_accepted_tokens: int
    prefill_ms: float
    decode_ms: float
    gpu_count: int
    kv_cache_gib_avg: float
    replica_kv_pool_gib: float = 160.0
    effective_batch_concurrency: float = 1.0


@dataclass(frozen=True)
class ReconciliationItem:
    """Result of reconciling one gateway observation against engine truth."""

    request_id: str
    tenant_id: str
    workload: str
    discrepancy_codes: tuple[str, ...]
    gateway_total_tokens: int
    engine_billable_tokens: int
    token_delta: int
    aborted_unbilled_output_tokens: int
    untracked_reasoning_tokens: int
    prefix_cache_reporting_delta: int
    multimodal_token_delta: int
    speculative_draft_tokens: int
    speculative_rejected_tokens: int
    authoritative_prompt_tokens: int
    authoritative_cached_tokens: int
    authoritative_output_tokens: int
    gpu_seconds_raw: float
    kv_weighted_gpu_seconds: float


@dataclass(frozen=True)
class ReconciliationSummary:
    """Batch-level reconciliation audit summary."""

    total_requests: int
    exact_match_count: int
    discrepancy_count: int
    exact_match_rate: float
    orphan_gateway_count: int
    orphan_engine_count: int
    gateway_total_tokens: int
    engine_total_billable_tokens: int
    net_token_delta: int
    abs_token_variance_pct: float
    aborted_stream_leak_tokens: int
    untracked_reasoning_tokens: int
    prefix_cache_delta_tokens: int
    multimodal_delta_tokens: int
    speculative_draft_tokens_total: int
    speculative_rejected_tokens_total: int
    discrepancy_breakdown: Mapping[str, int]
    items: tuple[ReconciliationItem, ...] = field(repr=False)


def reconcile_request(
    gw: GatewayObservation,
    eng: EngineAccountingEvent,
    *,
    tile_size_px: int = 448,
    tokens_per_tile: int = 256,
    audio_tokens_per_sec: float = 25.0,
) -> ReconciliationItem:
    """Reconcile a single Gateway observation against Inference Engine truth.

    Engine accounting is authoritative for physical GPU compute, prefix-cache
    hits, hidden reasoning tokens, multimodal token expansion, and tokens
    generated before a client aborted an SSE stream. Speculative draft tokens
    are tracked for efficiency diagnostics but excluded from tenant token bills.
    """
    if gw.request_id != eng.request_id:
        raise ValueError(f"Mismatched request_id: {gw.request_id} vs {eng.request_id}")

    codes: list[str] = []

    gw_total = (
        gw.prompt_tokens_reported
        + gw.visible_output_tokens_reported
        + gw.reasoning_tokens_reported
    )
    eng_billable = (
        eng.prompt_tokens_actual
        + eng.visible_output_tokens_actual
        + eng.reasoning_tokens_actual
    )

    # 1. Client-aborted stream missing final usage chunk
    aborted_leak = 0
    if gw.status == "client_aborted" or eng.status == "client_aborted":
        gw_out = gw.visible_output_tokens_reported + gw.reasoning_tokens_reported
        eng_out = eng.visible_output_tokens_actual + eng.reasoning_tokens_actual
        aborted_leak = max(0, eng_out - gw_out)
        if not gw.reported_usage_chunk_received or aborted_leak > 0:
            codes.append("client_aborted_missing_usage")

    # 2. Hidden reasoning tokens omitted or under-reported at gateway
    untracked_reasoning = max(
        0, eng.reasoning_tokens_actual - gw.reasoning_tokens_reported
    )
    if untracked_reasoning > 0:
        codes.append("hidden_reasoning_omitted")

    # 3. Cached prefix mismatch (gateway missed prefix hit or over-credited)
    prefix_delta = eng.cached_prefix_tokens_actual - gw.cached_tokens_reported
    if prefix_delta != 0:
        codes.append("prefix_cache_mismatch")

    # 4. Vision / audio multimodal token-equivalent drift
    expected_vision = sum(
        compute_vision_tokens(w, h, tile_size_px=tile_size_px, tokens_per_tile=tokens_per_tile)
        for (w, h) in gw.image_dimensions
    )
    expected_audio = (
        compute_audio_tokens(gw.audio_seconds, tokens_per_second=audio_tokens_per_sec)
        if gw.audio_seconds > 0
        else 0
    )
    mm_expected = expected_vision + expected_audio
    mm_actual = eng.vision_tile_tokens_actual + eng.audio_equivalent_tokens_actual
    mm_delta = mm_actual - mm_expected
    if mm_delta != 0 or (mm_actual > 0 and gw.prompt_tokens_reported < eng.prompt_tokens_actual):
        codes.append("multimodal_token_expansion_drift")

    # 5. Speculative draft tokens present (verify gateway did not mistakenly bill drafts)
    spec_rejected = eng.speculative_draft_tokens - eng.speculative_accepted_tokens
    if eng.speculative_draft_tokens > 0:
        if gw.visible_output_tokens_reported > eng.visible_output_tokens_actual:
            codes.append("speculative_draft_overbilled")
        else:
            codes.append("speculative_draft_excluded_ok")

    # 6. General prompt token mismatch not solely explained by missing abort usage
    if (
        gw.prompt_tokens_reported != eng.prompt_tokens_actual
        and "client_aborted_missing_usage" not in codes
        and "multimodal_token_expansion_drift" not in codes
    ):
        codes.append("prompt_token_mismatch")

    # Compute GPU-seconds and KV-weighted GPU-seconds
    gpu_s_raw = eng.gpu_count * (eng.prefill_ms + eng.decode_ms) / 1000.0
    kv_share = min(1.0, eng.kv_cache_gib_avg / eng.replica_kv_pool_gib)
    slot_share = 1.0 / eng.effective_batch_concurrency
    kv_weighted_gpu_s = (
        eng.gpu_count * (eng.prefill_ms / 1000.0)
        + eng.gpu_count * (eng.decode_ms / 1000.0) * max(kv_share, slot_share)
    )

    return ReconciliationItem(
        request_id=gw.request_id,
        tenant_id=gw.tenant_id,
        workload=gw.workload,
        discrepancy_codes=tuple(codes),
        gateway_total_tokens=gw_total,
        engine_billable_tokens=eng_billable,
        token_delta=eng_billable - gw_total,
        aborted_unbilled_output_tokens=aborted_leak,
        untracked_reasoning_tokens=untracked_reasoning,
        prefix_cache_reporting_delta=prefix_delta,
        multimodal_token_delta=mm_delta,
        speculative_draft_tokens=eng.speculative_draft_tokens,
        speculative_rejected_tokens=spec_rejected,
        authoritative_prompt_tokens=eng.prompt_tokens_actual,
        authoritative_cached_tokens=eng.cached_prefix_tokens_actual,
        authoritative_output_tokens=eng.visible_output_tokens_actual + eng.reasoning_tokens_actual,
        gpu_seconds_raw=gpu_s_raw,
        kv_weighted_gpu_seconds=kv_weighted_gpu_s,
    )


def reconcile_batch(
    gateway_records: Iterable[GatewayObservation],
    engine_events: Iterable[EngineAccountingEvent],
) -> ReconciliationSummary:
    """Reconcile full Gateway and Inference Engine streams by request_id."""
    gw_map = {g.request_id: g for g in gateway_records}
    eng_map = {e.request_id: e for e in engine_events}

    common_ids = sorted(set(gw_map.keys()) & set(eng_map.keys()))
    orphan_gw = len(set(gw_map.keys()) - set(eng_map.keys()))
    orphan_eng = len(set(eng_map.keys()) - set(gw_map.keys()))

    items: list[ReconciliationItem] = []
    breakdown: dict[str, int] = {}

    for rid in common_ids:
        item = reconcile_request(gw_map[rid], eng_map[rid])
        items.append(item)
        for code in item.discrepancy_codes:
            breakdown[code] = breakdown.get(code, 0) + 1

    def _has_real_discrepancy(it: ReconciliationItem) -> bool:
        non_benign = [c for c in it.discrepancy_codes if c != "speculative_draft_excluded_ok"]
        return len(non_benign) > 0 or it.token_delta != 0

    disc_count = sum(1 for it in items if _has_real_discrepancy(it))
    exact_count = len(items) - disc_count
    gw_tokens = sum(it.gateway_total_tokens for it in items)
    eng_tokens = sum(it.engine_billable_tokens for it in items)
    abs_delta = sum(abs(it.token_delta) for it in items)
    variance_pct = (100.0 * abs_delta / eng_tokens) if eng_tokens > 0 else 0.0

    return ReconciliationSummary(
        total_requests=len(items),
        exact_match_count=exact_count,
        discrepancy_count=disc_count,
        exact_match_rate=(exact_count / len(items)) if items else 1.0,
        orphan_gateway_count=orphan_gw,
        orphan_engine_count=orphan_eng,
        gateway_total_tokens=gw_tokens,
        engine_total_billable_tokens=eng_tokens,
        net_token_delta=eng_tokens - gw_tokens,
        abs_token_variance_pct=variance_pct,
        aborted_stream_leak_tokens=sum(it.aborted_unbilled_output_tokens for it in items),
        untracked_reasoning_tokens=sum(it.untracked_reasoning_tokens for it in items),
        prefix_cache_delta_tokens=sum(abs(it.prefix_cache_reporting_delta) for it in items),
        multimodal_delta_tokens=sum(abs(it.multimodal_token_delta) for it in items),
        speculative_draft_tokens_total=sum(it.speculative_draft_tokens for it in items),
        speculative_rejected_tokens_total=sum(it.speculative_rejected_tokens for it in items),
        discrepancy_breakdown=breakdown,
        items=tuple(items),
    )
