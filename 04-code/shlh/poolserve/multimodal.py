"""Multimodal serving models: VLM vision-encoder bursts, image caching, and ASR queues.

Quantifies:
  1. Dynamic-resolution ViT patch count, merged visual token count, ViT prefill burst
     latency, and content-addressed image-embedding cache savings + RAM/VRAM footprint.
  2. Batched Whisper-class ASR transcription queues with VAD silence removal, real-time
     factor (RTF), monthly GPU-hours, and TCO vs commercial transcription APIs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shlh.poolserve.embeddings import (
    BYTES_PER_GB,
    BYTES_PER_MB,
    BYTES_PER_MIB,
    HardwareProfile,
)


@dataclass(frozen=True)
class VisionEncoderSpec:
    """Specification for a Vision Transformer (ViT) front-end attached to a VLM."""

    name: str
    vit_params_millions: float
    vit_layers: int
    vit_hidden_dim: int
    patch_size: int  # e.g., 14 px
    tile_size: int  # e.g., 448 px
    spatial_merge_factor: int  # e.g., 2 (2x2 pixel-shuffle -> 4x visual token reduction)
    llm_hidden_dim: int  # Post-projector embedding dimension entering the LLM
    max_tiles: int = 12
    include_thumbnail_tile: bool = True
    precision_bytes: float = 2.0  # BF16


@dataclass(frozen=True)
class VisionRequestCost:
    """Compute, visual-token, and image-cache breakdown for one multimodal document."""

    image_width: int
    image_height: int
    num_tiles: int
    raw_patches_total: int
    merged_visual_tokens: int
    vit_flops: float
    vit_latency_ms: float
    projector_embedding_mb: float
    projector_embedding_mib: float
    llm_prefill_ms_added: float
    total_cold_vision_ms: float
    total_warm_cache_ms: float
    cache_saving_ms: float


@dataclass(frozen=True)
class ImageCacheSizing:
    """Capacity and hit-rate economics for a content-addressed image embedding cache."""

    embedding_mib_per_page: float
    cache_budget_gib: float
    cached_pages_capacity: int
    monthly_requests: int
    effective_hit_rate: float
    vit_ms_saved_per_month: float
    vit_gpu_hours_saved_per_month: float
    mean_vision_ms_no_cache: float
    mean_vision_ms_with_cache: float


@dataclass(frozen=True)
class AsrModelSpec:
    """Specification for a Whisper-class encoder-decoder ASR model."""

    name: str
    encoder_params_millions: float
    decoder_params_millions: float
    encoder_layers: int
    decoder_layers: int
    hidden_dim: int
    vocab_size: int = 51866
    chunk_seconds: float = 30.0
    encoder_frames_per_chunk: int = 1500  # 30 s @ 50 Hz mel encoder frames
    mean_tokens_per_chunk: int = 90  # ~180 tokens per 30 s speech chunk including timestamps
    beam_width: int = 5
    precision_bytes: float = 2.0


@dataclass(frozen=True)
class AsrBatchAnalysis:
    """Throughput, RTF, GPU-hour, and monthly cost analysis for batched ASR."""

    model_name: str
    hardware_name: str
    monthly_audio_hours: float
    vad_silence_fraction: float
    speech_audio_hours: float
    batch_chunks: int
    chunk_batch_latency_ms: float
    real_time_factor: float  # Processing seconds per 1 second of raw audio (lower is faster)
    speed_multiplier_x_realtime: float  # 1 / RTF
    monthly_gpu_hours_needed: float
    peak_burst_gpus_needed: float
    self_hosted_monthly_usd: float
    commercial_api_monthly_usd: float
    monthly_savings_usd: float


def vision_encoder_catalogue() -> dict[str, VisionEncoderSpec]:
    """Return representative VLM vision-encoder front-ends."""
    return {
        "siglip_400m_tile448": VisionEncoderSpec(
            name="SigLIP-SO400M-class dynamic-tile ViT (448px tiles, 2x2 merge)",
            vit_params_millions=428.0,
            vit_layers=27,
            vit_hidden_dim=1152,
            patch_size=14,
            tile_size=448,
            spatial_merge_factor=2,
            llm_hidden_dim=5120,
            max_tiles=12,
            include_thumbnail_tile=True,
            precision_bytes=2.0,
        ),
        "qwen_vit_675m_native": VisionEncoderSpec(
            name="Native-resolution ViT-675M (14px patch, 2x2 merge)",
            vit_params_millions=675.0,
            vit_layers=32,
            vit_hidden_dim=1280,
            patch_size=14,
            tile_size=448,
            spatial_merge_factor=2,
            llm_hidden_dim=5120,
            max_tiles=12,
            include_thumbnail_tile=False,
            precision_bytes=2.0,
        ),
    }


def asr_model_catalogue() -> dict[str, AsrModelSpec]:
    """Return representative OSI-licensed ASR models."""
    return {
        "whisper_large_v3_turbo": AsrModelSpec(
            name="Whisper-large-v3-turbo (809M, 32-enc / 4-dec, beam=5, BF16)",
            encoder_params_millions=637.0,
            decoder_params_millions=172.0,
            encoder_layers=32,
            decoder_layers=4,
            hidden_dim=1280,
            beam_width=5,
            precision_bytes=2.0,
        ),
        "whisper_large_v3": AsrModelSpec(
            name="Whisper-large-v3 (1.55B, 32-enc / 32-dec, beam=5, BF16)",
            encoder_params_millions=637.0,
            decoder_params_millions=913.0,
            encoder_layers=32,
            decoder_layers=32,
            hidden_dim=1280,
            beam_width=5,
            precision_bytes=2.0,
        ),
    }


def vision_request_cost(
    spec: VisionEncoderSpec,
    hw: HardwareProfile,
    image_width: int,
    image_height: int,
    llm_active_params_billions: float = 31.0,
    llm_prefill_hw: HardwareProfile | None = None,
) -> VisionRequestCost:
    """Compute ViT patch count, merged visual tokens, ViT burst latency, and cache size."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be strictly positive")
    if spec.tile_size % spec.patch_size != 0:
        raise ValueError("tile_size must be evenly divisible by patch_size")
    patches_side = spec.tile_size // spec.patch_size
    if patches_side % spec.spatial_merge_factor != 0:
        raise ValueError("patches per tile side must be divisible by spatial_merge_factor")

    grid_w = max(1, math.ceil(image_width / spec.tile_size))
    grid_h = max(1, math.ceil(image_height / spec.tile_size))
    raw_tiles = min(spec.max_tiles, grid_w * grid_h)
    num_tiles = raw_tiles + (1 if (spec.include_thumbnail_tile and raw_tiles > 1) else 0)

    patches_per_tile = patches_side * patches_side
    raw_patches_total = num_tiles * patches_per_tile
    merged_tokens_per_tile = (patches_side // spec.spatial_merge_factor) ** 2
    merged_visual_tokens = num_tiles * merged_tokens_per_tile

    linear_flops = 2.0 * (spec.vit_params_millions * 1e6) * float(raw_patches_total)
    attn_flops = (
        4.0
        * spec.vit_layers
        * spec.vit_hidden_dim
        * float(num_tiles)
        * float(patches_per_tile**2)
    )
    vit_flops = linear_flops + attn_flops

    weight_bytes = spec.vit_params_millions * 1e6 * spec.precision_bytes
    act_bytes = 4.0 * spec.vit_layers * spec.vit_hidden_dim * float(raw_patches_total) * 2.0
    bytes_moved = weight_bytes + act_bytes

    compute_ms = (vit_flops / (hw.effective_tflops_bf16 * 1e12)) * 1_000.0
    memory_ms = (bytes_moved / (hw.effective_bw_gb_s * BYTES_PER_GB)) * 1_000.0
    vit_latency_ms = hw.kernel_overhead_ms + max(compute_ms, memory_ms)

    emb_bytes = float(merged_visual_tokens * spec.llm_hidden_dim) * spec.precision_bytes
    emb_mb = emb_bytes / BYTES_PER_MB
    emb_mib = emb_bytes / BYTES_PER_MIB

    prefill_hw = llm_prefill_hw if llm_prefill_hw is not None else hw
    llm_prefill_flops = 2.0 * (llm_active_params_billions * 1e9) * float(merged_visual_tokens)
    llm_prefill_ms = (llm_prefill_flops / (prefill_hw.effective_tflops_bf16 * 1e12)) * 1_000.0

    # Cache hit bypasses ViT compute; pays 0.40 ms hash lookup + PCIe Gen4 H2D transfer (~24 GB/s)
    cache_lookup_ms = 0.40 + (emb_bytes / (24.0 * BYTES_PER_GB)) * 1_000.0
    total_cold = vit_latency_ms + llm_prefill_ms
    total_warm = cache_lookup_ms + llm_prefill_ms

    return VisionRequestCost(
        image_width=image_width,
        image_height=image_height,
        num_tiles=num_tiles,
        raw_patches_total=raw_patches_total,
        merged_visual_tokens=merged_visual_tokens,
        vit_flops=vit_flops,
        vit_latency_ms=vit_latency_ms,
        projector_embedding_mb=emb_mb,
        projector_embedding_mib=emb_mib,
        llm_prefill_ms_added=llm_prefill_ms,
        total_cold_vision_ms=total_cold,
        total_warm_cache_ms=total_warm,
        cache_saving_ms=max(0.0, total_cold - total_warm),
    )


def size_image_embedding_cache(
    vision_cost: VisionRequestCost,
    cache_budget_gib: float,
    monthly_requests: int,
    retry_rate: float = 0.06,
    multi_turn_repeat_rate: float = 0.25,
) -> ImageCacheSizing:
    """Size a content-addressed SHA-256 image embedding cache and compute monthly savings."""
    if cache_budget_gib <= 0 or monthly_requests <= 0:
        raise ValueError("cache_budget_gib and monthly_requests must be positive")
    if not (0.0 <= retry_rate < 1.0) or not (0.0 <= multi_turn_repeat_rate < 1.0):
        raise ValueError("retry_rate and multi_turn_repeat_rate must be in [0, 1)")

    budget_mib = cache_budget_gib * 1024.0
    capacity_pages = int(budget_mib // vision_cost.projector_embedding_mib)
    effective_hit = 1.0 - (1.0 - retry_rate) * (1.0 - multi_turn_repeat_rate)

    mean_no_cache = vision_cost.total_cold_vision_ms
    mean_with_cache = (
        (1.0 - effective_hit) * vision_cost.total_cold_vision_ms
        + effective_hit * vision_cost.total_warm_cache_ms
    )
    saved_ms_month = float(monthly_requests) * effective_hit * vision_cost.cache_saving_ms
    saved_gpu_hours = saved_ms_month / 3_600_000.0

    return ImageCacheSizing(
        embedding_mib_per_page=vision_cost.projector_embedding_mib,
        cache_budget_gib=cache_budget_gib,
        cached_pages_capacity=capacity_pages,
        monthly_requests=monthly_requests,
        effective_hit_rate=effective_hit,
        vit_ms_saved_per_month=saved_ms_month,
        vit_gpu_hours_saved_per_month=saved_gpu_hours,
        mean_vision_ms_no_cache=mean_no_cache,
        mean_vision_ms_with_cache=mean_with_cache,
    )


def analyze_asr_batch_queue(
    model: AsrModelSpec,
    hw: HardwareProfile,
    monthly_audio_hours: float,
    batch_chunks: int = 32,
    vad_silence_fraction: float = 0.18,
    commercial_usd_per_min: float = 0.006,
    peak_to_mean_ratio: float = 3.5,
    dedicated_pool_gpus: int = 1,
) -> AsrBatchAnalysis:
    """Model batched Whisper-class ASR throughput, RTF, GPU-hours, and monthly TCO.

    Accounts for:
      - Audio encoder linear projections + full bidirectional self-attention over
        1,500 Mel frames per 30-second chunk.
      - Autoregressive beam-search decoder (effective batch B * beam_width) reading
        decoder weights, lm_head vocabulary projection, and per-chunk cross-attention
        KV cache (2 * L_dec * 1,500 * d * b_w bytes per chunk) on every decode step.
      - Host-side VAD + Mel-spectrogram extraction amortised across the batch.
    """
    if monthly_audio_hours <= 0 or batch_chunks <= 0:
        raise ValueError("monthly_audio_hours and batch_chunks must be strictly positive")
    if not (0.0 <= vad_silence_fraction < 0.9):
        raise ValueError("vad_silence_fraction must be in [0, 0.9)")

    speech_hours = monthly_audio_hours * (1.0 - vad_silence_fraction)

    # 1. Encoder pass: linear projections + full self-attention over 1,500 frames per chunk
    enc_linear_flops = (
        2.0
        * (model.encoder_params_millions * 1e6)
        * float(batch_chunks * model.encoder_frames_per_chunk)
    )
    enc_attn_flops = (
        4.0
        * model.encoder_layers
        * model.hidden_dim
        * float(batch_chunks)
        * float(model.encoder_frames_per_chunk**2)
    )
    enc_flops = enc_linear_flops + enc_attn_flops
    enc_weight_bytes = model.encoder_params_millions * 1e6 * model.precision_bytes
    enc_compute_ms = (enc_flops / (hw.effective_tflops_bf16 * 1e12)) * 1_000.0
    enc_mem_ms = (enc_weight_bytes / (hw.effective_bw_gb_s * BYTES_PER_GB)) * 1_000.0
    enc_ms = hw.kernel_overhead_ms + max(enc_compute_ms, enc_mem_ms)

    # 2. Decoder autoregressive pass with beam search (B_eff = batch_chunks * beam_width)
    eff_dec_batch = float(batch_chunks * model.beam_width)
    dec_weight_bytes = model.decoder_params_millions * 1e6 * model.precision_bytes
    # Cross-attention KV cache read per step: 2 * L_dec * frames * d * b_w * batch_chunks
    # (shared across beams of the same chunk, plus self-attention KV across beams)
    cross_kv_bytes = (
        2.0
        * model.decoder_layers
        * model.encoder_frames_per_chunk
        * model.hidden_dim
        * model.precision_bytes
        * float(batch_chunks)
    )
    self_kv_bytes = (
        2.0
        * model.decoder_layers
        * (model.mean_tokens_per_chunk / 2.0)
        * model.hidden_dim
        * model.precision_bytes
        * eff_dec_batch
    )
    dec_step_bytes = dec_weight_bytes + cross_kv_bytes + self_kv_bytes
    dec_step_flops = (
        2.0 * (model.decoder_params_millions * 1e6) * eff_dec_batch
        + 4.0
        * model.decoder_layers
        * model.hidden_dim
        * float(model.encoder_frames_per_chunk)
        * eff_dec_batch
    )
    dec_step_compute_ms = (dec_step_flops / (hw.effective_tflops_bf16 * 1e12)) * 1_000.0
    dec_step_mem_ms = (dec_step_bytes / (hw.effective_bw_gb_s * BYTES_PER_GB)) * 1_000.0
    dec_step_ms = 0.25 + max(dec_step_compute_ms, dec_step_mem_ms)
    dec_ms = float(model.mean_tokens_per_chunk) * dec_step_ms

    # 3. CPU VAD + Mel-spectrogram + beam-search host synchronisation overhead (~12 ms/chunk)
    pipeline_overhead_ms = 12.0 * float(batch_chunks)
    batch_latency_ms = enc_ms + dec_ms + pipeline_overhead_ms

    speech_audio_sec_per_batch = float(batch_chunks) * model.chunk_seconds
    raw_audio_sec_per_batch = speech_audio_sec_per_batch / (1.0 - vad_silence_fraction)

    rtf = (batch_latency_ms / 1_000.0) / raw_audio_sec_per_batch
    speed_x = 1.0 / rtf
    monthly_gpu_hours = monthly_audio_hours * rtf

    # 21 workdays * 8 business hours = 168 business hours/month
    mean_business_gpu_util = monthly_gpu_hours / 168.0
    peak_gpus = mean_business_gpu_util * peak_to_mean_ratio

    commercial_usd = monthly_audio_hours * 60.0 * commercial_usd_per_min
    self_hosted_usd = float(dedicated_pool_gpus) * hw.monthly_cost_usd
    savings_usd = commercial_usd - self_hosted_usd

    return AsrBatchAnalysis(
        model_name=model.name,
        hardware_name=hw.name,
        monthly_audio_hours=monthly_audio_hours,
        vad_silence_fraction=vad_silence_fraction,
        speech_audio_hours=speech_hours,
        batch_chunks=batch_chunks,
        chunk_batch_latency_ms=batch_latency_ms,
        real_time_factor=rtf,
        speed_multiplier_x_realtime=speed_x,
        monthly_gpu_hours_needed=monthly_gpu_hours,
        peak_burst_gpus_needed=peak_gpus,
        self_hosted_monthly_usd=self_hosted_usd,
        commercial_api_monthly_usd=commercial_usd,
        monthly_savings_usd=savings_usd,
    )
