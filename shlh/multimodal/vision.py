"""Vision-Language Model (VLM) image preprocessing, dynamic tiling, ViT patch
tokenisation arithmetic, and prefill / KV-cache memory calculators.

Unit conventions:
- Decimal gigabytes (GB) = 10^9 bytes; binary gibibytes (GiB) = 2^30 bytes.
- Decimal megabytes (MB) = 10^6 bytes; binary mebibytes (MiB) = 2^20 bytes.
- FLOPs are floating-point operations (1 multiply-accumulate = 2 FLOPs).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

BYTES_PER_MB = 1_000_000
BYTES_PER_GB = 1_000_000_000
BYTES_PER_MIB = 1_048_576
BYTES_PER_GIB = 1_073_741_824

# ISO 216 A4 physical dimensions in inches (210 mm x 297 mm)
A4_WIDTH_INCHES = 210.0 / 25.4
A4_HEIGHT_INCHES = 297.0 / 25.4


@dataclass(frozen=True)
class VisionEncoderSpec:
    """Planning specification for a Vision-Language Model (VLM)."""

    name: str
    patch_size: int  # P: square patch side in pixels (e.g. 14 or 16)
    spatial_merge: int  # r: spatial pooling / pixel-shuffle factor per axis (e.g. 2 -> 4 patches/token)
    tile_size: int  # square tile side in pixels for dynamic tiling (e.g. 448 or 336)
    max_tiles: int  # T_max: upper bound on high-res grid tiles (excluding optional thumbnail)
    include_thumbnail: bool  # whether a global overview tile is prepended
    overhead_tokens_per_tile: int  # separator / newline markers per tile
    # Vision Transformer (ViT) encoder geometry
    vit_layers: int
    vit_hidden: int
    vit_mlp_ratio: float
    vit_weights_gb: float
    # LLM decoder geometry
    total_params_b: float
    active_params_b: float
    llm_layers: int
    global_layers: int
    sliding_window: int  # 0 when all layers are global
    d_model: int
    kv_heads: int
    head_dim: int
    weights_gb: float  # quantised LLM + ViT weights in decimal GB
    kv_bytes_per_elem: int = 2  # 2 for BF16/FP16, 1 for FP8

    @property
    def sliding_layers(self) -> int:
        return self.llm_layers - self.global_layers


@dataclass(frozen=True)
class HardwareProfile:
    """Planning compute and memory profile for an inference target."""

    name: str
    achieved_prefill_tflops: float  # sustained achieved TFLOP/s (e.g. 50% of peak)
    memory_bandwidth_gb_s: float  # sustained decimal GB/s
    usable_vram_gb: float  # available memory after OS/runtime reserve (decimal GB)
    hourly_cost_usd: float  # planning hourly cost (0.0 for owned laptop/on-prem amortised separately)


@dataclass(frozen=True)
class TilingResult:
    """Exact patch and visual-token count for one image under a given strategy."""

    strategy: str  # "native" | "fixed_resize" | "dynamic_tiling"
    input_width: int
    input_height: int
    processed_width: int
    processed_height: int
    grid_cols: int
    grid_rows: int
    highres_tiles: int
    total_tiles: int
    patches_per_tile: int
    total_patches: int
    visual_tokens_raw: float
    visual_tokens: int
    marker_tokens: int
    total_image_tokens: int
    effective_dpi_scale: float  # fraction of original linear resolution preserved


@dataclass(frozen=True)
class VLMPrefillProfile:
    """End-to-end prefill compute, latency, KV memory, and concurrency profile."""

    model_name: str
    hardware_name: str
    strategy: str
    dpi: int
    pages: int
    tiling: TilingResult
    text_prompt_tokens: int
    total_prefill_tokens: int
    vit_gflops: float
    llm_linear_gflops: float
    llm_attention_gflops: float
    total_prefill_gflops: float
    vit_time_ms: float
    llm_prefill_time_ms: float
    total_prefill_time_ms: float
    kv_cache_bytes: int
    kv_cache_mb: float
    kv_cache_mib: float
    kv_cache_gb: float
    kv_cache_gib: float
    headroom_after_weights_gb: float
    max_concurrent_requests: int
    fits_memory: bool


def a4_pixels_at_dpi(dpi: int) -> Tuple[int, int]:
    """Return (width_px, height_px) for an ISO A4 portrait page at given DPI."""
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    width = int(round(A4_WIDTH_INCHES * dpi))
    height = int(round(A4_HEIGHT_INCHES * dpi))
    return width, height


def compute_visual_tokens_native(
    width: int,
    height: int,
    patch_size: int,
    spatial_merge: int,
    overhead_tokens: int = 2,
) -> TilingResult:
    """Compute exact visual tokens for a native-resolution ViT without tiling.

    Formula:
        n_h = ceil(H / P),  n_w = ceil(W / P)
        N_vis_raw = (n_h * n_w) / r^2
        With r-aligned spatial pooling:
        n_h_pad = r * ceil(n_h / r),  n_w_pad = r * ceil(n_w / r)
        N_vis = (n_h_pad // r) * (n_w_pad // r)
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if patch_size <= 0 or spatial_merge <= 0:
        raise ValueError("patch_size and spatial_merge must be positive")

    n_w = math.ceil(width / patch_size)
    n_h = math.ceil(height / patch_size)
    n_w_pad = spatial_merge * math.ceil(n_w / spatial_merge)
    n_h_pad = spatial_merge * math.ceil(n_h / spatial_merge)

    raw_tokens = (n_w * n_h) / (spatial_merge**2)
    vis_tokens = (n_w_pad // spatial_merge) * (n_h_pad // spatial_merge)
    total_patches = n_w_pad * n_h_pad

    return TilingResult(
        strategy="native",
        input_width=width,
        input_height=height,
        processed_width=n_w_pad * patch_size,
        processed_height=n_h_pad * patch_size,
        grid_cols=1,
        grid_rows=1,
        highres_tiles=1,
        total_tiles=1,
        patches_per_tile=total_patches,
        total_patches=total_patches,
        visual_tokens_raw=round(raw_tokens, 4),
        visual_tokens=vis_tokens,
        marker_tokens=overhead_tokens,
        total_image_tokens=vis_tokens + overhead_tokens,
        effective_dpi_scale=1.0,
    )


def _select_best_tile_grid(
    width: int,
    height: int,
    tile_size: int,
    max_tiles: int,
) -> Tuple[int, int]:
    """Select an aspect-ratio-preserving (cols, rows) grid with 1 <= cols*rows <= max_tiles.

    Follows the standard AnyRes / InternVL dynamic-tiling criterion:
    1. Enumerate valid (c, r) pairs with 1 <= c * r <= max_tiles.
    2. Prefer grids that closely match the image aspect ratio W/H.
    3. Break ties by choosing the grid whose canvas area is closest to (without
       excessively upscaling beyond) the source image area.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if tile_size <= 0 or max_tiles <= 0:
        raise ValueError("tile_size and max_tiles must be positive")

    src_aspect = width / height
    src_area = width * height

    best_grid = (1, 1)
    best_score = float("inf")

    for rows in range(1, max_tiles + 1):
        for cols in range(1, max_tiles // rows + 1):
            grid_aspect = cols / rows
            # Symmetric log-aspect distortion
            aspect_err = abs(math.log(grid_aspect / src_aspect))
            canvas_w = cols * tile_size
            canvas_h = rows * tile_size
            # Scale factor needed to fit image into canvas without cropping
            scale = min(canvas_w / width, canvas_h / height)
            # Penalise downscaling heavily (losing OCR legibility) and excessive upscaling modestly
            if scale < 1.0:
                res_penalty = 1.4 * (1.0 - scale)
            else:
                res_penalty = 0.25 * (scale - 1.0)
            # Mildly penalise wasted whitespace area
            fitted_area = (width * scale) * (height * scale)
            waste_penalty = 0.15 * (1.0 - fitted_area / (canvas_w * canvas_h))
            # Avoid unnecessary upscale beyond source area when a smaller grid covers >=95%
            upscale_area_ratio = (canvas_w * canvas_h) / max(src_area, 1)
            area_penalty = 0.08 * max(0.0, upscale_area_ratio - 1.5)

            score = aspect_err + res_penalty + waste_penalty + area_penalty
            if score < best_score:
                best_score = score
                best_grid = (cols, rows)

    return best_grid


def compute_dynamic_tiling(
    width: int,
    height: int,
    spec: VisionEncoderSpec,
    strategy: str = "dynamic_tiling",
) -> TilingResult:
    """Calculate tile grid and exact visual tokens under fixed_resize, dynamic_tiling, or native."""
    if strategy == "native":
        return compute_visual_tokens_native(
            width=width,
            height=height,
            patch_size=spec.patch_size,
            spatial_merge=spec.spatial_merge,
            overhead_tokens=spec.overhead_tokens_per_tile,
        )

    patches_per_side = math.ceil(spec.tile_size / spec.patch_size)
    patches_per_side_pad = spec.spatial_merge * math.ceil(patches_per_side / spec.spatial_merge)
    patches_per_tile = patches_per_side_pad * patches_per_side_pad
    tokens_per_tile = (patches_per_side_pad // spec.spatial_merge) ** 2

    if strategy == "fixed_resize":
        cols, rows = 1, 1
        highres_tiles = 1
        total_tiles = 1
        eff_scale = min(1.0, min(spec.tile_size / width, spec.tile_size / height))
        proc_w, proc_h = spec.tile_size, spec.tile_size
    elif strategy == "dynamic_tiling":
        cols, rows = _select_best_tile_grid(width, height, spec.tile_size, spec.max_tiles)
        highres_tiles = cols * rows
        use_thumb = spec.include_thumbnail and highres_tiles > 1
        total_tiles = highres_tiles + (1 if use_thumb else 0)
        proc_w, proc_h = cols * spec.tile_size, rows * spec.tile_size
        eff_scale = min(1.0, min(proc_w / width, proc_h / height))
    else:
        raise ValueError(f"Unknown tiling strategy: {strategy}")

    total_patches = total_tiles * patches_per_tile
    vis_tokens = total_tiles * tokens_per_tile
    marker_tokens = total_tiles * spec.overhead_tokens_per_tile

    return TilingResult(
        strategy=strategy,
        input_width=width,
        input_height=height,
        processed_width=proc_w,
        processed_height=proc_h,
        grid_cols=cols,
        grid_rows=rows,
        highres_tiles=highres_tiles,
        total_tiles=total_tiles,
        patches_per_tile=patches_per_tile,
        total_patches=total_patches,
        visual_tokens_raw=float(vis_tokens),
        visual_tokens=vis_tokens,
        marker_tokens=marker_tokens,
        total_image_tokens=vis_tokens + marker_tokens,
        effective_dpi_scale=round(eff_scale, 4),
    )


def compute_vit_gflops(spec: VisionEncoderSpec, tiling: TilingResult) -> float:
    """Compute Vision Transformer forward-pass FLOPs in GFLOPs (10^9 FLOPs).

    Per transformer layer on a tile of N_p patches with hidden dimension d:
      - QKV + Output projections: 4 * 2 * N_p * d^2 = 8 * N_p * d^2
      - Attention (QK^T + AV):    2 * 2 * N_p^2 * d = 4 * N_p^2 * d
      - FFN (2 linear layers, ratio m): 2 * 2 * m * N_p * d^2 = 4 * m * N_p * d^2
    Plus patch-embedding projection: 2 * N_p * (3 * P^2) * d.
    """
    n_p = tiling.patches_per_tile
    d = spec.vit_hidden
    patch_embed_flops = 2.0 * n_p * (3 * spec.patch_size * spec.patch_size) * d
    per_layer_flops = (
        8.0 * n_p * (d**2)
        + 4.0 * (n_p**2) * d
        + 4.0 * spec.vit_mlp_ratio * n_p * (d**2)
    )
    per_tile_flops = patch_embed_flops + spec.vit_layers * per_layer_flops
    total_flops = tiling.total_tiles * per_tile_flops
    return total_flops / 1e9


def compute_kv_cache_bytes(spec: VisionEncoderSpec, seq_len: int) -> int:
    """Compute exact KV-cache size in bytes for one sequence of length seq_len.

    Separates global full-attention layers from sliding-window layers:
        KV_bytes = 2 * kv_heads * head_dim * kv_bytes_per_elem * (
            L_global * seq_len + L_sliding * min(seq_len, W_sliding)
        )
    """
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative")
    bytes_per_layer_per_token = 2 * spec.kv_heads * spec.head_dim * spec.kv_bytes_per_elem
    global_tokens = spec.global_layers * seq_len
    if spec.sliding_layers > 0 and spec.sliding_window > 0:
        sliding_tokens = spec.sliding_layers * min(seq_len, spec.sliding_window)
    else:
        sliding_tokens = spec.sliding_layers * seq_len
    return int(bytes_per_layer_per_token * (global_tokens + sliding_tokens))


def profile_vlm_prefill(
    spec: VisionEncoderSpec,
    hw: HardwareProfile,
    dpi: int = 200,
    pages: int = 1,
    strategy: str = "dynamic_tiling",
    text_prompt_tokens: int = 320,
    output_tokens_reserved: int = 220,
) -> VLMPrefillProfile:
    """Profile visual tokenisation, ViT + LLM prefill FLOPs/latency, KV memory, and concurrency."""
    if pages <= 0:
        raise ValueError("pages must be positive")
    w, h = a4_pixels_at_dpi(dpi)
    tiling = compute_dynamic_tiling(w, h, spec, strategy=strategy)

    total_image_tokens = tiling.total_image_tokens * pages
    total_prefill_tokens = total_image_tokens + text_prompt_tokens
    total_seq_for_kv = total_prefill_tokens + output_tokens_reserved

    # 1. ViT encoder FLOPs across all pages
    vit_gflops = compute_vit_gflops(spec, tiling) * pages

    # 2. LLM prefill FLOPs: linear 2 * P_active * N + attention term
    llm_linear_gflops = 2.0 * spec.active_params_b * total_prefill_tokens
    # Attention FLOPs: 4 * d_model * N^2 per global layer; capped at sliding window for SW layers
    attn_global_flops = 4.0 * spec.global_layers * spec.d_model * (total_prefill_tokens**2)
    if spec.sliding_layers > 0 and spec.sliding_window > 0:
        eff_sw = min(total_prefill_tokens, spec.sliding_window)
        attn_sw_flops = 4.0 * spec.sliding_layers * spec.d_model * total_prefill_tokens * eff_sw
    else:
        attn_sw_flops = 4.0 * spec.sliding_layers * spec.d_model * (total_prefill_tokens**2)
    llm_attention_gflops = (attn_global_flops + attn_sw_flops) / 1e9

    total_prefill_gflops = vit_gflops + llm_linear_gflops + llm_attention_gflops

    # 3. Planning lower-bound prefill latencies (ms) at achieved TFLOP/s
    # Note: 1 TFLOP/s = 1,000 GFLOP/s -> time_ms = gflops / achieved_tflops
    vit_time_ms = vit_gflops / hw.achieved_prefill_tflops
    llm_prefill_time_ms = (llm_linear_gflops + llm_attention_gflops) / hw.achieved_prefill_tflops
    total_prefill_time_ms = vit_time_ms + llm_prefill_time_ms

    # 4. KV-cache footprint (decimal & binary) and concurrency ceiling
    kv_bytes = compute_kv_cache_bytes(spec, total_seq_for_kv)
    headroom_gb = hw.usable_vram_gb - spec.weights_gb
    if headroom_gb <= 0.0:
        fits = False
        max_conc = 0
    else:
        headroom_bytes = headroom_gb * BYTES_PER_GB
        # Add 15% activation workspace safety margin for ViT + prefill intermediates
        effective_req_bytes = kv_bytes * 1.15
        max_conc = int(headroom_bytes // effective_req_bytes) if effective_req_bytes > 0 else 0
        fits = max_conc >= 1

    return VLMPrefillProfile(
        model_name=spec.name,
        hardware_name=hw.name,
        strategy=strategy,
        dpi=dpi,
        pages=pages,
        tiling=tiling,
        text_prompt_tokens=text_prompt_tokens,
        total_prefill_tokens=total_prefill_tokens,
        vit_gflops=round(vit_gflops, 2),
        llm_linear_gflops=round(llm_linear_gflops, 2),
        llm_attention_gflops=round(llm_attention_gflops, 2),
        total_prefill_gflops=round(total_prefill_gflops, 2),
        vit_time_ms=round(vit_time_ms, 2),
        llm_prefill_time_ms=round(llm_prefill_time_ms, 2),
        total_prefill_time_ms=round(total_prefill_time_ms, 2),
        kv_cache_bytes=kv_bytes,
        kv_cache_mb=round(kv_bytes / BYTES_PER_MB, 3),
        kv_cache_mib=round(kv_bytes / BYTES_PER_MIB, 3),
        kv_cache_gb=round(kv_bytes / BYTES_PER_GB, 5),
        kv_cache_gib=round(kv_bytes / BYTES_PER_GIB, 5),
        headroom_after_weights_gb=round(headroom_gb, 3),
        max_concurrent_requests=max_conc,
        fits_memory=fits,
    )


def canonical_vlm_specs() -> Dict[str, VisionEncoderSpec]:
    """Return planning VLM specifications aligned with Chapters 5, 8, and 9."""
    return {
        "gemma4_31b_fp8": VisionEncoderSpec(
            name="Gemma 4 31B VLM (FP8)",
            patch_size=14,
            spatial_merge=2,
            tile_size=448,
            max_tiles=12,
            include_thumbnail=True,
            overhead_tokens_per_tile=2,
            vit_layers=27,
            vit_hidden=1152,
            vit_mlp_ratio=3.736,
            vit_weights_gb=0.45,
            total_params_b=30.7,
            active_params_b=30.7,
            llm_layers=60,
            global_layers=10,
            sliding_window=1024,
            d_model=5376,
            kv_heads=8,
            head_dim=256,
            weights_gb=30.7,
            kv_bytes_per_elem=2,
        ),
        "gemma4_26b_a4b_fp8": VisionEncoderSpec(
            name="Gemma 4 26B-A4B VLM (FP8)",
            patch_size=14,
            spatial_merge=2,
            tile_size=448,
            max_tiles=12,
            include_thumbnail=True,
            overhead_tokens_per_tile=2,
            vit_layers=27,
            vit_hidden=1152,
            vit_mlp_ratio=3.736,
            vit_weights_gb=0.45,
            total_params_b=26.0,
            active_params_b=4.0,
            llm_layers=42,
            global_layers=7,
            sliding_window=1024,
            d_model=4096,
            kv_heads=4,
            head_dim=256,
            weights_gb=26.4,
            kv_bytes_per_elem=2,
        ),
        "qwen3_vl_8b_int4": VisionEncoderSpec(
            name="Qwen-VL 8B-class (INT4)",
            patch_size=14,
            spatial_merge=2,
            tile_size=448,
            max_tiles=9,
            include_thumbnail=True,
            overhead_tokens_per_tile=2,
            vit_layers=24,
            vit_hidden=1024,
            vit_mlp_ratio=4.0,
            vit_weights_gb=0.40,
            total_params_b=8.2,
            active_params_b=8.2,
            llm_layers=36,
            global_layers=36,
            sliding_window=0,
            d_model=4096,
            kv_heads=8,
            head_dim=128,
            weights_gb=5.2,
            kv_bytes_per_elem=2,
        ),
        "aldermoor_osi_vlm_32b_fp8": VisionEncoderSpec(
            name="OSI Apache-2.0 32B VLM (FP8)",
            patch_size=14,
            spatial_merge=2,
            tile_size=448,
            max_tiles=12,
            include_thumbnail=True,
            overhead_tokens_per_tile=2,
            vit_layers=27,
            vit_hidden=1152,
            vit_mlp_ratio=4.0,
            vit_weights_gb=0.45,
            total_params_b=32.5,
            active_params_b=32.5,
            llm_layers=64,
            global_layers=64,
            sliding_window=0,
            d_model=5120,
            kv_heads=8,
            head_dim=128,
            weights_gb=33.0,
            kv_bytes_per_elem=2,
        ),
    }


def canonical_hardware_profiles() -> Dict[str, HardwareProfile]:
    """Return hardware planning profiles consistent with Chapters 2, 5, 8, and 9."""
    return {
        "h100_80gb": HardwareProfile(
            name="1x H100 SXM 80 GB (FP8 50% peak)",
            achieved_prefill_tflops=495.0,
            memory_bandwidth_gb_s=1675.0,  # 50% of 3,350 GB/s
            usable_vram_gb=72.0,  # 80 GB minus 8 GB CUDA/runtime reserve (matches Ch5/Ch8 41.3 GB after 30.7 GB)
            hourly_cost_usd=5.49,  # USD 4,008 / 730 h from Ch2 case ledger
        ),
        "m5_pro_48gb": HardwareProfile(
            name="MacBook Pro M5 Pro 48 GB",
            achieved_prefill_tflops=21.8,  # Ch9/Ch15 planning compute
            memory_bandwidth_gb_s=307.0,
            usable_vram_gb=35.0,  # 48 GB - 13 GB (macOS 6 + apps 6 + overhead 1 from Ch9)
            hourly_cost_usd=0.0,
        ),
        "m5_pro_24gb_nilgiri": HardwareProfile(
            name="Nilgiri MacBook Pro M5 Pro 24 GB",
            achieved_prefill_tflops=21.8,
            memory_bandwidth_gb_s=307.0,
            usable_vram_gb=12.0,  # Nilgiri Ch9 team rule: memory - 12 GB
            hourly_cost_usd=0.0,
        ),
        "deskside_128gb_nilgiri": HardwareProfile(
            name="Nilgiri Desk-Side 128 GB Unified",
            achieved_prefill_tflops=43.6,
            memory_bandwidth_gb_s=614.0,
            usable_vram_gb=96.0,  # Ch5: 75% of 128 GB
            hourly_cost_usd=0.0,
        ),
    }


def dpi_sweep_summary(
    spec_key: str = "gemma4_31b_fp8",
    hw_key: str = "h100_80gb",
    dpis: Tuple[int, ...] = (72, 100, 150, 200, 300, 600),
) -> List[Dict[str, object]]:
    """Run a DPI sweep comparing fixed_resize, dynamic_tiling, and native strategies."""
    spec = canonical_vlm_specs()[spec_key]
    hw = canonical_hardware_profiles()[hw_key]
    rows: List[Dict[str, object]] = []
    for dpi in dpis:
        for strategy in ("fixed_resize", "dynamic_tiling", "native"):
            prof = profile_vlm_prefill(spec, hw, dpi=dpi, pages=1, strategy=strategy)
            rows.append(
                {
                    "dpi": dpi,
                    "strategy": strategy,
                    "input_px": f"{prof.tiling.input_width}x{prof.tiling.input_height}",
                    "grid": f"{prof.tiling.grid_cols}x{prof.tiling.grid_rows}",
                    "total_tiles": prof.tiling.total_tiles,
                    "visual_tokens": prof.tiling.visual_tokens,
                    "total_prefill_tokens": prof.total_prefill_tokens,
                    "total_prefill_gflops": prof.total_prefill_gflops,
                    "total_prefill_time_ms": prof.total_prefill_time_ms,
                    "kv_cache_mib": prof.kv_cache_mib,
                    "max_concurrent_requests": prof.max_concurrent_requests,
                    "effective_dpi_scale": prof.tiling.effective_dpi_scale,
                }
            )
    return rows


def to_dict(obj: object) -> Dict[str, object]:
    """Serialise dataclass results cleanly."""
    return asdict(obj)  # type: ignore[arg-type]
