"""Tuned vLLM deployment generator and 24-hour diurnal goodput / TTFT / TPOT simulator.

All benchmark curves produced by this module are deterministic analytical/queueing
simulations labelled SIMULATED (Tier T0).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from shlh.cap3_cloud.sizing_parity import (
    GPUSpec,
    ModelArchitectureSpec,
    QuantisationFormat,
    WorkloadProfile,
    size_gpu_deployment,
)


@dataclass(frozen=True)
class VLLMTuningConfig:
    """Explicit production vLLM serving configuration for Reference Architectures 7 & 8."""

    model_id: str
    quant_name: str
    tp_size: int
    replicas: int
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 16_384
    enable_prefix_caching: bool = True
    block_size: int = 16
    enable_chunked_prefill: bool = True
    max_num_batched_tokens: int = 8_192
    max_num_seqs: int = 64
    kv_cache_dtype: str = "fp8"        # "auto" (BF16) or "fp8"
    guided_decoding_backend: str = "xgrammar"  # "none" or "xgrammar"
    otel_endpoint: str = "http://otel-collector.observability.svc:4317"
    prometheus_port: int = 8000


def render_vllm_command(cfg: VLLMTuningConfig) -> list[str]:
    """Render reproducible vLLM OpenAI-compatible server CLI flags."""
    cmd = [
        "vllm", "serve", cfg.model_id,
        "--tensor-parallel-size", str(cfg.tp_size),
        "--gpu-memory-utilization", f"{cfg.gpu_memory_utilization:.2f}",
        "--max-model-len", str(cfg.max_model_len),
        "--block-size", str(cfg.block_size),
        "--max-num-batched-tokens", str(cfg.max_num_batched_tokens),
        "--max-num-seqs", str(cfg.max_num_seqs),
        "--kv-cache-dtype", cfg.kv_cache_dtype,
        "--port", str(cfg.prometheus_port),
        "--otlp-traces-endpoint", cfg.otel_endpoint,
        "--disable-log-requests",
    ]
    if cfg.quant_name == "FP8":
        cmd.extend(["--quantization", "fp8"])
    elif cfg.quant_name == "AWQ-INT4":
        cmd.extend(["--quantization", "awq_marlin"])
    if cfg.enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    if cfg.enable_chunked_prefill:
        cmd.append("--enable-chunked-prefill")
    else:
        cmd.append("--no-enable-chunked-prefill")
    if cfg.guided_decoding_backend != "none":
        cmd.extend(["--guided-decoding-backend", cfg.guided_decoding_backend])
    return cmd


def render_prometheus_alert_rules(workload: WorkloadProfile, service_name: str) -> dict[str, Any]:
    """Generate Prometheus alerting rules for TTFT, TPOT, KV-cache pressure, and goodput."""
    ttft_s = workload.ttft_slo_ms / 1000.0
    tpot_s = workload.tpot_slo_ms / 1000.0
    return {
        "group": f"vllm-{service_name}-slo",
        "metrics_scraped": [
            "vllm:time_to_first_token_seconds_bucket",
            "vllm:time_per_output_token_seconds_bucket",
            "vllm:gpu_cache_usage_perc",
            "vllm:num_requests_waiting",
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total",
        ],
        "alerts": [
            {
                "name": f"{service_name}_TTFT_P95_Breach",
                "expr": (
                    f'histogram_quantile(0.95, sum(rate(vllm:time_to_first_token_seconds_bucket'
                    f'{{service="{service_name}"}}[5m])) by (le)) > {ttft_s:.3f}'
                ),
                "for": "5m",
                "severity": "page",
            },
            {
                "name": f"{service_name}_TPOT_P95_Breach",
                "expr": (
                    f'histogram_quantile(0.95, sum(rate(vllm:time_per_output_token_seconds_bucket'
                    f'{{service="{service_name}"}}[5m])) by (le)) > {tpot_s:.4f}'
                ),
                "for": "5m",
                "severity": "page",
            },
            {
                "name": f"{service_name}_KVCache_Saturation",
                "expr": f'avg(vllm:gpu_cache_usage_perc{{service="{service_name}"}}) > 0.88',
                "for": "3m",
                "severity": "warn",
            },
            {
                "name": f"{service_name}_PrefixCache_Collapse",
                "expr": (
                    f'(rate(vllm:prefix_cache_hits_total{{service="{service_name}"}}[10m]) / '
                    f'clamp_min(rate(vllm:prefix_cache_queries_total{{service="{service_name}"}}[10m]), 1)) < 0.25'
                ),
                "for": "10m",
                "severity": "warn",
            },
        ],
    }


def diurnal_load_curve(pmr: float) -> list[float]:
    """Return 24 normalised hourly multipliers with exact mean 1.0 and exact peak == pmr.

    Models an Indian/EU enterprise business-day curve (trough 01:00-05:00 IST, morning ramp
    09:00-12:00 IST, afternoon peak 14:00-16:00 IST, evening taper) via monotonic power scaling
    x^gamma / mean(x^gamma) solved by bisection so all hours remain strictly positive.
    """
    if pmr < 1.0:
        raise ValueError("peak-to-mean ratio (pmr) must be >= 1.0")
    if math.isclose(pmr, 1.0):
        return [1.0] * 24

    raw = [
        0.26, 0.20, 0.18, 0.18, 0.22, 0.34,   # 00:00 - 05:00
        0.55, 0.82, 1.15, 1.48, 1.72, 1.85,   # 06:00 - 11:00
        1.68, 1.80, 1.98, 2.08, 1.88, 1.56,   # 12:00 - 17:00
        1.20, 0.92, 0.72, 0.56, 0.42, 0.32,   # 18:00 - 23:00
    ]

    def _peak_for_gamma(g: float) -> tuple[float, list[float]]:
        powered = [x ** g for x in raw]
        mean_p = sum(powered) / len(powered)
        norm = [p / mean_p for p in powered]
        return max(norm), norm

    lo, hi = 0.0, 12.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        pk, _ = _peak_for_gamma(mid)
        if pk < pmr:
            lo = mid
        else:
            hi = mid
    _, normalised = _peak_for_gamma(0.5 * (lo + hi))
    return [round(x, 4) for x in normalised]


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def simulate_diurnal_goodput(
    workload: WorkloadProfile,
    model: ModelArchitectureSpec,
    quant: QuantisationFormat,
    gpu: GPUSpec,
    tuning: VLLMTuningConfig,
    burst_multiplier: float = 1.0,
    valid_output_rate: float = 0.998,
) -> dict[str, Any]:
    """Simulate 24-hour diurnal load on a tuned or untuned vLLM deployment (SIMULATED Tier T0).

    Models:
    - Prefix caching (block-aligned 16-token chunks) reducing uncached prefill tokens.
    - Guided JSON decoding eliminating schema-failure retries while adding small FSM mask overhead.
    - Chunked prefill bounding inter-token latency (ITL/TPOT) stalls caused by long concurrent prefills.
    - M/G/c-style queueing delay rising sharply as replica utilisation rho -> 1.
    - Goodput = offered RPS * P(TTFT <= SLO) * P(TPOT <= SLO) * valid_output_rate.
    """
    guided_active = workload.requires_guided_json and (tuning.guided_decoding_backend != "none")
    sizing = size_gpu_deployment(
        workload=workload,
        model=model,
        quant=quant,
        gpu=gpu,
        tp_size=tuning.tp_size,
        gpu_memory_utilization=tuning.gpu_memory_utilization,
        enable_prefix_caching=tuning.enable_prefix_caching,
        guided_json_eliminates_retries=guided_active,
        ha_extra_replicas=0,
    )
    if not sizing.fits:
        raise ValueError(f"Configuration does not fit GPU memory: {sizing.fit_reason}")

    # Prefix caching only caches full aligned blocks of size tuning.block_size
    aligned_prefix = (workload.cached_prefix_tokens // tuning.block_size) * tuning.block_size
    cached_tokens = aligned_prefix * workload.prefix_cache_hit_rate if tuning.enable_prefix_caching else 0.0
    uncached_prefill = max(64.0, workload.mean_input_tokens - cached_tokens)
    total_output_tokens = float(workload.mean_output_tokens + workload.mean_reasoning_tokens)

    # Base service times on one replica
    base_prefill_ms = (uncached_prefill / sizing.prefill_tok_s_per_replica) * 1000.0
    # Per-sequence decode speed at moderate batching (bounded by single-stream bandwidth)
    ref_batch = min(16, sizing.max_concurrent_seqs)
    per_seq_decode_tok_s = sizing.decode_tok_s_per_replica_at_batch16 / ref_batch
    # Guided decoding FSM mask evaluation adds ~1.4 ms/token overhead (xgrammar bitmask)
    fsm_overhead_ms = 1.4 if guided_active else 0.0
    base_tpot_ms = (1000.0 / per_seq_decode_tok_s) + fsm_overhead_ms

    # Without chunked prefill, a concurrent long prefill stalls active decode tokens (head-of-line blocking)
    # With chunked prefill, prefill is sliced into max_num_batched_tokens chunks, capping ITL stall
    chunk_ratio = min(1.0, tuning.max_num_batched_tokens / max(uncached_prefill, 1.0))
    if tuning.enable_chunked_prefill:
        # Bounded stall proportional to chunk time amortised over decode steps
        hol_stall_ms_at_rho1 = min(22.0, 0.045 * base_prefill_ms * chunk_ratio)
    else:
        # Unchunked long prefills inject massive ITL jitter directly proportional to prefill duration
        hol_stall_ms_at_rho1 = 0.42 * base_prefill_ms

    # Effective valid output rate: without guided JSON on schema workload, retries/invalid JSON hurt goodput
    effective_valid_rate = valid_output_rate if (not workload.requires_guided_json or guided_active) else (
        valid_output_rate * (1.0 - workload.schema_retry_rate * 0.45)
    )

    curve = diurnal_load_curve(workload.diurnal_pmr)
    cluster_capacity_rps = sizing.replica_capacity_rps * tuning.replicas
    hourly_rows: list[dict[str, Any]] = []

    total_reqs_day = 0.0
    total_good_reqs_day = 0.0
    peak_ttft_p95 = 0.0
    peak_tpot_p95 = 0.0
    peak_rho = 0.0
    peak_kv_occ = 0.0
    peak_goodput_pct = 100.0

    for hour, mult in enumerate(curve):
        offered_rps = sizing.mean_rps * mult * burst_multiplier
        rho = offered_rps / max(cluster_capacity_rps, 1e-6)
        rho_eff = min(rho, 0.985)

        # Queueing wait (Kingman approximation with CV^2_a = 1.0, CV^2_s = 0.65)
        mean_service_ms = base_prefill_ms + (total_output_tokens * base_tpot_ms) * 0.12
        queue_wait_ms = (
            (0.825 * (rho_eff / max(1.0 - rho_eff, 0.015)) * (base_prefill_ms * 0.55 + 35.0))
            / math.sqrt(tuning.replicas)
        )
        if rho >= 0.985:
            # Saturated overload penalty
            queue_wait_ms += (rho - 0.95) * 4_500.0

        ttft_p50_ms = base_prefill_ms + 0.65 * queue_wait_ms
        # p95 reflects arrival bursts and prompt length variance (CV ~ 0.35)
        ttft_p95_ms = (base_prefill_ms * 1.38) + 2.35 * queue_wait_ms

        # TPOT increases modestly with batch size + head-of-line prefill interference
        batch_slowdown = 1.0 + 0.38 * (rho_eff ** 1.4)
        tpot_p50_ms = base_tpot_ms * batch_slowdown + (0.28 * hol_stall_ms_at_rho1 * rho_eff)
        tpot_p95_ms = base_tpot_ms * (batch_slowdown * 1.18) + (hol_stall_ms_at_rho1 * (rho_eff ** 0.85))

        # KV cache occupancy via Little's Law across replicas
        est_residence_s = (ttft_p50_ms + total_output_tokens * tpot_p50_ms) / 1000.0
        active_seqs_per_replica = (offered_rps / tuning.replicas) * est_residence_s
        kv_occ_pct = min(99.5, (active_seqs_per_replica / max(sizing.max_concurrent_seqs, 1)) * 100.0)
        if kv_occ_pct > 90.0:
            # KV preemption/recomputation penalty kicks in above 90% KV cache occupancy
            preempt_ms = (kv_occ_pct - 90.0) * 85.0
            ttft_p95_ms += preempt_ms
            tpot_p95_ms += preempt_ms * 0.04

        # Probability of satisfying TTFT SLO and TPOT SLO (log-normal approximation from p50 & p95)
        def _slo_prob(p50: float, p95: float, slo: float) -> float:
            p50_safe = max(p50, 0.1)
            p95_safe = max(p95, p50_safe * 1.02)
            sigma = max(0.05, math.log(p95_safe / p50_safe) / 1.6448536)
            z = (math.log(max(slo, 0.1)) - math.log(p50_safe)) / sigma
            return _normal_cdf(z)

        p_ttft = _slo_prob(ttft_p50_ms, ttft_p95_ms, workload.ttft_slo_ms)
        p_tpot = _slo_prob(tpot_p50_ms, tpot_p95_ms, workload.tpot_slo_ms)
        # Joint compliance (conservative Fréchet-weighted product accounting for correlation)
        good_frac = min(p_ttft, p_tpot) * (0.45 + 0.55 * max(p_ttft, p_tpot)) * effective_valid_rate
        goodput_rps = offered_rps * good_frac
        goodput_pct = good_frac * 100.0

        hour_reqs = offered_rps * 3600.0
        total_reqs_day += hour_reqs
        total_good_reqs_day += goodput_rps * 3600.0

        peak_ttft_p95 = max(peak_ttft_p95, ttft_p95_ms)
        peak_tpot_p95 = max(peak_tpot_p95, tpot_p95_ms)
        peak_rho = max(peak_rho, rho)
        peak_kv_occ = max(peak_kv_occ, kv_occ_pct)
        if rho >= 0.70 * (sizing.mean_rps * workload.diurnal_pmr * burst_multiplier / max(cluster_capacity_rps, 1e-6)):
            peak_goodput_pct = min(peak_goodput_pct, goodput_pct)

        hourly_rows.append({
            "hour": hour,
            "diurnal_mult": mult,
            "offered_rps": round(offered_rps, 4),
            "goodput_rps": round(goodput_rps, 4),
            "goodput_pct": round(goodput_pct, 2),
            "gpu_util_pct": round(min(100.0, rho * 100.0), 2),
            "kv_cache_occ_pct": round(kv_occ_pct, 2),
            "ttft_p50_ms": round(ttft_p50_ms, 1),
            "ttft_p95_ms": round(ttft_p95_ms, 1),
            "tpot_p50_ms": round(tpot_p50_ms, 2),
            "tpot_p95_ms": round(tpot_p95_ms, 2),
        })

    daily_goodput_pct = (total_good_reqs_day / max(total_reqs_day, 1.0)) * 100.0
    mean_gpu_util_pct = sum(r["gpu_util_pct"] for r in hourly_rows) / 24.0

    return {
        "workload_id": workload.workload_id,
        "model_id": model.model_id,
        "quant_name": quant.name,
        "gpu_sku": gpu.sku,
        "replicas": tuning.replicas,
        "tp_size": tuning.tp_size,
        "enable_prefix_caching": tuning.enable_prefix_caching,
        "enable_chunked_prefill": tuning.enable_chunked_prefill,
        "guided_decoding_backend": tuning.guided_decoding_backend,
        "burst_multiplier": burst_multiplier,
        "uncached_prefill_tokens": round(uncached_prefill, 1),
        "ttft_slo_ms": workload.ttft_slo_ms,
        "tpot_slo_ms": workload.tpot_slo_ms,
        "daily_goodput_pct": round(daily_goodput_pct, 2),
        "peak_hour_goodput_pct": round(peak_goodput_pct, 2),
        "peak_ttft_p95_ms": round(peak_ttft_p95, 1),
        "peak_tpot_p95_ms": round(peak_tpot_p95, 2),
        "mean_gpu_util_pct": round(mean_gpu_util_pct, 2),
        "peak_gpu_util_pct": round(min(100.0, peak_rho * 100.0), 2),
        "peak_kv_cache_occ_pct": round(peak_kv_occ, 2),
        "hourly": hourly_rows,
    }
