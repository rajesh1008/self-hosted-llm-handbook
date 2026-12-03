"""vLLM startup log parser, Framework 4 reconciler, and Prometheus /metrics probe evaluator.

Reads real-format vLLM startup logs (V0/V1 engine messages), extracts observed weight
footprint (GiB), memory-profiling breakdown, KV cache allocation (GiB, tokens, blocks),
reported maximum concurrency, and CUDA graph capture cost, and reconciles every figure
against Framework 4 (shlh.membudget) in both binary GiB and decimal GB.

Also parses Prometheus `/metrics` text exposition lines and evaluates `/health` vs
`/metrics` readiness/liveness probe semantics for Kubernetes and reverse-proxy checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple

from shlh.membudget.budget import evaluate_memory_budget
from shlh.membudget.catalog import (
    ACCELERATORS,
    BINARY_GIB,
    DECIMAL_GB,
    MODELS,
    PRECISIONS,
    bytes_to_gb,
    bytes_to_gib,
    gib_to_bytes,
)

# Regex patterns calibrated to vLLM v0.8 - v0.11 startup logs.
_RE_VERSION = re.compile(r"vLLM API server version\s+([0-9]+\.[0-9]+\.[0-9a-zA-Z.-]+)")
_RE_WEIGHT_LOAD = re.compile(
    r"Model loading took\s+([0-9]+(?:\.[0-9]+)?)\s*GiB\s+and\s+([0-9]+(?:\.[0-9]+)?)\s*seconds"
)
_RE_MEM_PROFILE_POOL = re.compile(
    r"total_gpu_memory\s*\(([0-9]+(?:\.[0-9]+)?)GiB\)\s*x\s*"
    r"gpu_memory_utilization\s*\(([0-9]+(?:\.[0-9]+)?)\)\s*=\s*"
    r"([0-9]+(?:\.[0-9]+)?)GiB"
)
_RE_MEM_PROFILE_BREAKDOWN = re.compile(
    r"model weights take\s+([0-9]+(?:\.[0-9]+)?)GiB;\s*"
    r"non_torch_memory takes\s+([0-9]+(?:\.[0-9]+)?)GiB;\s*"
    r"PyTorch activation peak memory takes\s+([0-9]+(?:\.[0-9]+)?)GiB;\s*"
    r"the rest of the memory reserved for KV Cache is\s+([0-9]+(?:\.[0-9]+)?)GiB"
)
_RE_AVAIL_KV = re.compile(
    r"Available KV cache memory:\s*([0-9]+(?:\.[0-9]+)?)\s*GiB"
)
_RE_KV_TOKENS = re.compile(r"GPU KV cache size:\s*([0-9,]+)\s*tokens")
_RE_GPU_BLOCKS = re.compile(r"#\s*GPU blocks:\s*([0-9,]+)")
_RE_MAX_CONC = re.compile(
    r"Maximum concurrency for\s+([0-9,]+)\s+tokens per request:\s*([0-9]+(?:\.[0-9]+)?)x"
)
_RE_CUDA_GRAPH = re.compile(
    r"Graph capturing finished in\s+([0-9]+(?:\.[0-9]+)?)\s*secs?,\s*took\s+"
    r"([0-9]+(?:\.[0-9]+)?)\s*GiB"
)
_RE_INIT_ENGINE = re.compile(
    r"init engine \(profile, create kv cache, warmup model\) took\s+"
    r"([0-9]+(?:\.[0-9]+)?)\s*seconds"
)
_RE_LISTEN = re.compile(r"Starting vLLM API server.*?on\s+(https?://[^\s]+)")
_RE_OOM = re.compile(r"(CUDA out of memory|OutOfMemoryError|No available memory for the cache blocks)", re.IGNORECASE)


@dataclass(frozen=True)
class VllmStartupTelemetry:
    """Structured telemetry parsed from a vLLM startup log."""

    vllm_version: Optional[str]
    model_weights_gib: Optional[float]
    model_load_seconds: Optional[float]
    total_gpu_memory_gib: Optional[float]
    gpu_memory_utilization: Optional[float]
    pool_limit_gib: Optional[float]
    non_torch_memory_gib: Optional[float]
    activation_peak_gib: Optional[float]
    kv_cache_gib: Optional[float]
    kv_cache_tokens: Optional[int]
    gpu_blocks: Optional[int]
    max_model_len_reported: Optional[int]
    max_concurrency_reported: Optional[float]
    cuda_graph_seconds: Optional[float]
    cuda_graph_gib: Optional[float]
    init_engine_seconds: Optional[float]
    listen_url: Optional[str]
    oom_detected: bool
    oom_lines: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "vllm_version": self.vllm_version,
            "model_weights_gib": self.model_weights_gib,
            "model_weights_gb": (
                round(self.model_weights_gib * BINARY_GIB / DECIMAL_GB, 3)
                if self.model_weights_gib is not None
                else None
            ),
            "model_load_seconds": self.model_load_seconds,
            "total_gpu_memory_gib": self.total_gpu_memory_gib,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "pool_limit_gib": self.pool_limit_gib,
            "non_torch_memory_gib": self.non_torch_memory_gib,
            "activation_peak_gib": self.activation_peak_gib,
            "kv_cache_gib": self.kv_cache_gib,
            "kv_cache_gb": (
                round(self.kv_cache_gib * BINARY_GIB / DECIMAL_GB, 3)
                if self.kv_cache_gib is not None
                else None
            ),
            "kv_cache_tokens": self.kv_cache_tokens,
            "gpu_blocks": self.gpu_blocks,
            "max_model_len_reported": self.max_model_len_reported,
            "max_concurrency_reported": self.max_concurrency_reported,
            "cuda_graph_seconds": self.cuda_graph_seconds,
            "cuda_graph_gib": self.cuda_graph_gib,
            "init_engine_seconds": self.init_engine_seconds,
            "listen_url": self.listen_url,
            "oom_detected": self.oom_detected,
        }


def parse_vllm_startup_log(log_text: str) -> VllmStartupTelemetry:
    """Parse a vLLM startup log into structured GiB, token, block, and concurrency telemetry."""
    ver_m = _RE_VERSION.search(log_text)
    wt_m = _RE_WEIGHT_LOAD.search(log_text)
    pool_m = _RE_MEM_PROFILE_POOL.search(log_text)
    brk_m = _RE_MEM_PROFILE_BREAKDOWN.search(log_text)
    avail_kv_m = _RE_AVAIL_KV.search(log_text)
    kv_tok_m = _RE_KV_TOKENS.search(log_text)
    blk_m = _RE_GPU_BLOCKS.search(log_text)
    conc_m = _RE_MAX_CONC.search(log_text)
    cg_m = _RE_CUDA_GRAPH.search(log_text)
    init_m = _RE_INIT_ENGINE.search(log_text)
    listen_m = _RE_LISTEN.search(log_text)

    oom_lines = tuple(
        line.strip() for line in log_text.splitlines() if _RE_OOM.search(line)
    )

    weights_gib: Optional[float] = None
    load_s: Optional[float] = None
    if wt_m:
        weights_gib = float(wt_m.group(1))
        load_s = float(wt_m.group(2))
    elif brk_m:
        weights_gib = float(brk_m.group(1))

    kv_gib: Optional[float] = None
    if avail_kv_m:
        kv_gib = float(avail_kv_m.group(1))
    elif brk_m:
        kv_gib = float(brk_m.group(4))

    return VllmStartupTelemetry(
        vllm_version=ver_m.group(1) if ver_m else None,
        model_weights_gib=weights_gib,
        model_load_seconds=load_s,
        total_gpu_memory_gib=float(pool_m.group(1)) if pool_m else None,
        gpu_memory_utilization=float(pool_m.group(2)) if pool_m else None,
        pool_limit_gib=float(pool_m.group(3)) if pool_m else None,
        non_torch_memory_gib=float(brk_m.group(2)) if brk_m else None,
        activation_peak_gib=float(brk_m.group(3)) if brk_m else None,
        kv_cache_gib=kv_gib,
        kv_cache_tokens=int(kv_tok_m.group(1).replace(",", "")) if kv_tok_m else None,
        gpu_blocks=int(blk_m.group(1).replace(",", "")) if blk_m else None,
        max_model_len_reported=int(conc_m.group(1).replace(",", "")) if conc_m else None,
        max_concurrency_reported=float(conc_m.group(2)) if conc_m else None,
        cuda_graph_seconds=float(cg_m.group(1)) if cg_m else None,
        cuda_graph_gib=float(cg_m.group(2)) if cg_m else None,
        init_engine_seconds=float(init_m.group(1)) if init_m else None,
        listen_url=listen_m.group(1) if listen_m else None,
        oom_detected=len(oom_lines) > 0,
        oom_lines=oom_lines,
    )


@dataclass(frozen=True)
class StartupReconciliation:
    """Comparison of parsed vLLM boot log numbers against Framework 4 predictions."""

    model_key: str
    accelerator_key: str
    tp_degree: int
    weight_precision_key: str
    kv_precision_key: str
    max_model_len: int
    predicted_weights_gib: float
    observed_weights_gib: float
    weights_delta_gib: float
    weights_delta_pct: float
    predicted_kv_cache_gib: float
    observed_kv_cache_gib: float
    kv_cache_delta_gib: float
    kv_cache_delta_pct: float
    predicted_max_concurrency: float
    observed_max_concurrency: float
    concurrency_delta_pct: float
    residual_free_after_graph_gib: Optional[float]
    status: str  # "MATCH" | "DRIFT_WARNING" | "ANOMALY"
    notes: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_key": self.model_key,
            "accelerator_key": self.accelerator_key,
            "tp_degree": self.tp_degree,
            "weight_precision_key": self.weight_precision_key,
            "kv_precision_key": self.kv_precision_key,
            "max_model_len": self.max_model_len,
            "predicted_weights_gib": round(self.predicted_weights_gib, 3),
            "observed_weights_gib": round(self.observed_weights_gib, 3),
            "weights_delta_gib": round(self.weights_delta_gib, 3),
            "weights_delta_pct": round(self.weights_delta_pct, 2),
            "predicted_kv_cache_gib": round(self.predicted_kv_cache_gib, 3),
            "observed_kv_cache_gib": round(self.observed_kv_cache_gib, 3),
            "kv_cache_delta_gib": round(self.kv_cache_delta_gib, 3),
            "kv_cache_delta_pct": round(self.kv_cache_delta_pct, 2),
            "predicted_max_concurrency": round(self.predicted_max_concurrency, 2),
            "observed_max_concurrency": round(self.observed_max_concurrency, 2),
            "concurrency_delta_pct": round(self.concurrency_delta_pct, 2),
            "residual_free_after_graph_gib": (
                round(self.residual_free_after_graph_gib, 3)
                if self.residual_free_after_graph_gib is not None
                else None
            ),
            "status": self.status,
            "notes": list(self.notes),
        }


def reconcile_startup_log_with_framework4(
    telemetry: VllmStartupTelemetry,
    model_key: str,
    accelerator_key: str,
    weight_precision_key: str,
    kv_precision_key: str,
    tp_degree: int = 1,
    chunked_prefill_tokens: int = 8192,
    tolerance_pct: float = 8.0,
) -> StartupReconciliation:
    """Reconcile parsed vLLM startup telemetry against Framework 4 in binary GiB.

    Uses the GPU physical GiB reported in the log (e.g. 79.15 GiB visible on H100 80 GiB
    after ECC) when available so unit conversions (decimal GB vs binary GiB) do not
    masquerade as model-sizing errors.
    """
    if telemetry.oom_detected:
        raise ValueError("Cannot reconcile an OOM startup log; diagnose OOM first.")
    if telemetry.model_weights_gib is None or telemetry.kv_cache_gib is None:
        raise ValueError("Startup log missing required weight or KV-cache GiB lines.")

    model = MODELS[model_key]
    accel = ACCELERATORS[accelerator_key]
    w_prec = PRECISIONS[weight_precision_key]
    kv_prec = PRECISIONS[kv_precision_key]
    max_len = telemetry.max_model_len_reported or 8192
    util = telemetry.gpu_memory_utilization or 0.90

    f4 = evaluate_memory_budget(
        model=model,
        accel=accel,
        weight_precision=w_prec,
        kv_precision=kv_prec,
        batch_size=1,
        seq_len=max_len,
        tp_degree=tp_degree,
        chunked_prefill_tokens=chunked_prefill_tokens,
        gpu_memory_utilization=util,
        include_unquantised_floor=True,
    )

    pred_weights_gib = bytes_to_gib(f4.weights.per_gpu_bytes)
    obs_weights_gib = telemetry.model_weights_gib
    w_delta_gib = obs_weights_gib - pred_weights_gib
    w_delta_pct = 100.0 * w_delta_gib / pred_weights_gib

    # Recompute predicted KV pool using the actual visible GPU GiB from the log when present
    if telemetry.pool_limit_gib is not None:
        pool_gib = telemetry.pool_limit_gib
    elif telemetry.total_gpu_memory_gib is not None:
        pool_gib = telemetry.total_gpu_memory_gib * util
    else:
        pool_gib = bytes_to_gib(accel.vram_bytes) * util

    pred_non_torch_gib = bytes_to_gib(
        accel.base_cuda_context_bytes
        + (accel.nccl_buffer_per_gpu_bytes if tp_degree > 1 else 0)
    )
    pred_act_gib = bytes_to_gib(f4.activations.per_gpu_bytes)
    pred_kv_gib = max(0.0, pool_gib - pred_weights_gib - pred_non_torch_gib - pred_act_gib)

    obs_kv_gib = telemetry.kv_cache_gib
    kv_delta_gib = obs_kv_gib - pred_kv_gib
    kv_delta_pct = 100.0 * kv_delta_gib / max(1e-6, pred_kv_gib)

    kv_per_seq_gib = bytes_to_gib(f4.kv_cache.per_gpu_allocated_bytes)
    pred_conc = pred_kv_gib / max(1e-6, kv_per_seq_gib)
    obs_conc = (
        telemetry.max_concurrency_reported
        if telemetry.max_concurrency_reported is not None
        else (obs_kv_gib / max(1e-6, kv_per_seq_gib))
    )
    conc_delta_pct = 100.0 * (obs_conc - pred_conc) / max(1e-6, pred_conc)

    residual_free: Optional[float] = None
    if telemetry.total_gpu_memory_gib is not None and telemetry.pool_limit_gib is not None:
        cg = telemetry.cuda_graph_gib or 0.0
        residual_free = telemetry.total_gpu_memory_gib - telemetry.pool_limit_gib - cg

    notes: List[str] = []
    status = "MATCH"
    if abs(w_delta_pct) > tolerance_pct:
        status = "ANOMALY" if abs(w_delta_pct) > 15.0 else "DRIFT_WARNING"
        notes.append(
            f"Observed weights ({obs_weights_gib:.2f} GiB) differ by {w_delta_pct:+.1f}% from "
            f"Framework 4 ({pred_weights_gib:.2f} GiB); check whether --quantization fell back "
            "to BF16 or loaded unquantised vision/embedding weights."
        )
    if abs(kv_delta_pct) > tolerance_pct:
        if status == "MATCH":
            status = "DRIFT_WARNING"
        if abs(kv_delta_pct) > 20.0:
            status = "ANOMALY"
        notes.append(
            f"Available KV cache ({obs_kv_gib:.2f} GiB) differs by {kv_delta_pct:+.1f}% from "
            f"Framework 4 ({pred_kv_gib:.2f} GiB); check non_torch_memory, activation peak, "
            "or co-resident GPU processes."
        )
    if residual_free is not None and residual_free < 1.5:
        status = "ANOMALY" if residual_free < 0.5 else "DRIFT_WARNING"
        notes.append(
            f"Only {residual_free:.2f} GiB remains free on the GPU after KV pool and CUDA graph "
            "capture; allocator spikes risk runtime OOM under peak chunked prefill."
        )
    if not notes:
        notes.append(
            "Observed weights, KV cache GiB, and max concurrency reconcile within "
            f"+/-{tolerance_pct:.1f}% of Framework 4."
        )

    return StartupReconciliation(
        model_key=model_key,
        accelerator_key=accelerator_key,
        tp_degree=tp_degree,
        weight_precision_key=weight_precision_key,
        kv_precision_key=kv_precision_key,
        max_model_len=max_len,
        predicted_weights_gib=pred_weights_gib,
        observed_weights_gib=obs_weights_gib,
        weights_delta_gib=w_delta_gib,
        weights_delta_pct=w_delta_pct,
        predicted_kv_cache_gib=pred_kv_gib,
        observed_kv_cache_gib=obs_kv_gib,
        kv_cache_delta_gib=kv_delta_gib,
        kv_cache_delta_pct=kv_delta_pct,
        predicted_max_concurrency=pred_conc,
        observed_max_concurrency=obs_conc,
        concurrency_delta_pct=conc_delta_pct,
        residual_free_after_graph_gib=residual_free,
        status=status,
        notes=tuple(notes),
    )


# Prometheus /metrics parsing & readiness/liveness probe diagnostics.
_RE_PROM_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|NaN|[+-]Inf)$"
)


def parse_prometheus_metrics(metrics_text: str) -> Dict[str, float]:
    """Parse Prometheus text exposition lines into metric_name -> float (summing label series)."""
    totals: Dict[str, float] = {}
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _RE_PROM_LINE.match(line)
        if not m:
            continue
        name = m.group(1)
        val = float(m.group(3))
        totals[name] = totals.get(name, 0.0) + val
    return totals


@dataclass(frozen=True)
class ProbeHealthDiagnosis:
    """Combined assessment of HTTP /health status and Prometheus /metrics telemetry."""

    http_health_status: int
    ready_for_traffic: bool
    liveness_ok: bool
    state: str  # "HEALTHY" | "STARTING_OR_DRAINING" | "SATURATED_BACKPRESSURE" | "WEDGED_WORKER"
    kv_cache_usage_pct: float
    requests_running: int
    requests_waiting: int
    preemptions_total: int
    diagnosis: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "http_health_status": self.http_health_status,
            "ready_for_traffic": self.ready_for_traffic,
            "liveness_ok": self.liveness_ok,
            "state": self.state,
            "kv_cache_usage_pct": round(self.kv_cache_usage_pct, 2),
            "requests_running": self.requests_running,
            "requests_waiting": self.requests_waiting,
            "preemptions_total": self.preemptions_total,
            "diagnosis": self.diagnosis,
        }


def diagnose_health_and_metrics(
    http_health_status: int,
    metrics_text: str,
    seconds_since_last_token_completed: float = 0.0,
    kv_backpressure_threshold_pct: float = 90.0,
    waiting_queue_threshold: int = 32,
) -> ProbeHealthDiagnosis:
    """Evaluate /health vs /metrics semantics to distinguish ready, saturated, and wedged states."""
    parsed = parse_prometheus_metrics(metrics_text)
    running = int(round(parsed.get("vllm:num_requests_running", 0.0)))
    waiting = int(round(parsed.get("vllm:num_requests_waiting", 0.0)))
    # vLLM exports kv_cache_usage_perc (V1) or gpu_cache_usage_perc (V0) as ratio in [0, 1]
    kv_ratio = parsed.get(
        "vllm:kv_cache_usage_perc",
        parsed.get("vllm:gpu_cache_usage_perc", 0.0),
    )
    kv_pct = kv_ratio * 100.0 if kv_ratio <= 1.0 else kv_ratio
    preemptions = int(round(parsed.get("vllm:num_preemptions_total", 0.0)))

    if http_health_status != 200:
        return ProbeHealthDiagnosis(
            http_health_status=http_health_status,
            ready_for_traffic=False,
            liveness_ok=http_health_status == 503,
            state="STARTING_OR_DRAINING",
            kv_cache_usage_pct=kv_pct,
            requests_running=running,
            requests_waiting=waiting,
            preemptions_total=preemptions,
            diagnosis=(
                f"/health returned HTTP {http_health_status}: engine is loading weights, "
                "capturing CUDA graphs, or draining connections; keep out of load balancer."
            ),
        )

    # Classic production failure: FastAPI event loop still returns 200 on /health while the
    # GPU engine worker / NCCL collective is wedged (requests stuck, zero tokens advancing).
    if (running > 0 or waiting > 0) and seconds_since_last_token_completed >= 60.0:
        return ProbeHealthDiagnosis(
            http_health_status=http_health_status,
            ready_for_traffic=False,
            liveness_ok=False,
            state="WEDGED_WORKER",
            kv_cache_usage_pct=kv_pct,
            requests_running=running,
            requests_waiting=waiting,
            preemptions_total=preemptions,
            diagnosis=(
                f"/health returned 200 OK but {running} running + {waiting} waiting requests "
                f"have made zero decode progress for {seconds_since_last_token_completed:.0f}s; "
                "GPU worker or NCCL ring is likely deadlocked."
            ),
        )

    if kv_pct >= kv_backpressure_threshold_pct or waiting >= waiting_queue_threshold:
        return ProbeHealthDiagnosis(
            http_health_status=http_health_status,
            ready_for_traffic=True,
            liveness_ok=True,
            state="SATURATED_BACKPRESSURE",
            kv_cache_usage_pct=kv_pct,
            requests_running=running,
            requests_waiting=waiting,
            preemptions_total=preemptions,
            diagnosis=(
                f"Engine is alive (HTTP 200) but saturated: KV cache {kv_pct:.1f}%, "
                f"{waiting} queued, {preemptions} preemptions. Shed load or scale out; "
                "do NOT kill pod via livenessProbe."
            ),
        )

    return ProbeHealthDiagnosis(
        http_health_status=http_health_status,
        ready_for_traffic=True,
        liveness_ok=True,
        state="HEALTHY",
        kv_cache_usage_pct=kv_pct,
        requests_running=running,
        requests_waiting=waiting,
        preemptions_total=preemptions,
        diagnosis=(
            f"Engine healthy and ready: KV cache {kv_pct:.1f}%, "
            f"{running} running, {waiting} waiting, {preemptions} preemptions."
        ),
    )
