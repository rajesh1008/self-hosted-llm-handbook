"""vLLM endpoint configuration validator, compatibility checker, and CLI/YAML generator.

Applies Framework 4 (memory budget equation from shlh.membudget) and Framework 5
(capacity envelope & economics) to validate production `vllm serve` deployments before
renting GPUs or rolling out containers. Catches the canonical operational traps:
  - unpinned container images (`:latest` or tag without sha256 digest),
  - host NVIDIA driver / container CUDA runtime / GPU compute-capability mismatches,
  - `max-model-len` exceeding native RoPE limits or leaving < 1 sequence of KV cache,
  - `gpu-memory-utilization` leaving zero headroom for CUDA graphs, sidecars, or NCCL,
  - silent OOM during CUDA graph capture,
  - missing `--served-model-name` leaking host paths and breaking client routing,
  - unauthenticated `0.0.0.0:8000` exposure without TLS termination,
  - air-gap / offline boot regressions (missing local path, HF_HUB_OFFLINE, or digest).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from shlh.membudget.budget import (
    MemoryBudgetBreakdown,
    evaluate_memory_budget,
)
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

# Minimum Linux NVIDIA host driver version required for each CUDA toolkit minor release
# (NVIDIA CUDA Compatibility Guide, Linux x86_64; consulted Nov 2026).
CUDA_MIN_LINUX_DRIVER: Dict[Tuple[int, int], Tuple[int, int]] = {
    (12, 1): (530, 30),
    (12, 2): (535, 54),
    (12, 4): (550, 54),
    (12, 6): (560, 28),
    (12, 8): (570, 26),
    (12, 9): (575, 51),
    (13, 0): (580, 65),
}

# Minimum GPU compute capability (major, minor) required for native hardware kernels.
GPU_COMPUTE_CAPABILITY: Dict[str, Tuple[int, int]] = {
    "a100_sxm_80gb": (8, 0),
    "l40s_48gb": (8, 9),
    "h100_sxm_80gb": (9, 0),
    "h200_sxm_141gb": (9, 0),
    "b200_192gb": (10, 0),
}

# Standard vLLM CUDA graph capture batch sizes (up to max_capture_size).
STANDARD_CUDA_GRAPH_BATCH_SIZES: Tuple[int, ...] = (
    1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_IMAGE_DIGEST_RE = re.compile(r"^[^@\s]+@sha256:[0-9a-f]{64}$")


def parse_version_pair(version_str: str) -> Tuple[int, int]:
    """Parse 'major.minor' (ignoring optional patch suffix) into an integer pair."""
    parts = version_str.strip().split(".")
    if len(parts) < 2:
        raise ValueError(f"Expected 'major.minor' version string, got {version_str!r}")
    return int(parts[0]), int(parts[1])


def estimate_cuda_graph_capture_bytes(
    hidden_size: int,
    num_layers: int,
    max_capture_batch: int,
    enforce_eager: bool = False,
) -> int:
    """Estimate GPU memory pinned by vLLM CUDA graph capture pool per GPU rank.

    When enforce_eager=True, graph capture is skipped (0 bytes). Otherwise vLLM
    captures one static CUDA graph per batch size up to max_capture_batch (capped at
    256 by default), pinning static activation buffers and graph descriptor state.
    Calibrated to match Framework 4 (~1.5–3.2 GiB on 30B–70B models at B=64..256).
    """
    if enforce_eager:
        return 0
    if max_capture_batch < 1:
        raise ValueError("max_capture_batch must be >= 1")
    captured_sizes = [b for b in STANDARD_CUDA_GRAPH_BATCH_SIZES if b <= max_capture_batch]
    if not captured_sizes:
        captured_sizes = [1]
    num_graphs = len(captured_sizes)
    # Base CUDA graph runtime metadata + per-graph descriptor & static workspace
    # Calibrated to empirical vLLM V1 piecewise CUDA graph capture (~1.8–2.8 GiB on 30B–120B).
    base_bytes = 768 * 1024 * 1024  # 768 MiB base CUDA graph runtime pool
    per_graph_bytes = int(
        (num_layers * hidden_size * 128) + (80 * 1024 * 1024)
    )
    # Largest captured batch requires contiguous activation scratch inside the pool
    peak_batch_bytes = int(max(captured_sizes) * hidden_size * 2 * 32)
    return base_bytes + num_graphs * per_graph_bytes + peak_batch_bytes


@dataclass(frozen=True)
class ValidationFinding:
    """One diagnostic error or warning produced by validate_vllm_config."""

    code: str
    severity: str  # "ERROR" | "WARNING"
    field: str
    message: str
    remediation: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "field": self.field,
            "message": self.message,
            "remediation": self.remediation,
        }


@dataclass(frozen=True)
class VllmServeConfig:
    """Declarative specification of a production `vllm serve` deployment."""

    name: str
    model_key: str                      # key in shlh.membudget.catalog.MODELS
    accelerator_key: str                # key in shlh.membudget.catalog.ACCELERATORS
    model_path: str                     # local path or HF repo ID
    served_model_name: Optional[str]    # --served-model-name (required in prod)
    container_image: str                # e.g. vllm/vllm-openai:v0.11.2@sha256:...
    host_driver_version: str            # e.g. "570.124.06"
    cuda_runtime_version: str           # e.g. "12.8"
    weight_precision_key: str = "fp8"
    kv_precision_key: str = "bf16"
    dtype: str = "bfloat16"
    quantization: Optional[str] = "fp8"
    kv_cache_dtype: str = "auto"
    tensor_parallel_size: int = 1
    max_model_len: int = 8192
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 8192
    gpu_memory_utilization: float = 0.90
    block_size: int = 16
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    enforce_eager: bool = False
    rope_scaling_factor: float = 1.0
    host: str = "127.0.0.1"
    port: int = 8000
    api_key_env: Optional[str] = "VLLM_API_KEY"
    api_key_inline: Optional[str] = None
    behind_tls_proxy: bool = True
    offline_mode: bool = False
    hf_hub_offline: bool = False
    weight_manifest_sha256: Optional[str] = None
    sidecar_vram_gib: float = 0.0
    require_pinned_image: bool = True
    workload_expected_prefix_hit: float = 0.50
    workload_target_concurrency: int = 16
    workload_p95_seq_len: int = 4096

    def __post_init__(self) -> None:
        if self.tensor_parallel_size < 1:
            raise ValueError("tensor_parallel_size must be >= 1")
        if self.max_model_len < 128:
            raise ValueError("max_model_len must be >= 128")
        if not (0.10 <= self.gpu_memory_utilization <= 0.999):
            raise ValueError("gpu_memory_utilization must lie in [0.10, 0.999]")
        if self.sidecar_vram_gib < 0:
            raise ValueError("sidecar_vram_gib must be >= 0")
        if self.port < 1 or self.port > 65535:
            raise ValueError("port must be in [1, 65535]")


@dataclass(frozen=True)
class ConfigValidationReport:
    """Result of validating a VllmServeConfig against Framework 4 and operational rules."""

    config_name: str
    passed: bool
    errors: Tuple[ValidationFinding, ...]
    warnings: Tuple[ValidationFinding, ...]
    framework4_budget: MemoryBudgetBreakdown
    vllm_pool_bytes: int
    available_kv_cache_bytes: int
    estimated_cuda_graph_bytes: int
    estimated_headroom_outside_pool_bytes: int
    required_outside_pool_bytes: int
    max_concurrency_at_max_model_len: float
    max_concurrency_at_p95_seq: float
    kv_bytes_per_token_per_gpu: float
    total_kv_tokens_capacity: int
    total_kv_blocks_capacity: int

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "config_name": self.config_name,
            "passed": self.passed,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "vllm_pool_gib": round(bytes_to_gib(self.vllm_pool_bytes), 3),
            "vllm_pool_gb": round(bytes_to_gb(self.vllm_pool_bytes), 3),
            "weights_per_gpu_gib": round(
                bytes_to_gib(self.framework4_budget.weights.per_gpu_bytes), 3
            ),
            "weights_per_gpu_gb": round(
                bytes_to_gb(self.framework4_budget.weights.per_gpu_bytes), 3
            ),
            "available_kv_cache_gib": round(bytes_to_gib(self.available_kv_cache_bytes), 3),
            "available_kv_cache_gb": round(bytes_to_gb(self.available_kv_cache_bytes), 3),
            "estimated_cuda_graph_gib": round(
                bytes_to_gib(self.estimated_cuda_graph_bytes), 3
            ),
            "headroom_outside_pool_gib": round(
                bytes_to_gib(self.estimated_headroom_outside_pool_bytes), 3
            ),
            "required_outside_pool_gib": round(
                bytes_to_gib(self.required_outside_pool_bytes), 3
            ),
            "kv_bytes_per_token_per_gpu": round(self.kv_bytes_per_token_per_gpu, 2),
            "total_kv_tokens_capacity": self.total_kv_tokens_capacity,
            "total_kv_blocks_capacity": self.total_kv_blocks_capacity,
            "max_concurrency_at_max_model_len": round(
                self.max_concurrency_at_max_model_len, 2
            ),
            "max_concurrency_at_p95_seq": round(self.max_concurrency_at_p95_seq, 2),
            "framework4_fits_target": self.framework4_budget.fits,
        }


def validate_vllm_config(cfg: VllmServeConfig) -> ConfigValidationReport:
    """Validate a vLLM configuration across compatibility, Framework 4 memory, security, and ops."""
    if cfg.model_key not in MODELS:
        raise KeyError(f"Unknown model_key {cfg.model_key!r}")
    if cfg.accelerator_key not in ACCELERATORS:
        raise KeyError(f"Unknown accelerator_key {cfg.accelerator_key!r}")
    if cfg.weight_precision_key not in PRECISIONS:
        raise KeyError(f"Unknown weight_precision_key {cfg.weight_precision_key!r}")
    if cfg.kv_precision_key not in PRECISIONS:
        raise KeyError(f"Unknown kv_precision_key {cfg.kv_precision_key!r}")

    model = MODELS[cfg.model_key]
    accel = ACCELERATORS[cfg.accelerator_key]
    w_prec = PRECISIONS[cfg.weight_precision_key]
    kv_prec = PRECISIONS[cfg.kv_precision_key]

    errors: List[ValidationFinding] = []
    warnings: List[ValidationFinding] = []

    # 1. Container image digest pinning
    if cfg.require_pinned_image:
        if ":latest" in cfg.container_image or not _IMAGE_DIGEST_RE.match(cfg.container_image):
            errors.append(
                ValidationFinding(
                    code="ERR_UNPINNED_IMAGE",
                    severity="ERROR",
                    field="container_image",
                    message=(
                        f"Container image {cfg.container_image!r} is not pinned by immutable "
                        "sha256 digest; upstream tag rebuilds silently alter CUDA/FlashInfer "
                        "kernels and break reproducibility."
                    ),
                    remediation=(
                        "Pin the exact release digest, e.g. "
                        "vllm/vllm-openai:v0.11.2@sha256:<64-hex-chars>."
                    ),
                )
            )

    # 2. NVIDIA host driver vs container CUDA runtime compatibility
    driver_ver = parse_version_pair(cfg.host_driver_version)
    cuda_ver = parse_version_pair(cfg.cuda_runtime_version)
    min_driver = CUDA_MIN_LINUX_DRIVER.get(cuda_ver)
    if min_driver is not None and driver_ver < min_driver:
        errors.append(
            ValidationFinding(
                code="ERR_DRIVER_CUDA_MISMATCH",
                severity="ERROR",
                field="host_driver_version",
                message=(
                    f"Host NVIDIA driver {cfg.host_driver_version} is older than the minimum "
                    f"{min_driver[0]}.{min_driver[1]} required by container CUDA {cfg.cuda_runtime_version}."
                ),
                remediation=(
                    f"Upgrade host driver to >= {min_driver[0]}.{min_driver[1]} or select a "
                    "vLLM image built against an older CUDA toolkit."
                ),
            )
        )

    # Compute capability check for native FP8 / MXFP4 kernels
    cc = GPU_COMPUTE_CAPABILITY.get(cfg.accelerator_key)
    if cc is not None:
        if cfg.quantization in ("fp8", "fbgemm_fp8") and cc < (8, 9):
            errors.append(
                ValidationFinding(
                    code="ERR_FP8_UNSUPPORTED_SM",
                    severity="ERROR",
                    field="quantization",
                    message=(
                        f"Native FP8 quantization requested on {accel.name} (sm_{cc[0]}{cc[1]}), "
                        "which lacks native FP8 Tensor Cores (requires >= sm_89 Ada/Hopper)."
                    ),
                    remediation="Use BF16 or W4A16/AWQ on sm_80 (A100), or deploy on H100/L40S/B200.",
                )
            )
        if cfg.quantization in ("mxfp4", "nvfp4") and cfg.weight_precision_key == "nvfp4" and cc < (10, 0):
            warnings.append(
                ValidationFinding(
                    code="WARN_NVFP4_EMULATED_SM",
                    severity="WARNING",
                    field="quantization",
                    message=(
                        f"NVFP4 requested on {accel.name} (sm_{cc[0]}{cc[1]}); native FP4 "
                        "Tensor Cores require Blackwell (sm_100), so Hopper will dequantise."
                    ),
                    remediation="Use FP8 or MXFP4 with Triton/Marlin kernels on H100, or target B200.",
                )
            )

    # 3. Missing --served-model-name
    if not cfg.served_model_name or not cfg.served_model_name.strip():
        errors.append(
            ValidationFinding(
                code="ERR_MISSING_SERVED_MODEL_NAME",
                severity="ERROR",
                field="served_model_name",
                message=(
                    f"--served-model-name is unset; vLLM will advertise the raw model path "
                    f"{cfg.model_path!r} on /v1/models and reject logical client model IDs."
                ),
                remediation="Set --served-model-name to a stable logical alias (e.g. 'saffron/gemma4-31b-fp8').",
            )
        )

    # 4. Network binding, API key auth, and TLS termination
    is_public_bind = cfg.host in ("0.0.0.0", "::", "")
    has_auth = bool(cfg.api_key_env) or bool(cfg.api_key_inline)
    if is_public_bind and not has_auth:
        errors.append(
            ValidationFinding(
                code="ERR_UNAUTH_PUBLIC_BIND",
                severity="ERROR",
                field="host",
                message=(
                    f"vLLM binds publicly on {cfg.host}:{cfg.port} with no bearer API key; "
                    "any host on the VPC/LAN can invoke the model or exfiltrate prompts."
                ),
                remediation="Bind --host 127.0.0.1 behind a TLS reverse proxy and require VLLM_API_KEY.",
            )
        )
    if is_public_bind and not cfg.behind_tls_proxy:
        errors.append(
            ValidationFinding(
                code="ERR_PLAINTEXT_PUBLIC_BIND",
                severity="ERROR",
                field="behind_tls_proxy",
                message=(
                    f"vLLM exposes plaintext HTTP on {cfg.host}:{cfg.port} without a TLS "
                    "reverse proxy; bearer tokens and client prompts traverse the wire in clear."
                ),
                remediation="Terminate TLS 1.3 in Nginx/Envoy/Caddy and bind vLLM strictly to 127.0.0.1.",
            )
        )
    if cfg.api_key_inline:
        warnings.append(
            ValidationFinding(
                code="WARN_INLINE_API_KEY",
                severity="WARNING",
                field="api_key_inline",
                message=(
                    "Passing --api-key inline on the command line or inside config.yaml leaks "
                    "the bearer secret into `ps aux`, `/proc/<pid>/cmdline`, and git repositories."
                ),
                remediation="Inject the secret via environment variable VLLM_API_KEY from a secret manager.",
            )
        )

    # 5. Offline / air-gap checks (Aldermoor pattern)
    if cfg.offline_mode:
        if not cfg.model_path.startswith("/"):
            errors.append(
                ValidationFinding(
                    code="ERR_AIRGAP_ONLINE_RESOLVE",
                    severity="ERROR",
                    field="model_path",
                    message=(
                        f"Offline mode enabled but model_path {cfg.model_path!r} is not an "
                        "absolute local mirror path; vLLM will attempt hub resolution and fail."
                    ),
                    remediation="Point model_path to the verified local mirror directory (e.g. /opt/models/...).",
                )
            )
        if not cfg.hf_hub_offline:
            errors.append(
                ValidationFinding(
                    code="ERR_AIRGAP_HUB_ENV_UNSET",
                    severity="ERROR",
                    field="hf_hub_offline",
                    message=(
                        "Offline mode requires HF_HUB_OFFLINE=1 (and TRANSFORMERS_OFFLINE=1) "
                        "so huggingface_hub never blocks on DNS/HTTPS timeouts during boot."
                    ),
                    remediation="Export HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 in container env.",
                )
            )
        if not cfg.weight_manifest_sha256 or not _SHA256_RE.match(cfg.weight_manifest_sha256):
            errors.append(
                ValidationFinding(
                    code="ERR_AIRGAP_MANIFEST_UNVERIFIED",
                    severity="ERROR",
                    field="weight_manifest_sha256",
                    message=(
                        "Offline/air-gap boot lacks a valid 64-hex-character signed weight "
                        "manifest sha256 digest."
                    ),
                    remediation="Verify safetensors + tokenizer + chat_template manifest sha256 before launch.",
                )
            )

    # 6. Native RoPE max_position_embeddings check
    effective_rope_limit = int(round(model.max_context * cfg.rope_scaling_factor))
    if cfg.max_model_len > effective_rope_limit:
        errors.append(
            ValidationFinding(
                code="ERR_MAX_MODEL_LEN_EXCEEDS_ROPE",
                severity="ERROR",
                field="max_model_len",
                message=(
                    f"max_model_len ({cfg.max_model_len:,}) exceeds model native RoPE ceiling "
                    f"({effective_rope_limit:,} = {model.max_context:,} x {cfg.rope_scaling_factor:.2f})."
                ),
                remediation=(
                    f"Lower --max-model-len to <= {effective_rope_limit} or supply validated "
                    "--rope-scaling parameters."
                ),
            )
        )

    # 7. Framework 4 exact memory budget & vLLM pool accounting
    f4_target = evaluate_memory_budget(
        model=model,
        accel=accel,
        weight_precision=w_prec,
        kv_precision=kv_prec,
        batch_size=max(1, cfg.workload_target_concurrency),
        seq_len=cfg.workload_p95_seq_len,
        tp_degree=cfg.tensor_parallel_size,
        block_size=cfg.block_size,
        chunked_prefill_tokens=cfg.max_num_batched_tokens if cfg.enable_chunked_prefill else None,
        cuda_graph_capture=not cfg.enforce_eager,
        cuda_graph_max_batch=min(cfg.max_num_seqs, 256),
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        include_unquantised_floor=True,
    )

    # Also compute per-sequence KV footprint at max_model_len and at p95 seq len
    f4_one_max = evaluate_memory_budget(
        model=model,
        accel=accel,
        weight_precision=w_prec,
        kv_precision=kv_prec,
        batch_size=1,
        seq_len=cfg.max_model_len,
        tp_degree=cfg.tensor_parallel_size,
        block_size=cfg.block_size,
        chunked_prefill_tokens=cfg.max_num_batched_tokens if cfg.enable_chunked_prefill else None,
        cuda_graph_capture=not cfg.enforce_eager,
        cuda_graph_max_batch=min(cfg.max_num_seqs, 256),
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        include_unquantised_floor=True,
    )
    f4_one_p95 = evaluate_memory_budget(
        model=model,
        accel=accel,
        weight_precision=w_prec,
        kv_precision=kv_prec,
        batch_size=1,
        seq_len=cfg.workload_p95_seq_len,
        tp_degree=cfg.tensor_parallel_size,
        block_size=cfg.block_size,
        chunked_prefill_tokens=cfg.max_num_batched_tokens if cfg.enable_chunked_prefill else None,
        cuda_graph_capture=not cfg.enforce_eager,
        cuda_graph_max_batch=min(cfg.max_num_seqs, 256),
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        include_unquantised_floor=True,
    )

    physical_bytes = accel.vram_bytes
    vllm_pool_bytes = int(round(physical_bytes * cfg.gpu_memory_utilization))
    weights_per_gpu = f4_one_max.weights.per_gpu_bytes
    # Non-torch runtime (CUDA context + NCCL if TP>1) + profiling peak activations inside vLLM pool
    non_torch_bytes = (
        accel.base_cuda_context_bytes
        + (accel.nccl_buffer_per_gpu_bytes if cfg.tensor_parallel_size > 1 else 0)
    )
    activation_peak_bytes = f4_one_max.activations.per_gpu_bytes
    available_kv_bytes = max(
        0,
        vllm_pool_bytes - weights_per_gpu - non_torch_bytes - activation_peak_bytes,
    )

    kv_per_seq_max = max(1, f4_one_max.kv_cache.per_gpu_allocated_bytes)
    kv_per_seq_p95 = max(1, f4_one_p95.kv_cache.per_gpu_allocated_bytes)
    max_conc_max_len = available_kv_bytes / kv_per_seq_max
    max_conc_p95 = available_kv_bytes / kv_per_seq_p95

    # Effective per-token KV bytes on one GPU at max_model_len (amortising sliding window)
    kv_bytes_per_token_gpu = kv_per_seq_max / cfg.max_model_len
    total_kv_blocks = int(available_kv_bytes // max(1, int(round(kv_bytes_per_token_gpu * cfg.block_size))))
    total_kv_tokens = total_kv_blocks * cfg.block_size

    # Headroom outside vLLM's gpu_memory_utilization pool:
    # Must accommodate CUDA graph capture pool + sidecar VRAM + PyTorch allocator fragmentation slack
    cuda_graph_bytes = estimate_cuda_graph_capture_bytes(
        hidden_size=model.hidden_size,
        num_layers=model.num_layers,
        max_capture_batch=min(cfg.max_num_seqs, 256),
        enforce_eager=cfg.enforce_eager,
    )
    sidecar_bytes = gib_to_bytes(cfg.sidecar_vram_gib)
    # Extra NCCL / driver allocator margin outside vLLM static KV pool
    driver_slack_bytes = int(round(0.025 * physical_bytes)) + (
        int(round(0.5 * BINARY_GIB)) if cfg.tensor_parallel_size > 1 else 0
    )
    headroom_outside_pool = physical_bytes - vllm_pool_bytes
    required_outside_pool = cuda_graph_bytes + sidecar_bytes + driver_slack_bytes

    if available_kv_bytes <= 0 or max_conc_max_len < 1.0:
        errors.append(
            ValidationFinding(
                code="ERR_MAX_MODEL_LEN_EXCEEDS_VRAM",
                severity="ERROR",
                field="max_model_len",
                message=(
                    f"Available KV cache ({bytes_to_gib(available_kv_bytes):.2f} GiB) cannot hold "
                    f"even 1 sequence at max_model_len={cfg.max_model_len:,} "
                    f"(requires {bytes_to_gib(kv_per_seq_max):.2f} GiB/seq; max concurrency = "
                    f"{max_conc_max_len:.2f}x)."
                ),
                remediation=(
                    "Reduce --max-model-len, enable --kv-cache-dtype fp8, increase "
                    "--tensor-parallel-size, or move to a larger VRAM GPU."
                ),
            )
        )

    if headroom_outside_pool < required_outside_pool:
        if not cfg.enforce_eager and headroom_outside_pool < (cuda_graph_bytes + sidecar_bytes):
            errors.append(
                ValidationFinding(
                    code="ERR_SILENT_CUDA_GRAPH_OOM",
                    severity="ERROR",
                    field="gpu_memory_utilization",
                    message=(
                        f"gpu_memory_utilization={cfg.gpu_memory_utilization:.2f} leaves only "
                        f"{bytes_to_gib(headroom_outside_pool):.2f} GiB outside vLLM's KV pool, "
                        f"which is smaller than CUDA graph capture ({bytes_to_gib(cuda_graph_bytes):.2f} GiB) "
                        f"+ sidecars ({cfg.sidecar_vram_gib:.2f} GiB). Boot will OOM silently during "
                        "'Capturing CUDA graphs' after weights load."
                    ),
                    remediation=(
                        "Lower --gpu-memory-utilization (typically 0.85-0.90 without sidecars, "
                        "or <= 0.80 with sidecars), reduce --max-num-seqs, or test with --enforce-eager."
                    ),
                )
            )
        else:
            errors.append(
                ValidationFinding(
                    code="ERR_ZERO_HEADROOM_OOM",
                    severity="ERROR",
                    field="gpu_memory_utilization",
                    message=(
                        f"gpu_memory_utilization={cfg.gpu_memory_utilization:.2f} leaves "
                        f"{bytes_to_gib(headroom_outside_pool):.2f} GiB outside the KV pool vs "
                        f"{bytes_to_gib(required_outside_pool):.2f} GiB needed for CUDA graphs, "
                        "sidecars, NCCL, and allocator slack."
                    ),
                    remediation=(
                        f"Lower --gpu-memory-utilization to <= "
                        f"{max(0.50, round(1.0 - (required_outside_pool / physical_bytes) - 0.01, 2)):.2f}."
                    ),
                )
            )

    # 8. Scheduler / batching / prefix caching sanity checks
    if cfg.max_num_batched_tokens < cfg.max_num_seqs:
        errors.append(
            ValidationFinding(
                code="ERR_BATCHED_TOKENS_LT_SEQS",
                severity="ERROR",
                field="max_num_batched_tokens",
                message=(
                    f"max_num_batched_tokens ({cfg.max_num_batched_tokens}) must be >= "
                    f"max_num_seqs ({cfg.max_num_seqs}) so every running sequence can emit at least 1 token."
                ),
                remediation=f"Set --max-num-batched-tokens >= {cfg.max_num_seqs}.",
            )
        )
    if not cfg.enable_chunked_prefill and cfg.max_num_batched_tokens < cfg.max_model_len:
        warnings.append(
            ValidationFinding(
                code="WARN_NO_CHUNKED_PREFILL_LIMIT",
                severity="WARNING",
                field="enable_chunked_prefill",
                message=(
                    "Chunked prefill is disabled while max_num_batched_tokens < max_model_len; "
                    "vLLM will reject long prompts or inflate prefill activation peaks."
                ),
                remediation="Enable --enable-chunked-prefill (default in vLLM V1) with 4,096-8,192 token chunks.",
            )
        )
    if not cfg.enable_prefix_caching and cfg.workload_expected_prefix_hit >= 0.30:
        warnings.append(
            ValidationFinding(
                code="WARN_PREFIX_CACHING_DISABLED",
                severity="WARNING",
                field="enable_prefix_caching",
                message=(
                    f"Automatic prefix caching is disabled despite {cfg.workload_expected_prefix_hit*100:.0f}% "
                    "expected shared prompt prefix; TTFT and prefill FLOPs will be wasted."
                ),
                remediation="Pass --enable-prefix-caching (default on in vLLM V1).",
            )
        )
    if max_conc_p95 < cfg.workload_target_concurrency:
        warnings.append(
            ValidationFinding(
                code="WARN_CONCURRENCY_BELOW_TARGET",
                severity="WARNING",
                field="workload_target_concurrency",
                message=(
                    f"KV pool supports {max_conc_p95:.1f}x concurrency at p95 length "
                    f"({cfg.workload_p95_seq_len:,} tokens), below target {cfg.workload_target_concurrency}."
                ),
                remediation="Enable FP8 KV cache, raise TP, or add a second replica.",
            )
        )

    return ConfigValidationReport(
        config_name=cfg.name,
        passed=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        framework4_budget=f4_target,
        vllm_pool_bytes=vllm_pool_bytes,
        available_kv_cache_bytes=available_kv_bytes,
        estimated_cuda_graph_bytes=cuda_graph_bytes,
        estimated_headroom_outside_pool_bytes=headroom_outside_pool,
        required_outside_pool_bytes=required_outside_pool,
        max_concurrency_at_max_model_len=max_conc_max_len,
        max_concurrency_at_p95_seq=max_conc_p95,
        kv_bytes_per_token_per_gpu=kv_bytes_per_token_gpu,
        total_kv_tokens_capacity=total_kv_tokens,
        total_kv_blocks_capacity=total_kv_blocks,
    )


def render_cli_args(cfg: VllmServeConfig) -> List[str]:
    """Generate a deterministic `vllm serve` argv list (secrets kept in env, never argv)."""
    args: List[str] = ["vllm", "serve", cfg.model_path]
    if cfg.served_model_name:
        args.extend(["--served-model-name", cfg.served_model_name])
    args.extend(["--host", cfg.host, "--port", str(cfg.port)])
    args.extend(["--dtype", cfg.dtype])
    if cfg.quantization:
        args.extend(["--quantization", cfg.quantization])
    if cfg.kv_cache_dtype != "auto":
        args.extend(["--kv-cache-dtype", cfg.kv_cache_dtype])
    if cfg.tensor_parallel_size > 1:
        args.extend(["--tensor-parallel-size", str(cfg.tensor_parallel_size)])
    args.extend(["--max-model-len", str(cfg.max_model_len)])
    args.extend(["--max-num-seqs", str(cfg.max_num_seqs)])
    args.extend(["--max-num-batched-tokens", str(cfg.max_num_batched_tokens)])
    args.extend(["--gpu-memory-utilization", f"{cfg.gpu_memory_utilization:.2f}"])
    args.extend(["--block-size", str(cfg.block_size)])
    if cfg.enable_prefix_caching:
        args.append("--enable-prefix-caching")
    else:
        args.append("--no-enable-prefix-caching")
    if cfg.enable_chunked_prefill:
        args.append("--enable-chunked-prefill")
    else:
        args.append("--no-enable-chunked-prefill")
    if cfg.enforce_eager:
        args.append("--enforce-eager")
    return args


def render_yaml_config(cfg: VllmServeConfig) -> str:
    """Render a version-controllable `vllm serve --config` YAML file (no inline secrets)."""
    lines = [
        f"# vLLM production serve configuration: {cfg.name}",
        f"# Container image: {cfg.container_image}",
        "# Secret injection: pass VLLM_API_KEY via environment (never store keys in YAML)",
        f"model: {cfg.model_path}",
    ]
    if cfg.served_model_name:
        lines.append(f"served-model-name: {cfg.served_model_name}")
    lines.extend(
        [
            f"host: {cfg.host}",
            f"port: {cfg.port}",
            f"dtype: {cfg.dtype}",
        ]
    )
    if cfg.quantization:
        lines.append(f"quantization: {cfg.quantization}")
    if cfg.kv_cache_dtype != "auto":
        lines.append(f"kv-cache-dtype: {cfg.kv_cache_dtype}")
    lines.extend(
        [
            f"tensor-parallel-size: {cfg.tensor_parallel_size}",
            f"max-model-len: {cfg.max_model_len}",
            f"max-num-seqs: {cfg.max_num_seqs}",
            f"max-num-batched-tokens: {cfg.max_num_batched_tokens}",
            f"gpu-memory-utilization: {cfg.gpu_memory_utilization:.2f}",
            f"block-size: {cfg.block_size}",
            f"enable-prefix-caching: {'true' if cfg.enable_prefix_caching else 'false'}",
            f"enable-chunked-prefill: {'true' if cfg.enable_chunked_prefill else 'false'}",
            f"enforce-eager: {'true' if cfg.enforce_eager else 'false'}",
        ]
    )
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class EconomicsComparison:
    """Break-even comparison of dedicated 1x H100 vLLM vs managed serverless open-weight API."""

    organisation: str
    monthly_input_mtok: float
    monthly_output_mtok: float
    current_api_spend_usd: float
    serverless_monthly_usd: float
    dedicated_gpu_rent_usd: float
    dedicated_ops_fte_usd: float
    dedicated_total_monthly_usd: float
    gpu_effective_utilisation_pct: float
    break_even_input_mtok_gpu_only: float
    break_even_input_mtok_fully_loaded: float
    recommendation: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "organisation": self.organisation,
            "monthly_input_mtok": round(self.monthly_input_mtok, 2),
            "monthly_output_mtok": round(self.monthly_output_mtok, 2),
            "current_api_spend_usd": round(self.current_api_spend_usd, 2),
            "serverless_monthly_usd": round(self.serverless_monthly_usd, 2),
            "dedicated_gpu_rent_usd": round(self.dedicated_gpu_rent_usd, 2),
            "dedicated_ops_fte_usd": round(self.dedicated_ops_fte_usd, 2),
            "dedicated_total_monthly_usd": round(self.dedicated_total_monthly_usd, 2),
            "gpu_effective_utilisation_pct": round(self.gpu_effective_utilisation_pct, 3),
            "break_even_input_mtok_gpu_only": round(self.break_even_input_mtok_gpu_only, 1),
            "break_even_input_mtok_fully_loaded": round(
                self.break_even_input_mtok_fully_loaded, 1
            ),
            "recommendation": self.recommendation,
        }


def evaluate_dedicated_vllm_vs_serverless(
    organisation: str,
    monthly_input_mtok: float,
    monthly_output_mtok: float,
    current_api_spend_usd: float,
    serverless_in_per_mtok: float = 0.15,
    serverless_out_per_mtok: float = 0.60,
    h100_hourly_usd: float = 5.49,  # 730 h * 5.49 ~= USD 4,008/mo (matches Ch 2 ledger)
    hours_per_month: float = 730.0,
    ops_fte_fraction: float = 0.25,
    fte_monthly_usd: float = 2829.0,  # Ch 3 case ledger S-0021 loaded FTE-month
    sustained_output_tps_per_gpu: float = 900.0,
    sustained_prefill_tps_per_gpu: float = 12000.0,
) -> EconomicsComparison:
    """Compare one dedicated rented H100 running vLLM against managed serverless open-weight API."""
    if monthly_input_mtok < 0 or monthly_output_mtok < 0:
        raise ValueError("Token volumes must be non-negative")
    serverless_cost = (
        monthly_input_mtok * serverless_in_per_mtok
        + monthly_output_mtok * serverless_out_per_mtok
    )
    gpu_rent = h100_hourly_usd * hours_per_month
    ops_cost = ops_fte_fraction * fte_monthly_usd
    dedicated_total = gpu_rent + ops_cost

    # Compute physical GPU-seconds consumed by the monthly token volume
    prefill_gpu_s = (monthly_input_mtok * 1e6) / sustained_prefill_tps_per_gpu
    decode_gpu_s = (monthly_output_mtok * 1e6) / sustained_output_tps_per_gpu
    total_gpu_s_avail = hours_per_month * 3600.0
    util_pct = 100.0 * (prefill_gpu_s + decode_gpu_s) / total_gpu_s_avail

    # Blended serverless price per million input tokens holding the output:input ratio fixed
    out_to_in = (monthly_output_mtok / monthly_input_mtok) if monthly_input_mtok > 0 else 0.2
    blended_per_in_mtok = serverless_in_per_mtok + out_to_in * serverless_out_per_mtok
    be_gpu_only = gpu_rent / blended_per_in_mtok
    be_fully_loaded = dedicated_total / blended_per_in_mtok

    if dedicated_total < serverless_cost:
        rec = "DEDICATED_VLLM"
    elif dedicated_total < current_api_spend_usd and serverless_cost < dedicated_total:
        rec = "SERVERLESS_CHEAPER_THAN_DEDICATED_CHECK_SOVEREIGNTY_AND_LATENCY"
    else:
        rec = "DO_NOT_SELF_HOST_VLLM_USE_SERVERLESS_OR_LOCAL_BOX"

    return EconomicsComparison(
        organisation=organisation,
        monthly_input_mtok=monthly_input_mtok,
        monthly_output_mtok=monthly_output_mtok,
        current_api_spend_usd=current_api_spend_usd,
        serverless_monthly_usd=serverless_cost,
        dedicated_gpu_rent_usd=gpu_rent,
        dedicated_ops_fte_usd=ops_cost,
        dedicated_total_monthly_usd=dedicated_total,
        gpu_effective_utilisation_pct=util_pct,
        break_even_input_mtok_gpu_only=be_gpu_only,
        break_even_input_mtok_fully_loaded=be_fully_loaded,
        recommendation=rec,
    )
