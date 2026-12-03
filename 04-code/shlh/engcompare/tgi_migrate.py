"""Deterministic Hugging Face TGI -> vLLM / SGLang flag translator and validator.

Hugging Face Text Generation Inference (TGI) entered maintenance mode in
December 2025. This module parses legacy TGI environment maps or CLI argument
lists, translates them deterministically into vLLM (V1) or SGLang server
invocations, flags semantic traps and unmapped blockers, and validates target
GPU memory headroom prior to cutover.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

TargetEngine = Literal["vllm", "sglang"]
MappingStatus = Literal[
    "EXACT",
    "APPROXIMATE",
    "SEMANTIC_TRAP",
    "OBSOLETE_OR_DROPPED",
    "UNMAPPED_BLOCKER",
]


@dataclass(frozen=True)
class TranslatedFlag:
    """Audit record for one TGI parameter translated to a target engine."""

    tgi_key: str
    tgi_value: str
    status: MappingStatus
    target_flags: tuple[str, ...]
    target_env: dict[str, str]
    note: str


@dataclass(frozen=True)
class MemoryCheckResult:
    """Pre-cutover VRAM feasibility check (decimal GB and binary GiB)."""

    gpu_vram_gib: float
    tensor_parallel_size: int
    total_vram_gib: float
    weights_gib_per_gpu: float
    allocated_static_gib_per_gpu: float
    kv_pool_gib_per_gpu: float
    activation_headroom_gib_per_gpu: float
    feasible: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class MigrationPlan:
    """Complete deterministic output of translating a TGI deployment."""

    target_engine: TargetEngine
    command: tuple[str, ...]
    env_vars: dict[str, str]
    entries: tuple[TranslatedFlag, ...]
    warnings: tuple[str, ...]
    blockers: tuple[str, ...]
    gateway_enforcements: tuple[str, ...]
    is_safe_to_deploy: bool
    memory_check: MemoryCheckResult | None = None


def normalize_tgi_inputs(
    env_map: dict[str, str] | None = None,
    cli_args: list[str] | None = None,
) -> dict[str, str]:
    """Normalise TGI environment variables and CLI flags into uppercase env keys."""
    merged: dict[str, str] = {}
    if env_map:
        for k, v in env_map.items():
            key = k.strip().upper().replace("-", "_")
            merged[key] = str(v).strip()

    if cli_args:
        i = 0
        while i < len(cli_args):
            token = cli_args[i].strip()
            if not token.startswith("--"):
                i += 1
                continue
            body = token[2:]
            if "=" in body:
                raw_k, raw_v = body.split("=", 1)
                merged[raw_k.upper().replace("-", "_")] = raw_v.strip()
                i += 1
            else:
                key = body.upper().replace("-", "_")
                if i + 1 < len(cli_args) and not cli_args[i + 1].startswith("--"):
                    merged[key] = cli_args[i + 1].strip()
                    i += 2
                else:
                    merged[key] = "true"
                    i += 1
    return merged


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(key: str, val: str) -> int:
    try:
        return int(val)
    except ValueError as exc:
        raise ValueError(f"TGI flag {key} expects an integer, got {val!r}") from exc


def _parse_float(key: str, val: str) -> float:
    try:
        return float(val)
    except ValueError as exc:
        raise ValueError(f"TGI flag {key} expects a float, got {val!r}") from exc


def verify_vram_headroom(
    target_engine: TargetEngine,
    gpu_vram_gib: float,
    weights_gb_total: float,
    tensor_parallel_size: int,
    mem_fraction_param: float,
    min_kv_pool_gib_per_gpu: float = 4.0,
    min_activation_headroom_gib: float = 4.0,
) -> MemoryCheckResult:
    """Validate pre-cutover VRAM allocation per GPU.

    Distinguishes decimal GB (10^9 bytes, typical model weight specs) from binary
    GiB (2^30 bytes, CUDA/GPU HBM allocator units: 80 GB H100 ~ 74.51 GiB usable
    or 80 GiB HBM3 depending on datasheet; callers supply explicit GiB).

    Crucially models the architectural difference between:
    - vLLM `--gpu-memory-utilization u`: total ceiling (weights + KV + activations)
      is u * VRAM; remaining (1 - u) * VRAM is left for NCCL/OS/CUDA driver.
      Inside u * VRAM, activations/CUDA graphs reserve ~0.06 * VRAM before KV pool.
    - SGLang `--mem-fraction-static s`: reserves s * VRAM *exclusively* for
      static weights + KV cache pool; dynamic activations and CUDA graphs MUST fit
      strictly inside the remaining (1 - s) * VRAM!
    """
    if gpu_vram_gib <= 0.0 or weights_gb_total <= 0.0 or tensor_parallel_size <= 0:
        raise ValueError("gpu_vram_gib, weights_gb_total, and tensor_parallel_size must be positive")
    if not (0.10 <= mem_fraction_param <= 0.99):
        raise ValueError(f"mem_fraction_param must be in [0.10, 0.99], got {mem_fraction_param}")

    # Convert decimal GB weights -> binary GiB
    gb_to_gib = 1e9 / float(1024**3)
    weights_gib_per_gpu = (weights_gb_total * gb_to_gib) / tensor_parallel_size

    warnings: list[str] = []
    if target_engine == "vllm":
        # vLLM profiles activation peak inside gpu_memory_utilization, leaving ~6%
        # of VRAM (min 3.5 GiB) for activations/CUDA graphs inside the budget and
        # (1 - u) for CUDA context/NCCL.
        cuda_and_nccl_gib = (1.0 - mem_fraction_param) * gpu_vram_gib
        internal_act_reserve = max(3.5, 0.06 * gpu_vram_gib)
        allocated_static = mem_fraction_param * gpu_vram_gib - internal_act_reserve
        kv_pool = allocated_static - weights_gib_per_gpu
        activation_headroom = internal_act_reserve + cuda_and_nccl_gib
        if cuda_and_nccl_gib < 2.0:
            warnings.append(
                f"vLLM --gpu-memory-utilization={mem_fraction_param:.2f} leaves only "
                f"{cuda_and_nccl_gib:.2f} GiB for CUDA driver/NCCL buffers."
            )
    else:
        # SGLang: mem_fraction_static covers ONLY weights + KV cache.
        # Dynamic activations + CUDA graphs + NCCL share (1 - s) * VRAM.
        allocated_static = mem_fraction_param * gpu_vram_gib
        kv_pool = allocated_static - weights_gib_per_gpu
        activation_headroom = (1.0 - mem_fraction_param) * gpu_vram_gib
        if activation_headroom < min_activation_headroom_gib:
            warnings.append(
                f"SGLang --mem-fraction-static={mem_fraction_param:.2f} leaves only "
                f"{activation_headroom:.2f} GiB for dynamic activations & CUDA graphs "
                f"(minimum recommended: {min_activation_headroom_gib:.2f} GiB); OOM risk during prefill."
            )

    if kv_pool < min_kv_pool_gib_per_gpu:
        warnings.append(
            f"Remaining KV cache pool is {kv_pool:.2f} GiB/GPU "
            f"(below {min_kv_pool_gib_per_gpu:.2f} GiB minimum); reduce weights precision or increase TP."
        )

    feasible = (kv_pool >= min_kv_pool_gib_per_gpu) and (
        activation_headroom >= min_activation_headroom_gib
    )

    return MemoryCheckResult(
        gpu_vram_gib=round(gpu_vram_gib, 3),
        tensor_parallel_size=tensor_parallel_size,
        total_vram_gib=round(gpu_vram_gib * tensor_parallel_size, 3),
        weights_gib_per_gpu=round(weights_gib_per_gpu, 3),
        allocated_static_gib_per_gpu=round(allocated_static, 3),
        kv_pool_gib_per_gpu=round(kv_pool, 3),
        activation_headroom_gib_per_gpu=round(activation_headroom, 3),
        feasible=feasible,
        warnings=tuple(warnings),
    )


def translate_tgi_config(
    target_engine: TargetEngine,
    env_map: dict[str, str] | None = None,
    cli_args: list[str] | None = None,
    *,
    strict_osi_airgap: bool = False,
    gpu_vram_gib: float | None = None,
    weights_gb_total: float | None = None,
) -> MigrationPlan:
    """Translate a legacy TGI configuration into a validated vLLM or SGLang plan.

    Catches unmapped flags, unsupported quantisation backends (e.g., EETQ),
    SGLang static-memory OOM traps, missing tensor-parallel shard counts,
    context-budget contradictions, and security/air-gap policy violations.
    """
    if target_engine not in ("vllm", "sglang"):
        raise ValueError(f"Unsupported target_engine: {target_engine!r}")

    cfg = normalize_tgi_inputs(env_map=env_map, cli_args=cli_args)
    entries: list[TranslatedFlag] = []
    cmd_flags: list[str] = []
    target_env: dict[str, str] = {}
    warnings: list[str] = []
    blockers: list[str] = []
    gateway_rules: list[str] = []

    # Model identifier is mandatory
    model_id = cfg.get("MODEL_ID")
    if not model_id:
        blockers.append("MODEL_ID is missing; cannot construct target server command.")
    else:
        if target_engine == "vllm":
            cmd_flags.extend(["vllm", "serve", model_id])
            entries.append(
                TranslatedFlag(
                    "MODEL_ID",
                    model_id,
                    "EXACT",
                    ("vllm", "serve", model_id),
                    {},
                    "Positional model argument in vLLM CLI.",
                )
            )
        else:
            cmd_flags.extend(["python3", "-m", "sglang.launch_server", "--model-path", model_id])
            entries.append(
                TranslatedFlag(
                    "MODEL_ID",
                    model_id,
                    "EXACT",
                    ("--model-path", model_id),
                    {},
                    "Mapped to SGLang --model-path.",
                )
            )

    # Cross-flag validation: MAX_INPUT_TOKENS / MAX_INPUT_LENGTH vs MAX_TOTAL_TOKENS
    max_input_raw = cfg.get("MAX_INPUT_TOKENS") or cfg.get("MAX_INPUT_LENGTH")
    max_total_raw = cfg.get("MAX_TOTAL_TOKENS")
    if max_input_raw and max_total_raw:
        mi = _parse_int("MAX_INPUT_TOKENS", max_input_raw)
        mt = _parse_int("MAX_TOTAL_TOKENS", max_total_raw)
        if mi >= mt:
            blockers.append(
                f"Invalid TGI token budget: MAX_INPUT_TOKENS ({mi}) >= MAX_TOTAL_TOKENS ({mt}); "
                "leaves zero room for generated output tokens."
            )

    # Cross-flag validation: SHARDED vs NUM_SHARD
    sharded = _parse_bool(cfg["SHARDED"]) if "SHARDED" in cfg else False
    num_shard = _parse_int("NUM_SHARD", cfg["NUM_SHARD"]) if "NUM_SHARD" in cfg else None
    if sharded and (num_shard is None or num_shard < 2):
        blockers.append(
            "SHARDED=true was set without NUM_SHARD >= 2; vLLM and SGLang require an explicit "
            "tensor-parallel degree (--tensor-parallel-size / --tp-size)."
        )
    tp_size = num_shard if num_shard is not None else 1

    # Track memory fraction for VRAM check
    resolved_mem_fraction = 0.90 if target_engine == "vllm" else 0.84

    # Deterministic iteration over all keys except MODEL_ID (already placed first)
    for key in sorted(cfg.keys()):
        if key == "MODEL_ID":
            continue
        val = cfg[key]

        if key == "REVISION":
            flag = "--revision"
            cmd_flags.extend([flag, val])
            entries.append(
                TranslatedFlag(key, val, "EXACT", (flag, val), {}, "Pins exact checkpoint revision.")
            )

        elif key == "PORT":
            port_i = _parse_int(key, val)
            cmd_flags.extend(["--port", str(port_i)])
            entries.append(
                TranslatedFlag(key, val, "EXACT", ("--port", str(port_i)), {}, "HTTP listening port.")
            )

        elif key == "HOSTNAME":
            cmd_flags.extend(["--host", val])
            entries.append(
                TranslatedFlag(key, val, "EXACT", ("--host", val), {}, "Bind interface address.")
            )

        elif key == "DTYPE":
            dtype_map = {
                "bfloat16": "bfloat16",
                "float16": "float16",
                "float32": "float32",
                "auto": "auto",
            }
            norm_dt = dtype_map.get(val.lower())
            if norm_dt is None:
                blockers.append(f"Unsupported DTYPE value {val!r}.")
                entries.append(
                    TranslatedFlag(key, val, "UNMAPPED_BLOCKER", (), {}, "Unrecognised dtype.")
                )
            else:
                cmd_flags.extend(["--dtype", norm_dt])
                entries.append(
                    TranslatedFlag(key, val, "EXACT", ("--dtype", norm_dt), {}, "Weight/activation dtype.")
                )

        elif key == "NUM_SHARD":
            n = _parse_int(key, val)
            flag = "--tensor-parallel-size" if target_engine == "vllm" else "--tp-size"
            cmd_flags.extend([flag, str(n)])
            entries.append(
                TranslatedFlag(key, val, "EXACT", (flag, str(n)), {}, "Tensor-parallel GPU count.")
            )

        elif key == "SHARDED":
            # Handled jointly with NUM_SHARD above
            note = (
                "Explicitly replaced by tensor-parallel size flag; no boolean sharded switch exists."
            )
            entries.append(TranslatedFlag(key, val, "APPROXIMATE", (), {}, note))

        elif key == "MAX_TOTAL_TOKENS":
            mt = _parse_int(key, val)
            flag = "--max-model-len" if target_engine == "vllm" else "--context-length"
            cmd_flags.extend([flag, str(mt)])
            entries.append(
                TranslatedFlag(
                    key,
                    val,
                    "EXACT",
                    (flag, str(mt)),
                    {},
                    "Caps combined prompt + completion tokens per request.",
                )
            )

        elif key in ("MAX_INPUT_TOKENS", "MAX_INPUT_LENGTH"):
            mi = _parse_int(key, val)
            msg = (
                f"Enforce max_input_tokens <= {mi} in the API gateway; neither vLLM nor SGLang "
                "enforces a separate input-only cap below --max-model-len / --context-length."
            )
            gateway_rules.append(msg)
            warnings.append(f"{key}={mi}: {msg}")
            entries.append(
                TranslatedFlag(
                    key,
                    val,
                    "SEMANTIC_TRAP",
                    (),
                    {},
                    "No 1:1 engine flag; failing to guard input length at the gateway lets long prompts starve output tokens.",
                )
            )

        elif key == "MAX_BATCH_PREFILL_TOKENS":
            mbp = _parse_int(key, val)
            if target_engine == "vllm":
                tflags = ("--max-num-batched-tokens", str(mbp))
                note = (
                    "Maps to chunked-prefill token budget in vLLM V1; note that vLLM V1 interleaves "
                    "decode tokens into the same token budget."
                )
            else:
                tflags = ("--chunked-prefill-size", str(mbp))
                note = (
                    "Maps to SGLang chunked prefill slice size; monitor TTFT vs ITL trade-off "
                    "on long contexts."
                )
            cmd_flags.extend(tflags)
            entries.append(TranslatedFlag(key, val, "APPROXIMATE", tflags, {}, note))

        elif key == "MAX_CONCURRENT_REQUESTS":
            mcr = _parse_int(key, val)
            if target_engine == "vllm":
                tflags = ("--max-num-seqs", str(mcr))
            else:
                tflags = ("--max-running-requests", str(mcr))
            cmd_flags.extend(tflags)
            msg = (
                f"TGI MAX_CONCURRENT_REQUESTS={mcr} was an HTTP admission cap (returning 429 on overflow); "
                f"{tflags[0]} caps active GPU batch sequences while extra HTTP requests queue inside the server. "
                "Configure a gateway concurrency limit if hard 429 shedding is required."
            )
            warnings.append(msg)
            gateway_rules.append(f"Configure HTTP admission cap <= {mcr} at gateway for 429 load-shedding parity.")
            entries.append(TranslatedFlag(key, val, "SEMANTIC_TRAP", tflags, {}, msg))

        elif key == "CUDA_MEMORY_FRACTION":
            frac = _parse_float(key, val)
            if target_engine == "vllm":
                resolved_mem_fraction = frac
                tflags = ("--gpu-memory-utilization", f"{frac:.2f}")
                cmd_flags.extend(tflags)
                entries.append(
                    TranslatedFlag(
                        key,
                        val,
                        "EXACT",
                        tflags,
                        {},
                        "Direct ceiling on total GPU VRAM used by weights + KV cache + activations.",
                    )
                )
            else:
                # Classic production OOM trap: SGLang --mem-fraction-static excludes dynamic activations!
                safe_static = round(min(frac - 0.06, 0.86), 2)
                resolved_mem_fraction = safe_static
                tflags = ("--mem-fraction-static", f"{safe_static:.2f}")
                cmd_flags.extend(tflags)
                msg = (
                    f"SEMANTIC TRAP: TGI CUDA_MEMORY_FRACTION={frac:.2f} caps ALL GPU memory, "
                    "whereas SGLang --mem-fraction-static reserves memory ONLY for static weights + KV pool "
                    f"(leaving 1-s for activations & CUDA graphs). Auto-derated to {safe_static:.2f} "
                    "to prevent prefill OOM."
                )
                warnings.append(msg)
                entries.append(TranslatedFlag(key, val, "SEMANTIC_TRAP", tflags, {}, msg))

        elif key == "QUANTIZE":
            q = val.lower()
            if q == "eetq":
                msg = (
                    "QUANTIZE=eetq (TGI-specific W8A16 kernel) is unsupported in both vLLM and SGLang; "
                    "re-export checkpoint to FP8 (W8A8) or AWQ/GPTQ before cutover."
                )
                blockers.append(msg)
                entries.append(TranslatedFlag(key, val, "UNMAPPED_BLOCKER", (), {}, msg))
            elif q in ("fp8", "awq", "gptq", "marlin", "gptq_marlin"):
                if target_engine == "vllm":
                    tflags = ("--quantization", q)
                else:
                    tflags = ("--quantization", q)
                cmd_flags.extend(tflags)
                if q == "fp8":
                    msg = (
                        "Verify checkpoint FP8 scaling format (block-wise vs per-tensor dynamic): "
                        "TGI dynamic online FP8 differs numerically from pre-calibrated FP8 checkpoints."
                    )
                    warnings.append(msg)
                    entries.append(TranslatedFlag(key, val, "SEMANTIC_TRAP", tflags, {}, msg))
                else:
                    entries.append(
                        TranslatedFlag(key, val, "EXACT", tflags, {}, f"Mapped {q} quantisation backend.")
                    )
            elif q in ("bitsandbytes", "bitsandbytes-nf4", "bitsandbytes-fp4"):
                if target_engine == "vllm":
                    tflags = ("--quantization", "bitsandbytes", "--load-format", "bitsandbytes")
                    cmd_flags.extend(tflags)
                    msg = (
                        f"TGI QUANTIZE={q} translated to vLLM bitsandbytes; expect major throughput "
                        "loss on Hopper/Blackwell GPUs compared with FP8 or AWQ Marlin."
                    )
                    warnings.append(msg)
                    entries.append(TranslatedFlag(key, val, "SEMANTIC_TRAP", tflags, {}, msg))
                else:
                    msg = (
                        f"QUANTIZE={q} is not a production-recommended path in SGLang; "
                        "re-quantise to FP8 or AWQ for SGLang deployment."
                    )
                    blockers.append(msg)
                    entries.append(TranslatedFlag(key, val, "UNMAPPED_BLOCKER", (), {}, msg))
            else:
                msg = f"Unrecognised TGI QUANTIZE backend {val!r}."
                blockers.append(msg)
                entries.append(TranslatedFlag(key, val, "UNMAPPED_BLOCKER", (), {}, msg))

        elif key == "PREFIX_CACHING":
            enabled = _parse_bool(val)
            if target_engine == "vllm":
                tflags = ("--enable-prefix-caching",) if enabled else ("--no-enable-prefix-caching",)
                cmd_flags.extend(tflags)
                entries.append(
                    TranslatedFlag(key, val, "EXACT", tflags, {}, "vLLM Automatic Prefix Caching toggle.")
                )
            else:
                # SGLang enables RadixAttention by default!
                tflags = () if enabled else ("--disable-radix-cache",)
                cmd_flags.extend(tflags)
                note = (
                    "RadixAttention prefix caching is enabled by default in SGLang (no flag needed)."
                    if enabled
                    else "Mapped to --disable-radix-cache."
                )
                entries.append(TranslatedFlag(key, val, "EXACT", tflags, {}, note))

        elif key == "TRUST_REMOTE_CODE":
            if _parse_bool(val):
                cmd_flags.append("--trust-remote-code")
                if strict_osi_airgap:
                    msg = (
                        "POLICY BLOCKER: TRUST_REMOTE_CODE=true executes unreviewed Python from model "
                        "repositories and is forbidden under strict air-gap / OSI change control."
                    )
                    blockers.append(msg)
                    entries.append(
                        TranslatedFlag(key, val, "UNMAPPED_BLOCKER", ("--trust-remote-code",), {}, msg)
                    )
                else:
                    msg = (
                        "TRUST_REMOTE_CODE=true carried forward; pin exact commit REVISION and audit "
                        "modelling Python files before production promotion."
                    )
                    warnings.append(msg)
                    entries.append(
                        TranslatedFlag(key, val, "SEMANTIC_TRAP", ("--trust-remote-code",), {}, msg)
                    )
            else:
                entries.append(
                    TranslatedFlag(key, val, "EXACT", (), {}, "Default safe mode (remote code disabled).")
                )

        elif key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            target_env["HF_TOKEN"] = val
            entries.append(
                TranslatedFlag(
                    key,
                    "<redacted>",
                    "EXACT",
                    (),
                    {"HF_TOKEN": "<redacted>"},
                    "Passed via environment variable (never CLI args) to keep secrets out of process lists.",
                )
            )

        elif key in ("WAITING_SERVED_RATIO", "MAX_WAITING_TOKENS"):
            if target_engine == "sglang" and key == "WAITING_SERVED_RATIO":
                msg = (
                    f"TGI {key}={val} has no exact equivalent; SGLang uses --schedule-policy (lpm/fcfs) "
                    "and --schedule-conservativeness to balance prefill vs decode queueing."
                )
            else:
                msg = (
                    f"TGI {key}={val} reflects TGI's continuous-batching queue heuristic; vLLM V1 uses "
                    "unified chunked prefill (--max-num-batched-tokens + --max-num-seqs) instead."
                )
            warnings.append(msg)
            entries.append(TranslatedFlag(key, val, "APPROXIMATE", (), {}, msg))

        elif key == "SPECULATE":
            k = _parse_int(key, val)
            msg = (
                f"TGI SPECULATE={k} used Medusa/n-gram TGI hooks; configure explicit speculative "
                "decoding method (ngram/eagle3/mtp) and batch bypass threshold B_cut in target engine."
            )
            warnings.append(msg)
            entries.append(TranslatedFlag(key, val, "SEMANTIC_TRAP", (), {}, msg))

        elif key == "LORA_ADAPTERS":
            if target_engine == "vllm":
                tflags = ("--enable-lora", "--lora-modules", val)
                cmd_flags.extend(tflags)
                entries.append(
                    TranslatedFlag(
                        key,
                        val,
                        "APPROXIMATE",
                        tflags,
                        {},
                        "Verify --max-lora-rank and --max-loras match adapter dimensions.",
                    )
                )
            else:
                tflags = ("--lora-paths", val)
                cmd_flags.extend(tflags)
                entries.append(
                    TranslatedFlag(
                        key,
                        val,
                        "APPROXIMATE",
                        tflags,
                        {},
                        "SGLang multi-LoRA syntax differs from TGI comma-separated hub IDs; verify adapter paths.",
                    )
                )

        elif key == "PROMETHEUS_PORT":
            msg = (
                f"TGI exported metrics on a separate PROMETHEUS_PORT={val}; vLLM and SGLang expose "
                "/metrics on the primary HTTP server port (SGLang requires --enable-metrics). "
                "Update Prometheus ServiceMonitor / scrape port and metric name mappings!"
            )
            warnings.append(msg)
            if target_engine == "sglang":
                cmd_flags.append("--enable-metrics")
                tflags = ("--enable-metrics",)
            else:
                tflags = ()
            entries.append(TranslatedFlag(key, val, "SEMANTIC_TRAP", tflags, {}, msg))

        elif key == "OTLP_ENDPOINT":
            if target_engine == "vllm":
                tflags = ("--otlp-traces-endpoint", val)
                cmd_flags.extend(tflags)
                entries.append(
                    TranslatedFlag(key, val, "EXACT", tflags, {}, "OpenTelemetry trace export endpoint.")
                )
            else:
                tflags = ("--enable-trace", "--otlp-traces-endpoint", val)
                cmd_flags.extend(tflags)
                entries.append(
                    TranslatedFlag(key, val, "EXACT", tflags, {}, "OpenTelemetry trace export endpoint.")
                )

        elif key == "CORS_ALLOW_ORIGIN":
            if target_engine == "vllm":
                tflags = ("--allowed-origins", f'["{val}"]')
                cmd_flags.extend(tflags)
                entries.append(
                    TranslatedFlag(key, val, "APPROXIMATE", tflags, {}, "vLLM expects JSON array of origins.")
                )
            else:
                gateway_rules.append(f"Terminate CORS header Access-Control-Allow-Origin={val} at reverse proxy.")
                entries.append(
                    TranslatedFlag(
                        key,
                        val,
                        "OBSOLETE_OR_DROPPED",
                        (),
                        {},
                        "Terminate CORS at API gateway / ingress for SGLang.",
                    )
                )

        elif key in ("VALIDATION_WORKERS", "MAX_BEST_OF", "MAX_STOP_SEQUENCES", "JSON_OUTPUT", "DISABLE_CUSTOM_KERNELS"):
            note_map = {
                "VALIDATION_WORKERS": "vLLM V1 / SGLang run tokenisation in dedicated async subprocesses automatically.",
                "MAX_BEST_OF": "Legacy beam/best_of cap; enforce n <= 1 at gateway if disallowing multi-sample fan-out.",
                "MAX_STOP_SEQUENCES": "Enforce stop-sequence count limit at API gateway if required.",
                "JSON_OUTPUT": "Structured logging configured via engine logging config JSON rather than TGI boolean.",
                "DISABLE_CUSTOM_KERNELS": "Debug escape hatch dropped; use --enforce-eager (vLLM) or --disable-cuda-graph (SGLang) only for diagnostics.",
            }
            entries.append(
                TranslatedFlag(key, val, "OBSOLETE_OR_DROPPED", (), {}, note_map[key])
            )

        else:
            msg = f"Unmapped TGI flag {key}={val!r}; manual engineering review required before cutover."
            blockers.append(msg)
            entries.append(TranslatedFlag(key, val, "UNMAPPED_BLOCKER", (), {}, msg))

    # Optional pre-cutover VRAM feasibility check
    mem_check: MemoryCheckResult | None = None
    if gpu_vram_gib is not None and weights_gb_total is not None:
        mem_check = verify_vram_headroom(
            target_engine=target_engine,
            gpu_vram_gib=gpu_vram_gib,
            weights_gb_total=weights_gb_total,
            tensor_parallel_size=tp_size,
            mem_fraction_param=resolved_mem_fraction,
        )
        warnings.extend(mem_check.warnings)
        if not mem_check.feasible:
            blockers.append(
                f"Pre-cutover VRAM check FAILED on {tp_size}x {gpu_vram_gib:.1f} GiB GPU: "
                f"KV pool={mem_check.kv_pool_gib_per_gpu:.2f} GiB, "
                f"activation headroom={mem_check.activation_headroom_gib_per_gpu:.2f} GiB."
            )

    return MigrationPlan(
        target_engine=target_engine,
        command=tuple(cmd_flags),
        env_vars=target_env,
        entries=tuple(entries),
        warnings=tuple(warnings),
        blockers=tuple(blockers),
        gateway_enforcements=tuple(gateway_rules),
        is_safe_to_deploy=len(blockers) == 0,
        memory_check=mem_check,
    )
