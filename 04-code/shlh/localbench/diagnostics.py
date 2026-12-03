"""Symptom-to-root-cause diagnostic engine and artefact/environment drift detector.

Implements the Unit 19 operational troubleshooting decision tree across macOS
Apple Silicon, Windows/WSL2 and Linux CUDA/ROCm, plus Aldermoor's strict digest
and environment verification gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .harness import ProvenanceRecord


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Observable telemetry collected from one local inference session."""

    host_os: str  # "macOS", "Linux", "Windows-WSL2"
    runtime_name: str  # "ollama", "llama.cpp", "lmstudio", "mlx"
    prompt_tokens_client: int
    prompt_tokens_engine: int
    cached_tokens: int
    ctx_window: int
    turn_index: int
    completion_tokens: int
    max_tokens: int
    finish_reason: str  # "stop", "length", "error", "cancelled"
    decode_tps_early: float
    decode_tps_late: float
    gpu_offload_pct: float
    memory_pressure_pct: float
    swap_used_gib: float
    compressed_mem_gib: float
    die_temp_c: float
    power_source: str = "mains"
    power_mode: str = "high_power"
    oom_killed: bool = False
    exit_code: int = 0
    special_token_leak: bool = False
    raw_stop_strings_found: Tuple[str, ...] = ()
    json_valid_rate: float = 1.0
    repetition_ngram_rate: float = 0.02
    kld_vs_fp16: float = 0.03
    sliding_window_size: int = 0  # > 0 if model uses local sliding attention without global coverage


@dataclass(frozen=True)
class DiagnosticFinding:
    """Actionable root-cause diagnosis with telemetry verification and fix."""

    code: str
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "LOW"
    symptom: str
    root_cause: str
    evidence: str
    verify_command: str
    corrective_fix: str
    runbook_section: str


@dataclass(frozen=True)
class DriftItem:
    """Single mismatch detected between pinned lockfile and observed provenance."""

    field_name: str
    expected: str
    observed: str
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "INFO"
    category: str  # "ARTEFACT", "RUNTIME", "CONFIG", "ENVIRONMENT"
    impact: str


@dataclass(frozen=True)
class DriftReport:
    """Summary of provenance comparison and verification gate outcome."""

    expected_fingerprint: str
    observed_fingerprint: str
    strict_airgap: bool
    gate_pass: bool
    critical_count: int
    high_count: int
    medium_count: int
    items: List[DriftItem] = field(default_factory=list)


def diagnose_telemetry(snap: TelemetrySnapshot) -> List[DiagnosticFinding]:
    """Evaluate a TelemetrySnapshot against the Unit 19 diagnostic decision tree.

    Returns findings sorted from highest to lowest severity. If every telemetry
    invariant is healthy, returns a single LOW-severity HEALTHY_BASELINE entry.
    """
    findings: List[DiagnosticFinding] = []

    # 1. Linux / WSL2 OOM killer (SIGKILL = 137)
    if snap.oom_killed or snap.exit_code == 137:
        cmd = (
            "dmesg -T | grep -iE 'killed process|out of memory' | tail -n 10"
            if snap.host_os in {"Linux", "Windows-WSL2"}
            else "log show --predicate 'eventMessage contains \"jetsam\"' --last 15m"
        )
        findings.append(
            DiagnosticFinding(
                code="LINUX_OOM_KILLER",
                severity="CRITICAL",
                symptom="Inference process terminated abruptly without Python/C++ traceback",
                root_cause="OS kernel OOM killer sent SIGKILL (exit 137) after host RAM + swap exhaustion",
                evidence=f"oom_killed={snap.oom_killed}, exit_code={snap.exit_code}, swap_used_gib={snap.swap_used_gib:.2f}",
                verify_command=cmd,
                corrective_fix=(
                    "Reduce num_ctx or num_parallel, quantise KV cache to q8_0, verify WSL2 .wslconfig memory cap, "
                    "and disable --mlock unless free host RAM exceeds 1.25x working set."
                ),
                runbook_section="RB-01",
            )
        )

    # 2. Silent context-window truncation
    if snap.prompt_tokens_client > snap.ctx_window or (
        snap.prompt_tokens_client > 0
        and snap.prompt_tokens_engine > 0
        and snap.prompt_tokens_engine < int(snap.prompt_tokens_client * 0.92)
    ):
        dropped = max(0, snap.prompt_tokens_client - snap.prompt_tokens_engine)
        findings.append(
            DiagnosticFinding(
                code="SILENT_CONTEXT_TRUNCATION",
                severity="CRITICAL",
                symptom="Model ignores early files, system instructions, or document clauses without error",
                root_cause=(
                    f"Client sent {snap.prompt_tokens_client} tokens into ctx_window={snap.ctx_window}; "
                    f"engine processed only {snap.prompt_tokens_engine} tokens (dropped ~{dropped})"
                ),
                evidence=(
                    f"client_tokens={snap.prompt_tokens_client}, engine_prompt_eval={snap.prompt_tokens_engine}, "
                    f"ctx_window={snap.ctx_window}"
                ),
                verify_command=(
                    "ollama show <persona> --modelfile | grep num_ctx  # and compare client tokeniser vs prompt_eval_count"
                ),
                corrective_fix=(
                    "Raise explicit num_ctx in the persona Modelfile or llama-server -c flag within the memory budget, "
                    "and add a client pre-flight guard rejecting prompts where client_tokens > ctx_window - max_tokens."
                ),
                runbook_section="RB-02",
            )
        )

    # 3. Chat template / stop sequence mismatch
    runaway_stop = (
        snap.finish_reason == "length"
        and snap.max_tokens > 0
        and snap.completion_tokens >= snap.max_tokens
        and (snap.special_token_leak or len(snap.raw_stop_strings_found) > 0)
    )
    if snap.special_token_leak or snap.raw_stop_strings_found or runaway_stop:
        leaked = ", ".join(snap.raw_stop_strings_found) if snap.raw_stop_strings_found else "control-token text"
        findings.append(
            DiagnosticFinding(
                code="TEMPLATE_OR_STOP_MISMATCH",
                severity="CRITICAL",
                symptom="Replies emit raw ChatML/Llama control markers, hallucinate the next user turn, or run to max_tokens",
                root_cause="Chat template or EOS/stop-token list disagrees with the model's training format",
                evidence=(
                    f"special_token_leak={snap.special_token_leak}, leaked=({leaked}), "
                    f"finish_reason={snap.finish_reason!r}, completion_tokens={snap.completion_tokens}/{snap.max_tokens}"
                ),
                verify_command="python3 -m shlh.gguf.inspect <model.gguf> --template --eos  # or ollama show --template",
                corrective_fix=(
                    "Pin tokenizer_config.json and chat template hashes in the model lock, explicitly declare every EOS "
                    "marker in the stop list, and assert zero raw special-token substrings in CI tests."
                ),
                runbook_section="RB-03",
            )
        )

    # 4. CPU/GPU split and macOS swap/compressed memory pressure
    if snap.gpu_offload_pct < 100.0 or snap.swap_used_gib >= 0.5 or snap.memory_pressure_pct >= 75.0:
        cmd = (
            "memory_pressure && sysctl vm.swapusage && ollama ps"
            if snap.host_os == "macOS"
            else "nvidia-smi && free -h && ollama ps"
        )
        findings.append(
            DiagnosticFinding(
                code="CPU_GPU_SPLIT_AND_SWAP",
                severity="HIGH",
                symptom="Throughput collapses 3x–10x and desktop UI stutters during generation",
                root_cause=(
                    "Working set exceeds GPU wired limit or VRAM, causing CPU/PCIe layer spill and/or host swap thrashing"
                ),
                evidence=(
                    f"gpu_offload_pct={snap.gpu_offload_pct:.1f}%, swap_used_gib={snap.swap_used_gib:.2f}, "
                    f"compressed_mem_gib={snap.compressed_mem_gib:.2f}, memory_pressure={snap.memory_pressure_pct:.1f}%"
                ),
                verify_command=cmd,
                corrective_fix=(
                    "Verify weights + KV + overhead fits within usable GPU memory and leaves >= 12 GiB for OS/apps on laptops; "
                    "unset OLLAMA_NUM_PARALLEL on single-user laptops and lower num_ctx or select a smaller quant."
                ),
                runbook_section="RB-04",
            )
        )

    # 5. Sustained thermal throttling
    if (
        snap.decode_tps_early > 0
        and (snap.decode_tps_late / snap.decode_tps_early) < 0.85
        and snap.die_temp_c >= 90.0
    ):
        droop_pct = (1.0 - snap.decode_tps_late / snap.decode_tps_early) * 100.0
        cmd = (
            "sudo powermetrics --samplers thermal,gpu_power -i 2000 -n 5"
            if snap.host_os == "macOS"
            else "nvidia-smi --query-gpu=temperature.gpu,clocks_throttle_reasons.hw_thermal_slowdown --format=csv -l 2"
        )
        findings.append(
            DiagnosticFinding(
                code="THERMAL_THROTTLING",
                severity="HIGH",
                symptom="First runs are fast, then decode speed decays steadily during sustained batch or coding sessions",
                root_cause="Sustained prefill/decode power exceeds chassis thermal dissipation, triggering hardware clock throttling",
                evidence=(
                    f"early_tps={snap.decode_tps_early:.2f}, late_tps={snap.decode_tps_late:.2f} "
                    f"(-{droop_pct:.1f}%), die_temp_c={snap.die_temp_c:.1f} C"
                ),
                verify_command=cmd,
                corrective_fix=(
                    "Ensure High Power fan curve, clear intake vents, insert brief cool-down pauses in long batch loops, "
                    "or move sustained batch jobs to a workstation with higher sustained thermal headroom."
                ),
                runbook_section="RB-05",
            )
        )

    # 6. Quantisation artefacts (JSON degradation, repetition loops, KLD spike)
    if (
        snap.json_valid_rate < 0.95
        or snap.repetition_ngram_rate > 0.15
        or snap.kld_vs_fp16 > 0.12
    ):
        findings.append(
            DiagnosticFinding(
                code="QUANTISATION_DEGRADATION",
                severity="HIGH",
                symptom="Structured JSON fails validation, prose enters repetition loops, or domain accuracy regresses",
                root_cause=(
                    "Aggressive quantisation, domain-mismatched importance matrix (imatrix), or wrong sampler/penalty settings"
                ),
                evidence=(
                    f"json_valid_rate={snap.json_valid_rate:.3f}, repetition_4gram={snap.repetition_ngram_rate:.3f}, "
                    f"kld_vs_fp16={snap.kld_vs_fp16:.3f}"
                ),
                verify_command="python3 labs/ch19/run_ch19.py --check-quant  # compare KLD and schema pass-rate vs 16-bit",
                corrective_fix=(
                    "Rebuild quantisation from 16-bit weights using in-domain calibration text, step up from 3-bit/IQ4_XS "
                    "to Q4_K_M or Q6_K/g64, enforce grammar-constrained decoding for JSON, and remove repetition penalties on extractive tasks."
                ),
                runbook_section="RB-06",
            )
        )

    # 7. Sliding-window attention drop (distinct from hard truncation)
    if (
        snap.sliding_window_size > 0
        and snap.prompt_tokens_engine <= snap.ctx_window
        and snap.prompt_tokens_engine > snap.sliding_window_size
    ):
        findings.append(
            DiagnosticFinding(
                code="SLIDING_WINDOW_DROP",
                severity="MEDIUM",
                symptom="Prompt fits num_ctx with zero truncation warnings, yet facts from early prompt positions are missed",
                root_cause=(
                    f"Prompt ({snap.prompt_tokens_engine} tok) exceeds local sliding-window span ({snap.sliding_window_size} tok); "
                    "only global-attention layers retain early tokens"
                ),
                evidence=(
                    f"prompt_tokens_engine={snap.prompt_tokens_engine}, sliding_window_size={snap.sliding_window_size}, "
                    f"ctx_window={snap.ctx_window}"
                ),
                verify_command="jq '{sliding_window, layer_types}' config.json",
                corrective_fix=(
                    "Place critical instructions and extracted case facts near the end of the prompt or repeat key constraints "
                    "inside the sliding window; validate recall at target context length on the golden set."
                ),
                runbook_section="RB-07",
            )
        )

    # 8. Prefix-cache thrashing on multi-turn sessions
    if snap.turn_index >= 2 and snap.prompt_tokens_engine > 0:
        cache_ratio = snap.cached_tokens / snap.prompt_tokens_engine
        if cache_ratio < 0.50:
            findings.append(
                DiagnosticFinding(
                    code="PREFIX_CACHE_THRASH",
                    severity="MEDIUM",
                    symptom="Every conversational turn pays full prefill latency instead of reusing prior KV state",
                    root_cause="Volatile text near top of prompt (timestamp/request ID), single-pair eviction, or slot preemption",
                    evidence=(
                        f"turn={snap.turn_index}, cached_tokens={snap.cached_tokens}/{snap.prompt_tokens_engine} "
                        f"({cache_ratio * 100.0:.1f}%)"
                    ),
                    verify_command="grep -E 'prompt_eval_count|cached_tokens' session_records.jsonl | tail -n 5",
                    corrective_fix=(
                        "Keep the system prompt byte-identical across turns (move dates into the user turn), switch from "
                        "drop-oldest-pair to block-drop history trimming, and dedicate one slot per interactive session."
                    ),
                    runbook_section="RB-08",
                )
            )

    # 9. Power source / mode benchmark contamination
    if snap.power_source != "mains" or snap.power_mode != "high_power":
        findings.append(
            DiagnosticFinding(
                code="POWER_MODE_DEGRADATION",
                severity="MEDIUM",
                symptom="Throughput trails team baseline by 8%–30% on identical hardware and model digests",
                root_cause="Laptop running on battery or reduced power profile caps GPU/SoC power envelope",
                evidence=f"power_source={snap.power_source!r}, power_mode={snap.power_mode!r}",
                verify_command=(
                    "pmset -g batt && pmset -g custom"
                    if snap.host_os == "macOS"
                    else "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
                ),
                corrective_fix="Connect mains power, enable High Power mode, and re-run warm-up + steady-state measurements.",
                runbook_section="RB-09",
            )
        )

    if not findings:
        findings.append(
            DiagnosticFinding(
                code="HEALTHY_BASELINE",
                severity="LOW",
                symptom="No anomalies detected in telemetry snapshot",
                root_cause="Memory, thermal, template, cache and power invariants all within nominal bounds",
                evidence=(
                    f"gpu_offload={snap.gpu_offload_pct:.1f}%, swap={snap.swap_used_gib:.2f} GiB, "
                    f"die_temp={snap.die_temp_c:.1f} C, json_valid={snap.json_valid_rate:.3f}"
                ),
                verify_command="python3 labs/ch19/run_ch19.py --verify-baseline",
                corrective_fix="Record provenance fingerprint alongside benchmark output.",
                runbook_section="RB-00",
            )
        )

    severity_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    findings.sort(key=lambda f: (severity_rank.get(f.severity, 9), f.code))
    return findings


def detect_drift(
    expected: ProvenanceRecord,
    observed: ProvenanceRecord,
    *,
    strict_airgap: bool = False,
) -> DriftReport:
    """Compare a pinned lockfile provenance against an observed runtime record.

    Under strict_airgap=True (Aldermoor change-board policy), only host_id and
    chip_or_gpu may differ between the outside twin and inside air-gap node;
    any CRITICAL, HIGH, or offline-enforcement discrepancy fails the gate.
    """
    items: List[DriftItem] = []

    field_rules: List[Tuple[str, str, str, str]] = [
        ("weights_sha256", "CRITICAL", "ARTEFACT", "Silent hub revision or wrong quant file; output invalid"),
        ("tokenizer_sha256", "CRITICAL", "ARTEFACT", "Tokeniser mismatch alters fertility k and token boundaries"),
        ("template_sha256", "CRITICAL", "ARTEFACT", "Chat template drift risks stop-token leaks or silent prompt change"),
        (
            "generation_profile_fingerprint",
            "CRITICAL",
            "CONFIG",
            "Sampler/budget settings diverged from audited generation profile",
        ),
        ("quant_format", "HIGH", "ARTEFACT", "Quantisation format changed; latency and accuracy not comparable"),
        ("quant_group_size", "HIGH", "ARTEFACT", "Quantisation group size changed; memory traffic and KLD shift"),
        ("runtime_name", "HIGH", "RUNTIME", "Different inference engine"),
        ("runtime_version", "HIGH", "RUNTIME", "Runtime version drift alters kernel performance and defaults"),
        ("backend", "HIGH", "RUNTIME", "Accelerator backend changed"),
        ("kv_cache_dtype", "HIGH", "CONFIG", "KV cache precision changed; affects memory footprint and recall"),
        ("ctx_window", "MEDIUM", "CONFIG", "Context window differs; truncation and KV cache pressure change"),
        ("num_parallel", "MEDIUM", "CONFIG", "Slot concurrency differs; changes KV reservation and memory pressure"),
        ("os_version", "MEDIUM", "ENVIRONMENT", "OS / Metal / driver stack differs across hosts"),
        ("power_source", "MEDIUM", "ENVIRONMENT", "Mains vs battery power alters sustained clocks"),
        ("power_mode", "MEDIUM", "ENVIRONMENT", "OS power profile differs"),
        ("offline_enforced", "CRITICAL" if strict_airgap else "MEDIUM", "ENVIRONMENT", "Offline/no-cloud flag changed"),
    ]

    for fname, severity, category, impact in field_rules:
        exp_val = getattr(expected, fname)
        obs_val = getattr(observed, fname)
        if exp_val != obs_val:
            items.append(
                DriftItem(
                    field_name=fname,
                    expected=str(exp_val),
                    observed=str(obs_val),
                    severity=severity,
                    category=category,
                    impact=impact,
                )
            )

    critical_count = sum(1 for i in items if i.severity == "CRITICAL")
    high_count = sum(1 for i in items if i.severity == "HIGH")
    medium_count = sum(1 for i in items if i.severity == "MEDIUM")

    if strict_airgap:
        gate_pass = (
            critical_count == 0
            and high_count == 0
            and observed.offline_enforced
            and not any(i.field_name in {"os_version", "ctx_window", "num_parallel"} for i in items)
        )
    else:
        gate_pass = critical_count == 0 and high_count == 0

    return DriftReport(
        expected_fingerprint=expected.fingerprint(),
        observed_fingerprint=observed.fingerprint(),
        strict_airgap=strict_airgap,
        gate_pass=gate_pass,
        critical_count=critical_count,
        high_count=high_count,
        medium_count=medium_count,
        items=items,
    )
