"""Preemption-thrash and ITL-jitter telemetry diagnostic engine.

Ingests live or simulated Prometheus-style serving-engine telemetry snapshots and
isolates root causes with single-variable, hypothesis-driven next actions rather than
multi-flag cargo-culting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from shlh.slotune.model import SLOContract, ServerFlags, SimulationResult


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Engine telemetry snapshot matching standard vLLM / SGLang Prometheus metrics."""

    profile_name: str
    kv_cache_usage_pct: float  # 0..100+
    preemptions_per_1k_requests: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p50_itl_ms: float
    p95_itl_ms: float
    p99_itl_ms: float
    prefix_cache_hit_rate: float  # 0..1
    potential_prefix_hit_rate: float  # Workload ceiling from prompt telemetry
    num_requests_running: int
    num_requests_waiting: int
    enforce_eager: bool
    cuda_graph_max_bs: int
    enable_chunked_prefill: bool
    max_num_batched_tokens: int
    kv_cache_dtype: str
    speculative_enabled: bool
    spec_effective_speedup: float
    vram_headroom_gb: float


@dataclass(frozen=True)
class DiagnosticFinding:
    """Single actionable diagnostic finding tied to an explicit telemetry signature."""

    code: str
    severity: str  # 'CRITICAL', 'WARNING', 'INFO'
    title: str
    evidence: str
    single_variable_hypothesis: str
    recommended_flag_change: str


@dataclass(frozen=True)
class DiagnosisReport:
    """Structured triage report prioritising root causes by severity."""

    profile_name: str
    healthy: bool
    itl_jitter_ratio_p99_p50: float
    itl_jitter_ratio_p95_p50: float
    findings: tuple[DiagnosticFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "healthy": self.healthy,
            "itl_jitter_ratio_p99_p50": self.itl_jitter_ratio_p99_p50,
            "itl_jitter_ratio_p95_p50": self.itl_jitter_ratio_p95_p50,
            "findings": [asdict(f) for f in self.findings],
        }


def snapshot_from_simulation(
    profile_name: str,
    sim: SimulationResult,
    potential_prefix_hit_rate: float,
    target_concurrency: int,
) -> TelemetrySnapshot:
    """Convert a SimulationResult into a Prometheus-compatible TelemetrySnapshot."""
    f = sim.flags
    running = sim.effective_batch_size
    waiting = max(0, target_concurrency - running)
    return TelemetrySnapshot(
        profile_name=profile_name,
        kv_cache_usage_pct=round(sim.kv_utilisation * 100.0, 2),
        preemptions_per_1k_requests=sim.preemption_rate_per_1k,
        p50_ttft_ms=sim.p50_ttft_ms,
        p95_ttft_ms=sim.p95_ttft_ms,
        p50_itl_ms=sim.p50_itl_ms,
        p95_itl_ms=sim.p95_itl_ms,
        p99_itl_ms=sim.p99_itl_ms,
        prefix_cache_hit_rate=sim.effective_prefix_hit_rate,
        potential_prefix_hit_rate=potential_prefix_hit_rate,
        num_requests_running=running,
        num_requests_waiting=waiting,
        enforce_eager=bool(f["enforce_eager"]),
        cuda_graph_max_bs=int(f["cuda_graph_max_bs"]),
        enable_chunked_prefill=bool(f["enable_chunked_prefill"]),
        max_num_batched_tokens=int(f["max_num_batched_tokens"]),
        kv_cache_dtype=str(f["kv_cache_dtype"]),
        speculative_enabled=bool(f["speculative_enabled"]),
        spec_effective_speedup=sim.spec_effective_speedup,
        vram_headroom_gb=float(sim.vram["unreserved_headroom_gb"]),
    )


def diagnose_telemetry(
    snap: TelemetrySnapshot,
    slo: SLOContract,
) -> DiagnosisReport:
    """Run deterministic preemption-thrash, ITL-jitter, and flag-pathology detectors."""
    findings: list[DiagnosticFinding] = []
    jitter_99 = snap.p99_itl_ms / max(0.01, snap.p50_itl_ms)
    jitter_95 = snap.p95_itl_ms / max(0.01, snap.p50_itl_ms)

    # 1. KV-cache preemption thrash detector
    if (
        snap.preemptions_per_1k_requests > slo.max_preemption_rate_per_1k
        or snap.kv_cache_usage_pct >= 88.0
    ):
        sev = "CRITICAL" if snap.preemptions_per_1k_requests > max(20.0, slo.max_preemption_rate_per_1k * 2.0) else "WARNING"
        if snap.kv_cache_dtype == "bf16":
            rec = "Enable --kv-cache-dtype fp8 (after golden-set gate) OR reduce --max-num-seqs by 25%"
        else:
            rec = "Reduce --max-num-seqs by 25% or raise --gpu-memory-utilization within VRAM headroom floor"
        findings.append(
            DiagnosticFinding(
                code="KV_PREEMPTION_THRASH",
                severity=sev,
                title="KV-cache saturation and preemption thrashing",
                evidence=(
                    f"kv_cache_usage={snap.kv_cache_usage_pct:.1f}%, "
                    f"preemptions={snap.preemptions_per_1k_requests:.1f}/1k requests "
                    f"(SLO <= {slo.max_preemption_rate_per_1k:.1f}/1k)"
                ),
                single_variable_hypothesis=(
                    "Active concurrent sequences exceed KV block pool capacity during length bursts, "
                    "triggering evictions and wasted prefix recomputation."
                ),
                recommended_flag_change=rec,
            )
        )

    # 2. Monolithic prefill head-of-line decode stall
    if not snap.enable_chunked_prefill and (jitter_99 >= 2.2 or snap.p95_itl_ms > slo.max_p95_itl_ms):
        findings.append(
            DiagnosticFinding(
                code="MONOLITHIC_PREFILL_STALL",
                severity="CRITICAL",
                title="Head-of-line decode freeze from disabled chunked prefill",
                evidence=(
                    f"enable_chunked_prefill=False; p99/p50 ITL jitter={jitter_99:.2f}x "
                    f"(p50={snap.p50_itl_ms:.2f} ms, p99={snap.p99_itl_ms:.2f} ms)"
                ),
                single_variable_hypothesis=(
                    "Long uncached prompts execute monolithically, pausing every active decode "
                    "sequence for the full prompt prefill duration."
                ),
                recommended_flag_change="Enable --enable-chunked-prefill with --max-num-batched-tokens 2048",
            )
        )

    # 3. Oversized chunked-prefill token budget causing ITL jitter
    if (
        snap.enable_chunked_prefill
        and (jitter_99 >= 1.85 or snap.p95_itl_ms > slo.max_p95_itl_ms)
        and snap.max_num_batched_tokens > 2048
    ):
        next_budget = max(1024, snap.max_num_batched_tokens // 2)
        findings.append(
            DiagnosticFinding(
                code="CHUNKED_PREFILL_ITL_JITTER",
                severity="CRITICAL" if snap.p95_itl_ms > slo.max_p95_itl_ms else "WARNING",
                title="Oversized prefill token budget inflating decode ITL jitter",
                evidence=(
                    f"max_num_batched_tokens={snap.max_num_batched_tokens}; "
                    f"p95_itl={snap.p95_itl_ms:.2f} ms (SLO <= {slo.max_p95_itl_ms:.1f} ms), "
                    f"p99/p50 jitter={jitter_99:.2f}x"
                ),
                single_variable_hypothesis=(
                    "Large prefill chunks piggybacking on decode steps stretch mixed-step duration "
                    "beyond the interactive ITL envelope."
                ),
                recommended_flag_change=f"Halve --max-num-batched-tokens to {next_budget} and re-verify p95 TTFT vs p95 ITL",
            )
        )

    # 4. CUDA graph bypass / eager-mode launch-latency penalty
    if snap.enforce_eager or snap.num_requests_running > snap.cuda_graph_max_bs:
        reason = (
            "enforce_eager=True"
            if snap.enforce_eager
            else f"running_seqs={snap.num_requests_running} > cuda_graph_max_bs={snap.cuda_graph_max_bs}"
        )
        sev = "CRITICAL" if snap.p95_itl_ms > slo.max_p95_itl_ms else "WARNING"
        findings.append(
            DiagnosticFinding(
                code="CUDA_GRAPH_BYPASS",
                severity=sev,
                title="Per-layer kernel launch overhead from eager execution",
                evidence=(
                    f"{reason}; p50_itl={snap.p50_itl_ms:.2f} ms, p95_itl={snap.p95_itl_ms:.2f} ms"
                ),
                single_variable_hypothesis=(
                    "Uncaptured decode steps pay Python/CUDA dispatch latency across every layer, "
                    "adding several milliseconds to baseline ITL."
                ),
                recommended_flag_change=(
                    "Remove --enforce-eager and set --cudagraph-capture-sizes / max capture >= max_num_seqs"
                ),
            )
        )

    # 5. Speculative decoding roofline overload
    if snap.speculative_enabled and snap.spec_effective_speedup < 1.0:
        findings.append(
            DiagnosticFinding(
                code="SPECULATIVE_ROOFLINE_OVERLOAD",
                severity="CRITICAL",
                title="Speculative decoding degrading throughput past hardware ridge point",
                evidence=(
                    f"speculative_enabled=True at running_seqs={snap.num_requests_running}; "
                    f"effective_speedup={snap.spec_effective_speedup:.3f}x (< 1.0x)"
                ),
                single_variable_hypothesis=(
                    "Parallel verification of B*(K+1) candidate tokens pushes the GPU compute-bound "
                    "while rejected tokens waste real FLOPs."
                ),
                recommended_flag_change="Disable speculative decoding on this batch pool (or enforce dynamic batch cutoff)",
            )
        )

    # 6. Prefix cache eviction / disabled APC
    if snap.potential_prefix_hit_rate >= 0.40 and (
        snap.prefix_cache_hit_rate < 0.50 * snap.potential_prefix_hit_rate
    ):
        findings.append(
            DiagnosticFinding(
                code="PREFIX_CACHE_UNDERUTILISED",
                severity="WARNING",
                title="Automatic prefix cache hit rate far below workload reuse potential",
                evidence=(
                    f"observed_hit_rate={snap.prefix_cache_hit_rate:.2%} vs "
                    f"potential={snap.potential_prefix_hit_rate:.2%}; p95_ttft={snap.p95_ttft_ms:.1f} ms"
                ),
                single_variable_hypothesis=(
                    "Either automatic prefix caching is disabled, prompt prefixes are non-deterministic, "
                    "or KV pool pressure is evicting warm prefix blocks between turns."
                ),
                recommended_flag_change="Enable --enable-prefix-caching, audit prompt prefix stability, and expand KV headroom (e.g. FP8 KV)",
            )
        )

    # 7. Admission queue starvation (max_num_seqs too low for concurrency)
    if snap.num_requests_waiting > 0 and snap.p95_ttft_ms > slo.max_p95_ttft_ms:
        findings.append(
            DiagnosticFinding(
                code="ADMISSION_QUEUE_STARVATION",
                severity="CRITICAL",
                title="Requests queueing at admission cap inflate p95 TTFT",
                evidence=(
                    f"waiting={snap.num_requests_waiting}, running={snap.num_requests_running}; "
                    f"p95_ttft={snap.p95_ttft_ms:.1f} ms (SLO <= {slo.max_p95_ttft_ms:.1f} ms)"
                ),
                single_variable_hypothesis=(
                    "max_num_seqs caps active execution below arrival concurrency despite available KV headroom."
                ),
                recommended_flag_change="Raise --max-num-seqs in steps of 16 while monitoring KV utilisation < 85%",
            )
        )

    # 8. Dangerous VRAM headroom floor (OOM hazard)
    if snap.vram_headroom_gb < slo.min_vram_headroom_gb:
        findings.append(
            DiagnosticFinding(
                code="LOW_VRAM_HEADROOM_OOM_RISK",
                severity="CRITICAL",
                title="Unreserved VRAM headroom below production OOM safety floor",
                evidence=(
                    f"unreserved_headroom={snap.vram_headroom_gb:.2f} GB "
                    f"(required >= {slo.min_vram_headroom_gb:.2f} GB)"
                ),
                single_variable_hypothesis=(
                    "gpu_memory_utilization leaves insufficient margin for NCCL buffers, "
                    "allocator fragmentation, or transient CUDA workspace spikes."
                ),
                recommended_flag_change="Lower --gpu-memory-utilization to restore >= min_vram_headroom_gb",
            )
        )

    # Sort findings: CRITICAL first, then WARNING, then INFO
    order = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
    findings.sort(key=lambda f: (order.get(f.severity, 9), f.code))
    healthy = not any(f.severity == "CRITICAL" for f in findings)

    return DiagnosisReport(
        profile_name=snap.profile_name,
        healthy=healthy,
        itl_jitter_ratio_p99_p50=round(jitter_99, 3),
        itl_jitter_ratio_p95_p50=round(jitter_95, 3),
        findings=tuple(findings),
    )
