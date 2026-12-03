"""Joint NVIDIA DCGM + inference-engine root-cause classifier and Grafana dashboards-as-code.

Correlates NVIDIA DCGM profiling/health telemetry (GR_ENGINE_ACTIVE, DRAM_ACTIVE,
PIPE_TENSOR_ACTIVE, FB_USED, XID_ERRORS, POWER_USAGE, PCIE/NVLINK throughput, clock
throttle reasons) with vLLM/SGLang engine metrics (num_requests_waiting,
gpu_cache_usage_perc, preemption rate, prefix_cache_hit_rate, TTFT, TPOT) to isolate
six distinct root-cause failure signatures in under 60 seconds, and generates/validates
Grafana golden-signal dashboards and Prometheus SLO burn-rate alerts as code.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

# NVML / DCGM clock throttle reason bitmask definitions (primary NVIDIA NVML bit positions)
THROTTLE_REASON_BITS: dict[int, str] = {
    0x0000000000000001: "GPU_IDLE",
    0x0000000000000002: "APPLICATIONS_CLOCKS_SETTING",
    0x0000000000000004: "SW_POWER_CAP",
    0x0000000000000008: "HW_SLOWDOWN",
    0x0000000000000010: "SYNC_BOOST",
    0x0000000000000020: "SW_THERMAL_SLOWDOWN",
    0x0000000000000040: "HW_THERMAL_SLOWDOWN",
    0x0000000000000080: "HW_POWER_BRAKE_SLOWDOWN",
}

# Harmful throttle mask (excludes benign GPU_IDLE and APPLICATIONS_CLOCKS_SETTING)
HARMFUL_THROTTLE_MASK: int = 0x0000000000000004 | 0x0000000000000008 | 0x0000000000000020 | 0x0000000000000040 | 0x0000000000000080

# Critical NVIDIA XID error catalogue
CRITICAL_XID_CATALOGUE: dict[int, str] = {
    31: "GPU memory page fault (illegal address / corrupted kernel)",
    43: "GPU stopped processing (kernel hang or illegal instruction)",
    48: "Double-bit ECC error (uncorrectable HBM memory fault)",
    63: "ECC page retirement / row remapping recording event",
    64: "ECC page retirement / row remapping failure",
    74: "NVLink error (link down or uncorrectable fabric error)",
    79: "GPU has fallen off the PCIe bus",
    94: "Contained ECC error (affected process terminated)",
    95: "Uncontained ECC error (GPU reset required)",
    119: "GSP RPC timeout",
}

FAILURE_SIGNATURES: tuple[str, ...] = (
    "HARDWARE_XID_OR_ECC_FAULT",
    "THERMAL_OR_POWER_THROTTLING",
    "KV_CACHE_EXHAUSTION_PREEMPTION",
    "INTERCONNECT_COLLECTIVE_STALL",
    "PREFILL_COMPUTE_BOTTLENECK",
    "DECODE_MEMORY_BANDWIDTH_SATURATION",
)


@dataclass(frozen=True)
class DCGMSnapshot:
    """Point-in-time (30-second window) NVIDIA DCGM hardware telemetry sample."""

    gr_engine_active: float  # 0..1 (DCGM_FI_PROF_GR_ENGINE_ACTIVE)
    dram_active: float  # 0..1 (DCGM_FI_PROF_DRAM_ACTIVE)
    pipe_tensor_active: float  # 0..1 (DCGM_FI_PROF_PIPE_TENSOR_ACTIVE)
    fb_used_mib: float  # MiB (DCGM_FI_DEV_FB_USED)
    fb_total_mib: float  # MiB (e.g. 81559 MiB on H100 80 GB)
    xid_error_code: int  # 0 if none (DCGM_FI_DEV_XID_ERRORS)
    ecc_dbe_volatile: int  # uncorrectable double-bit ECC count
    power_usage_w: float  # W (DCGM_FI_DEV_POWER_USAGE)
    power_limit_w: float  # W (e.g. 700 W on H100 SXM5)
    gpu_temp_c: float  # Celsius (DCGM_FI_DEV_GPU_TEMP)
    throttle_reasons_bitmask: int  # NVML throttle bitmask
    pcie_throughput_gbps: float  # combined TX+RX GB/s (decimal)
    nvlink_throughput_gbps: float  # combined TX+RX GB/s (decimal)

    @property
    def fb_used_ratio(self) -> float:
        return self.fb_used_mib / self.fb_total_mib if self.fb_total_mib > 0 else 0.0

    @property
    def power_ratio(self) -> float:
        return self.power_usage_w / self.power_limit_w if self.power_limit_w > 0 else 0.0


@dataclass(frozen=True)
class EngineSnapshot:
    """Point-in-time (30-second window) vLLM/SGLang inference engine telemetry sample."""

    num_requests_running: int  # vllm:num_requests_running
    num_requests_waiting: int  # vllm:num_requests_waiting
    gpu_cache_usage_perc: float  # 0..1 (vllm:gpu_cache_usage_perc)
    preemption_rate_per_s: float  # rate(vllm:num_preemptions_total[1m])
    prefix_cache_hit_rate: float  # 0..1 (vllm:prefix_cache_hit_rate)
    ttft_p95_ms: float  # ms
    tpot_p95_ms: float  # ms
    error_rate_pct: float = 0.0  # 0..100


@dataclass(frozen=True)
class RootCauseDiagnosis:
    """Structured diagnostic verdict produced by joint DCGM + engine correlation."""

    signature: str
    severity: str  # "P0_CRITICAL" | "P1_HIGH" | "P2_DEGRADED" | "NOMINAL"
    confidence: float  # 0..1
    evidence: list[str]
    immediate_mitigation: str
    why_naive_gpu_util_misses_it: str


def decode_throttle_reasons(bitmask: int) -> list[str]:
    """Decode NVML/DCGM clock throttle bitmask into human-readable flags."""
    if bitmask < 0:
        raise ValueError("throttle bitmask must be non-negative")
    return [name for bit, name in THROTTLE_REASON_BITS.items() if bitmask & bit]


def decode_xid_code(xid_code: int) -> str:
    """Return human-readable explanation for an NVIDIA XID error code."""
    if xid_code == 0:
        return "No XID error"
    return CRITICAL_XID_CATALOGUE.get(xid_code, f"Unclassified NVIDIA XID {xid_code}")


def classify_saturation_root_cause(
    dcgm: DCGMSnapshot,
    engine: EngineSnapshot,
) -> RootCauseDiagnosis:
    """Correlate DCGM hardware telemetry with inference engine metrics to isolate root cause.

    Evaluates a deterministic, priority-ordered diagnostic decision tree covering six
    distinct failure signatures plus HEALTHY_NOMINAL, designed for < 60-second SRE triage.
    """
    # 1. Hardware XID or double-bit ECC fault (highest priority: physical safety & correctness)
    if dcgm.xid_error_code > 0 or dcgm.ecc_dbe_volatile > 0:
        evidence = []
        if dcgm.xid_error_code > 0:
            evidence.append(
                f"DCGM XID={dcgm.xid_error_code} ({decode_xid_code(dcgm.xid_error_code)})"
            )
        if dcgm.ecc_dbe_volatile > 0:
            evidence.append(f"Uncorrectable double-bit ECC errors={dcgm.ecc_dbe_volatile}")
        if engine.error_rate_pct > 0:
            evidence.append(f"Engine request error rate={engine.error_rate_pct:.2f}%")
        evidence.append(
            f"Queue waiting={engine.num_requests_waiting}, running={engine.num_requests_running}"
        )
        return RootCauseDiagnosis(
            signature="HARDWARE_XID_OR_ECC_FAULT",
            severity="P0_CRITICAL",
            confidence=0.99,
            evidence=evidence,
            immediate_mitigation=(
                "Cordon node immediately, drain in-flight requests to healthy replicas, "
                "capture nvidia-bug-report.sh and dmesg XID lines, and trigger GPU health-check / RMA."
            ),
            why_naive_gpu_util_misses_it=(
                "A GPU that drops off the bus (XID 79) or faults kernels (XID 48/94) often freezes "
                "or reports stale utilisation counters while silently killing worker processes."
            ),
        )

    # 2. Hardware thermal or power throttling
    harmful_throttles = decode_throttle_reasons(dcgm.throttle_reasons_bitmask & HARMFUL_THROTTLE_MASK)
    if harmful_throttles or dcgm.gpu_temp_c >= 84.0:
        evidence = [
            f"Active harmful throttle flags={harmful_throttles or ['TEMP_EXCEEDANCE']}",
            f"GPU temp={dcgm.gpu_temp_c:.1f} C, power={dcgm.power_usage_w:.0f} W / {dcgm.power_limit_w:.0f} W",
            f"Uniform latency rise: TTFT p95={engine.ttft_p95_ms:.0f} ms, TPOT p95={engine.tpot_p95_ms:.1f} ms",
        ]
        return RootCauseDiagnosis(
            signature="THERMAL_OR_POWER_THROTTLING",
            severity="P1_HIGH",
            confidence=0.95,
            evidence=evidence,
            immediate_mitigation=(
                "Shift traffic away from affected host, verify nvidia-smi power limit and rack cooling/fans, "
                "and inspect BMC/IPMI chassis inlet temperature before restoring capacity."
            ),
            why_naive_gpu_util_misses_it=(
                "GR_ENGINE_ACTIVE stays near 80-95% during clock throttling because SMs remain busy "
                "at halved clock frequency, masking a 1.5x-2.5x drop in real FLOP/s."
            ),
        )

    # 3. KV-cache exhaustion & preemption storm
    if engine.gpu_cache_usage_perc >= 0.90 and (
        engine.preemption_rate_per_s >= 0.2 or engine.num_requests_waiting >= 8
    ):
        evidence = [
            f"gpu_cache_usage_perc={engine.gpu_cache_usage_perc * 100.0:.1f}% (>= 90% ceiling)",
            f"preemption_rate={engine.preemption_rate_per_s:.2f}/s, waiting={engine.num_requests_waiting}",
            f"DCGM FB used={dcgm.fb_used_ratio * 100.0:.1f}%, DRAM active={dcgm.dram_active * 100.0:.1f}%",
            f"Tail latency collapse: TTFT p95={engine.ttft_p95_ms:.0f} ms, TPOT p95={engine.tpot_p95_ms:.1f} ms",
        ]
        return RootCauseDiagnosis(
            signature="KV_CACHE_EXHAUSTION_PREEMPTION",
            severity="P1_HIGH",
            confidence=0.96,
            evidence=evidence,
            immediate_mitigation=(
                "Cap max_num_seqs / admission concurrency at the router, enforce max_tokens caps, "
                "enable FP8 KV cache where validated, or scale out replicas immediately."
            ),
            why_naive_gpu_util_misses_it=(
                "Preemption forces continuous KV recomputation, which keeps GR_ENGINE_ACTIVE and "
                "VRAM allocation high and deceptively healthy while useful goodput collapses."
            ),
        )

    # 4. Interconnect / collective communication stall (NVLink degradation or PCIe fallback)
    if (
        dcgm.pipe_tensor_active < 0.25
        and dcgm.dram_active < 0.42
        and (dcgm.pcie_throughput_gbps >= 20.0 or (dcgm.gr_engine_active >= 0.65 and dcgm.nvlink_throughput_gbps < 40.0))
        and (engine.tpot_p95_ms >= 55.0 or engine.ttft_p95_ms >= 800.0)
    ):
        evidence = [
            f"High GR_ENGINE_ACTIVE ({dcgm.gr_engine_active * 100.0:.1f}%) with collapsed Tensor ({dcgm.pipe_tensor_active * 100.0:.1f}%) and DRAM ({dcgm.dram_active * 100.0:.1f}%)",
            f"PCIe throughput={dcgm.pcie_throughput_gbps:.1f} GB/s, NVLink throughput={dcgm.nvlink_throughput_gbps:.1f} GB/s",
            f"TPOT p95={engine.tpot_p95_ms:.1f} ms, TTFT p95={engine.ttft_p95_ms:.0f} ms at cache={engine.gpu_cache_usage_perc * 100.0:.1f}%",
        ]
        return RootCauseDiagnosis(
            signature="INTERCONNECT_COLLECTIVE_STALL",
            severity="P1_HIGH",
            confidence=0.91,
            evidence=evidence,
            immediate_mitigation=(
                "Check NCCL_DEBUG=INFO and nvidia-smi nvlink --status for NVLink fallback to PCIe/SHM, "
                "verify NUMA/PCIe topology affinity, and inspect tensor-parallel all-reduce stragglers."
            ),
            why_naive_gpu_util_misses_it=(
                "NCCL collective spin-wait kernels occupy SMs and report 85-100% GPU utilisation in "
                "nvidia-smi while PIPE_TENSOR_ACTIVE and DRAM_ACTIVE sit idle below 20-35%."
            ),
        )

    # 5. Prefill compute bottleneck / prefix-cache invalidation
    if (
        dcgm.pipe_tensor_active >= 0.55
        and engine.ttft_p95_ms >= 1200.0
        and (engine.prefix_cache_hit_rate < 0.30 or engine.num_requests_waiting >= 5)
    ):
        evidence = [
            f"PIPE_TENSOR_ACTIVE={dcgm.pipe_tensor_active * 100.0:.1f}% (compute-bound GEMM saturation)",
            f"TTFT p95={engine.ttft_p95_ms:.0f} ms, prefix_cache_hit_rate={engine.prefix_cache_hit_rate * 100.0:.1f}%",
            f"Waiting queue={engine.num_requests_waiting}, KV cache={engine.gpu_cache_usage_perc * 100.0:.1f}% (not exhausted)",
        ]
        return RootCauseDiagnosis(
            signature="PREFILL_COMPUTE_BOTTLENECK",
            severity="P2_DEGRADED",
            confidence=0.92,
            evidence=evidence,
            immediate_mitigation=(
                "Audit system-prompt prefix stability (remove per-request timestamps/IDs), verify "
                "prefix-aware routing affinity, enable chunked prefill, or isolate prefill/decode pools."
            ),
            why_naive_gpu_util_misses_it=(
                "Tensor Core saturation looks like peak hardware efficiency on an infrastructure chart, "
                "even when a broken prefix cache is forcing redundant quadratic/long prefills."
            ),
        )

    # 6. Decode HBM memory-bandwidth saturation
    if (
        dcgm.dram_active >= 0.75
        and dcgm.pipe_tensor_active < 0.40
        and engine.tpot_p95_ms >= 45.0
        and engine.preemption_rate_per_s < 0.2
    ):
        evidence = [
            f"DRAM_ACTIVE={dcgm.dram_active * 100.0:.1f}% (HBM bandwidth ceiling) vs PIPE_TENSOR_ACTIVE={dcgm.pipe_tensor_active * 100.0:.1f}%",
            f"TPOT p95={engine.tpot_p95_ms:.1f} ms with {engine.num_requests_running} concurrent running sequences",
            f"Zero/minimal preemption ({engine.preemption_rate_per_s:.2f}/s), KV cache={engine.gpu_cache_usage_perc * 100.0:.1f}%",
        ]
        return RootCauseDiagnosis(
            signature="DECODE_MEMORY_BANDWIDTH_SATURATION",
            severity="P2_DEGRADED",
            confidence=0.90,
            evidence=evidence,
            immediate_mitigation=(
                "Reduce max_num_seqs per replica to stay inside TPOT SLO, evaluate FP8/INT8 KV cache "
                "or weight quantisation to cut bytes read per decode step, or add decode replicas."
            ),
            why_naive_gpu_util_misses_it=(
                "PIPE_TENSOR_ACTIVE sits around 15-30% during memory-bound decode, tempting engineers "
                "to pack even larger batches onto a GPU whose HBM bandwidth is already saturated."
            ),
        )

    return RootCauseDiagnosis(
        signature="HEALTHY_NOMINAL",
        severity="NOMINAL",
        confidence=0.94,
        evidence=[
            f"TTFT p95={engine.ttft_p95_ms:.0f} ms, TPOT p95={engine.tpot_p95_ms:.1f} ms",
            f"KV cache={engine.gpu_cache_usage_perc * 100.0:.1f}%, waiting={engine.num_requests_waiting}, preemptions={engine.preemption_rate_per_s:.2f}/s",
            f"DCGM GR={dcgm.gr_engine_active * 100.0:.1f}%, Tensor={dcgm.pipe_tensor_active * 100.0:.1f}%, DRAM={dcgm.dram_active * 100.0:.1f}%, XID=0",
        ],
        immediate_mitigation="No action required; continue normal SLO burn-rate monitoring.",
        why_naive_gpu_util_misses_it="Baseline nominal envelope for comparison.",
    )


def simulate_six_failure_scenarios() -> list[dict[str, Any]]:
    """Return synthetic Tier T0 snapshots for nominal baseline + all 6 failure signatures.

    Hardware envelope represents an H100 80 GB SXM5 class node (81,559 MiB VRAM, 700 W TDP)
    serving Saffron Ledger's synthetic production workloads.
    """
    scenarios: list[tuple[str, DCGMSnapshot, EngineSnapshot]] = [
        (
            "Nominal baseline",
            DCGMSnapshot(
                gr_engine_active=0.62,
                dram_active=0.48,
                pipe_tensor_active=0.36,
                fb_used_mib=58_200.0,
                fb_total_mib=81_559.0,
                xid_error_code=0,
                ecc_dbe_volatile=0,
                power_usage_w=430.0,
                power_limit_w=700.0,
                gpu_temp_c=64.0,
                throttle_reasons_bitmask=0,
                pcie_throughput_gbps=2.4,
                nvlink_throughput_gbps=145.0,
            ),
            EngineSnapshot(
                num_requests_running=18,
                num_requests_waiting=1,
                gpu_cache_usage_perc=0.58,
                preemption_rate_per_s=0.0,
                prefix_cache_hit_rate=0.68,
                ttft_p95_ms=340.0,
                tpot_p95_ms=24.0,
                error_rate_pct=0.02,
            ),
        ),
        (
            "S1: KV-cache exhaustion & preemption storm",
            DCGMSnapshot(
                gr_engine_active=0.88,
                dram_active=0.76,
                pipe_tensor_active=0.44,
                fb_used_mib=77_480.0,
                fb_total_mib=81_559.0,
                xid_error_code=0,
                ecc_dbe_volatile=0,
                power_usage_w=590.0,
                power_limit_w=700.0,
                gpu_temp_c=73.0,
                throttle_reasons_bitmask=0,
                pcie_throughput_gbps=3.1,
                nvlink_throughput_gbps=180.0,
            ),
            EngineSnapshot(
                num_requests_running=44,
                num_requests_waiting=37,
                gpu_cache_usage_perc=0.97,
                preemption_rate_per_s=2.40,
                prefix_cache_hit_rate=0.41,
                ttft_p95_ms=4250.0,
                tpot_p95_ms=92.0,
                error_rate_pct=0.40,
            ),
        ),
        (
            "S2: Prefill compute bottleneck (prefix-cache invalidation)",
            DCGMSnapshot(
                gr_engine_active=0.94,
                dram_active=0.52,
                pipe_tensor_active=0.78,
                fb_used_mib=61_400.0,
                fb_total_mib=81_559.0,
                xid_error_code=0,
                ecc_dbe_volatile=0,
                power_usage_w=645.0,
                power_limit_w=700.0,
                gpu_temp_c=76.0,
                throttle_reasons_bitmask=0,
                pcie_throughput_gbps=4.2,
                nvlink_throughput_gbps=210.0,
            ),
            EngineSnapshot(
                num_requests_running=16,
                num_requests_waiting=22,
                gpu_cache_usage_perc=0.61,
                preemption_rate_per_s=0.0,
                prefix_cache_hit_rate=0.06,
                ttft_p95_ms=3180.0,
                tpot_p95_ms=31.0,
                error_rate_pct=0.05,
            ),
        ),
        (
            "S3: Decode HBM memory-bandwidth saturation",
            DCGMSnapshot(
                gr_engine_active=0.84,
                dram_active=0.87,
                pipe_tensor_active=0.21,
                fb_used_mib=68_900.0,
                fb_total_mib=81_559.0,
                xid_error_code=0,
                ecc_dbe_volatile=0,
                power_usage_w=510.0,
                power_limit_w=700.0,
                gpu_temp_c=69.0,
                throttle_reasons_bitmask=0,
                pcie_throughput_gbps=2.8,
                nvlink_throughput_gbps=165.0,
            ),
            EngineSnapshot(
                num_requests_running=64,
                num_requests_waiting=3,
                gpu_cache_usage_perc=0.78,
                preemption_rate_per_s=0.0,
                prefix_cache_hit_rate=0.64,
                ttft_p95_ms=490.0,
                tpot_p95_ms=68.5,
                error_rate_pct=0.03,
            ),
        ),
        (
            "S4: Interconnect / collective communication stall (PCIe fallback)",
            DCGMSnapshot(
                gr_engine_active=0.91,
                dram_active=0.22,
                pipe_tensor_active=0.14,
                fb_used_mib=59_800.0,
                fb_total_mib=81_559.0,
                xid_error_code=0,
                ecc_dbe_volatile=0,
                power_usage_w=340.0,
                power_limit_w=700.0,
                gpu_temp_c=58.0,
                throttle_reasons_bitmask=0,
                pcie_throughput_gbps=26.4,
                nvlink_throughput_gbps=0.0,
            ),
            EngineSnapshot(
                num_requests_running=20,
                num_requests_waiting=14,
                gpu_cache_usage_perc=0.55,
                preemption_rate_per_s=0.0,
                prefix_cache_hit_rate=0.62,
                ttft_p95_ms=1420.0,
                tpot_p95_ms=84.0,
                error_rate_pct=0.08,
            ),
        ),
        (
            "S5: Thermal & hardware clock throttling",
            DCGMSnapshot(
                gr_engine_active=0.89,
                dram_active=0.58,
                pipe_tensor_active=0.41,
                fb_used_mib=60_100.0,
                fb_total_mib=81_559.0,
                xid_error_code=0,
                ecc_dbe_volatile=0,
                power_usage_w=465.0,
                power_limit_w=700.0,
                gpu_temp_c=88.0,
                throttle_reasons_bitmask=0x0000000000000028,  # HW_SLOWDOWN | SW_THERMAL_SLOWDOWN
                pcie_throughput_gbps=2.2,
                nvlink_throughput_gbps=110.0,
            ),
            EngineSnapshot(
                num_requests_running=22,
                num_requests_waiting=11,
                gpu_cache_usage_perc=0.64,
                preemption_rate_per_s=0.0,
                prefix_cache_hit_rate=0.66,
                ttft_p95_ms=1120.0,
                tpot_p95_ms=54.0,
                error_rate_pct=0.04,
            ),
        ),
        (
            "S6: Hardware XID 48 / double-bit ECC memory fault",
            DCGMSnapshot(
                gr_engine_active=0.12,
                dram_active=0.09,
                pipe_tensor_active=0.04,
                fb_used_mib=54_000.0,
                fb_total_mib=81_559.0,
                xid_error_code=48,
                ecc_dbe_volatile=3,
                power_usage_w=195.0,
                power_limit_w=700.0,
                gpu_temp_c=61.0,
                throttle_reasons_bitmask=0,
                pcie_throughput_gbps=0.5,
                nvlink_throughput_gbps=12.0,
            ),
            EngineSnapshot(
                num_requests_running=2,
                num_requests_waiting=48,
                gpu_cache_usage_perc=0.22,
                preemption_rate_per_s=0.0,
                prefix_cache_hit_rate=0.50,
                ttft_p95_ms=9800.0,
                tpot_p95_ms=140.0,
                error_rate_pct=18.50,
            ),
        ),
    ]

    results: list[dict[str, Any]] = []
    for label, dcgm, eng in scenarios:
        diag = classify_saturation_root_cause(dcgm, eng)
        results.append(
            {
                "scenario": label,
                "signature": diag.signature,
                "severity": diag.severity,
                "confidence": diag.confidence,
                "dcgm": {
                    "gr_engine_active": dcgm.gr_engine_active,
                    "pipe_tensor_active": dcgm.pipe_tensor_active,
                    "dram_active": dcgm.dram_active,
                    "fb_used_ratio": round(dcgm.fb_used_ratio, 3),
                    "gpu_temp_c": dcgm.gpu_temp_c,
                    "throttle_reasons": decode_throttle_reasons(dcgm.throttle_reasons_bitmask),
                    "xid_error_code": dcgm.xid_error_code,
                    "ecc_dbe_volatile": dcgm.ecc_dbe_volatile,
                    "pcie_gbps": dcgm.pcie_throughput_gbps,
                    "nvlink_gbps": dcgm.nvlink_throughput_gbps,
                },
                "engine": {
                    "running": eng.num_requests_running,
                    "waiting": eng.num_requests_waiting,
                    "gpu_cache_usage_perc": eng.gpu_cache_usage_perc,
                    "preemption_rate_per_s": eng.preemption_rate_per_s,
                    "prefix_cache_hit_rate": eng.prefix_cache_hit_rate,
                    "ttft_p95_ms": eng.ttft_p95_ms,
                    "tpot_p95_ms": eng.tpot_p95_ms,
                },
                "evidence": diag.evidence,
                "mitigation": diag.immediate_mitigation,
            }
        )
    return results


def generate_golden_signal_dashboard(
    title: str = "LLM Inference Golden Signals & DCGM Correlation",
    uid: str = "shlh-llm-obs-v1",
    ttft_slo_s: float = 1.0,
    tpot_slo_s: float = 0.050,
    datasource_uid: str = "${DS_PROMETHEUS}",
) -> dict[str, Any]:
    """Generate a Grafana dashboard-as-code JSON document (schemaVersion 39).

    Organises panels into four operational rows:
    1. Inference Golden Signals & SLO Burn (Latency, Traffic/Tokens, Errors, Burn Rate)
    2. Engine Scheduler & KV-Cache Saturation (vLLM/SGLang)
    3. NVIDIA DCGM Hardware Profiling & Fabric
    4. Telemetry Pipeline Health & Cardinality Guardrails
    """
    panels: list[dict[str, Any]] = [
        # Row 1: Golden Signals
        {"id": 1, "type": "row", "title": "1. Inference Golden Signals & SLO Burn", "gridPos": {"x": 0, "y": 0, "w": 24, "h": 1}},
        {
            "id": 2,
            "type": "timeseries",
            "title": "TTFT Quantiles (p50 / p95 / p99)",
            "gridPos": {"x": 0, "y": 1, "w": 8, "h": 8},
            "datasource": {"type": "prometheus", "uid": datasource_uid},
            "fieldConfig": {"defaults": {"unit": "s", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": ttft_slo_s}]}}},
            "targets": [
                {"refId": "A", "legendFormat": "p50 {{model}}", "expr": 'histogram_quantile(0.50, sum by (le, model) (rate(vllm:time_to_first_token_seconds_bucket{cluster="$cluster",model=~"$model"}[$__rate_interval])))'},
                {"refId": "B", "legendFormat": "p95 {{model}}", "expr": 'histogram_quantile(0.95, sum by (le, model) (rate(vllm:time_to_first_token_seconds_bucket{cluster="$cluster",model=~"$model"}[$__rate_interval])))'},
                {"refId": "C", "legendFormat": "p99 {{model}}", "expr": 'histogram_quantile(0.99, sum by (le, model) (rate(vllm:time_to_first_token_seconds_bucket{cluster="$cluster",model=~"$model"}[$__rate_interval])))'},
            ],
        },
        {
            "id": 3,
            "type": "timeseries",
            "title": "TPOT / Inter-Token Latency (p50 / p95 / p99)",
            "gridPos": {"x": 8, "y": 1, "w": 8, "h": 8},
            "datasource": {"type": "prometheus", "uid": datasource_uid},
            "fieldConfig": {"defaults": {"unit": "s", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": tpot_slo_s}]}}},
            "targets": [
                {"refId": "A", "legendFormat": "p50 {{model}}", "expr": 'histogram_quantile(0.50, sum by (le, model) (rate(vllm:time_per_output_token_seconds_bucket{cluster="$cluster",model=~"$model"}[$__rate_interval])))'},
                {"refId": "B", "legendFormat": "p95 {{model}}", "expr": 'histogram_quantile(0.95, sum by (le, model) (rate(vllm:time_per_output_token_seconds_bucket{cluster="$cluster",model=~"$model"}[$__rate_interval])))'},
                {"refId": "C", "legendFormat": "p99 {{model}}", "expr": 'histogram_quantile(0.99, sum by (le, model) (rate(vllm:time_per_output_token_seconds_bucket{cluster="$cluster",model=~"$model"}[$__rate_interval])))'},
            ],
        },
        {
            "id": 4,
            "type": "timeseries",
            "title": "Token Throughput & Request Error Rate",
            "gridPos": {"x": 16, "y": 1, "w": 8, "h": 8},
            "datasource": {"type": "prometheus", "uid": datasource_uid},
            "fieldConfig": {"defaults": {"unit": "short"}},
            "targets": [
                {"refId": "A", "legendFormat": "Output tok/s {{model}}", "expr": 'sum by (model) (rate(vllm:generation_tokens_total{cluster="$cluster",model=~"$model"}[$__rate_interval]))'},
                {"refId": "B", "legendFormat": "Prompt tok/s {{model}}", "expr": 'sum by (model) (rate(vllm:prompt_tokens_total{cluster="$cluster",model=~"$model"}[$__rate_interval]))'},
                {"refId": "C", "legendFormat": "5xx/Abort ratio", "expr": 'sum(rate(llm_gateway_requests_total{cluster="$cluster",status=~"5..|aborted"}[$__rate_interval])) / clamp_min(sum(rate(llm_gateway_requests_total{cluster="$cluster"}[$__rate_interval])), 1e-9)'},
            ],
        },
        # Row 2: Engine Scheduler & KV Cache
        {"id": 10, "type": "row", "title": "2. Engine Scheduler & KV-Cache Saturation", "gridPos": {"x": 0, "y": 9, "w": 24, "h": 1}},
        {
            "id": 11,
            "type": "timeseries",
            "title": "Running vs Waiting Queue Depth",
            "gridPos": {"x": 0, "y": 10, "w": 8, "h": 7},
            "datasource": {"type": "prometheus", "uid": datasource_uid},
            "targets": [
                {"refId": "A", "legendFormat": "Running {{instance}}", "expr": 'sum by (instance) (vllm:num_requests_running{cluster="$cluster",model=~"$model"})'},
                {"refId": "B", "legendFormat": "Waiting {{instance}}", "expr": 'sum by (instance) (vllm:num_requests_waiting{cluster="$cluster",model=~"$model"})'},
            ],
        },
        {
            "id": 12,
            "type": "timeseries",
            "title": "KV-Cache Utilisation & Preemption Rate",
            "gridPos": {"x": 8, "y": 10, "w": 8, "h": 7},
            "datasource": {"type": "prometheus", "uid": datasource_uid},
            "targets": [
                {"refId": "A", "legendFormat": "KV cache % {{instance}}", "expr": 'avg by (instance) (vllm:gpu_cache_usage_perc{cluster="$cluster",model=~"$model"})'},
                {"refId": "B", "legendFormat": "Preemptions/s {{instance}}", "expr": 'sum by (instance) (rate(vllm:num_preemptions_total{cluster="$cluster",model=~"$model"}[$__rate_interval]))'},
            ],
        },
        {
            "id": 13,
            "type": "timeseries",
            "title": "Prefix Cache Hit Rate",
            "gridPos": {"x": 16, "y": 10, "w": 8, "h": 7},
            "datasource": {"type": "prometheus", "uid": datasource_uid},
            "targets": [
                {"refId": "A", "legendFormat": "Prefix hit ratio {{model}}", "expr": 'sum by (model) (rate(vllm:prefix_cache_hits_total{cluster="$cluster",model=~"$model"}[$__rate_interval])) / clamp_min(sum by (model) (rate(vllm:prefix_cache_queries_total{cluster="$cluster",model=~"$model"}[$__rate_interval])), 1e-9)'},
            ],
        },
        # Row 3: DCGM Hardware Profiling & Fabric
        {"id": 20, "type": "row", "title": "3. NVIDIA DCGM Hardware Profiling & Fabric", "gridPos": {"x": 0, "y": 17, "w": 24, "h": 1}},
        {
            "id": 21,
            "type": "timeseries",
            "title": "GPU Compute vs Memory Roofline (GR / Tensor / DRAM Active)",
            "gridPos": {"x": 0, "y": 18, "w": 8, "h": 7},
            "datasource": {"type": "prometheus", "uid": datasource_uid},
            "targets": [
                {"refId": "A", "legendFormat": "GR_ENGINE_ACTIVE gpu={{gpu}}", "expr": 'avg by (gpu, instance) (DCGM_FI_PROF_GR_ENGINE_ACTIVE{cluster="$cluster",instance=~"$instance"})'},
                {"refId": "B", "legendFormat": "PIPE_TENSOR_ACTIVE gpu={{gpu}}", "expr": 'avg by (gpu, instance) (DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{cluster="$cluster",instance=~"$instance"})'},
                {"refId": "C", "legendFormat": "DRAM_ACTIVE gpu={{gpu}}", "expr": 'avg by (gpu, instance) (DCGM_FI_PROF_DRAM_ACTIVE{cluster="$cluster",instance=~"$instance"})'},
            ],
        },
        {
            "id": 22,
            "type": "timeseries",
            "title": "Interconnect Throughput (NVLink vs PCIe) & VRAM Used",
            "gridPos": {"x": 8, "y": 18, "w": 8, "h": 7},
            "datasource": {"type": "prometheus", "uid": datasource_uid},
            "targets": [
                {"refId": "A", "legendFormat": "NVLink TX+RX gpu={{gpu}}", "expr": 'sum by (gpu, instance) (DCGM_FI_PROF_NVLINK_TX_BYTES{cluster="$cluster"} + DCGM_FI_PROF_NVLINK_RX_BYTES{cluster="$cluster"})'},
                {"refId": "B", "legendFormat": "PCIe TX+RX gpu={{gpu}}", "expr": 'sum by (gpu, instance) (DCGM_FI_PROF_PCIE_TX_BYTES{cluster="$cluster"} + DCGM_FI_PROF_PCIE_RX_BYTES{cluster="$cluster"})'},
                {"refId": "C", "legendFormat": "FB Used MiB gpu={{gpu}}", "expr": 'DCGM_FI_DEV_FB_USED{cluster="$cluster",instance=~"$instance"}'},
            ],
        },
        {
            "id": 23,
            "type": "timeseries",
            "title": "Hardware Health: Power, Temp, Throttling & XID Errors",
            "gridPos": {"x": 16, "y": 18, "w": 8, "h": 7},
            "datasource": {"type": "prometheus", "uid": datasource_uid},
            "targets": [
                {"refId": "A", "legendFormat": "Power W gpu={{gpu}}", "expr": 'DCGM_FI_DEV_POWER_USAGE{cluster="$cluster",instance=~"$instance"}'},
                {"refId": "B", "legendFormat": "Temp C gpu={{gpu}}", "expr": 'DCGM_FI_DEV_GPU_TEMP{cluster="$cluster",instance=~"$instance"}'},
                {"refId": "C", "legendFormat": "Throttle mask gpu={{gpu}}", "expr": 'DCGM_FI_DEV_CLOCK_THROTTLE_REASONS{cluster="$cluster",instance=~"$instance"}'},
                {"refId": "D", "legendFormat": "XID errors gpu={{gpu}}", "expr": 'DCGM_FI_DEV_XID_ERRORS{cluster="$cluster",instance=~"$instance"}'},
            ],
        },
        # Row 4: Telemetry Health & Cardinality Guardrails
        {"id": 30, "type": "row", "title": "4. Telemetry Health & Cardinality Guardrails", "gridPos": {"x": 0, "y": 25, "w": 24, "h": 1}},
        {
            "id": 31,
            "type": "timeseries",
            "title": "Prometheus TSDB Head Series & OTel Collector Drops",
            "gridPos": {"x": 0, "y": 26, "w": 24, "h": 6},
            "datasource": {"type": "prometheus", "uid": datasource_uid},
            "targets": [
                {"refId": "A", "legendFormat": "TSDB Active Series", "expr": 'prometheus_tsdb_head_series{cluster="$cluster"}'},
                {"refId": "B", "legendFormat": "OTel Dropped Spans/s", "expr": 'sum(rate(otelcol_exporter_send_failed_spans_total{cluster="$cluster"}[$__rate_interval]))'},
                {"refId": "C", "legendFormat": "PII Redactions/s", "expr": 'sum(rate(otel_genai_pii_redactions_total{cluster="$cluster"}[$__rate_interval]))'},
            ],
        },
    ]

    return {
        "uid": uid,
        "title": title,
        "schemaVersion": 39,
        "version": 1,
        "editable": False,
        "refresh": "15s",
        "tags": ["llm", "inference", "otel", "prometheus", "dcgm", "golden-signals"],
        "templating": {
            "list": [
                {"name": "cluster", "type": "query", "query": "label_values(vllm:num_requests_running, cluster)"},
                {"name": "model", "type": "query", "query": 'label_values(vllm:num_requests_running{cluster="$cluster"}, model)', "multi": True, "includeAll": True},
                {"name": "instance", "type": "query", "query": 'label_values(DCGM_FI_PROF_GR_ENGINE_ACTIVE{cluster="$cluster"}, instance)', "multi": True, "includeAll": True},
            ]
        },
        "panels": panels,
    }


def validate_grafana_dashboard(dashboard: Mapping[str, Any]) -> dict[str, Any]:
    """Statically lint a Grafana dashboard-as-code JSON document for production SRE hygiene."""
    errors: list[str] = []
    warnings: list[str] = []

    for req_key in ("uid", "title", "schemaVersion", "panels"):
        if req_key not in dashboard:
            errors.append(f"Missing required dashboard root key {req_key!r}")

    panels = dashboard.get("panels", [])
    if not isinstance(panels, list) or not panels:
        errors.append("Dashboard must contain a non-empty 'panels' list")
        return {"valid": False, "errors": errors, "warnings": warnings, "panel_count": 0, "query_count": 0}

    seen_ids: set[int] = set()
    all_exprs: list[str] = []

    forbidden_lbl_re = re.compile(
        r"\b(?:user_id|request_id|session_id|prompt_hash|trace_id|client_ip|document_id)\b"
    )

    for panel in panels:
        pid = panel.get("id")
        if pid in seen_ids:
            errors.append(f"Duplicate panel id: {pid}")
        seen_ids.add(pid)
        for target in panel.get("targets", []):
            expr = str(target.get("expr", ""))
            if not expr.strip():
                errors.append(f"Panel {pid} has an empty PromQL expression")
                continue
            all_exprs.append(expr)
            if "histogram_quantile(" in expr:
                if "rate(" not in expr and "increase(" not in expr:
                    errors.append(f"Panel {pid} uses histogram_quantile without rate()/increase()")
                if not re.search(r"\bby\s*\([^)]*\ble\b", expr):
                    errors.append(f"Panel {pid} uses histogram_quantile without preserving 'le' label in sum by (le, ...)")
            bad_match = forbidden_lbl_re.search(expr)
            if bad_match:
                errors.append(
                    f"Panel {pid} references forbidden high-cardinality label {bad_match.group(0)!r}"
                )

    joined = "\n".join(all_exprs)
    required_signals = {
        "ttft": "time_to_first_token",
        "tpot": "time_per_output_token",
        "tokens": "tokens_total",
        "kv_cache": "gpu_cache_usage_perc",
        "preemptions": "num_preemptions_total",
        "dcgm_tensor": "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
        "dcgm_dram": "DCGM_FI_PROF_DRAM_ACTIVE",
        "dcgm_xid": "DCGM_FI_DEV_XID_ERRORS",
        "tsdb_cardinality": "prometheus_tsdb_head_series",
    }
    for sig_name, needle in required_signals.items():
        if needle not in joined:
            warnings.append(f"Dashboard missing recommended telemetry signal {sig_name!r} ({needle})")

    if dashboard.get("editable", True):
        warnings.append("Dashboard has editable=True; GitOps dashboards-as-code should set editable=False")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "panel_count": len(panels),
        "query_count": len(all_exprs),
    }


def generate_alert_rules(
    ttft_slo_s: float = 1.0,
    error_budget_fraction: float = 0.005,
) -> list[dict[str, Any]]:
    """Generate Prometheus alerting rules for multi-window SLO burn and DCGM/engine faults."""
    fast_burn_threshold = round(14.4 * error_budget_fraction, 6)
    slow_burn_threshold = round(6.0 * error_budget_fraction, 6)
    return [
        {
            "alert": "LLMInferenceTTFTFastBurn",
            "expr": (
                f'(1 - (sum(rate(vllm:time_to_first_token_seconds_bucket{{le="{ttft_slo_s}"}}[5m])) '
                f'/ clamp_min(sum(rate(vllm:time_to_first_token_seconds_count[5m])), 1e-9))) > {fast_burn_threshold} '
                f'and (1 - (sum(rate(vllm:time_to_first_token_seconds_bucket{{le="{ttft_slo_s}"}}[1h])) '
                f'/ clamp_min(sum(rate(vllm:time_to_first_token_seconds_count[1h])), 1e-9))) > {fast_burn_threshold}'
            ),
            "for": "2m",
            "labels": {"severity": "page", "pillar": "slo_burn"},
            "annotations": {
                "summary": f"Fast 14.4x TTFT SLO error-budget burn (>{ttft_slo_s}s target)",
            },
        },
        {
            "alert": "LLMInferenceTTFTSlowBurn",
            "expr": (
                f'(1 - (sum(rate(vllm:time_to_first_token_seconds_bucket{{le="{ttft_slo_s}"}}[30m])) '
                f'/ clamp_min(sum(rate(vllm:time_to_first_token_seconds_count[30m])), 1e-9))) > {slow_burn_threshold} '
                f'and (1 - (sum(rate(vllm:time_to_first_token_seconds_bucket{{le="{ttft_slo_s}"}}[6h])) '
                f'/ clamp_min(sum(rate(vllm:time_to_first_token_seconds_count[6h])), 1e-9))) > {slow_burn_threshold}'
            ),
            "for": "15m",
            "labels": {"severity": "ticket", "pillar": "slo_burn"},
            "annotations": {
                "summary": f"Sustained 6x TTFT SLO error-budget burn (>{ttft_slo_s}s target)",
            },
        },
        {
            "alert": "VLLMKVCachePreemptionStorm",
            "expr": 'avg by (instance, model) (vllm:gpu_cache_usage_perc) > 0.90 and sum by (instance, model) (rate(vllm:num_preemptions_total[1m])) > 0.2',
            "for": "1m",
            "labels": {"severity": "page", "signature": "KV_CACHE_EXHAUSTION_PREEMPTION"},
            "annotations": {"summary": "KV-cache saturation triggering active request preemptions"},
        },
        {
            "alert": "DCGMHardwareXIDError",
            "expr": "DCGM_FI_DEV_XID_ERRORS > 0",
            "for": "0m",
            "labels": {"severity": "page", "signature": "HARDWARE_XID_OR_ECC_FAULT"},
            "annotations": {"summary": "NVIDIA DCGM reported hardware XID error; cordon and drain node"},
        },
        {
            "alert": "DCGMThermalOrPowerThrottling",
            "expr": "(DCGM_FI_DEV_CLOCK_THROTTLE_REASONS and on() vector(1)) >= 4 and DCGM_FI_DEV_GPU_TEMP >= 84",
            "for": "2m",
            "labels": {"severity": "page", "signature": "THERMAL_OR_POWER_THROTTLING"},
            "annotations": {"summary": "GPU experiencing harmful thermal or power clock throttling"},
        },
        {
            "alert": "PrometheusCardinalityBudgetExceeded",
            "expr": "prometheus_tsdb_head_series > 150000",
            "for": "5m",
            "labels": {"severity": "ticket", "pillar": "telemetry_hygiene"},
            "annotations": {"summary": "TSDB active head series exceeded 150,000 guardrail"},
        },
    ]
