"""Synthetic GPU profiler trace classifier (Nsight Systems + Nsight Compute + PyTorch Profiler).

Classifies an inference workload snapshot into its dominant hardware or software
bottleneck with explicit diagnostic evidence and concrete remediation steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ProfileSnapshot:
    """Combined Nsight Systems (timeline) and Nsight Compute (kernel) metric summary."""
    name: str
    sm_compute_pct: float                # achieved % of peak Tensor Core FLOP/s (0..100)
    dram_bw_pct: float                   # achieved % of peak HBM bandwidth (0..100)
    achieved_occupancy_pct: float        # active warps / max warps per SM (0..100)
    gpu_active_pct: float                # fraction of wall time GPU executes kernels (0..100)
    host_launch_gap_pct: float           # fraction of wall time in host-launch bubbles (0..100)
    nccl_comm_pct: float                 # fraction of GPU time inside NCCL collectives (0..100)
    h2d_d2h_pct: float                   # fraction of wall time stalled on PCIe copies (0..100)
    shared_bank_conflict_factor: float   # >= 1.0 (1.0 = conflict-free)
    mean_kernel_us: float                # average kernel duration in microseconds
    data_provenance: str = "SIMULATED (Tier T0)"


@dataclass(frozen=True)
class DiagnosticVerdict:
    """Structured bottleneck classification and remediation plan."""
    snapshot_name: str
    primary_bottleneck: str
    secondary_flags: Tuple[str, ...]
    evidence: Tuple[str, ...]
    recommended_actions: Tuple[str, ...]
    headroom_multiplier_bound: float
    data_provenance: str


def _validate_snapshot(s: ProfileSnapshot) -> None:
    pct_fields = (
        ("sm_compute_pct", s.sm_compute_pct),
        ("dram_bw_pct", s.dram_bw_pct),
        ("achieved_occupancy_pct", s.achieved_occupancy_pct),
        ("gpu_active_pct", s.gpu_active_pct),
        ("host_launch_gap_pct", s.host_launch_gap_pct),
        ("nccl_comm_pct", s.nccl_comm_pct),
        ("h2d_d2h_pct", s.h2d_d2h_pct),
    )
    for field_name, val in pct_fields:
        if not (0.0 <= val <= 100.0):
            raise ValueError(f"{field_name} must be in [0, 100]; got {val}")
    if s.shared_bank_conflict_factor < 1.0:
        raise ValueError("shared_bank_conflict_factor must be >= 1.0")
    if s.mean_kernel_us <= 0.0:
        raise ValueError("mean_kernel_us must be strictly positive")


def classify_profile(snapshot: ProfileSnapshot) -> DiagnosticVerdict:
    """Classify a combined Nsight Systems + Nsight Compute trace snapshot.

    Decision hierarchy (matching real profiling practice: eliminate timeline bubbles
    first, then isolate communication/PCIe stalls, then evaluate on-device roofline
    saturation and SM latency limits):
      1. Host launch overhead / CPU starvation (Nsight Systems timeline gaps)
      2. PCIe host-to-device / device-to-host transfer stalls
      3. Multi-GPU NCCL collective communication stalls
      4. Shared-memory bank-conflict serialisation
      5. On-device roofline: compute-bound (>= 60% SM Tensor Core) vs HBM bandwidth-bound (>= 60% DRAM BW)
      6. Latency / low-occupancy / wave-quantisation bound (neither roof reached)
    """
    _validate_snapshot(snapshot)
    evidence: List[str] = []
    secondary: List[str] = []
    actions: List[str] = []

    if snapshot.host_launch_gap_pct >= 25.0 or (snapshot.gpu_active_pct < 65.0 and snapshot.mean_kernel_us < 20.0):
        primary = "host_launch_bound"
        evidence.append(
            f"GPU active {snapshot.gpu_active_pct:.1f}% with {snapshot.host_launch_gap_pct:.1f}% inter-kernel host gaps "
            f"(mean kernel {snapshot.mean_kernel_us:.1f} us)"
        )
        actions.extend([
            "Capture the decode step inside CUDA Graphs to amortise Python/driver launch overhead",
            "Fuse small element-wise ops (RMSNorm + residual add, RoPE, SiLU*gate) in Triton or FlashInfer",
            "Eliminate synchronous cudaStreamSynchronize / .item() calls inside the token loop",
        ])
        headroom = 100.0 / max(snapshot.gpu_active_pct, 10.0)
    elif snapshot.h2d_d2h_pct >= 15.0:
        primary = "host_device_transfer_bound"
        evidence.append(f"PCIe H2D/D2H copy stalls consume {snapshot.h2d_d2h_pct:.1f}% of wall time")
        actions.extend([
            "Allocate host buffers in page-locked (pinned) memory and copy asynchronously on a dedicated CUDA stream",
            "Check NUMA affinity (numactl / hwloc) so the host process runs on the socket local to the GPU PCIe root complex",
            "Keep KV-cache blocks and sampling logits resident on GPU to avoid per-step D2H stalls",
        ])
        headroom = 100.0 / max(100.0 - snapshot.h2d_d2h_pct, 20.0)
    elif snapshot.nccl_comm_pct >= 25.0:
        primary = "communication_bound"
        evidence.append(f"NCCL collectives consume {snapshot.nccl_comm_pct:.1f}% of GPU execution time")
        actions.extend([
            "Verify NVLink/NVSwitch topology with nvidia-smi topo -m and confirm NCCL_P2P_DISABLE is unset",
            "Check NCCL_DEBUG=INFO for accidental PCIe/SHM fallback across NUMA sockets",
            "Reduce tensor-parallel degree (e.g. 2x TP4 instead of 1x TP8) or overlap all-reduce with GEMM tiles",
        ])
        headroom = 100.0 / max(100.0 - snapshot.nccl_comm_pct, 25.0)
    elif snapshot.shared_bank_conflict_factor >= 4.0 and snapshot.sm_compute_pct < 55.0 and snapshot.dram_bw_pct < 55.0:
        primary = "shared_memory_bank_conflict_bound"
        evidence.append(
            f"Shared-memory bank-conflict replay factor {snapshot.shared_bank_conflict_factor:.1f}x "
            f"while SM compute ({snapshot.sm_compute_pct:.1f}%) and DRAM BW ({snapshot.dram_bw_pct:.1f}%) are both under-utilised"
        )
        actions.extend([
            "Apply +1 element padding or XOR swizzling (CuTe/CUTLASS swizzle) to shared-memory tiles",
            "Inspect Nsight Compute l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
        ])
        headroom = min(snapshot.shared_bank_conflict_factor, 4.0)
    elif snapshot.sm_compute_pct >= 60.0 and snapshot.sm_compute_pct >= snapshot.dram_bw_pct:
        primary = "compute_bound"
        evidence.append(
            f"Tensor Core throughput at {snapshot.sm_compute_pct:.1f}% of dense peak "
            f"(DRAM BW {snapshot.dram_bw_pct:.1f}%)"
        )
        actions.extend([
            "Move matrix multiplies to lower precision (BF16 -> FP8 on Hopper, or FP8 -> NVFP4/MXFP4 on Blackwell)",
            "Verify CUTLASS/cuBLASLt tile sizes avoid wave quantisation on odd hidden dimensions",
            "Keep prefill separated from latency-sensitive decode (chunked prefill or disaggregated prefill/decode)",
        ])
        headroom = 100.0 / max(snapshot.sm_compute_pct, 60.0)
    elif snapshot.dram_bw_pct >= 60.0:
        primary = "memory_bandwidth_bound"
        evidence.append(
            f"HBM throughput saturated at {snapshot.dram_bw_pct:.1f}% of datasheet ceiling "
            f"(SM compute {snapshot.sm_compute_pct:.1f}%)"
        )
        actions.extend([
            "Increase decode batch size via continuous batching to raise GEMM arithmetic intensity toward the ridge point",
            "Quantise weights (FP8 / MXFP4) and KV cache (FP8) to cut bytes read per token",
            "For bandwidth-limited workloads, prefer H200 (4.8 TB/s) or B200 (8.0 TB/s) over H100 (3.35 TB/s)",
        ])
        headroom = 100.0 / max(snapshot.dram_bw_pct, 60.0)
    else:
        primary = "latency_or_occupancy_bound"
        evidence.append(
            f"Neither compute ({snapshot.sm_compute_pct:.1f}%) nor HBM bandwidth ({snapshot.dram_bw_pct:.1f}%) "
            f"is saturated; achieved occupancy {snapshot.achieved_occupancy_pct:.1f}%"
        )
        actions.extend([
            "Inspect Nsight Compute warp stall reasons (long scoreboard, barrier, not selected) and register spill count",
            "Split K or split KV across more thread blocks (FlashDecoding / Split-K GEMM) to eliminate SM under-fill",
            "Check thread-block register pressure and shared-memory footprint against SM ceilings",
        ])
        headroom = min(3.0, 70.0 / max(snapshot.sm_compute_pct, snapshot.dram_bw_pct, 20.0))

    # Secondary flags (non-exclusive warnings)
    if snapshot.achieved_occupancy_pct < 35.0 and primary != "compute_bound":
        secondary.append("low_sm_occupancy")
    if snapshot.shared_bank_conflict_factor >= 2.0 and primary != "shared_memory_bank_conflict_bound":
        secondary.append("shared_memory_bank_conflicts")
    if snapshot.nccl_comm_pct >= 15.0 and primary != "communication_bound":
        secondary.append("elevated_nccl_overhead")
    if snapshot.host_launch_gap_pct >= 10.0 and primary != "host_launch_bound":
        secondary.append("noticeable_launch_gaps")

    return DiagnosticVerdict(
        snapshot_name=snapshot.name,
        primary_bottleneck=primary,
        secondary_flags=tuple(secondary),
        evidence=tuple(evidence),
        recommended_actions=tuple(actions),
        headroom_multiplier_bound=round(headroom, 2),
        data_provenance=snapshot.data_provenance,
    )


SYNTHETIC_CASE_PROFILES: Dict[str, ProfileSnapshot] = {
    "aldermoor_eager_decode": ProfileSnapshot(
        name="Aldermoor 8x H100 — eager Python decode (batch 4, no CUDA Graphs)",
        sm_compute_pct=6.5,
        dram_bw_pct=28.0,
        achieved_occupancy_pct=38.0,
        gpu_active_pct=41.0,
        host_launch_gap_pct=48.0,
        nccl_comm_pct=11.0,
        h2d_d2h_pct=2.0,
        shared_bank_conflict_factor=1.0,
        mean_kernel_us=9.5,
    ),
    "aldermoor_pcie_nccl_misconfig": ProfileSnapshot(
        name="Aldermoor 8x H100 — TP8 decode with NCCL PCIe/NUMA misconfiguration",
        sm_compute_pct=14.0,
        dram_bw_pct=39.0,
        achieved_occupancy_pct=52.0,
        gpu_active_pct=88.0,
        host_launch_gap_pct=5.0,
        nccl_comm_pct=46.0,
        h2d_d2h_pct=3.0,
        shared_bank_conflict_factor=1.0,
        mean_kernel_us=42.0,
    ),
    "aldermoor_tuned_tp4_decode": ProfileSnapshot(
        name="Aldermoor 8x H100 — 2x TP4 CUDA-Graphed FP8 decode (batch 32/replica)",
        sm_compute_pct=19.5,
        dram_bw_pct=78.5,
        achieved_occupancy_pct=64.0,
        gpu_active_pct=94.0,
        host_launch_gap_pct=2.5,
        nccl_comm_pct=11.5,
        h2d_d2h_pct=0.5,
        shared_bank_conflict_factor=1.0,
        mean_kernel_us=85.0,
    ),
    "saffron_h100_prefill_contract": ProfileSnapshot(
        name="Saffron Ledger 1x H100 — Gemma 4 31B FP8 prefill (44.5k contract)",
        sm_compute_pct=72.0,
        dram_bw_pct=26.0,
        achieved_occupancy_pct=68.0,
        gpu_active_pct=96.5,
        host_launch_gap_pct=1.0,
        nccl_comm_pct=0.0,
        h2d_d2h_pct=1.5,
        shared_bank_conflict_factor=1.0,
        mean_kernel_us=420.0,
    ),
    "custom_kernel_bank_conflict": ProfileSnapshot(
        name="Prototype Triton/CUDA transpose tile — unpadded stride-32 shared memory",
        sm_compute_pct=18.0,
        dram_bw_pct=31.0,
        achieved_occupancy_pct=50.0,
        gpu_active_pct=92.0,
        host_launch_gap_pct=2.0,
        nccl_comm_pct=0.0,
        h2d_d2h_pct=0.5,
        shared_bank_conflict_factor=16.0,
        mean_kernel_us=65.0,
    ),
}
