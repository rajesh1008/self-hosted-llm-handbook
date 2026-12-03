"""GPU SM execution hierarchy, occupancy, bank-conflict, coalescing, and CUDA Graph models (Chapter 21).

Models NVIDIA CUDA SM scheduling (Ampere/Hopper/Blackwell 32-thread warps) and AMD
CDNA CU scheduling (64-lane wavefronts) from hardware resource constraints.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Sequence

from shlh.gpuarch.roofline import AcceleratorSpec


@dataclass(frozen=True)
class OccupancyResult:
    """Theoretical SM occupancy breakdown for a thread-block kernel launch."""
    accelerator: str
    threads_per_block: int
    warps_per_block: int
    registers_per_thread: int
    shared_mem_bytes_per_block: int
    blocks_limited_by_warps: int
    blocks_limited_by_blocks: int
    blocks_limited_by_registers: int
    blocks_limited_by_shared_mem: int
    active_blocks_per_sm: int
    active_warps_per_sm: int
    max_warps_per_sm: int
    theoretical_occupancy: float       # 0.0 .. 1.0
    limiting_resource: str             # "registers" | "shared_memory" | "warp_limit" | "block_limit" | "infeasible"
    allocated_regs_per_block: int
    allocated_shared_bytes_per_block: int


def _round_up(value: int, granularity: int) -> int:
    if granularity <= 0:
        raise ValueError("granularity must be positive")
    return ((value + granularity - 1) // granularity) * granularity


def compute_sm_occupancy(
    spec: AcceleratorSpec,
    threads_per_block: int,
    registers_per_thread: int,
    shared_mem_bytes_per_block: int = 0,
    reg_alloc_granularity_per_warp: int = 256,
    shared_alloc_granularity_bytes: int = 128,
    max_regs_per_thread: int = 255,
) -> OccupancyResult:
    """Compute exact theoretical SM occupancy from warp, block, register, and shared-memory limits.

    Follows the CUDA Occupancy Calculator rules for Ampere/Hopper/Blackwell SMs:
    - Each warp allocates registers rounded up to 256 registers per warp (8 registers/thread
      granularity on 32-thread warps).
    - Dynamic + static shared memory per block is rounded up to 128-byte granularity.
    - Active blocks per SM is the minimum across four hardware ceilings.
    """
    if threads_per_block <= 0 or registers_per_thread < 0 or shared_mem_bytes_per_block < 0:
        raise ValueError("threads_per_block must be > 0; registers and shared memory must be >= 0")
    if registers_per_thread > max_regs_per_thread:
        raise ValueError(f"registers_per_thread ({registers_per_thread}) exceeds hardware cap ({max_regs_per_thread})")

    warp_size = spec.warp_size
    warps_per_block = math.ceil(threads_per_block / warp_size)
    max_threads_per_block = 1024  # CUDA / HIP standard block cap
    if threads_per_block > max_threads_per_block:
        raise ValueError(f"threads_per_block ({threads_per_block}) exceeds {max_threads_per_block}")

    blocks_by_warps = spec.max_warps_per_sm // warps_per_block
    blocks_by_blocks = spec.max_blocks_per_sm

    if registers_per_thread == 0 or spec.regs_per_sm_32bit == 0:
        regs_per_block = 0
        blocks_by_regs = spec.max_blocks_per_sm
    else:
        regs_per_warp = _round_up(registers_per_thread * warp_size, reg_alloc_granularity_per_warp)
        regs_per_block = regs_per_warp * warps_per_block
        blocks_by_regs = spec.regs_per_sm_32bit // regs_per_block

    shared_sm_bytes = int(round(spec.shared_mem_per_sm_kib * 1024))
    if shared_mem_bytes_per_block == 0:
        alloc_shared = 0
        blocks_by_shared = spec.max_blocks_per_sm
    else:
        alloc_shared = _round_up(shared_mem_bytes_per_block, shared_alloc_granularity_bytes)
        blocks_by_shared = shared_sm_bytes // alloc_shared

    limits = {
        "registers": blocks_by_regs,
        "shared_memory": blocks_by_shared,
        "warp_limit": blocks_by_warps,
        "block_limit": blocks_by_blocks,
    }
    active_blocks = min(limits.values())
    active_warps = active_blocks * warps_per_block
    occupancy = active_warps / spec.max_warps_per_sm if spec.max_warps_per_sm > 0 else 0.0

    if active_blocks == 0:
        limiting = "infeasible"
    else:
        # Priority order when tied reflects actionable tuning levers
        for key in ("registers", "shared_memory", "warp_limit", "block_limit"):
            if limits[key] == active_blocks:
                limiting = key
                break
        else:
            limiting = "block_limit"

    return OccupancyResult(
        accelerator=spec.key,
        threads_per_block=threads_per_block,
        warps_per_block=warps_per_block,
        registers_per_thread=registers_per_thread,
        shared_mem_bytes_per_block=shared_mem_bytes_per_block,
        blocks_limited_by_warps=blocks_by_warps,
        blocks_limited_by_blocks=blocks_by_blocks,
        blocks_limited_by_registers=blocks_by_regs,
        blocks_limited_by_shared_mem=blocks_by_shared,
        active_blocks_per_sm=active_blocks,
        active_warps_per_sm=active_warps,
        max_warps_per_sm=spec.max_warps_per_sm,
        theoretical_occupancy=occupancy,
        limiting_resource=limiting,
        allocated_regs_per_block=regs_per_block,
        allocated_shared_bytes_per_block=alloc_shared,
    )


def wave_quantisation_efficiency(total_blocks: int, num_sms: int, active_blocks_per_sm: int) -> float:
    """Fraction of SM capacity utilised across waves (quantifies tail-wave waste).

    One full wave dispatches W = num_sms * active_blocks_per_sm blocks simultaneously.
    If total_blocks = W + 1, the GPU executes two full wave durations for W + 1 blocks,
    yielding efficiency (W + 1) / (2 * W) ≈ 50%.
    """
    if total_blocks <= 0 or num_sms <= 0 or active_blocks_per_sm <= 0:
        raise ValueError("total_blocks, num_sms, and active_blocks_per_sm must be positive")
    wave_size = num_sms * active_blocks_per_sm
    waves = math.ceil(total_blocks / wave_size)
    return total_blocks / (waves * wave_size)


@dataclass(frozen=True)
class BankConflictResult:
    """Shared-memory bank-conflict analysis for a warp accessing strided elements."""
    stride_elements: int
    element_bytes: int
    warp_size: int
    num_banks: int
    max_ways_per_bank: int             # 1 = conflict-free; 32 = full 32-way serialisation
    distinct_banks_touched: int
    broadcast_words: int               # number of shared words broadcast to >1 lane
    efficiency: float                  # 1.0 / max_ways_per_bank


def shared_memory_bank_conflicts(
    stride_elements: int,
    element_bytes: int = 4,
    warp_size: int = 32,
    num_banks: int = 32,
    bank_width_bytes: int = 4,
) -> BankConflictResult:
    """Compute exact shared-memory bank-conflict replay factor for a warp.

    Each thread lane t in [0, warp_size) accesses byte offset t * stride_elements * element_bytes.
    Multiple threads reading the *same* 4-byte word in the same bank are served via hardware
    broadcast in a single transaction (no conflict). Multiple threads accessing *distinct*
    4-byte words mapped to the same bank serialise into separate transactions.
    """
    if stride_elements < 0 or element_bytes <= 0 or warp_size <= 0 or num_banks <= 0 or bank_width_bytes <= 0:
        raise ValueError("Invalid parameters for shared memory bank-conflict model")

    bank_to_words: dict[int, set[int]] = {}
    word_counts: Counter[int] = Counter()
    for lane in range(warp_size):
        byte_addr = lane * stride_elements * element_bytes
        word_idx = byte_addr // bank_width_bytes
        bank_idx = word_idx % num_banks
        bank_to_words.setdefault(bank_idx, set()).add(word_idx)
        word_counts[word_idx] += 1

    max_ways = max(len(words) for words in bank_to_words.values())
    broadcasts = sum(1 for c in word_counts.values() if c > 1)
    return BankConflictResult(
        stride_elements=stride_elements,
        element_bytes=element_bytes,
        warp_size=warp_size,
        num_banks=num_banks,
        max_ways_per_bank=max_ways,
        distinct_banks_touched=len(bank_to_words),
        broadcast_words=broadcasts,
        efficiency=1.0 / max_ways,
    )


@dataclass(frozen=True)
class CoalescingResult:
    """Global HBM/L2 memory coalescing analysis for one warp transaction."""
    warp_size: int
    element_bytes: int
    sector_bytes: int
    useful_bytes: int
    sectors_touched: int
    bytes_fetched: int
    ideal_sectors: int
    coalescing_efficiency: float       # useful_bytes / bytes_fetched


def coalescing_efficiency(
    addresses_bytes: Sequence[int],
    element_bytes: int = 4,
    sector_bytes: int = 32,
) -> CoalescingResult:
    """Compute exact global memory sector coalescing efficiency for a warp's addresses.

    NVIDIA L2/HBM memory transactions operate in 32-byte sectors. A coalesced 32-thread
    FP32 load (128 contiguous bytes aligned to 32 B) touches 4 sectors (100% efficiency).
    A misaligned offset (+4 B) touches 5 sectors (80% efficiency); a stride-32 access
    touches 32 sectors (12.5% efficiency, burning 8x HBM bandwidth).
    """
    if not addresses_bytes:
        raise ValueError("addresses_bytes must be non-empty")
    if element_bytes <= 0 or sector_bytes <= 0:
        raise ValueError("element_bytes and sector_bytes must be positive")
    sectors = set()
    for addr in addresses_bytes:
        if addr < 0:
            raise ValueError("Byte addresses must be non-negative")
        start_sec = addr // sector_bytes
        end_sec = (addr + element_bytes - 1) // sector_bytes
        for sec in range(start_sec, end_sec + 1):
            sectors.add(sec)

    useful = len(addresses_bytes) * element_bytes
    fetched = len(sectors) * sector_bytes
    ideal = math.ceil(useful / sector_bytes)
    return CoalescingResult(
        warp_size=len(addresses_bytes),
        element_bytes=element_bytes,
        sector_bytes=sector_bytes,
        useful_bytes=useful,
        sectors_touched=len(sectors),
        bytes_fetched=fetched,
        ideal_sectors=ideal,
        coalescing_efficiency=useful / fetched,
    )


@dataclass(frozen=True)
class LaunchOverheadResult:
    """Comparison of eager per-kernel Python/CUDA launch vs CUDA Graph replay."""
    num_kernels: int
    gpu_compute_time_us: float
    eager_host_time_us: float
    eager_wall_time_us: float
    eager_gpu_utilisation_pct: float
    graph_wall_time_us: float
    graph_gpu_utilisation_pct: float
    speedup: float


def decode_step_launch_overhead(
    num_kernels: int,
    mean_kernel_gpu_us: float,
    eager_host_launch_us: float = 15.0,
    graph_launch_overhead_us: float = 18.0,
    graph_inter_kernel_gap_us: float = 0.6,
) -> LaunchOverheadResult:
    """Model a single LLM decode step with eager dispatch vs CUDA Graph replay.

    In eager mode, if the CPU cannot enqueue kernels faster than the GPU drains them
    (eager_host_launch_us > mean_kernel_gpu_us), the GPU stalls between kernels and
    wall time approaches num_kernels * eager_host_launch_us (+ last kernel tail).
    With a captured CUDA Graph, the host submits the entire DAG in one driver call
    (graph_launch_overhead_us), leaving only tiny device-side scheduling gaps.
    """
    if num_kernels <= 0 or mean_kernel_gpu_us <= 0 or eager_host_launch_us < 0:
        raise ValueError("num_kernels and mean_kernel_gpu_us must be > 0; launch overhead >= 0")

    gpu_work = num_kernels * mean_kernel_gpu_us
    eager_host = num_kernels * eager_host_launch_us
    # Pipelined CPU->GPU stream: wall time is max(CPU dispatch stream + 1 kernel, first launch + GPU work)
    eager_wall = max(eager_host + mean_kernel_gpu_us, eager_host_launch_us + gpu_work)
    graph_wall = graph_launch_overhead_us + gpu_work + max(0, num_kernels - 1) * graph_inter_kernel_gap_us

    return LaunchOverheadResult(
        num_kernels=num_kernels,
        gpu_compute_time_us=gpu_work,
        eager_host_time_us=eager_host,
        eager_wall_time_us=eager_wall,
        eager_gpu_utilisation_pct=100.0 * gpu_work / eager_wall,
        graph_wall_time_us=graph_wall,
        graph_gpu_utilisation_pct=100.0 * gpu_work / graph_wall,
        speedup=eager_wall / graph_wall,
    )
