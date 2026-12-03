"""H100 / H200 / B200 MIG geometry, placement bin-packing, and GPU sharing comparator.

Connects Framework 4 (GPU memory & partitioning budgets) directly to Kubernetes
scheduling policies. Explicitly distinguishes decimal gigabytes (GB, 10^9 B)
from binary gibibytes (GiB, 2^30 B).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

BYTES_PER_GB = 1_000_000_000
BYTES_PER_GIB = 1_073_741_824  # 2^30


def decimal_gb_to_gib(gb: float) -> float:
    """Convert decimal gigabytes (10^9 bytes) to binary gibibytes (2^30 bytes)."""
    return (gb * BYTES_PER_GB) / BYTES_PER_GIB


def gib_to_decimal_gb(gib: float) -> float:
    """Convert binary gibibytes (2^30 bytes) to decimal gigabytes (10^9 bytes)."""
    return (gib * BYTES_PER_GIB) / BYTES_PER_GB


@dataclass(frozen=True)
class MIGProfileSpec:
    """Hardware specification for a single NVIDIA MIG GPU Instance profile."""

    name: str
    compute_slices: int  # GPCs / compute slices (out of 7)
    memory_slices: int  # HBM memory slices (out of 8)
    sms: int
    usable_vram_gib: float  # Binary GiB actually allocatable after ECC/reserved
    advertised_vram_gb: float  # Vendor decimal GB label in profile name
    hbm_bandwidth_gbps: float  # Proportional decimal GB/s slice bandwidth
    l2_cache_mib: float  # Hardware-isolated L2 cache partition in MiB
    valid_starts: Tuple[int, ...]  # Legal starting slot indices in 8-slot crossbar
    max_instances: int


@dataclass(frozen=True)
class GPUArchitectureSpec:
    """Physical data-centre GPU architecture parameters supporting MIG."""

    arch_key: str
    product_name: str
    compute_capability: str
    min_driver_major: int
    total_sms: int
    advertised_hbm_gb: float
    usable_hbm_gib: float
    hbm_bandwidth_gbps: float
    l2_cache_mib: float
    nvlink_bw_gbps: float
    monthly_usd_reference: float  # Planning reference (Chapter 2: USD 4,008/mo for H100)
    profiles: Tuple[MIGProfileSpec, ...]

    def profile_by_name(self, name: str) -> MIGProfileSpec:
        for p in self.profiles:
            if p.name == name:
                return p
        raise KeyError(f"Unknown MIG profile '{name}' for {self.arch_key}")


def _build_architectures() -> Dict[str, GPUArchitectureSpec]:
    """Construct exact MIG profile tables for H100 SXM5, H200 SXM, and B200 SXM.

    Notes on hardware geometry:
    - Hopper (H100/H200) and Blackwell (B200) expose 7 MIG compute slices across
      an 8-slot HBM memory-slice placement grid (slots 0..7).
    - Slot 7 carries HBM memory bandwidth/capacity without an independent compute
      GPC, which enforces the asymmetric placement matrix:
        * 1g.X: starts {0, 1, 2, 3, 4, 5, 6} (max 7)
        * 1g.2X: starts {0, 2, 4, 6} (max 4, absorbs slot 7 when placed at 6)
        * 2g.2X: starts {0, 2, 4} (max 3, cannot start at 6)
        * 3g.4X: starts {0, 4} (max 2, absorbs slot 7 when placed at 4)
        * 4g.4X: starts {0} (max 1, lower half only)
        * 7g.8X: starts {0} (max 1, whole GPU)
    """
    h100_profiles = (
        MIGProfileSpec(
            name="1g.10gb",
            compute_slices=1,
            memory_slices=1,
            sms=16,
            usable_vram_gib=9.25,
            advertised_vram_gb=10.0,
            hbm_bandwidth_gbps=418.75,
            l2_cache_mib=6.25,
            valid_starts=(0, 1, 2, 3, 4, 5, 6),
            max_instances=7,
        ),
        MIGProfileSpec(
            name="1g.20gb",
            compute_slices=1,
            memory_slices=2,
            sms=16,
            usable_vram_gib=19.00,
            advertised_vram_gb=20.0,
            hbm_bandwidth_gbps=837.50,
            l2_cache_mib=12.50,
            valid_starts=(0, 2, 4, 6),
            max_instances=4,
        ),
        MIGProfileSpec(
            name="2g.20gb",
            compute_slices=2,
            memory_slices=2,
            sms=32,
            usable_vram_gib=19.00,
            advertised_vram_gb=20.0,
            hbm_bandwidth_gbps=837.50,
            l2_cache_mib=12.50,
            valid_starts=(0, 2, 4),
            max_instances=3,
        ),
        MIGProfileSpec(
            name="3g.40gb",
            compute_slices=3,
            memory_slices=4,
            sms=48,
            usable_vram_gib=38.75,
            advertised_vram_gb=40.0,
            hbm_bandwidth_gbps=1675.00,
            l2_cache_mib=25.00,
            valid_starts=(0, 4),
            max_instances=2,
        ),
        MIGProfileSpec(
            name="4g.40gb",
            compute_slices=4,
            memory_slices=4,
            sms=64,
            usable_vram_gib=38.75,
            advertised_vram_gb=40.0,
            hbm_bandwidth_gbps=1675.00,
            l2_cache_mib=25.00,
            valid_starts=(0,),
            max_instances=1,
        ),
        MIGProfileSpec(
            name="7g.80gb",
            compute_slices=7,
            memory_slices=8,
            sms=132,
            usable_vram_gib=78.00,  # ~79.1 GB decimal usable after ECC overhead (~73.67 GiB raw 80GB; NVIDIA reports ~79.1 GiB on 80 GiB HBM3 H100 SXM5 = 85.9 GB decimal)
            advertised_vram_gb=80.0,
            hbm_bandwidth_gbps=3350.00,
            l2_cache_mib=50.00,
            valid_starts=(0,),
            max_instances=1,
        ),
    )
    # Note on H100 SXM5 HBM3 capacity: H100 SXM5 ships with 80 GiB physical HBM3
    # (85.90 GB decimal), with ~78.0-79.1 GiB usable after ECC/firmware reservation;
    # NVIDIA's MIG profile names use rounded "gb" strings ("1g.10gb" = ~9.25-9.5 GiB usable).
    # We record both advertised label and conservative usable binary GiB explicitly.

    h200_profiles = (
        MIGProfileSpec(
            name="1g.18gb",
            compute_slices=1,
            memory_slices=1,
            sms=16,
            usable_vram_gib=16.50,
            advertised_vram_gb=18.0,
            hbm_bandwidth_gbps=600.00,
            l2_cache_mib=6.25,
            valid_starts=(0, 1, 2, 3, 4, 5, 6),
            max_instances=7,
        ),
        MIGProfileSpec(
            name="1g.35gb",
            compute_slices=1,
            memory_slices=2,
            sms=16,
            usable_vram_gib=33.50,
            advertised_vram_gb=35.0,
            hbm_bandwidth_gbps=1200.00,
            l2_cache_mib=12.50,
            valid_starts=(0, 2, 4, 6),
            max_instances=4,
        ),
        MIGProfileSpec(
            name="2g.35gb",
            compute_slices=2,
            memory_slices=2,
            sms=32,
            usable_vram_gib=33.50,
            advertised_vram_gb=35.0,
            hbm_bandwidth_gbps=1200.00,
            l2_cache_mib=12.50,
            valid_starts=(0, 2, 4),
            max_instances=3,
        ),
        MIGProfileSpec(
            name="3g.71gb",
            compute_slices=3,
            memory_slices=4,
            sms=48,
            usable_vram_gib=67.50,
            advertised_vram_gb=71.0,
            hbm_bandwidth_gbps=2400.00,
            l2_cache_mib=25.00,
            valid_starts=(0, 4),
            max_instances=2,
        ),
        MIGProfileSpec(
            name="4g.71gb",
            compute_slices=4,
            memory_slices=4,
            sms=64,
            usable_vram_gib=67.50,
            advertised_vram_gb=71.0,
            hbm_bandwidth_gbps=2400.00,
            l2_cache_mib=25.00,
            valid_starts=(0,),
            max_instances=1,
        ),
        MIGProfileSpec(
            name="7g.141gb",
            compute_slices=7,
            memory_slices=8,
            sms=132,
            usable_vram_gib=136.00,
            advertised_vram_gb=141.0,
            hbm_bandwidth_gbps=4800.00,
            l2_cache_mib=50.00,
            valid_starts=(0,),
            max_instances=1,
        ),
    )

    b200_profiles = (
        MIGProfileSpec(
            name="1g.23gb",
            compute_slices=1,
            memory_slices=1,
            sms=18,
            usable_vram_gib=21.00,
            advertised_vram_gb=23.0,
            hbm_bandwidth_gbps=1000.00,
            l2_cache_mib=15.75,
            valid_starts=(0, 1, 2, 3, 4, 5, 6),
            max_instances=7,
        ),
        MIGProfileSpec(
            name="1g.45gb",
            compute_slices=1,
            memory_slices=2,
            sms=18,
            usable_vram_gib=42.50,
            advertised_vram_gb=45.0,
            hbm_bandwidth_gbps=2000.00,
            l2_cache_mib=31.50,
            valid_starts=(0, 2, 4, 6),
            max_instances=4,
        ),
        MIGProfileSpec(
            name="2g.45gb",
            compute_slices=2,
            memory_slices=2,
            sms=36,
            usable_vram_gib=42.50,
            advertised_vram_gb=45.0,
            hbm_bandwidth_gbps=2000.00,
            l2_cache_mib=31.50,
            valid_starts=(0, 2, 4),
            max_instances=3,
        ),
        MIGProfileSpec(
            name="3g.90gb",
            compute_slices=3,
            memory_slices=4,
            sms=54,
            usable_vram_gib=85.50,
            advertised_vram_gb=90.0,
            hbm_bandwidth_gbps=4000.00,
            l2_cache_mib=63.00,
            valid_starts=(0, 4),
            max_instances=2,
        ),
        MIGProfileSpec(
            name="4g.90gb",
            compute_slices=4,
            memory_slices=4,
            sms=72,
            usable_vram_gib=85.50,
            advertised_vram_gb=90.0,
            hbm_bandwidth_gbps=4000.00,
            l2_cache_mib=63.00,
            valid_starts=(0,),
            max_instances=1,
        ),
        MIGProfileSpec(
            name="7g.180gb",
            compute_slices=7,
            memory_slices=8,
            sms=148,
            usable_vram_gib=173.00,
            advertised_vram_gb=180.0,
            hbm_bandwidth_gbps=8000.00,
            l2_cache_mib=126.00,
            valid_starts=(0,),
            max_instances=1,
        ),
    )

    return {
        "H100-80GB": GPUArchitectureSpec(
            arch_key="H100-80GB",
            product_name="NVIDIA H100 80GB HBM3",
            compute_capability="sm_90",
            min_driver_major=525,
            total_sms=132,
            advertised_hbm_gb=80.0,
            usable_hbm_gib=78.00,
            hbm_bandwidth_gbps=3350.0,
            l2_cache_mib=50.0,
            nvlink_bw_gbps=900.0,
            monthly_usd_reference=4008.0,
            profiles=h100_profiles,
        ),
        "H200-141GB": GPUArchitectureSpec(
            arch_key="H200-141GB",
            product_name="NVIDIA H200 141GB HBM3e",
            compute_capability="sm_90",
            min_driver_major=550,
            total_sms=132,
            advertised_hbm_gb=141.0,
            usable_hbm_gib=136.00,
            hbm_bandwidth_gbps=4800.0,
            l2_cache_mib=50.0,
            nvlink_bw_gbps=900.0,
            monthly_usd_reference=5650.0,
            profiles=h200_profiles,
        ),
        "B200-180GB": GPUArchitectureSpec(
            arch_key="B200-180GB",
            product_name="NVIDIA B200 180GB HBM3e",
            compute_capability="sm_100",
            min_driver_major=570,
            total_sms=148,
            advertised_hbm_gb=180.0,
            usable_hbm_gib=173.00,
            hbm_bandwidth_gbps=8000.0,
            l2_cache_mib=126.0,
            nvlink_bw_gbps=1800.0,
            monthly_usd_reference=7900.0,
            profiles=b200_profiles,
        ),
    }


GPU_ARCHITECTURES: Dict[str, GPUArchitectureSpec] = _build_architectures()


@dataclass(frozen=True)
class WorkloadSpec:
    """Framework 4 memory & compute specification for a Kubernetes serving workload."""

    name: str
    weights_gib: float
    kv_cache_gib: float
    runtime_overhead_gib: float
    min_compute_slices: int = 1
    replicas: int = 1
    require_whole_gpu: bool = False
    isolation_tier: str = "hard_hardware"  # hard_hardware | shared_process | best_effort

    @property
    def total_required_gib(self) -> float:
        return round(self.weights_gib + self.kv_cache_gib + self.runtime_overhead_gib, 4)


@dataclass(frozen=True)
class MIGPlacement:
    """Concrete slot assignment of one workload replica onto a MIG slice."""

    workload_name: str
    replica_index: int
    profile_name: str
    start_slot: int
    memory_slices: int
    compute_slices: int
    required_gib: float
    allocated_gib: float

    @property
    def end_slot_exclusive(self) -> int:
        return self.start_slot + self.memory_slices

    @property
    def internal_waste_gib(self) -> float:
        return round(max(0.0, self.allocated_gib - self.required_gib), 4)


@dataclass
class MIGPackedGPU:
    """One physical GPU holding one or more non-overlapping MIG placements."""

    gpu_index: int
    arch_key: str
    whole_gpu_dedicated: bool
    placements: List[MIGPlacement] = field(default_factory=list)

    @property
    def used_memory_slices(self) -> int:
        return sum(p.memory_slices for p in self.placements)

    @property
    def used_compute_slices(self) -> int:
        return sum(p.compute_slices for p in self.placements)

    @property
    def allocated_vram_gib(self) -> float:
        return round(sum(p.allocated_gib for p in self.placements), 4)

    @property
    def required_vram_gib(self) -> float:
        return round(sum(p.required_gib for p in self.placements), 4)

    @property
    def occupied_slots(self) -> List[int]:
        slots: List[int] = []
        for p in self.placements:
            slots.extend(range(p.start_slot, p.end_slot_exclusive))
        return sorted(slots)

    def to_dict(self) -> Dict[str, object]:
        spec = GPU_ARCHITECTURES[self.arch_key]
        return {
            "gpu_index": self.gpu_index,
            "arch_key": self.arch_key,
            "whole_gpu_dedicated": self.whole_gpu_dedicated,
            "used_memory_slices": self.used_memory_slices,
            "used_compute_slices": self.used_compute_slices,
            "free_memory_slices": 8 - self.used_memory_slices,
            "free_compute_slices": 7 - self.used_compute_slices,
            "occupied_slots": self.occupied_slots,
            "required_vram_gib": self.required_vram_gib,
            "allocated_vram_gib": self.allocated_vram_gib,
            "vram_utilisation_pct": round(
                100.0 * self.required_vram_gib / spec.usable_hbm_gib, 2
            ),
            "slice_utilisation_pct": round(100.0 * self.used_memory_slices / 8.0, 2),
            "placements": [asdict(p) for p in self.placements],
        }


@dataclass(frozen=True)
class MIGPackResult:
    """Summary of packing a fleet of workloads onto physical GPUs with MIG."""

    arch_key: str
    gpus_with_mig: int
    gpus_without_mig: int
    mig_partitioned_gpus: int
    dedicated_whole_gpus: int
    gpu_reduction_count: int
    monthly_cost_with_mig_usd: float
    monthly_cost_without_mig_usd: float
    monthly_savings_usd: float
    mean_vram_utilisation_pct: float
    total_internal_fragmentation_gib: float
    total_external_free_memory_slices: int
    packed_gpus: Tuple[MIGPackedGPU, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "arch_key": self.arch_key,
            "gpus_with_mig": self.gpus_with_mig,
            "gpus_without_mig": self.gpus_without_mig,
            "mig_partitioned_gpus": self.mig_partitioned_gpus,
            "dedicated_whole_gpus": self.dedicated_whole_gpus,
            "gpu_reduction_count": self.gpu_reduction_count,
            "monthly_cost_with_mig_usd": self.monthly_cost_with_mig_usd,
            "monthly_cost_without_mig_usd": self.monthly_cost_without_mig_usd,
            "monthly_savings_usd": self.monthly_savings_usd,
            "mean_vram_utilisation_pct": self.mean_vram_utilisation_pct,
            "total_internal_fragmentation_gib": self.total_internal_fragmentation_gib,
            "total_external_free_memory_slices": self.total_external_free_memory_slices,
            "packed_gpus": [g.to_dict() for g in self.packed_gpus],
        }


def select_smallest_mig_profile(
    workload: WorkloadSpec,
    arch_key: str = "H100-80GB",
    safety_headroom_gib: float = 0.0,
) -> MIGProfileSpec:
    """Return the smallest MIG profile satisfying Framework 4 VRAM and compute bounds."""
    if arch_key not in GPU_ARCHITECTURES:
        raise ValueError(f"Unsupported GPU architecture: {arch_key}")
    spec = GPU_ARCHITECTURES[arch_key]
    needed_gib = workload.total_required_gib + safety_headroom_gib
    if needed_gib > spec.usable_hbm_gib:
        raise ValueError(
            f"Workload '{workload.name}' needs {needed_gib:.2f} GiB, exceeding "
            f"{arch_key} single-GPU usable HBM ({spec.usable_hbm_gib:.2f} GiB); "
            f"multi-GPU tensor parallelism required."
        )
    if workload.require_whole_gpu:
        return spec.profiles[-1]

    candidates = [
        p
        for p in spec.profiles
        if p.usable_vram_gib >= needed_gib
        and p.compute_slices >= workload.min_compute_slices
    ]
    if not candidates:
        raise ValueError(
            f"No MIG profile on {arch_key} satisfies {needed_gib:.2f} GiB and "
            f"{workload.min_compute_slices} compute slices."
        )
    # Minimise memory slices first (scarcer crossbar width), then compute slices
    candidates.sort(key=lambda p: (p.memory_slices, p.compute_slices, p.usable_vram_gib))
    return candidates[0]


def _can_place(occupied_mask: int, start: int, width: int) -> bool:
    for slot in range(start, start + width):
        if slot < 0 or slot >= 8:
            return False
        if (occupied_mask >> slot) & 1:
            return False
    return True


def _mark_slots(occupied_mask: int, start: int, width: int) -> int:
    mask = occupied_mask
    for slot in range(start, start + width):
        mask |= 1 << slot
    return mask


def verify_placement_sequence(
    arch_key: str,
    profile_and_starts: Sequence[Tuple[str, int]],
) -> Dict[str, object]:
    """Validate an explicit sequence of (profile_name, start_slot) on one physical GPU.

    Directly demonstrates the slot-7 hardware placement constraint: placing 3g.40gb
    at slot 0 strands slot 7 (which lacks a compute GPC), whereas placing 3g.40gb at
    slot 4 absorbs slot 7 and allows 2g.20gb(0) + 1g.10gb(2) + 1g.10gb(3) to reach
    100% memory-slice and compute-slice occupancy.
    """
    spec = GPU_ARCHITECTURES[arch_key]
    mask = 0
    used_compute = 0
    used_memory = 0
    errors: List[str] = []
    placed: List[Dict[str, object]] = []

    for prof_name, start_slot in profile_and_starts:
        prof = spec.profile_by_name(prof_name)
        if start_slot not in prof.valid_starts:
            errors.append(
                f"Illegal start slot {start_slot} for {prof_name}; "
                f"valid starts are {list(prof.valid_starts)}."
            )
            continue
        if not _can_place(mask, start_slot, prof.memory_slices):
            errors.append(
                f"Slot collision placing {prof_name} at start={start_slot} "
                f"(width={prof.memory_slices})."
            )
            continue
        mask = _mark_slots(mask, start_slot, prof.memory_slices)
        used_compute += prof.compute_slices
        used_memory += prof.memory_slices
        placed.append(
            {
                "profile": prof_name,
                "start_slot": start_slot,
                "end_slot_exclusive": start_slot + prof.memory_slices,
                "compute_slices": prof.compute_slices,
                "memory_slices": prof.memory_slices,
                "usable_vram_gib": prof.usable_vram_gib,
            }
        )

    free_slots = [s for s in range(8) if not ((mask >> s) & 1)]
    slot7_stranded = (free_slots == [7])
    return {
        "arch_key": arch_key,
        "valid": len(errors) == 0 and used_compute <= 7 and used_memory <= 8,
        "errors": errors,
        "used_compute_slices": used_compute,
        "used_memory_slices": used_memory,
        "free_slots": free_slots,
        "slot7_stranded_unusable_for_1g": slot7_stranded,
        "placed": placed,
    }


def _solve_single_gpu_assignment(
    items: Sequence[Tuple[WorkloadSpec, int, MIGProfileSpec]],
) -> Optional[List[MIGPlacement]]:
    """Exact backtracking solver testing whether all items legally fit on one GPU.

    Prefers placing 3g.4X at slot 4 (absorbing memory-only slot 7) before slot 0 so
    that remaining compute slices 0..3 stay contiguous for 2g/1g instances.
    """
    if sum(p.memory_slices for _, _, p in items) > 8:
        return None
    if sum(p.compute_slices for _, _, p in items) > 7:
        return None

    ordered = sorted(
        items,
        key=lambda x: (-x[2].memory_slices, -x[2].compute_slices, x[0].name, x[1]),
    )
    placements: List[MIGPlacement] = []

    def backtrack(idx: int, mask: int) -> bool:
        if idx == len(ordered):
            return True
        wl, rep_idx, prof = ordered[idx]
        # Try highest start slot first for 3g/1g.2X to absorb memory-only slot 7
        starts = (
            tuple(reversed(prof.valid_starts))
            if (prof.memory_slices in (2, 4) and 7 in range(prof.valid_starts[-1], prof.valid_starts[-1] + prof.memory_slices))
            else prof.valid_starts
        )
        for start in starts:
            if _can_place(mask, start, prof.memory_slices):
                placements.append(
                    MIGPlacement(
                        workload_name=wl.name,
                        replica_index=rep_idx,
                        profile_name=prof.name,
                        start_slot=start,
                        memory_slices=prof.memory_slices,
                        compute_slices=prof.compute_slices,
                        required_gib=wl.total_required_gib,
                        allocated_gib=prof.usable_vram_gib,
                    )
                )
                if backtrack(idx + 1, _mark_slots(mask, start, prof.memory_slices)):
                    return True
                placements.pop()
        return False

    if backtrack(0, 0):
        return list(placements)
    return None


def pack_mig_workloads(
    workloads: Sequence[WorkloadSpec],
    arch_key: str = "H100-80GB",
    safety_headroom_gib: float = 0.0,
) -> MIGPackResult:
    """Pack serving workloads onto minimum physical GPUs honouring MIG crossbar rules."""
    spec = GPU_ARCHITECTURES[arch_key]
    dedicated_items: List[Tuple[WorkloadSpec, int, MIGProfileSpec]] = []
    mig_items: List[Tuple[WorkloadSpec, int, MIGProfileSpec]] = []

    for wl in workloads:
        if wl.replicas <= 0:
            raise ValueError(f"Workload '{wl.name}' must have replicas >= 1")
        prof = select_smallest_mig_profile(
            wl, arch_key=arch_key, safety_headroom_gib=safety_headroom_gib
        )
        for rep in range(1, wl.replicas + 1):
            if wl.require_whole_gpu or prof.memory_slices == 8:
                dedicated_items.append((wl, rep, spec.profiles[-1]))
            else:
                mig_items.append((wl, rep, prof))

    # Sort MIG replicas largest-first (First-Fit Decreasing with exact per-GPU crossbar check)
    mig_items.sort(
        key=lambda x: (-x[2].memory_slices, -x[2].compute_slices, x[0].name, x[1])
    )

    mig_bins: List[List[Tuple[WorkloadSpec, int, MIGProfileSpec]]] = []
    mig_solutions: List[List[MIGPlacement]] = []

    for item in mig_items:
        placed = False
        for bin_idx, existing in enumerate(mig_bins):
            candidate = existing + [item]
            sol = _solve_single_gpu_assignment(candidate)
            if sol is not None:
                mig_bins[bin_idx] = candidate
                mig_solutions[bin_idx] = sol
                placed = True
                break
        if not placed:
            sol = _solve_single_gpu_assignment([item])
            if sol is None:
                raise RuntimeError(f"Single item {item[0].name} failed MIG placement")
            mig_bins.append([item])
            mig_solutions.append(sol)

    packed_gpus: List[MIGPackedGPU] = []
    gpu_counter = 0

    for sol in mig_solutions:
        packed_gpus.append(
            MIGPackedGPU(
                gpu_index=gpu_counter,
                arch_key=arch_key,
                whole_gpu_dedicated=False,
                placements=sorted(sol, key=lambda p: p.start_slot),
            )
        )
        gpu_counter += 1

    for wl, rep, whole_prof in dedicated_items:
        packed_gpus.append(
            MIGPackedGPU(
                gpu_index=gpu_counter,
                arch_key=arch_key,
                whole_gpu_dedicated=True,
                placements=[
                    MIGPlacement(
                        workload_name=wl.name,
                        replica_index=rep,
                        profile_name=whole_prof.name,
                        start_slot=0,
                        memory_slices=8,
                        compute_slices=7,
                        required_gib=wl.total_required_gib,
                        allocated_gib=whole_prof.usable_vram_gib,
                    )
                ],
            )
        )
        gpu_counter += 1

    total_replicas = len(mig_items) + len(dedicated_items)
    gpus_with_mig = len(packed_gpus)
    gpus_without_mig = total_replicas  # 1 replica = 1 whole GPU without sharing
    monthly_with = round(gpus_with_mig * spec.monthly_usd_reference, 2)
    monthly_without = round(gpus_without_mig * spec.monthly_usd_reference, 2)
    savings = round(monthly_without - monthly_with, 2)

    total_req = sum(g.required_vram_gib for g in packed_gpus)
    total_cap = gpus_with_mig * spec.usable_hbm_gib if gpus_with_mig > 0 else 1.0
    mean_util = round(100.0 * total_req / total_cap, 2) if gpus_with_mig > 0 else 0.0
    internal_frag = round(
        sum(p.internal_waste_gib for g in packed_gpus for p in g.placements), 4
    )
    external_free_slices = sum(8 - g.used_memory_slices for g in packed_gpus)

    return MIGPackResult(
        arch_key=arch_key,
        gpus_with_mig=gpus_with_mig,
        gpus_without_mig=gpus_without_mig,
        mig_partitioned_gpus=len(mig_solutions),
        dedicated_whole_gpus=len(dedicated_items),
        gpu_reduction_count=gpus_without_mig - gpus_with_mig,
        monthly_cost_with_mig_usd=monthly_with,
        monthly_cost_without_mig_usd=monthly_without,
        monthly_savings_usd=savings,
        mean_vram_utilisation_pct=mean_util,
        total_internal_fragmentation_gib=internal_frag,
        total_external_free_memory_slices=external_free_slices,
        packed_gpus=tuple(packed_gpus),
    )


@dataclass(frozen=True)
class SharingComparisonRow:
    """Analytical comparison row for a GPU sharing mode at k co-resident workloads."""

    mode: str
    co_resident_workloads: int
    memory_isolation: bool
    bandwidth_isolation: bool
    fault_isolation: bool
    compute_qos_enforcement: str
    effective_throughput_efficiency: float  # Fraction of ideal aggregate GPU throughput
    p99_latency_multiplier: float  # Analytical multiplier vs dedicated baseline (SIMULATED)
    oom_blast_radius_pods: int  # Pods killed/corrupted by one rogue OOM/fault
    max_safe_multi_tenant: bool


def compare_sharing_modes(
    co_resident_counts: Sequence[int] = (1, 2, 4, 7),
    base_context_switch_loss: float = 0.032,
) -> List[SharingComparisonRow]:
    """Quantitatively compare Dedicated, MIG, MPS, and Time-Slicing (SIMULATED Tier T0).

    Analytical models:
    - Dedicated: k = 1 only (each workload gets a whole GPU); 0% contention.
    - MIG: hardware-isolated SMs, L2 cache, and HBM controllers -> 1.00x tail inflation,
      tiny ~1.5% fixed crossbar/ECC slice overhead when partitioned (k > 1), zero OOM/fault blast.
    - MPS: shared address space & daemon (~2.5% base overhead), L2/HBM contention grows as
      1 + 0.14 * (k - 1) under mixed prefill/decode bursts, shared fault domain blasts all k pods.
    - Time-Slicing: temporal preemption overhead eta(k) = min(0.45, base * (k - 1)^1.25),
      zero memory isolation (all k pods share physical HBM -> OOM blast = k),
      super-linear p99 tail amplification L_p99(k) = (1 + 0.55 * (k - 1)) / (1 - eta(k)).
    """
    rows: List[SharingComparisonRow] = []
    for k in co_resident_counts:
        if k < 1 or k > 7:
            raise ValueError(f"co_resident_count must be between 1 and 7; got {k}")

        # 1. Dedicated (reference per GPU, k=1 effective per physical GPU)
        if k == 1:
            rows.append(
                SharingComparisonRow(
                    mode="Dedicated",
                    co_resident_workloads=1,
                    memory_isolation=True,
                    bandwidth_isolation=True,
                    fault_isolation=True,
                    compute_qos_enforcement="hardware_whole_gpu",
                    effective_throughput_efficiency=1.000,
                    p99_latency_multiplier=1.000,
                    oom_blast_radius_pods=1,
                    max_safe_multi_tenant=True,
                )
            )

        # 2. MIG (hardware-isolated up to 7 slices on H100/H200/B200)
        mig_eff = 1.000 if k == 1 else round(1.0 - 0.015 - 0.004 * (k - 1), 4)
        rows.append(
            SharingComparisonRow(
                mode="MIG",
                co_resident_workloads=k,
                memory_isolation=True,
                bandwidth_isolation=True,
                fault_isolation=True,
                compute_qos_enforcement="hardware_sm_l2_hbm_slices",
                effective_throughput_efficiency=mig_eff,
                p99_latency_multiplier=1.000,
                oom_blast_radius_pods=1,
                max_safe_multi_tenant=True,
            )
        )

        # 3. MPS (compute concurrency with shared address space & L2/HBM contention)
        mps_eff = round(max(0.65, 1.0 - 0.025 - 0.028 * (k - 1)), 4)
        mps_p99 = round(1.0 + 0.14 * (k - 1) + 0.015 * ((k - 1) ** 2), 4)
        rows.append(
            SharingComparisonRow(
                mode="MPS",
                co_resident_workloads=k,
                memory_isolation=False,  # Pinned limit optional, address space & fault domain shared
                bandwidth_isolation=False,
                fault_isolation=False,
                compute_qos_enforcement="active_thread_pct_soft_qos",
                effective_throughput_efficiency=mps_eff,
                p99_latency_multiplier=mps_p99,
                oom_blast_radius_pods=k,
                max_safe_multi_tenant=False,
            )
        )

        # 4. Time-Slicing (Device Plugin replicas, zero memory/bandwidth/fault isolation)
        eta_cs = min(0.45, base_context_switch_loss * ((k - 1) ** 1.25)) if k > 1 else 0.0
        ts_eff = round(1.0 - eta_cs, 4)
        ts_p99 = round((1.0 + 0.55 * (k - 1)) / (1.0 - eta_cs), 4)
        rows.append(
            SharingComparisonRow(
                mode="Time-Slicing",
                co_resident_workloads=k,
                memory_isolation=False,
                bandwidth_isolation=False,
                fault_isolation=False,
                compute_qos_enforcement="none_preemptive_quanta",
                effective_throughput_efficiency=ts_eff,
                p99_latency_multiplier=ts_p99,
                oom_blast_radius_pods=k,
                max_safe_multi_tenant=False,
            )
        )

    return rows


@dataclass(frozen=True)
class TenantIsolationDecision:
    """Governance verdict for admitting a GPU sharing mode in a target environment."""

    organisation: str
    mode: str
    admitted: bool
    reasons: Tuple[str, ...]


def evaluate_isolation_policy(
    organisation: str,
    mode: str,
    multi_tenant: bool,
    regulated_clinical_or_restricted: bool,
    strict_p99_sla: bool,
) -> TenantIsolationDecision:
    """Apply hard enterprise isolation rules to a proposed GPU sharing strategy."""
    valid_modes = {"Dedicated", "MIG", "MPS", "Time-Slicing"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown sharing mode '{mode}'; expected one of {sorted(valid_modes)}")

    reasons: List[str] = []
    admitted = True

    if mode == "Time-Slicing":
        if multi_tenant or regulated_clinical_or_restricted:
            admitted = False
            reasons.append(
                "REJECTED: Time-Slicing provides zero HBM memory isolation and shares a single "
                "GPU fault domain; any tenant can trigger cross-pod OOM kills or leak timing channels."
            )
        if strict_p99_sla:
            admitted = False
            reasons.append(
                "REJECTED: Preemptive GPU context switching induces super-linear p99 latency spikes "
                "(1.60x at k=2, 3.03x at k=4, 6.15x at k=7 in Tier T0 simulation)."
            )
        if admitted:
            reasons.append(
                "ADMITTED WITH CAUTION: Acceptable only for non-production single-tenant dev/CI notebooks."
            )
    elif mode == "MPS":
        if regulated_clinical_or_restricted and multi_tenant:
            admitted = False
            reasons.append(
                "REJECTED: MPS couples all co-resident clients into a shared CUDA fault domain; "
                "an unrecoverable exception in one process terminates the MPS daemon and every peer."
            )
        elif strict_p99_sla and multi_tenant:
            admitted = False
            reasons.append(
                "REJECTED: Shared L2 cache and HBM3 controllers create noisy-neighbour tail inflation "
                "under mixed prefill/decode bursts."
            )
        else:
            reasons.append(
                "ADMITTED: Permitted for trusted single-tenant internal microservice co-location with "
                "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT enforced."
            )
    elif mode == "MIG":
        reasons.append(
            "ADMITTED: Hardware-enforced SM, L2 cache, memory-controller, and HBM isolation "
            "eliminates cross-tenant OOM and noisy-neighbour bandwidth leakage."
        )
    else:  # Dedicated
        reasons.append(
            "ADMITTED: Full physical GPU dedication gives maximal fault, memory, and NVLink isolation."
        )

    return TenantIsolationDecision(
        organisation=organisation,
        mode=mode,
        admitted=admitted,
        reasons=tuple(reasons),
    )
