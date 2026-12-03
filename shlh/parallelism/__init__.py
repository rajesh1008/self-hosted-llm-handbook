"""First-principles distributed LLM parallelism, collective communication and layout optimisation.

Companion package for Unit 48 (Consolidated Chapter 14, Sections 14.1-14.3)
of *The Self-Hosted LLM Handbook - Definitive Mastery Edition*.
"""

from shlh.parallelism.collectives import (
    FABRIC_PRESETS,
    CollectiveCost,
    LinkSpec,
    all_gather_cost,
    all_reduce_cost,
    all_to_all_cost,
    overlap_step_time_us,
    p2p_cost,
    reduce_scatter_cost,
    ring_vs_tree_crossover_bytes,
)
from shlh.parallelism.layouts import (
    GPU_PRESETS,
    MODEL_PRESETS,
    GpuSpec,
    LayoutEvaluation,
    ModelSpec,
    ParallelLayout,
    cp_ring_vs_ulysses_comparison,
    evaluate_layout,
    ep_all_to_all_volume_bytes,
    pp_bubble_fraction,
    tp_comm_volume_bytes,
)
from shlh.parallelism.optimiser import (
    aldermoor_node_comparison,
    cross_node_tp_latency_sweep,
    saffron_70b_layout_comparison,
    solve_tp_breakeven_alpha_us,
    tp_scaling_curve,
)

__all__ = [
    "FABRIC_PRESETS",
    "GPU_PRESETS",
    "MODEL_PRESETS",
    "CollectiveCost",
    "GpuSpec",
    "LayoutEvaluation",
    "LinkSpec",
    "ModelSpec",
    "ParallelLayout",
    "aldermoor_node_comparison",
    "all_gather_cost",
    "all_reduce_cost",
    "all_to_all_cost",
    "cp_ring_vs_ulysses_comparison",
    "cross_node_tp_latency_sweep",
    "ep_all_to_all_volume_bytes",
    "evaluate_layout",
    "overlap_step_time_us",
    "p2p_cost",
    "pp_bubble_fraction",
    "reduce_scatter_cost",
    "ring_vs_tree_crossover_bytes",
    "saffron_70b_layout_comparison",
    "solve_tp_breakeven_alpha_us",
    "tp_comm_volume_bytes",
    "tp_scaling_curve",
]
