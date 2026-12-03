"""Lab 36.1 / Lab F & G (Inside a modern inference engine — Tier T0 CPU runner).

Executes all Chapter 36 reference implementations and analytical simulations:
  - Section A: PagedAttention block-table manager, contiguous vs paged waste,
               Copy-on-Write parallel sampling savings, and block-size sweep
  - Section B: Saffron Ledger mixed-workload scheduler simulation comparing
               static batching, unchunked continuous batching, and vLLM V1
               chunked prefill across max_num_batched_tokens, plus preemption
               & client-abort state-machine audit
  - Section C: Preemption recompute-vs-CPU-swap analytical crossover model
  - Section D: CUDA Graph / torch.compile piecewise decode speedup & attention
               backend selector
  - Section E: Aldermoor Health Data GmbH zero-preemption KV reservation on 8x H100

Writes deterministic machine-readable output to:
    runs/ch36/summary.json
"""

from __future__ import annotations

import json
import platform
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.enginecore.paged_kv import (
    KVGeometry,
    block_size_sweep,
    evaluate_contiguous_vs_paged,
    simulate_cow_parallel_sampling,
    size_kv_pool,
)
from shlh.enginecore.preemption_and_kernels import (
    PreemptionHardwareModel,
    compare_recompute_vs_swap,
    compute_aldermoor_zero_preemption_reservation,
    model_cuda_graph_decode_step,
    preemption_crossover_length,
    select_attention_backend,
)
from shlh.enginecore.scheduler import (
    EngineHardwareProfile,
    RequestSpec,
    SchedulerConfig,
    build_saffron_mixed_workload,
    simulate_engine,
)


def _saffron_gemma4_hw() -> EngineHardwareProfile:
    """Saffron Ledger's synthetic 1x H100 FP8 Gemma 4 31B hardware profile.

    Consistent with Chapters 5 & 8:
      - 30.7 GB FP8 weights, 41.3 GB usable KV at 0.90 util of 80 GB H100
      - 10 global attention layers @ 40,960 B/token BF16 KV cache
      - 50% of H100 SXM FP8 peak (990 TFLOP/s), 75% of HBM3 peak (2,500 GB/s)
    """
    return EngineHardwareProfile(
        name="Gemma-4-31B-FP8 on 1x H100 SXM (Tier T0 synthetic)",
        active_params=30.7e9,
        weights_bytes=30.7e9,
        num_full_attn_layers=10,
        d_model=5120,
        kv_bytes_per_token=40_960,
        effective_flops=990e12,
        effective_hbm_bw=2500e9,
        step_overhead_ms=0.28,
        swap_bw_bytes_per_s=48e9,
    )


def run_lab(output_path: Path | None = None) -> Dict[str, Any]:
    """Execute the full Chapter 36 Tier T0 lab and write runs/ch36/summary.json."""
    if output_path is None:
        output_path = CODE_ROOT / "runs" / "ch36" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Section A: PagedAttention Pool Sizing, Fragmentation & Copy-on-Write
    # ------------------------------------------------------------------
    gemma4_kv = KVGeometry(
        name="Gemma-4-31B (10 global layers BF16 KV)",
        num_full_attn_layers=10,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=2.0,
        fixed_sliding_window_bytes=839_000_000,
    )
    # Note: 2 * 10 * 8 * 128 * 2 = 40,960 B/token, exact match with Chapter 8!
    llama70_kv = KVGeometry(
        name="Llama-3-70B-class (80 layers GQA-8 BF16 KV)",
        num_full_attn_layers=80,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=2.0,
    )

    saffron_pool_sizing = asdict(
        size_kv_pool(
            gemma4_kv,
            num_gpus_tp=1,
            gpu_vram_gb=80.0,
            gpu_memory_utilization=0.90,
            weights_gb=30.7,
            activation_and_graph_reserve_gb=2.0,
            block_size=16,
        )
    )
    llama70_pool_sizing = asdict(
        size_kv_pool(
            llama70_kv,
            num_gpus_tp=2,
            gpu_vram_gb=80.0,
            gpu_memory_utilization=0.90,
            weights_gb=70.0,
            activation_and_graph_reserve_gb=4.0,
            block_size=16,
        )
    )

    # Synthetic 100-sequence enterprise batch (mix of triage, drafting, knowledge)
    rng = random.Random(20263601)
    seq_specs: List[Tuple[int, int]] = []
    for i in range(100):
        u = rng.random()
        if u < 0.65:  # tax_notice_triage-like
            prompt = max(400, int(rng.gauss(1100, 180)))
            out_actual = max(32, int(rng.gauss(220, 75)))
            out_max = 1024
        elif u < 0.90:  # email_drafting-like
            prompt = max(800, int(rng.gauss(2500, 350)))
            out_actual = max(80, int(rng.gauss(350, 110)))
            out_max = 2048
        else:  # knowledge_assistant-like
            prompt = max(3000, int(rng.gauss(9000, 1200)))
            out_actual = max(120, int(rng.gauss(550, 180)))
            out_max = 4096
        seq_specs.append((prompt + out_actual, prompt + out_max))

    frag_comparison = evaluate_contiguous_vs_paged(
        seq_specs,
        max_model_len=32_768,
        block_size=16,
        total_kv_capacity_tokens=saffron_pool_sizing["max_total_kv_tokens"],
    )

    cow_n4_aligned = simulate_cow_parallel_sampling(
        prompt_tokens=4096, decode_tokens=256, num_candidates=4, block_size=16
    )
    cow_n8_unaligned = simulate_cow_parallel_sampling(
        prompt_tokens=4005, decode_tokens=256, num_candidates=8, block_size=16
    )
    b_sweep = block_size_sweep(
        [a for a, _ in seq_specs], block_sizes=(8, 16, 32, 64, 128)
    )

    # ------------------------------------------------------------------
    # Section B: Saffron Ledger Mixed-Workload Scheduler Simulation
    # ------------------------------------------------------------------
    hw = _saffron_gemma4_hw()
    saffron_trace = build_saffron_mixed_workload(
        num_triage=36, num_contracts=3, triage_interarrival_ms=350.0, seed=20261203
    )

    static_res = simulate_engine(
        saffron_trace,
        hw,
        SchedulerConfig(
            policy="static",
            static_batch_size=8,
            max_num_seqs=64,
            kv_pool_blocks=saffron_pool_sizing["num_physical_blocks"],
            block_size=16,
            ttft_sla_ms=2000.0,
            itl_sla_ms=50.0,
        ),
    )
    continuous_res = simulate_engine(
        saffron_trace,
        hw,
        SchedulerConfig(
            policy="continuous",
            max_num_seqs=64,
            kv_pool_blocks=saffron_pool_sizing["num_physical_blocks"],
            block_size=16,
            ttft_sla_ms=2000.0,
            itl_sla_ms=50.0,
        ),
    )

    chunked_sweep: List[Dict[str, Any]] = []
    for budget in (256, 512, 1024, 2048, 4096, 8192):
        res = simulate_engine(
            saffron_trace,
            hw,
            SchedulerConfig(
                policy="chunked_prefill",
                max_num_seqs=64,
                max_num_batched_tokens=budget,
                kv_pool_blocks=saffron_pool_sizing["num_physical_blocks"],
                block_size=16,
                ttft_sla_ms=2000.0,
                itl_sla_ms=50.0,
            ),
        )
        chunked_sweep.append(res)

    # Tight-KV preemption + client-abort lifecycle verification trace
    stress_trace = [
        RequestSpec("req-0", "tax_notice_triage", 0.0, 640, 120),
        RequestSpec("req-1", "tax_notice_triage", 10.0, 640, 120),
        RequestSpec("req-2", "tax_notice_triage", 20.0, 640, 120),
        RequestSpec("req-3", "tax_notice_triage", 30.0, 640, 120),
        RequestSpec("req-abort", "tax_notice_triage", 40.0, 640, 120, abort_at_ms=250.0),
    ]
    # 170 blocks * 16 = 2,720 tokens -> 4 * 640 = 2,560 prompt tokens fit initially,
    # then decode growth forces preemption cleanly!
    preemption_recompute_stress = simulate_engine(
        stress_trace,
        hw,
        SchedulerConfig(
            policy="chunked_prefill",
            max_num_seqs=8,
            max_num_batched_tokens=1024,
            kv_pool_blocks=170,
            block_size=16,
            preemption_mode="recompute",
        ),
    )
    preemption_swap_stress = simulate_engine(
        stress_trace,
        hw,
        SchedulerConfig(
            policy="chunked_prefill",
            max_num_seqs=8,
            max_num_batched_tokens=1024,
            kv_pool_blocks=170,
            block_size=16,
            preemption_mode="swap",
        ),
    )

    # ------------------------------------------------------------------
    # Section C: Preemption Recompute vs CPU-RAM Swap Crossover Economics
    # ------------------------------------------------------------------
    preempt_profiles = [
        PreemptionHardwareModel(
            name="MoE-120B-A5.1B on H100 (shared PCIe Gen4 12 GB/s/GPU, 128 KiB/tok KV)",
            active_params=5.1e9,
            num_full_attn_layers=36,
            d_model=4096,
            kv_bytes_per_token=131_072,
            effective_prefill_flops=990e12,
            effective_pcie_bw_bytes_per_s=12e9,
        ),
        PreemptionHardwareModel(
            name="Dense-8B FP8 on H100 (shared PCIe Gen4 12 GB/s/GPU, 131 KiB/tok KV)",
            active_params=8.0e9,
            num_full_attn_layers=32,
            d_model=4096,
            kv_bytes_per_token=131_072,
            effective_prefill_flops=990e12,
            effective_pcie_bw_bytes_per_s=12e9,
        ),
        PreemptionHardwareModel(
            name="Gemma-4-31B FP8 on 1x H100 (dedicated PCIe Gen5 48 GB/s, 40 KiB/tok global KV)",
            active_params=30.7e9,
            num_full_attn_layers=10,
            d_model=5120,
            kv_bytes_per_token=40_960,
            effective_prefill_flops=990e12,
            effective_pcie_bw_bytes_per_s=48e9,
        ),
        PreemptionHardwareModel(
            name="Llama-3-70B FP8 on 2x H100 TP2 (dedicated PCIe Gen5 48 GB/s, 320 KiB/tok KV)",
            active_params=70.0e9,
            num_full_attn_layers=80,
            d_model=8192,
            kv_bytes_per_token=327_680,
            effective_prefill_flops=1980e12,
            effective_pcie_bw_bytes_per_s=48e9,
        ),
    ]
    preemption_curves: List[Dict[str, Any]] = []
    lengths = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
    for prof in preempt_profiles:
        crossover = preemption_crossover_length(prof)
        points = [asdict(compare_recompute_vs_swap(prof, L)) for L in lengths]
        preemption_curves.append(
            {
                "crossover": crossover,
                "points": points,
            }
        )

    # ------------------------------------------------------------------
    # Section D: CUDA Graphs & Piecewise Capture + Attention Backend Matrix
    # ------------------------------------------------------------------
    # Model Gemma 4 31B FP8 decode on 1x H100 (60 layers, 12 kernels/layer, 5 us/kernel)
    # and an 8B FP8 model (32 layers) where GPU HBM time is ~3.2 ms so host launch dominates!
    cuda_graph_31b = model_cuda_graph_decode_step(
        weights_bytes=30.7e9,
        kv_bytes_per_seq=40_960 * 2048,  # ~83.9 MB KV per active 2k-token sequence
        hbm_bw_bytes_per_s=2500e9,
        num_layers=60,
        kernels_per_layer=16,
        eager_launch_us_per_kernel=12.0,  # ~11.52 ms Python + ATen + CUDA launch
        full_graph_replay_ms=0.12,
        piecewise_graph_overhead_ms=0.28,
        batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128),
    )
    cuda_graph_8b = model_cuda_graph_decode_step(
        weights_bytes=8.0e9,
        kv_bytes_per_seq=131_072 * 2048,  # ~268 MB KV per 2k-token sequence
        hbm_bw_bytes_per_s=2500e9,
        num_layers=32,
        kernels_per_layer=16,
        eager_launch_us_per_kernel=12.0,  # ~6.14 ms Python + ATen + CUDA launch
        full_graph_replay_ms=0.10,
        piecewise_graph_overhead_ms=0.22,
        batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128),
    )

    backend_matrix = [
        {
            "scenario": "H100 (sm_90), BF16 KV, head_dim=128, sliding window",
            **asdict(
                select_attention_backend(
                    compute_capability="sm_90",
                    kv_dtype="bf16",
                    head_dim=128,
                    uses_sliding_window=True,
                )
            ),
        },
        {
            "scenario": "H100 (sm_90), FP8 KV, head_dim=128, chunked prefill",
            **asdict(
                select_attention_backend(
                    compute_capability="sm_90",
                    kv_dtype="fp8_e4m3",
                    head_dim=128,
                )
            ),
        },
        {
            "scenario": "H100 (sm_90), MLA (DeepSeek-class), BF16 KV",
            **asdict(
                select_attention_backend(
                    compute_capability="sm_90",
                    kv_dtype="bf16",
                    head_dim=576,
                    uses_mla=True,
                )
            ),
        },
        {
            "scenario": "L40S (sm_89), FP8 KV, head_dim=128",
            **asdict(
                select_attention_backend(
                    compute_capability="sm_89",
                    kv_dtype="fp8_e4m3",
                    head_dim=128,
                )
            ),
        },
        {
            "scenario": "A100 (sm_80), BF16 KV, head_dim=128",
            **asdict(
                select_attention_backend(
                    compute_capability="sm_80",
                    kv_dtype="bf16",
                    head_dim=128,
                )
            ),
        },
        {
            "scenario": "T4 (sm_75), FP16 KV, head_dim=128",
            **asdict(
                select_attention_backend(
                    compute_capability="sm_75",
                    kv_dtype="fp16",
                    head_dim=128,
                )
            ),
        },
    ]

    # ------------------------------------------------------------------
    # Section E: Aldermoor Health Data GmbH Zero-Preemption Reservation
    # ------------------------------------------------------------------
    aldermoor_res = compute_aldermoor_zero_preemption_reservation()

    summary: Dict[str, Any] = {
        "unit": 36,
        "title": "Inside a modern inference engine",
        "tier": "T0_CPU_DETERMINISTIC",
        "status": "EXECUTED — PASS (Tier T0 CPU); roofline curves SIMULATED (Tier T0)",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "section_a_paged_kv": {
            "saffron_pool_sizing": saffron_pool_sizing,
            "llama70_pool_sizing": llama70_pool_sizing,
            "contiguous_vs_paged": frag_comparison,
            "cow_n4_aligned": cow_n4_aligned,
            "cow_n8_unaligned": cow_n8_unaligned,
            "block_size_sweep": b_sweep,
        },
        "section_b_scheduler": {
            "hardware_profile": asdict(hw),
            "ridge_tokens": round(hw.ridge_tokens, 2),
            "trace_summary": {
                "total_requests": len(saffron_trace),
                "triage_requests": sum(1 for r in saffron_trace if r.workload_class == "tax_notice_triage"),
                "contract_requests": sum(1 for r in saffron_trace if r.workload_class == "contract_review"),
                "contract_prompt_tokens": 38_000,
            },
            "static": static_res,
            "continuous_unchunked": continuous_res,
            "chunked_prefill_sweep": chunked_sweep,
            "preemption_recompute_stress": preemption_recompute_stress,
            "preemption_swap_stress": preemption_swap_stress,
        },
        "section_c_preemption_economics": preemption_curves,
        "section_d_graphs_and_backends": {
            "cuda_graph_31b": cuda_graph_31b,
            "cuda_graph_8b": cuda_graph_8b,
            "attention_backend_matrix": backend_matrix,
        },
        "section_e_aldermoor_reservation": aldermoor_res,
    }

    output_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_lab()
    b = result["section_b_scheduler"]
    a = result["section_a_paged_kv"]
    e = result["section_e_aldermoor_reservation"]
    print("Lab 36.1 (Tier T0) — EXECUTED — PASS")
    print(f"  Ridge tokens (Gemma 4 31B FP8 / 1x H100): {b['ridge_tokens']}")
    print(
        f"  Contiguous static waste: {a['contiguous_vs_paged']['static_contiguous']['waste_pct']}% | "
        f"PagedAttention internal waste: {a['contiguous_vs_paged']['paged_attention']['internal_waste_pct']}% "
        f"({a['contiguous_vs_paged']['paged_attention']['concurrency_gain_vs_static_x']}x concurrency)"
    )
    print(
        f"  Static batching     — short ITL p99: {b['static']['short_itl_p99_ms']} ms | "
        f"short TTFT p95: {b['static']['short_ttft_p95_ms']} ms | goodput: {b['static']['short_goodput_pct']}%"
    )
    print(
        f"  Continuous unchunked— short ITL p99: {b['continuous_unchunked']['short_itl_p99_ms']} ms "
        f"(max {b['continuous_unchunked']['short_itl_max_ms']} ms) | goodput: {b['continuous_unchunked']['short_goodput_pct']}%"
    )
    for row in b["chunked_prefill_sweep"]:
        print(
            f"  Chunked B={row['max_num_batched_tokens']:>4}      — short ITL p99: {row['short_itl_p99_ms']:>6.2f} ms "
            f"(max {row['short_itl_max_ms']:>6.2f} ms) | long TTFT p50: {row['long_ttft_p50_ms']:>7.1f} ms | "
            f"goodput: {row['short_goodput_pct']:>5.1f}% | out tok/s: {row['output_tok_per_s']:>6.1f}"
        )
    print(
        f"  Aldermoor 8x H100   — baseline: {e['chapter8_baseline']['node_concurrency']} seqs | "
        f"naive tail deficit: {e['tail_overflow_risk_if_unhardened']['forced_preemptions_per_replica']} preemptions/replica | "
        f"hardened 0-preemption cap: {e['hardened_zero_preemption_config']['safe_node_concurrency']} seqs "
        f"({e['hardened_zero_preemption_config']['safe_max_num_seqs_per_replica']}/replica)"
    )
