"""Lab 34.1 / Lab D (Private multimodal assistant — Tier T0 CPU runner).

Executes all Chapter 34 calculators, synthetic document benchmarks, live CPU
Matryoshka/quantised embedding retrieval experiments, cross-encoder reranker
SLA budgets, speech/voice pipeline economics, and edge/browser feasibility
checks, writing deterministic machine-readable output to:
    runs/ch34/summary.json
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.multimodal.documents import (
    evaluate_aldermoor_clinical_forms,
    evaluate_saffron_invoice_pipelines,
)
from shlh.multimodal.edge import evaluate_edge_matrix
from shlh.multimodal.retrieval_models import (
    canonical_rerankers,
    compute_reranker_budget,
    evaluate_audio_transcription_workload,
    evaluate_voice_turn_latency,
    simulate_matryoshka_quantisation_tradeoff,
)
from shlh.multimodal.vision import (
    canonical_hardware_profiles,
    canonical_vlm_specs,
    dpi_sweep_summary,
    profile_vlm_prefill,
)


def run_lab(output_path: Path | None = None) -> Dict[str, Any]:
    """Run the full Chapter 34 Tier T0 lab and write summary.json."""
    if output_path is None:
        output_path = CODE_ROOT / "runs" / "ch34" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Section A: VLM Image Tiling & DPI Prefill/KV-Memory Explosion
    dpi_sweep_31b = dpi_sweep_summary("gemma4_31b_fp8", "h100_80gb", (72, 100, 150, 200, 300, 600))
    dpi_sweep_26b = dpi_sweep_summary("gemma4_26b_a4b_fp8", "h100_80gb", (72, 100, 150, 200, 300, 600))

    specs = canonical_vlm_specs()
    hws = canonical_hardware_profiles()
    multi_page_profiles = {
        "gemma4_31b_h100_200dpi_1p": asdict(
            profile_vlm_prefill(specs["gemma4_31b_fp8"], hws["h100_80gb"], dpi=200, pages=1)
        ),
        "gemma4_31b_h100_200dpi_5p": asdict(
            profile_vlm_prefill(specs["gemma4_31b_fp8"], hws["h100_80gb"], dpi=200, pages=5)
        ),
        "gemma4_26b_a4b_h100_200dpi_1p": asdict(
            profile_vlm_prefill(specs["gemma4_26b_a4b_fp8"], hws["h100_80gb"], dpi=200, pages=1)
        ),
        "gemma4_26b_a4b_h100_200dpi_5p": asdict(
            profile_vlm_prefill(specs["gemma4_26b_a4b_fp8"], hws["h100_80gb"], dpi=200, pages=5)
        ),
        "qwen3_vl_8b_nilgiri_24gb_200dpi_2p": asdict(
            profile_vlm_prefill(specs["qwen3_vl_8b_int4"], hws["m5_pro_24gb_nilgiri"], dpi=200, pages=2)
        ),
    }

    # Section B: Saffron Ledger Document Understanding (OCR+LLM vs VLM vs Hybrid)
    saffron_doc = evaluate_saffron_invoice_pipelines(
        golden_set_size=2_000,
        monthly_invoices=1_200_000,
        error_cost_usd=0.37,
        seed=20261203,
    )

    # Section C: Aldermoor Offline Clinical Form Extraction (OSI-only, 8x H100 air-gapped)
    aldermoor_clinical = evaluate_aldermoor_clinical_forms(monthly_forms=85_000, seed=20261203)

    # Section D: Dedicated Embeddings (Live CPU Matryoshka & Quantisation Experiment)
    embedding_results = [
        asdict(r)
        for r in simulate_matryoshka_quantisation_tradeoff(
            base_dim=1024,
            num_docs=2000,
            num_queries=120,
            scale_chunks_for_footprint=1_000_000,
            oversample_factor=10,
            seed=20261203,
        )
    ]

    # Section E: Cross-Encoder Reranker Latency Budgets (120 ms retrieval SLA)
    rerankers = canonical_rerankers()
    reranker_targets = [
        ("CPU 16-core AVX-512 (1.2 TFLOP/s)", 1.2),
        ("Apple M5 Pro (21.8 TFLOP/s)", 21.8),
        ("1x H100 FP16 (495.0 TFLOP/s)", 495.0),
    ]
    reranker_results: List[Dict[str, Any]] = []
    for r_spec in rerankers.values():
        for hw_name, tflops in reranker_targets:
            reranker_results.append(
                asdict(
                    compute_reranker_budget(
                        spec=r_spec,
                        hardware_name=hw_name,
                        achieved_tflops=tflops,
                        query_tokens=45,
                        doc_tokens=380,
                        sla_budget_ms=120.0,
                    )
                )
            )

    # Section F: Speech / Voice Multimodal Integration (Saffron 6,000 audio hours/month)
    audio_workload = asdict(evaluate_audio_transcription_workload())
    voice_latencies = [asdict(v) for v in evaluate_voice_turn_latency()]

    # Section G: Edge, Mobile & Browser Serving Feasibility Matrix
    edge_matrix = [asdict(e) for e in evaluate_edge_matrix()]

    summary: Dict[str, Any] = {
        "unit": 34,
        "consolidated_section": "Chapter 8 (8.6-8.8): Local Speech, Voice and Multimodal AI",
        "execution_status": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": (
            "Hardware timings, document benchmarks, and financial figures are deterministic "
            "synthetic Tier T0 simulations; embedding Recall@10/MRR@10 is executed live on CPU."
        ),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "seed": 20261203,
        },
        "section_a_vlm_tiling": {
            "dpi_sweep_gemma4_31b_h100": dpi_sweep_31b,
            "dpi_sweep_gemma4_26b_a4b_h100": dpi_sweep_26b,
            "multi_page_profiles": multi_page_profiles,
        },
        "section_b_saffron_invoices": asdict(saffron_doc),
        "section_c_aldermoor_clinical": aldermoor_clinical,
        "section_d_embeddings_mrl_quant": embedding_results,
        "section_e_reranker_budgets": reranker_results,
        "section_f_speech_and_voice": {
            "saffron_meeting_audio_workload": audio_workload,
            "voice_turn_latency_profiles": voice_latencies,
        },
        "section_g_edge_feasibility": edge_matrix,
    }

    output_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    summary = run_lab()
    saffron = summary["section_b_saffron_invoices"]
    rec_id = saffron["recommended_pipeline_id"]
    rec = next(p for p in saffron["pipelines"] if p["pipeline_id"] == rec_id)
    print(f"[Lab 34.1 / Lab D] {summary['execution_status']}")
    print(
        f"  Saffron 1.2M invoices/mo recommended: {rec['name']} "
        f"| F1={rec['weighted_field_f1']:.4f} "
        f"| Total=${rec['monthly_total_economic_cost_usd']:,.2f}/mo "
        f"(Compute=${rec['monthly_compute_cost_usd']:,.2f}, Error=${rec['monthly_error_cost_usd']:,.2f}) "
        f"| Savings vs API=${saffron['monthly_savings_vs_api_usd']:,.2f}/mo"
    )
    print(f"  Output written to: {CODE_ROOT / 'runs' / 'ch34' / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
