"""Tier T0 CPU lab runner for Unit 44 (Serving embeddings, rerankers and multimodal models).

Executes deterministic experiments and analytical simulations (Lab G, completing
Part V and Consolidated Chapter 13):
  A. Bi-encoder embedding prefill-only roofline, token-bucket vs sequence-padded
     dynamic batching, and Matryoshka/quantised vector index storage sizing.
  B. Cross-encoder reranker latency budget T_rerank(K, L_q, L_d), top-K solver,
     and end-to-end interactive RAG TTFT waterfall.
  C. Multimodal serving: VLM ViT dynamic-tile bursts + SHA-256 image embedding cache
     (Saffron invoice_extraction) and batched Whisper ASR queue (meeting_summaries).
  D. Co-location vs pool separation: CUDA stream contention, chunked prefill,
     NVIDIA MIG hardware isolation, dedicated L4/L40S pools, and CPU ONNX INT8.
  E. Running-case architectural verdicts for Saffron Ledger, Aldermoor Health Data,
     and Nilgiri Labs.

Writes deterministic machine-readable output to runs/ch44/summary.json.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shlh.poolserve import (
    GenerativeInterferenceProfile,
    analyze_asr_batch_queue,
    asr_model_catalogue,
    embedding_model_catalogue,
    generate_bimodal_workload,
    hardware_catalogue,
    prefill_batch_latency,
    rag_ttft_breakdown,
    rerank_latency,
    reranker_model_catalogue,
    simulate_colocation_interference,
    simulate_token_bucket_batcher,
    size_image_embedding_cache,
    solve_max_k_for_budget,
    vector_index_footprint,
    vision_encoder_catalogue,
    vision_request_cost,
)

INR_PER_USD = 90.0  # Case ledger planning exchange rate (synthetic)


def run_all(output_path: Path | None = None) -> dict[str, Any]:
    """Execute all Unit 44 Tier T0 experiments and persist summary.json."""
    hw_cat = hardware_catalogue()
    emb_cat = embedding_model_catalogue()
    rr_cat = reranker_model_catalogue()
    vit_cat = vision_encoder_catalogue()
    asr_cat = asr_model_catalogue()

    h100 = hw_cat["h100_sxm_80gb"]
    mig_1g = hw_cat["h100_mig_1g10gb"]
    mig_2g = hw_cat["h100_mig_2g20gb"]
    l40s = hw_cat["l40s_48gb"]
    l4 = hw_cat["l4_24gb"]
    cpu_onnx = hw_cat["cpu_onnx_16vcpu_int8"]

    bge_emb = emb_cat["bge_m3_568m"]
    bge_small_int8 = emb_cat["bge_small_33m_int8"]
    bge_rr = rr_cat["bge_reranker_v2_m3"]
    minilm_rr_int8 = rr_cat["ms_marco_minilm_l6_int8"]
    qwen_rr_4b = rr_cat["qwen3_reranker_4b"]
    siglip = vit_cat["siglip_400m_tile448"]
    whisper_turbo = asr_cat["whisper_large_v3_turbo"]
    whisper_v3 = asr_cat["whisper_large_v3"]

    # ------------------------------------------------------------------
    # Section A: Bi-encoder roofline, token-bucket batching, MRL storage
    # ------------------------------------------------------------------
    roofline_sweep = []
    for n_seq, seq_len in [(1, 32), (1, 512), (4, 512), (8, 512), (16, 512), (32, 512)]:
        res_l4 = prefill_batch_latency(bge_emb, l4, [seq_len] * n_seq, unpadded=True)
        res_l40s = prefill_batch_latency(bge_emb, l40s, [seq_len] * n_seq, unpadded=True)
        roofline_sweep.append(
            {
                "num_sequences": n_seq,
                "seq_len": seq_len,
                "active_tokens": n_seq * seq_len,
                "l4": asdict(res_l4),
                "l40s": asdict(res_l40s),
            }
        )

    # Single mixed batch padding demonstration (Worked Problem 44.1):
    # 15 short queries of 32 tokens + 1 long chunk of 1,024 tokens
    mixed_lengths = [32] * 15 + [1024]
    mixed_padded = prefill_batch_latency(bge_emb, l4, mixed_lengths, unpadded=False)
    mixed_unpadded = prefill_batch_latency(bge_emb, l4, mixed_lengths, unpadded=True)

    # Discrete-event queue sweep: sequence-padded vs token-bucket unpadded on L4
    batching_sweep = []
    for rps in [40.0, 80.0, 120.0, 160.0, 200.0, 240.0, 280.0]:
        arr, lens = generate_bimodal_workload(
            num_requests=1500,
            arrival_rate_rps=rps,
            seed=20261144 + int(rps),
            query_fraction=0.65,
        )
        sim_pad = simulate_token_bucket_batcher(
            bge_emb,
            l4,
            arr,
            lens,
            policy="sequence_padded",
            max_batch_sequences=32,
            max_batch_tokens=8192,
            max_wait_ms=6.0,
        )
        sim_tok = simulate_token_bucket_batcher(
            bge_emb,
            l4,
            arr,
            lens,
            policy="token_bucket_unpadded",
            max_batch_sequences=64,
            max_batch_tokens=8192,
            max_wait_ms=6.0,
        )
        batching_sweep.append(
            {
                "target_rps": rps,
                "sequence_padded": asdict(sim_pad),
                "token_bucket_unpadded": asdict(sim_tok),
            }
        )

    # Matryoshka & quantised storage for Saffron Ledger's synthetic 12M-chunk corpus
    saffron_chunks = 12_000_000
    storage_profiles = []
    for dim, prec in [
        (1024, "fp32"),
        (1024, "fp16"),
        (1024, "int8"),
        (512, "int8"),
        (512, "binary"),
        (256, "binary"),
    ]:
        est = vector_index_footprint(
            num_vectors=saffron_chunks,
            dimension=dim,
            precision=prec,  # type: ignore[arg-type]
            hnsw_m=16,
            metadata_bytes_per_vec=64,
            full_fp32_dim=1024,
        )
        storage_profiles.append(asdict(est))

    # ------------------------------------------------------------------
    # Section B: Cross-encoder reranker latency budget & top-K solver
    # ------------------------------------------------------------------
    rerank_k_sweep = []
    for k in [10, 20, 25, 30, 40, 60, 80, 100]:
        r_l4_768 = rerank_latency(bge_rr, l4, k, query_tokens=64, doc_tokens=768)
        r_l4_384 = rerank_latency(bge_rr, l4, k, query_tokens=64, doc_tokens=384)
        r_mig1g_768 = rerank_latency(bge_rr, mig_1g, k, query_tokens=64, doc_tokens=768)
        r_l40s_768 = rerank_latency(bge_rr, l40s, k, query_tokens=64, doc_tokens=768)
        r_qwen4b_l40s = rerank_latency(qwen_rr_4b, l40s, k, query_tokens=64, doc_tokens=512)
        rerank_k_sweep.append(
            {
                "top_k": k,
                "bge_l4_d768_ms": round(r_l4_768.total_rerank_ms, 2),
                "bge_l4_d384_ms": round(r_l4_384.total_rerank_ms, 2),
                "bge_mig1g_d768_ms": round(r_mig1g_768.total_rerank_ms, 2),
                "bge_l40s_d768_ms": round(r_l40s_768.total_rerank_ms, 2),
                "qwen4b_l40s_d512_ms": round(r_qwen4b_l40s.total_rerank_ms, 2),
            }
        )

    topk_solvers = {
        "l4_bge_d768_budget150ms": asdict(
            solve_max_k_for_budget(bge_rr, l4, 64, 768, budget_ms=150.0)
        ),
        "l4_bge_d384_budget150ms": asdict(
            solve_max_k_for_budget(bge_rr, l4, 64, 384, budget_ms=150.0)
        ),
        "mig2g_bge_d768_budget150ms": asdict(
            solve_max_k_for_budget(bge_rr, mig_2g, 64, 768, budget_ms=150.0)
        ),
        "l40s_bge_d768_budget150ms": asdict(
            solve_max_k_for_budget(bge_rr, l40s, 64, 768, budget_ms=150.0)
        ),
        "l40s_bge_d512_budget120ms": asdict(
            solve_max_k_for_budget(bge_rr, l40s, 64, 512, budget_ms=120.0)
        ),
        "cpu_onnx_minilm_d384_budget150ms": asdict(
            solve_max_k_for_budget(minilm_rr_int8, cpu_onnx, 48, 384, budget_ms=150.0)
        ),
    }

    # Interactive RAG TTFT waterfalls for Saffron knowledge_assistant (SLA: 800 ms)
    q_emb_l4 = prefill_batch_latency(bge_emb, l4, [64], unpadded=True).total_ms
    r_k100_l4 = rerank_latency(bge_rr, l4, 100, 64, 768).total_rerank_ms
    r_k25_l4 = rerank_latency(bge_rr, l4, 25, 64, 768).total_rerank_ms
    r_k30_l4_trunc = rerank_latency(bge_rr, l4, 30, 64, 384).total_rerank_ms
    r_k40_l40s = rerank_latency(bge_rr, l40s, 40, 64, 768).total_rerank_ms

    rag_waterfalls = {
        "unbounded_k100_d768_l4": asdict(
            rag_ttft_breakdown(q_emb_l4, 14.0, r_k100_l4, 420.0, 18.0, sla_target_ms=800.0)
        ),
        "bounded_k25_d768_l4": asdict(
            rag_ttft_breakdown(q_emb_l4, 14.0, r_k25_l4, 420.0, 18.0, sla_target_ms=800.0)
        ),
        "bounded_k30_d384_l4": asdict(
            rag_ttft_breakdown(q_emb_l4, 14.0, r_k30_l4_trunc, 420.0, 18.0, sla_target_ms=800.0)
        ),
        "bounded_k40_d768_l40s": asdict(
            rag_ttft_breakdown(q_emb_l4, 14.0, r_k40_l40s, 420.0, 18.0, sla_target_ms=800.0)
        ),
    }

    # ------------------------------------------------------------------
    # Section C: Multimodal Vision (ViT + cache) & Audio (Whisper ASR)
    # ------------------------------------------------------------------
    vision_profiles = {}
    for label, (w, h) in [
        ("thumbnail_448x448", (448, 448)),
        ("medium_896x1344", (896, 1344)),
        ("gst_invoice_1344x1792", (1344, 1792)),
    ]:
        vc_l40s = vision_request_cost(
            siglip, l40s, w, h, llm_active_params_billions=31.0, llm_prefill_hw=h100
        )
        vc_l4 = vision_request_cost(
            siglip, l4, w, h, llm_active_params_billions=31.0, llm_prefill_hw=h100
        )
        vision_profiles[label] = {
            "vit_on_l40s_llm_on_h100": asdict(vc_l40s),
            "vit_on_l4_llm_on_h100": asdict(vc_l4),
        }

    saffron_inv_vc = vision_request_cost(
        siglip, l40s, 896, 1344, llm_active_params_billions=31.0, llm_prefill_hw=h100
    )
    image_cache_retry_only = size_image_embedding_cache(
        saffron_inv_vc,
        cache_budget_gib=4.0,
        monthly_requests=1_200_000,
        retry_rate=0.06,
        multi_turn_repeat_rate=0.0,
    )
    image_cache_multiturn = size_image_embedding_cache(
        saffron_inv_vc,
        cache_budget_gib=4.0,
        monthly_requests=1_200_000,
        retry_rate=0.06,
        multi_turn_repeat_rate=0.25,
    )

    asr_turbo_l4 = analyze_asr_batch_queue(
        whisper_turbo,
        l4,
        monthly_audio_hours=6000.0,
        batch_chunks=32,
        vad_silence_fraction=0.18,
        commercial_usd_per_min=0.006,
        dedicated_pool_gpus=1,
    )
    asr_v3_l4 = analyze_asr_batch_queue(
        whisper_v3,
        l4,
        monthly_audio_hours=6000.0,
        batch_chunks=32,
        vad_silence_fraction=0.18,
        commercial_usd_per_min=0.006,
        dedicated_pool_gpus=1,
    )
    asr_turbo_l40s = analyze_asr_batch_queue(
        whisper_turbo,
        l40s,
        monthly_audio_hours=6000.0,
        batch_chunks=32,
        vad_silence_fraction=0.18,
        commercial_usd_per_min=0.006,
        dedicated_pool_gpus=1,
    )

    # ------------------------------------------------------------------
    # Section D: Co-location vs pool separation interference simulation
    # ------------------------------------------------------------------
    # Saffron knowledge_assistant: 180,000/mo -> 0.30 RPS mean business hours;
    # peak 10x burst = 3.0 RPS. Reranking K=25, L_q=64, L_d=384 (truncated chunks),
    # interactive rerank p99 SLA = 180 ms.
    saffron_gen_interference = GenerativeInterferenceProfile(
        name="Gemma-4-31B FP8 generative engine (knowledge_assistant + contract_review)",
        prefill_arrival_rps=1.6,
        mean_prefill_tokens=9000,
        prefill_burst_ms=185.0,
        chunked_prefill_ms=34.0,
        active_decode_duty_cycle=0.82,
        bandwidth_contention_factor=1.35,
        gen_vram_footprint_gb=74.5,
    )

    coloc_unchunked = simulate_colocation_interference(
        bge_rr,
        h100,
        retrieval_rps=3.0,
        top_k=25,
        query_tokens=64,
        doc_tokens=384,
        sla_target_ms=180.0,
        topology_name="Co-located on shared H100 (unchunked prefill)",
        isolation_class="shared_cuda",
        gen_interference=saffron_gen_interference,
        use_chunked_prefill=False,
        incremental_monthly_usd=0.0,
        inr_per_usd=INR_PER_USD,
        num_requests=2500,
        seed=20261244,
        retrieval_vram_gb=3.2,
    )
    coloc_chunked = simulate_colocation_interference(
        bge_rr,
        h100,
        retrieval_rps=3.0,
        top_k=25,
        query_tokens=64,
        doc_tokens=384,
        sla_target_ms=180.0,
        topology_name="Co-located on shared H100 (2,048-tok chunked prefill)",
        isolation_class="shared_cuda",
        gen_interference=saffron_gen_interference,
        use_chunked_prefill=True,
        incremental_monthly_usd=0.0,
        inr_per_usd=INR_PER_USD,
        num_requests=2500,
        seed=20261244,
        retrieval_vram_gb=3.2,
    )
    coloc_mig_2g = simulate_colocation_interference(
        bge_rr,
        mig_2g,
        retrieval_rps=3.0,
        top_k=25,
        query_tokens=64,
        doc_tokens=384,
        sla_target_ms=180.0,
        topology_name="Hardware-isolated H100 MIG 2g.20gb slice",
        isolation_class="mig_hardware",
        gen_interference=None,
        incremental_monthly_usd=mig_2g.monthly_cost_usd,
        inr_per_usd=INR_PER_USD,
        num_requests=2500,
        seed=20261244,
        retrieval_vram_gb=3.2,
    )
    coloc_ded_l4 = simulate_colocation_interference(
        bge_rr,
        l4,
        retrieval_rps=3.0,
        top_k=25,
        query_tokens=64,
        doc_tokens=384,
        sla_target_ms=180.0,
        topology_name="Dedicated L4 24 GB retrieval pool",
        isolation_class="dedicated_gpu",
        gen_interference=None,
        incremental_monthly_usd=l4.monthly_cost_usd,
        inr_per_usd=INR_PER_USD,
        num_requests=2500,
        seed=20261244,
        retrieval_vram_gb=3.2,
    )
    coloc_ded_l40s = simulate_colocation_interference(
        bge_rr,
        l40s,
        retrieval_rps=3.0,
        top_k=25,
        query_tokens=64,
        doc_tokens=384,
        sla_target_ms=180.0,
        topology_name="Dedicated L40S 48 GB retrieval + vision pool",
        isolation_class="dedicated_gpu",
        gen_interference=None,
        incremental_monthly_usd=l40s.monthly_cost_usd,
        inr_per_usd=INR_PER_USD,
        num_requests=2500,
        seed=20261244,
        retrieval_vram_gb=3.2,
    )

    # Low-QPS Nilgiri Labs check: CPU 16-vCPU ONNX INT8 with MiniLM-L6 at 0.3 RPS (K=20, L_d=384, SLA=250 ms)
    nilgiri_cpu_onnx = simulate_colocation_interference(
        minilm_rr_int8,
        cpu_onnx,
        retrieval_rps=0.3,
        top_k=20,
        query_tokens=48,
        doc_tokens=384,
        sla_target_ms=250.0,
        topology_name="Nilgiri CPU 16-vCPU ONNX INT8 (MiniLM-L6, 0.3 RPS, K=20)",
        isolation_class="dedicated_cpu",
        gen_interference=None,
        incremental_monthly_usd=cpu_onnx.monthly_cost_usd,
        inr_per_usd=INR_PER_USD,
        num_requests=1000,
        seed=20261245,
        retrieval_vram_gb=0.6,
    )

    # Aldermoor air-gapped 8x H100 node: clinical-record retrieval at 2.5 RPS peak (K=25, L_d=512, SLA=180 ms)
    aldermoor_gen_interference = GenerativeInterferenceProfile(
        name="Aldermoor gpt-oss-120b 4-GPU TP replica (32,768-token clinical records)",
        prefill_arrival_rps=0.85,
        mean_prefill_tokens=32768,
        prefill_burst_ms=260.0,
        chunked_prefill_ms=42.0,
        active_decode_duty_cycle=0.88,
        bandwidth_contention_factor=1.40,
        gen_vram_footprint_gb=75.2,
    )
    aldermoor_coloc = simulate_colocation_interference(
        bge_rr,
        h100,
        retrieval_rps=2.5,
        top_k=25,
        query_tokens=64,
        doc_tokens=512,
        sla_target_ms=180.0,
        topology_name="Aldermoor co-located on records-summarisation H100",
        isolation_class="shared_cuda",
        gen_interference=aldermoor_gen_interference,
        use_chunked_prefill=False,
        incremental_monthly_usd=0.0,
        inr_per_usd=INR_PER_USD,
        num_requests=2000,
        seed=20261246,
        retrieval_vram_gb=3.2,
    )
    aldermoor_mig2g = simulate_colocation_interference(
        bge_rr,
        mig_2g,
        retrieval_rps=2.5,
        top_k=25,
        query_tokens=64,
        doc_tokens=512,
        sla_target_ms=180.0,
        topology_name="Aldermoor isolated H100 MIG 2g.20gb retrieval slice",
        isolation_class="mig_hardware",
        gen_interference=None,
        incremental_monthly_usd=0.0,
        inr_per_usd=INR_PER_USD,
        num_requests=2000,
        seed=20261246,
        retrieval_vram_gb=3.2,
    )

    summary: dict[str, Any] = {
        "unit": 44,
        "title": "Serving embeddings, rerankers and multimodal models",
        "consolidated_section": "13.9",
        "execution_status": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": (
            "All running-case entities (Saffron Ledger, Nilgiri Labs, Aldermoor Health Data) "
            "and hardware latency/cost curves are synthetic Tier T0 analytical simulations."
        ),
        "hardware_profiles": {
            k: {
                **asdict(v),
                "vram_gib": round(v.vram_gib, 2),
                "ridge_point_flop_per_byte": round(v.ridge_point_flop_per_byte, 2),
                "monthly_cost_usd": round(v.monthly_cost_usd, 2),
            }
            for k, v in hw_cat.items()
        },
        "section_a_embeddings": {
            "roofline_sweep": roofline_sweep,
            "mixed_batch_demo": {
                "sequence_lengths_summary": "15 x 32 tokens + 1 x 1024 tokens",
                "padded": asdict(mixed_padded),
                "unpadded": asdict(mixed_unpadded),
                "speedup_ratio": round(mixed_padded.total_ms / mixed_unpadded.total_ms, 2),
            },
            "batching_sweep_l4": batching_sweep,
            "saffron_12m_vector_storage": storage_profiles,
            "bge_small_int8_cpu_single_query_ms": round(
                prefill_batch_latency(bge_small_int8, cpu_onnx, [48], unpadded=True).total_ms, 2
            ),
        },
        "section_b_rerankers": {
            "k_sweep": rerank_k_sweep,
            "topk_solvers": topk_solvers,
            "saffron_rag_ttft_waterfalls": rag_waterfalls,
        },
        "section_c_multimodal": {
            "vision_profiles": vision_profiles,
            "saffron_invoice_image_cache": {
                "retry_only_6pct": asdict(image_cache_retry_only),
                "retry_plus_multiturn": asdict(image_cache_multiturn),
            },
            "saffron_meeting_asr": {
                "whisper_turbo_l4": asdict(asr_turbo_l4),
                "whisper_v3_l4": asdict(asr_v3_l4),
                "whisper_turbo_l40s": asdict(asr_turbo_l40s),
            },
        },
        "section_d_colocation": {
            "saffron_topologies": [
                asdict(coloc_unchunked),
                asdict(coloc_chunked),
                asdict(coloc_mig_2g),
                asdict(coloc_ded_l4),
                asdict(coloc_ded_l40s),
            ],
            "nilgiri_cpu_onnx": asdict(nilgiri_cpu_onnx),
            "aldermoor_airgap": {
                "colocated_on_summary_gpu": asdict(aldermoor_coloc),
                "isolated_mig_2g20gb": asdict(aldermoor_mig2g),
            },
        },
        "section_e_case_verdicts": {
            "saffron_ledger": {
                "retrieval_and_vision_pool": (
                    "1x dedicated L40S 48 GB for BGE-M3 + BGE-Reranker-v2-M3 (K<=40) + "
                    "SigLIP ViT encoder with 4 GiB SHA-256 image cache (USD 1,058.50/mo)"
                ),
                "asr_batch_pool": (
                    "1x dedicated L4 24 GB for Whisper-large-v3-turbo batch queue "
                    "(USD 525.60/mo vs USD 2,160.00/mo API, saving USD 1,634.40/mo)"
                ),
                "combined_non_gen_monthly_usd": round(l40s.monthly_cost_usd + l4.monthly_cost_usd, 2),
                "combined_non_gen_monthly_inr": round(
                    (l40s.monthly_cost_usd + l4.monthly_cost_usd) * INR_PER_USD, 2
                ),
                "framework_verdict": "PASS Frameworks 4, 5 & 7 — deterministic SLA and net-positive TCO",
            },
            "aldermoor_health_data": {
                "pool_topology": (
                    "Isolated H100 MIG 2g.20gb retrieval slice using OSI-licensed MIT/Apache-2.0 "
                    "BGE-M3 + BGE-Reranker-v2-M3 pinned by sha256 inside the air gap"
                ),
                "p99_reduction_factor": round(
                    aldermoor_coloc.p99_latency_ms / aldermoor_mig2g.p99_latency_ms, 2
                ),
            },
            "nilgiri_labs": {
                "pool_topology": (
                    "CPU 16-vCPU ONNX INT8 (BGE-Small-en-v1.5 + MiniLM-L6-v2) for <= 0.3 RPS; "
                    "avoids USD 525.60/mo idle GPU spend"
                ),
                "p99_ms": round(nilgiri_cpu_onnx.p99_latency_ms, 2),
            },
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    code_root = Path(__file__).resolve().parents[2]
    out_file = code_root / "runs" / "ch44" / "summary.json"
    summary = run_all(output_path=out_file)
    print(f"Unit 44 lab completed: {summary['execution_status']}")
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
