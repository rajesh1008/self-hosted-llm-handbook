"""Document understanding & visual grounding evaluator:
OCR + structured text LLM vs end-to-end VLM vs confidence-gated hybrid cascade.

Evaluates Saffron Ledger's `invoice_extraction` workload (1,200,000 invoices/month,
wrong invoice field cost USD 0.37, golden set 2,000 invoices, planning FX Rs 90/USD)
and Aldermoor Health Data GmbH's offline clinical form extraction (strict OSI-only,
air-gapped 8x H100 node, zero cloud OCR).

All fixtures and pipeline scores are deterministic synthetic simulations
(seed=20261203) built for Tier T0 CPU verification.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from shlh.multimodal.vision import (
    canonical_hardware_profiles,
    canonical_vlm_specs,
    profile_vlm_prefill,
)

SAFFRON_MONTHLY_INVOICES = 1_200_000
SAFFRON_FIELDS_PER_INVOICE = 12  # vendor, gstin, inv_no, date, subtotal, cgst, sgst, total, 4 line-item checks
SAFFRON_ERROR_COST_USD = 0.37  # Chapter 3 case ledger: wrong invoice field USD 0.37
SAFFRON_INR_PER_USD = 90.0
SAFFRON_GOLDEN_SET_SIZE = 2_000


@dataclass(frozen=True)
class DocumentStratum:
    """One layout / visual-complexity stratum of an invoice corpus."""

    stratum_id: str
    label: str
    volume_share: float  # sums to 1.0 across corpus
    mean_pages: float
    scan_dpi: int
    has_multicolumn_table: bool
    has_stamps_or_skew: bool
    has_handwriting: bool


@dataclass(frozen=True)
class PipelineSpec:
    """Operating specification for a document extraction pipeline."""

    pipeline_id: str
    name: str
    architecture: str  # "ocr_llm" | "vlm" | "hybrid" | "commercial_api"
    vlm_spec_key: str | None  # None for pure OCR+LLM or commercial API
    ocr_latency_ms: float
    llm_prefill_ms_override: float | None  # used for pure text LLM or API
    decode_ms_per_page: float
    compute_cost_per_1k_usd: float  # direct GPU / serverless / API inference cost per 1,000 invoices
    schema_retry_rate: float
    # Per-stratum true field recall & precision parameters (synthetic planning model)
    stratum_field_accuracy: Dict[str, float]
    stratum_table_accuracy: Dict[str, float]
    stratum_grounding_iou: Dict[str, float]
    # Hybrid escalation fraction per stratum (0.0 for non-hybrid)
    escalation_share: Dict[str, float]


@dataclass(frozen=True)
class StratumMetrics:
    """Measured synthetic evaluation metrics on one document stratum."""

    stratum_id: str
    label: str
    sample_invoices: int
    field_precision: float
    field_recall: float
    field_f1: float
    table_exact_match: float
    checksum_pass_rate: float
    grounding_iou_50_rate: float
    wrong_fields_per_invoice: float


@dataclass(frozen=True)
class InvoicePipelineResult:
    """Full accuracy, latency, and monthly economic verdict for one pipeline."""

    pipeline_id: str
    name: str
    architecture: str
    golden_sample_size: int
    macro_field_f1: float
    weighted_field_f1: float
    weighted_table_accuracy: float
    weighted_checksum_pass: float
    weighted_grounding_iou_50: float
    mean_wrong_fields_per_invoice: float
    effective_retry_rate: float
    mean_latency_ms: float
    p95_latency_ms: float
    monthly_compute_cost_usd: float
    monthly_error_cost_usd: float
    monthly_total_economic_cost_usd: float
    monthly_total_economic_cost_inr: float
    cost_per_1k_invoices_usd: float
    h100_gpu_hours_per_month: float
    vlm_escalation_fraction: float
    stratum_breakdown: List[StratumMetrics]


@dataclass(frozen=True)
class SaffronDocumentBenchmark:
    """Aggregate comparison across all candidate invoice pipelines."""

    seed: int
    golden_set_size: int
    monthly_invoices: int
    error_cost_per_wrong_field_usd: float
    pipelines: List[InvoicePipelineResult]
    recommended_pipeline_id: str
    monthly_savings_vs_api_usd: float
    monthly_savings_vs_pure_ocr_usd: float


def saffron_invoice_strata() -> List[DocumentStratum]:
    """Return Saffron Ledger's four synthetic invoice layout strata."""
    return [
        DocumentStratum(
            stratum_id="S1_clean_digital",
            label="Clean digital / single-column PDF",
            volume_share=0.55,
            mean_pages=1.2,
            scan_dpi=150,
            has_multicolumn_table=False,
            has_stamps_or_skew=False,
            has_handwriting=False,
        ),
        DocumentStratum(
            stratum_id="S2_multicolumn_table",
            label="Multi-column dense line-item tables",
            volume_share=0.25,
            mean_pages=2.0,
            scan_dpi=200,
            has_multicolumn_table=True,
            has_stamps_or_skew=False,
            has_handwriting=False,
        ),
        DocumentStratum(
            stratum_id="S3_stamps_skew",
            label="Rubber stamps, seals & skewed scans",
            volume_share=0.12,
            mean_pages=1.6,
            scan_dpi=200,
            has_multicolumn_table=True,
            has_stamps_or_skew=True,
            has_handwriting=False,
        ),
        DocumentStratum(
            stratum_id="S4_handwritten_marginalia",
            label="Handwritten marginalia & tax edits",
            volume_share=0.08,
            mean_pages=1.5,
            scan_dpi=250,
            has_multicolumn_table=True,
            has_stamps_or_skew=True,
            has_handwriting=True,
        ),
    ]


def _compute_vlm_cost_and_latency(
    vlm_key: str,
    strata: List[DocumentStratum],
    decode_tokens: int = 220,
) -> Tuple[float, float, float]:
    """Compute volume-weighted prefill+decode latency (ms), GPU-hours/1.2M, and USD/1k invoices.

    Uses Chapter 2's H100 hourly rate (USD 4,008 / 730 h = USD 5.49/h) at 65%
    average utilisation (including batching efficiency and queue slack).
    """
    spec = canonical_vlm_specs()[vlm_key]
    hw = canonical_hardware_profiles()["h100_80gb"]
    # Decode rate lower bound from active weights bandwidth (GB/s / active_weights_gb)
    active_weights_gb = spec.weights_gb * (spec.active_params_b / spec.total_params_b)
    # Single-stream decode tok/s; at steady batch=8 effective throughput scales ~4.5x
    single_decode_tps = hw.memory_bandwidth_gb_s / max(active_weights_gb, 1.0)
    batch_effective_tps = single_decode_tps * 4.5

    weighted_latency_ms = 0.0
    weighted_gpu_sec_per_invoice = 0.0

    for st in strata:
        pages_int = max(1, int(round(st.mean_pages)))
        prof = profile_vlm_prefill(
            spec,
            hw,
            dpi=st.scan_dpi,
            pages=pages_int,
            strategy="dynamic_tiling",
            text_prompt_tokens=320,
            output_tokens_reserved=decode_tokens,
        )
        # Single-request user-observed decode latency using 50%-of-peak bandwidth planning bound
        decode_ms = (decode_tokens / single_decode_tps) * 1000.0
        # Add 25 ms image decode/resize CPU overhead per page
        total_ms = 25.0 * st.mean_pages + prof.total_prefill_time_ms + decode_ms
        weighted_latency_ms += st.volume_share * total_ms

        # Dedicated GPU-seconds consumed per invoice at batch=8 amortised decode
        gpu_sec = (prof.total_prefill_time_ms / 1000.0) + (decode_tokens / batch_effective_tps)
        weighted_gpu_sec_per_invoice += st.volume_share * gpu_sec

    # Account for 65% sustained fleet utilisation
    effective_gpu_hours_1_2m = (
        SAFFRON_MONTHLY_INVOICES * weighted_gpu_sec_per_invoice / 3600.0
    ) / 0.65
    monthly_gpu_cost = effective_gpu_hours_1_2m * hw.hourly_cost_usd
    cost_per_1k = monthly_gpu_cost / (SAFFRON_MONTHLY_INVOICES / 1000.0)
    return round(weighted_latency_ms, 2), round(effective_gpu_hours_1_2m, 2), round(cost_per_1k, 4)


def saffron_candidate_pipelines() -> List[PipelineSpec]:
    """Define Saffron Ledger's candidate invoice-extraction pipelines."""
    strata = saffron_invoice_strata()
    lat_26b, _, cost_26b_1k = _compute_vlm_cost_and_latency("gemma4_26b_a4b_fp8", strata)
    lat_31b, _, cost_31b_1k = _compute_vlm_cost_and_latency("gemma4_31b_fp8", strata)

    # Commercial mid-tier vision API from Ch1 case ledger:
    # 1,800 input (600 cached @ 70% hit -> 420 cached @ $0.10 + 1380 uncached @ $2.00) + 220 output @ $10.00
    # Plus 6% retries -> per invoice: ((420*0.10 + 1380*2.00 + 220*10.00)/1e6) * 1.06 = $0.005302 -> $5.302 / 1k
    api_cost_per_1k = ((420 * 0.10 + 1380 * 2.00 + 220 * 10.00) / 1_000_000.0) * 1.06 * 1000.0

    # Pure local OCR (CPU/light GPU PaddleOCR ~ 120 ms/page) + serverless open text LLM (gpt-oss-20b/120b)
    # 650 input + 220 output @ $0.15/$0.60 per Mtok + $0.14 CPU OCR infra per 1k -> ~$0.37 / 1k
    ocr_llm_cost_per_1k = (650 * 0.15 + 220 * 0.60) / 1000.0 + 0.14

    # Hybrid cascade: run fast local OCR + layout/confidence scorer on all invoices;
    # escalate 5% of S1 (checksum fail), 55% of S2 (complex tables), 90% of S3 (stamps), 100% of S4 (handwriting)
    # -> weighted escalation = 0.55*0.05 + 0.25*0.55 + 0.12*0.90 + 0.08*1.00 = 0.353 (35.3% to Gemma 4 31B VLM)
    hybrid_esc = {
        "S1_clean_digital": 0.05,
        "S2_multicolumn_table": 0.55,
        "S3_stamps_skew": 0.90,
        "S4_handwritten_marginalia": 1.00,
    }
    weighted_esc = sum(st.volume_share * hybrid_esc[st.stratum_id] for st in strata)
    hybrid_cost_per_1k = ocr_llm_cost_per_1k + weighted_esc * cost_31b_1k

    return [
        PipelineSpec(
            pipeline_id="commercial_vision_api",
            name="Commercial Mid-Tier Vision API (Incumbent)",
            architecture="commercial_api",
            vlm_spec_key=None,
            ocr_latency_ms=0.0,
            llm_prefill_ms_override=420.0,
            decode_ms_per_page=880.0,
            compute_cost_per_1k_usd=round(api_cost_per_1k, 4),
            schema_retry_rate=0.06,
            stratum_field_accuracy={
                "S1_clean_digital": 0.992,
                "S2_multicolumn_table": 0.968,
                "S3_stamps_skew": 0.935,
                "S4_handwritten_marginalia": 0.895,
            },
            stratum_table_accuracy={
                "S1_clean_digital": 0.985,
                "S2_multicolumn_table": 0.942,
                "S3_stamps_skew": 0.905,
                "S4_handwritten_marginalia": 0.840,
            },
            stratum_grounding_iou={
                "S1_clean_digital": 0.94,
                "S2_multicolumn_table": 0.89,
                "S3_stamps_skew": 0.84,
                "S4_handwritten_marginalia": 0.78,
            },
            escalation_share={st.stratum_id: 0.0 for st in strata},
        ),
        PipelineSpec(
            pipeline_id="ocr_plus_text_llm",
            name="Local OCR + Text-Only Open LLM (gpt-oss)",
            architecture="ocr_llm",
            vlm_spec_key=None,
            ocr_latency_ms=145.0,
            llm_prefill_ms_override=38.0,
            decode_ms_per_page=180.0,
            compute_cost_per_1k_usd=round(ocr_llm_cost_per_1k, 4),
            schema_retry_rate=0.085,
            stratum_field_accuracy={
                "S1_clean_digital": 0.990,
                "S2_multicolumn_table": 0.885,  # reading-order scramble on multi-column tables
                "S3_stamps_skew": 0.780,        # rubber stamp occlusion corrupts OCR tokens
                "S4_handwritten_marginalia": 0.560,  # near-blind to cursive tax adjustments
            },
            stratum_table_accuracy={
                "S1_clean_digital": 0.978,
                "S2_multicolumn_table": 0.760,
                "S3_stamps_skew": 0.650,
                "S4_handwritten_marginalia": 0.410,
            },
            stratum_grounding_iou={
                "S1_clean_digital": 0.98,  # OCR gives crisp word boxes on clean pages
                "S2_multicolumn_table": 0.82,
                "S3_stamps_skew": 0.68,
                "S4_handwritten_marginalia": 0.35,
            },
            escalation_share={st.stratum_id: 0.0 for st in strata},
        ),
        PipelineSpec(
            pipeline_id="vlm_gemma4_26b_a4b",
            name="End-to-End VLM: Gemma 4 26B-A4B (FP8, 1x H100)",
            architecture="vlm",
            vlm_spec_key="gemma4_26b_a4b_fp8",
            ocr_latency_ms=0.0,
            llm_prefill_ms_override=lat_26b,
            decode_ms_per_page=0.0,
            compute_cost_per_1k_usd=round(cost_26b_1k, 4),
            schema_retry_rate=0.045,
            stratum_field_accuracy={
                "S1_clean_digital": 0.989,
                "S2_multicolumn_table": 0.958,
                "S3_stamps_skew": 0.922,
                "S4_handwritten_marginalia": 0.870,
            },
            stratum_table_accuracy={
                "S1_clean_digital": 0.980,
                "S2_multicolumn_table": 0.930,
                "S3_stamps_skew": 0.890,
                "S4_handwritten_marginalia": 0.815,
            },
            stratum_grounding_iou={
                "S1_clean_digital": 0.93,
                "S2_multicolumn_table": 0.88,
                "S3_stamps_skew": 0.84,
                "S4_handwritten_marginalia": 0.79,
            },
            escalation_share={st.stratum_id: 1.0 for st in strata},
        ),
        PipelineSpec(
            pipeline_id="vlm_gemma4_31b",
            name="End-to-End VLM: Gemma 4 31B Dense (FP8, 1x H100)",
            architecture="vlm",
            vlm_spec_key="gemma4_31b_fp8",
            ocr_latency_ms=0.0,
            llm_prefill_ms_override=lat_31b,
            decode_ms_per_page=0.0,
            compute_cost_per_1k_usd=round(cost_31b_1k, 4),
            schema_retry_rate=0.032,
            stratum_field_accuracy={
                "S1_clean_digital": 0.993,
                "S2_multicolumn_table": 0.974,
                "S3_stamps_skew": 0.946,
                "S4_handwritten_marginalia": 0.912,
            },
            stratum_table_accuracy={
                "S1_clean_digital": 0.988,
                "S2_multicolumn_table": 0.954,
                "S3_stamps_skew": 0.920,
                "S4_handwritten_marginalia": 0.865,
            },
            stratum_grounding_iou={
                "S1_clean_digital": 0.95,
                "S2_multicolumn_table": 0.91,
                "S3_stamps_skew": 0.88,
                "S4_handwritten_marginalia": 0.84,
            },
            escalation_share={st.stratum_id: 1.0 for st in strata},
        ),
        PipelineSpec(
            pipeline_id="hybrid_ocr_gemma4_31b",
            name="Confidence-Gated Hybrid (OCR+LLM -> Gemma 4 31B VLM)",
            architecture="hybrid",
            vlm_spec_key="gemma4_31b_fp8",
            ocr_latency_ms=145.0,
            llm_prefill_ms_override=lat_31b,
            decode_ms_per_page=180.0,
            compute_cost_per_1k_usd=round(hybrid_cost_per_1k, 4),
            schema_retry_rate=0.028,
            stratum_field_accuracy={
                "S1_clean_digital": 0.9965,  # deterministic digital text/OCR + checksum gate avoids VLM digit slips
                "S2_multicolumn_table": 0.975,
                "S3_stamps_skew": 0.946,
                "S4_handwritten_marginalia": 0.912,
            },
            stratum_table_accuracy={
                "S1_clean_digital": 0.988,
                "S2_multicolumn_table": 0.950,
                "S3_stamps_skew": 0.918,
                "S4_handwritten_marginalia": 0.865,
            },
            stratum_grounding_iou={
                "S1_clean_digital": 0.98,
                "S2_multicolumn_table": 0.92,
                "S3_stamps_skew": 0.88,
                "S4_handwritten_marginalia": 0.84,
            },
            escalation_share=hybrid_esc,
        ),
    ]


def evaluate_saffron_invoice_pipelines(
    golden_set_size: int = SAFFRON_GOLDEN_SET_SIZE,
    monthly_invoices: int = SAFFRON_MONTHLY_INVOICES,
    error_cost_usd: float = SAFFRON_ERROR_COST_USD,
    seed: int = 20261203,
) -> SaffronDocumentBenchmark:
    """Deterministically simulate and score all invoice extraction pipelines on
    Saffron Ledger's 2,000-invoice synthetic golden set and scale economics to
    1,200,000 invoices/month.
    """
    if golden_set_size <= 0 or monthly_invoices <= 0:
        raise ValueError("golden_set_size and monthly_invoices must be positive")

    strata = saffron_invoice_strata()
    candidates = saffron_candidate_pipelines()
    rng = random.Random(seed)

    # Pre-allocate exact integer sample counts per stratum summing to golden_set_size
    stratum_counts: Dict[str, int] = {}
    allocated = 0
    for idx, st in enumerate(strata):
        if idx == len(strata) - 1:
            cnt = golden_set_size - allocated
        else:
            cnt = int(round(golden_set_size * st.volume_share))
            allocated += cnt
        stratum_counts[st.stratum_id] = cnt

    # Precompute GPU-hours for VLM models
    _, gpu_h_26b, _ = _compute_vlm_cost_and_latency("gemma4_26b_a4b_fp8", strata)
    _, gpu_h_31b, _ = _compute_vlm_cost_and_latency("gemma4_31b_fp8", strata)
    gpu_hours_map = {
        "gemma4_26b_a4b_fp8": gpu_h_26b,
        "gemma4_31b_fp8": gpu_h_31b,
    }

    results: List[InvoicePipelineResult] = []

    for pipe in candidates:
        breakdown: List[StratumMetrics] = []
        weighted_f1 = 0.0
        weighted_table = 0.0
        weighted_checksum = 0.0
        weighted_iou = 0.0
        weighted_wrong_fields = 0.0

        for st in strata:
            n_docs = stratum_counts[st.stratum_id]
            p_acc = pipe.stratum_field_accuracy[st.stratum_id]
            p_tbl = pipe.stratum_table_accuracy[st.stratum_id]
            p_iou = pipe.stratum_grounding_iou[st.stratum_id]

            tp = 0
            fp = 0
            fn = 0
            table_hits = 0
            checksum_hits = 0
            iou_hits = 0
            wrong_field_total = 0

            for _ in range(n_docs):
                doc_all_numeric_ok = True
                for f_idx in range(SAFFRON_FIELDS_PER_INVOICE):
                    if rng.random() < p_acc:
                        tp += 1
                    else:
                        wrong_field_total += 1
                        if f_idx >= 4:  # monetary / line-item fields affect arithmetic checksum
                            doc_all_numeric_ok = False
                        # Split extraction failure into hallucinated value (FP+FN) vs missed null (FN)
                        if rng.random() < 0.65:
                            fp += 1
                            fn += 1
                        else:
                            fn += 1
                if rng.random() < p_tbl:
                    table_hits += 1
                if doc_all_numeric_ok:
                    checksum_hits += 1
                if rng.random() < p_iou:
                    iou_hits += 1

            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
            wrong_per_inv = wrong_field_total / n_docs

            breakdown.append(
                StratumMetrics(
                    stratum_id=st.stratum_id,
                    label=st.label,
                    sample_invoices=n_docs,
                    field_precision=round(prec, 4),
                    field_recall=round(rec, 4),
                    field_f1=round(f1, 4),
                    table_exact_match=round(table_hits / n_docs, 4),
                    checksum_pass_rate=round(checksum_hits / n_docs, 4),
                    grounding_iou_50_rate=round(iou_hits / n_docs, 4),
                    wrong_fields_per_invoice=round(wrong_per_inv, 4),
                )
            )
            weighted_f1 += st.volume_share * f1
            weighted_table += st.volume_share * (table_hits / n_docs)
            weighted_checksum += st.volume_share * (checksum_hits / n_docs)
            weighted_iou += st.volume_share * (iou_hits / n_docs)
            weighted_wrong_fields += st.volume_share * wrong_per_inv

        macro_f1 = sum(m.field_f1 for m in breakdown) / len(breakdown)
        esc_frac = sum(
            st.volume_share * pipe.escalation_share[st.stratum_id] for st in strata
        )

        # Latency computation
        mean_pages = sum(st.volume_share * st.mean_pages for st in strata)
        if pipe.architecture == "ocr_llm":
            mean_lat = pipe.ocr_latency_ms * mean_pages + (pipe.llm_prefill_ms_override or 0.0) + pipe.decode_ms_per_page
            p95_lat = mean_lat * 1.45
        elif pipe.architecture == "vlm":
            mean_lat = pipe.llm_prefill_ms_override or 0.0
            p95_lat = mean_lat * 1.60
        elif pipe.architecture == "hybrid":
            ocr_part = pipe.ocr_latency_ms * mean_pages + 38.0 + pipe.decode_ms_per_page
            vlm_part = pipe.llm_prefill_ms_override or 0.0
            mean_lat = (1.0 - esc_frac) * ocr_part + esc_frac * (pipe.ocr_latency_ms * mean_pages + vlm_part)
            p95_lat = (pipe.ocr_latency_ms * mean_pages + vlm_part) * 1.35
        else:
            mean_lat = (pipe.llm_prefill_ms_override or 0.0) + pipe.decode_ms_per_page
            p95_lat = mean_lat * 1.85

        # Monthly compute & error economics
        retry_mult = 1.0 + pipe.schema_retry_rate
        # API cost already includes its 6% retry multiplier; local pipelines scale with retry_mult
        if pipe.architecture == "commercial_api":
            monthly_compute = (monthly_invoices / 1000.0) * pipe.compute_cost_per_1k_usd
        else:
            monthly_compute = (monthly_invoices / 1000.0) * pipe.compute_cost_per_1k_usd * retry_mult

        monthly_error_cost = monthly_invoices * weighted_wrong_fields * error_cost_usd
        total_econ_usd = monthly_compute + monthly_error_cost

        if pipe.architecture == "vlm" and pipe.vlm_spec_key:
            gpu_hours = gpu_hours_map[pipe.vlm_spec_key] * retry_mult * (monthly_invoices / SAFFRON_MONTHLY_INVOICES)
        elif pipe.architecture == "hybrid" and pipe.vlm_spec_key:
            gpu_hours = gpu_hours_map[pipe.vlm_spec_key] * esc_frac * retry_mult * (monthly_invoices / SAFFRON_MONTHLY_INVOICES)
        else:
            gpu_hours = 0.0

        results.append(
            InvoicePipelineResult(
                pipeline_id=pipe.pipeline_id,
                name=pipe.name,
                architecture=pipe.architecture,
                golden_sample_size=golden_set_size,
                macro_field_f1=round(macro_f1, 4),
                weighted_field_f1=round(weighted_f1, 4),
                weighted_table_accuracy=round(weighted_table, 4),
                weighted_checksum_pass=round(weighted_checksum, 4),
                weighted_grounding_iou_50=round(weighted_iou, 4),
                mean_wrong_fields_per_invoice=round(weighted_wrong_fields, 4),
                effective_retry_rate=pipe.schema_retry_rate,
                mean_latency_ms=round(mean_lat, 1),
                p95_latency_ms=round(p95_lat, 1),
                monthly_compute_cost_usd=round(monthly_compute, 2),
                monthly_error_cost_usd=round(monthly_error_cost, 2),
                monthly_total_economic_cost_usd=round(total_econ_usd, 2),
                monthly_total_economic_cost_inr=round(total_econ_usd * SAFFRON_INR_PER_USD, 0),
                cost_per_1k_invoices_usd=round(total_econ_usd / (monthly_invoices / 1000.0), 3),
                h100_gpu_hours_per_month=round(gpu_hours, 2),
                vlm_escalation_fraction=round(esc_frac, 4),
                stratum_breakdown=breakdown,
            )
        )

    best = min(results, key=lambda r: r.monthly_total_economic_cost_usd)
    api_res = next(r for r in results if r.pipeline_id == "commercial_vision_api")
    ocr_res = next(r for r in results if r.pipeline_id == "ocr_plus_text_llm")

    return SaffronDocumentBenchmark(
        seed=seed,
        golden_set_size=golden_set_size,
        monthly_invoices=monthly_invoices,
        error_cost_per_wrong_field_usd=error_cost_usd,
        pipelines=results,
        recommended_pipeline_id=best.pipeline_id,
        monthly_savings_vs_api_usd=round(api_res.monthly_total_economic_cost_usd - best.monthly_total_economic_cost_usd, 2),
        monthly_savings_vs_pure_ocr_usd=round(ocr_res.monthly_total_economic_cost_usd - best.monthly_total_economic_cost_usd, 2),
    )


def evaluate_aldermoor_clinical_forms(
    monthly_forms: int = 85_000,
    seed: int = 20261203,
) -> Dict[str, object]:
    """Evaluate Aldermoor Health Data GmbH's air-gapped clinical intake form extraction.

    Constraints from case ledger:
    - Air-gapped 8x H100 node in Leipzig; zero cloud OCR permitted.
    - Strict OSI-approved licences only (e.g. Apache-2.0 32B VLM + Apache-2.0 OCR).
    - Safety rule: any handwritten medication dosage or ticked allergy checkbox with
      confidence < 0.96 is routed to mandatory clinical-coder human verification.
    """
    spec = canonical_vlm_specs()["aldermoor_osi_vlm_32b_fp8"]
    hw = canonical_hardware_profiles()["h100_80gb"]

    # 2-page scanned A4 clinical intake form at 200 DPI
    prof_200 = profile_vlm_prefill(
        spec, hw, dpi=200, pages=2, strategy="dynamic_tiling", text_prompt_tokens=420, output_tokens_reserved=280
    )
    # 8x H100 replicas -> 8x throughput
    node_gpu_hours_vlm_only = (
        monthly_forms * ((prof_200.total_prefill_time_ms / 1000.0) + (280.0 / (50.8 * 4.5))) / 3600.0
    ) / 0.65
    node_utilisation_pct = (node_gpu_hours_vlm_only / (8.0 * 730.0)) * 100.0

    # Synthetic accuracy comparison on 600 clinical forms (checkboxes + handwritten dosage)
    rng = random.Random(seed + 17)
    n_forms = 600
    checkbox_ocr_ok = sum(1 for _ in range(n_forms) if rng.random() < 0.61)
    checkbox_vlm_ok = sum(1 for _ in range(n_forms) if rng.random() < 0.962)
    handwritten_dosage_ocr_ok = sum(1 for _ in range(n_forms) if rng.random() < 0.44)
    handwritten_dosage_vlm_ok = sum(1 for _ in range(n_forms) if rng.random() < 0.905)
    # With confidence gating (escalate bottom 14% handwritten dosage forms to human coder)
    human_review_share = 0.14
    post_gate_dosage_safety = round(
        min(0.998, (handwritten_dosage_vlm_ok / n_forms) + human_review_share * 0.90), 4
    )

    return {
        "organisation": "Aldermoor Health Data GmbH (Leipzig, air-gapped 8x H100)",
        "licence_gate": "OSI-only (Apache-2.0 weights + SHA-256 signed manifest; zero cloud OCR)",
        "monthly_forms": monthly_forms,
        "form_pages": 2,
        "scan_dpi": 200,
        "vlm_model": spec.name,
        "visual_tokens_per_form": prof_200.tiling.total_image_tokens * 2,
        "prefill_time_ms_single_h100": prof_200.total_prefill_time_ms,
        "kv_cache_mib_per_form": prof_200.kv_cache_mib,
        "max_concurrent_forms_per_gpu": prof_200.max_concurrent_requests,
        "max_concurrent_forms_8gpu_node": prof_200.max_concurrent_requests * 8,
        "monthly_gpu_hours_required": round(node_gpu_hours_vlm_only, 2),
        "node_capacity_utilisation_pct": round(node_utilisation_pct, 2),
        "checkbox_accuracy_ocr_only": round(checkbox_ocr_ok / n_forms, 4),
        "checkbox_accuracy_osi_vlm": round(checkbox_vlm_ok / n_forms, 4),
        "handwritten_dosage_accuracy_ocr_only": round(handwritten_dosage_ocr_ok / n_forms, 4),
        "handwritten_dosage_accuracy_osi_vlm": round(handwritten_dosage_vlm_ok / n_forms, 4),
        "human_review_escalation_share": human_review_share,
        "post_gate_dosage_accuracy_with_human_review": post_gate_dosage_safety,
    }
