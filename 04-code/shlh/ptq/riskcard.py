"""Framework 9: The Quantisation Risk Card, KL-divergence telemetry, and promotion gate.

Implements:
  - Token-level forward KL divergence D_KL(P_ref || P_cand), p95/p99 tail KL, perplexity delta,
    and same-top-1 agreement rate from synthetic next-token logit distributions.
  - Structured-output JSON schema compliance & arithmetic-invariant regression simulation
    (demonstrating how <0.02 perplexity drift can mask an 8+ percentage-point JSON schema crash!).
  - Framework 9 QuantisationRiskCard dataclass, GateThresholds, deterministic promotion gate
    (PROMOTE / CONDITIONAL_SHADOW / BLOCK), financial error-cost modelling, and SHA-256 card digest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DistributionalDrift:
    """Token-level divergence metrics between BF16 reference and quantised candidate."""

    mean_kl_nats: float
    p95_kl_nats: float
    p99_kl_nats: float
    ref_perplexity: float
    cand_perplexity: float
    delta_perplexity: float
    top1_agreement_pct: float
    structural_token_p99_kl_nats: float


@dataclass(frozen=True)
class GateThresholds:
    """Organisation-specific promotion thresholds for Framework 9."""

    max_mean_kl_nats: float = 0.030
    max_p99_kl_nats: float = 0.250
    max_delta_perplexity: float = 0.15
    max_golden_drop_pp: float = 0.80
    max_schema_drop_pp: float = 0.50
    min_top1_agreement_pct: float = 92.0
    require_pinned_calibration_hash: bool = True


@dataclass(frozen=True)
class QuantisationRiskCard:
    """Framework 9 — The Quantisation Risk Card (Blueprint §14 #7)."""

    card_id: str
    organisation: str
    workload: str
    model_name: str
    variant_name: str
    format_spec: str
    calibration_dataset: str
    calibration_sha256: str
    weights_gb: float
    weights_gib: float
    vram_total_gb: float
    hardware_target: str
    decode_tok_s: float
    prefill_tok_s: float
    throughput_vs_bf16: float
    mean_kl_nats: float
    p99_kl_nats: float
    delta_perplexity: float
    top1_agreement_pct: float
    golden_accuracy_pct: float
    golden_delta_pp: float
    schema_compliance_pct: float
    schema_delta_pp: float
    monthly_error_cost_delta_usd: float
    verdict: str  # "PROMOTE", "CONDITIONAL_SHADOW", "BLOCK"
    failed_gates: tuple[str, ...]
    card_sha256: str


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def compute_distributional_drift(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    target_token_ids: np.ndarray,
    structural_mask: np.ndarray | None = None,
) -> DistributionalDrift:
    """Compute exact token-level forward KL(P_ref || P_cand), perplexity delta, and top-1 match.

    Args:
        ref_logits: shape (N, V) BF16 reference logits
        cand_logits: shape (N, V) quantised candidate logits
        target_token_ids: shape (N,) integer ground-truth next tokens
        structural_mask: optional boolean mask (N,) identifying JSON delimiter / schema-critical positions
    """
    if ref_logits.shape != cand_logits.shape:
        raise ValueError("ref_logits and cand_logits must have identical shape")
    n_tok = ref_logits.shape[0]
    if target_token_ids.shape != (n_tok,):
        raise ValueError("target_token_ids length must match number of token positions")

    p_ref = _softmax(ref_logits)
    p_cand = _softmax(cand_logits)

    eps = 1e-12
    log_p_ref = np.log(np.clip(p_ref, eps, 1.0))
    log_p_cand = np.log(np.clip(p_cand, eps, 1.0))

    # Forward KL per token: sum_v P_ref(v) * (log P_ref(v) - log P_cand(v))
    kl_per_tok = np.sum(p_ref * (log_p_ref - log_p_cand), axis=-1)
    kl_per_tok = np.maximum(kl_per_tok, 0.0)

    idx = np.arange(n_tok)
    nll_ref = -log_p_ref[idx, target_token_ids]
    nll_cand = -log_p_cand[idx, target_token_ids]
    ppl_ref = float(np.exp(np.mean(nll_ref)))
    ppl_cand = float(np.exp(np.mean(nll_cand)))

    top1_match = np.argmax(ref_logits, axis=-1) == np.argmax(cand_logits, axis=-1)
    top1_pct = float(np.mean(top1_match) * 100.0)

    if structural_mask is not None and np.any(structural_mask):
        struct_p99 = float(np.percentile(kl_per_tok[structural_mask], 99))
    else:
        struct_p99 = float(np.percentile(kl_per_tok, 99))

    return DistributionalDrift(
        mean_kl_nats=round(float(np.mean(kl_per_tok)), 5),
        p95_kl_nats=round(float(np.percentile(kl_per_tok, 95)), 5),
        p99_kl_nats=round(float(np.percentile(kl_per_tok, 99)), 5),
        ref_perplexity=round(ppl_ref, 4),
        cand_perplexity=round(ppl_cand, 4),
        delta_perplexity=round(ppl_cand - ppl_ref, 4),
        top1_agreement_pct=round(top1_pct, 2),
        structural_token_p99_kl_nats=round(struct_p99, 5),
    )


def simulate_invoice_schema_regression(
    n_invoices: int = 2000,
    tokens_per_invoice: int = 40,
    vocab_size: int = 32,
    seed: int = 202646,
) -> dict[str, Any]:
    """Simulate Saffron Ledger's 2,000-invoice golden set under BF16 vs FP8 vs 4-bit PTQ variants.

    Demonstrates the critical PTQ pathology: a poorly calibrated 4-bit variant (WikiText
    calibration) perturbs rare structural/delimiter tokens (`}`, `,`, decimal digits) while
    leaving prose tokens almost untouched, producing <0.02 perplexity increase yet collapsing
    strict JSON schema validity from 99.4% to ~91.2%!
    """
    rng = np.random.default_rng(seed)
    n_total = n_invoices * tokens_per_invoice

    # Each invoice has 36 regular tokens and 4 schema-critical structural/numeric tokens (10%)
    structural_mask = np.zeros((n_invoices, tokens_per_invoice), dtype=bool)
    structural_mask[:, [7, 19, 31, 39]] = True  # key delimiter, GSTIN prefix, decimal, closing brace

    # Construct sharp reference logits (realistic structured invoice template)
    ref_logits = rng.normal(0.0, 0.30, size=(n_invoices, tokens_per_invoice, vocab_size))
    target_ids = rng.integers(0, vocab_size, size=(n_invoices, tokens_per_invoice))
    ii = np.arange(n_invoices)[:, None]
    tt = np.arange(tokens_per_invoice)[None, :]
    # Boost ground-truth token; tight runner-up on structural delimiter/digit positions
    ref_logits[ii, tt, target_ids] += 5.8
    runner_up = (target_ids + 1) % vocab_size
    ref_logits[ii, tt, runner_up] += np.where(structural_mask, 4.15, 1.2)

    # Small baseline ambiguity in BF16 (~99.4% strict 4-slot JSON schema compliance)
    base_noise = rng.normal(0.0, 0.22, size=ref_logits.shape)
    ref_eval_logits = ref_logits + base_noise

    variants = {
        "BF16": {"prose_sigma": 0.0, "struct_sigma": 0.0, "struct_bias": 0.0},
        "FP8_W8A8": {"prose_sigma": 0.08, "struct_sigma": 0.11, "struct_bias": 0.01},
        "W4A16_AWQ_generic_wikitext": {"prose_sigma": 0.12, "struct_sigma": 0.44, "struct_bias": 0.42},
        "W4A16_AWQ_domain_invoices": {"prose_sigma": 0.13, "struct_sigma": 0.15, "struct_bias": 0.03},
        "MXFP4_W4A4_rotated": {"prose_sigma": 0.12, "struct_sigma": 0.13, "struct_bias": 0.02},
    }

    results: dict[str, Any] = {}
    ref_flat = ref_eval_logits.reshape(n_total, vocab_size)
    tgt_flat = target_ids.reshape(n_total)
    smask_flat = structural_mask.reshape(n_total)

    for name, cfg in variants.items():
        if name == "BF16":
            cand = ref_eval_logits.copy()
        else:
            prose_noise = rng.normal(0.0, cfg["prose_sigma"], size=ref_logits.shape)
            struct_noise = rng.normal(0.0, cfg["struct_sigma"], size=ref_logits.shape)
            cand = ref_eval_logits + np.where(structural_mask[:, :, None], struct_noise, prose_noise)
            if cfg["struct_bias"] > 0.0:
                # Systematic calibration shift pushes runner-up delimiter toward target on structural slots
                cand[ii, tt, runner_up] += np.where(structural_mask, cfg["struct_bias"], 0.0)

        drift = compute_distributional_drift(ref_flat, cand.reshape(n_total, vocab_size), tgt_flat, smask_flat)

        # An invoice passes strict JSON schema iff ALL 4 structural positions predict the valid token
        preds = np.argmax(cand, axis=-1)
        struct_ok = np.all(preds[:, [7, 19, 31, 39]] == target_ids[:, [7, 19, 31, 39]], axis=1)
        schema_pct = float(np.mean(struct_ok) * 100.0)

        # Field accuracy across all tokens (weighted)
        field_acc_pct = float(np.mean(preds == target_ids) * 100.0)
        # Golden-set pass requires schema valid AND >= 95% field exact match
        per_invoice_field = np.mean(preds == target_ids, axis=1)
        golden_pass_pct = float(np.mean(struct_ok & (per_invoice_field >= 0.95)) * 100.0)

        results[name] = {
            "drift": asdict(drift),
            "schema_compliance_pct": round(schema_pct, 2),
            "field_accuracy_pct": round(field_acc_pct, 2),
            "golden_pass_pct": round(golden_pass_pct, 2),
            "failed_invoices": int(np.sum(~struct_ok)),
        }

    return {
        "n_invoices": n_invoices,
        "tokens_per_invoice": tokens_per_invoice,
        "variants": results,
    }


def evaluate_risk_card(
    *,
    card_id: str,
    organisation: str,
    workload: str,
    model_name: str,
    variant_name: str,
    format_spec: str,
    calibration_dataset: str,
    calibration_sha256: str,
    weights_gb: float,
    weights_gib: float,
    vram_total_gb: float,
    hardware_target: str,
    decode_tok_s: float,
    prefill_tok_s: float,
    throughput_vs_bf16: float,
    mean_kl_nats: float,
    p99_kl_nats: float,
    delta_perplexity: float,
    top1_agreement_pct: float,
    golden_accuracy_pct: float,
    ref_golden_accuracy_pct: float,
    schema_compliance_pct: float,
    ref_schema_compliance_pct: float,
    monthly_volume: int,
    error_cost_usd: float,
    thresholds: GateThresholds | None = None,
) -> QuantisationRiskCard:
    """Build a Framework 9 Quantisation Risk Card and run the deterministic promotion gate."""
    th = thresholds or GateThresholds()
    golden_delta_pp = round(golden_accuracy_pct - ref_golden_accuracy_pct, 2)
    schema_delta_pp = round(schema_compliance_pct - ref_schema_compliance_pct, 2)

    # Financial impact of additional failed tasks per month (positive = extra cost)
    extra_error_rate = max(0.0, (ref_golden_accuracy_pct - golden_accuracy_pct) / 100.0)
    monthly_error_cost_delta = round(monthly_volume * extra_error_rate * error_cost_usd, 2)

    failed: list[str] = []
    if th.require_pinned_calibration_hash and (not calibration_sha256 or len(calibration_sha256) < 12):
        failed.append("unpinned_calibration_hash")
    if mean_kl_nats > th.max_mean_kl_nats:
        failed.append(f"mean_kl_exceeds_limit ({mean_kl_nats:.4f} > {th.max_mean_kl_nats:.4f})")
    if p99_kl_nats > th.max_p99_kl_nats:
        failed.append(f"p99_kl_exceeds_limit ({p99_kl_nats:.4f} > {th.max_p99_kl_nats:.4f})")
    if delta_perplexity > th.max_delta_perplexity:
        failed.append(f"delta_ppl_exceeds_limit ({delta_perplexity:.4f} > {th.max_delta_perplexity:.4f})")
    if (-golden_delta_pp) > th.max_golden_drop_pp:
        failed.append(f"golden_accuracy_drop ({golden_delta_pp:+.2f} pp < -{th.max_golden_drop_pp:.2f} pp)")
    if (-schema_delta_pp) > th.max_schema_drop_pp:
        failed.append(f"schema_compliance_drop ({schema_delta_pp:+.2f} pp < -{th.max_schema_drop_pp:.2f} pp)")
    if top1_agreement_pct < th.min_top1_agreement_pct:
        failed.append(f"top1_agreement_low ({top1_agreement_pct:.2f}% < {th.min_top1_agreement_pct:.2f}%)")

    # Promotion decision logic:
    # - Hard BLOCK if schema compliance fails, golden accuracy fails, calibration unpinned, or >1 gate fails
    # - CONDITIONAL_SHADOW if only a soft distributional tail warning (e.g. p99 KL) fails while golden & schema pass
    # - PROMOTE if zero gates fail
    hard_fail_prefixes = ("schema_compliance_drop", "golden_accuracy_drop", "unpinned_calibration_hash")
    has_hard_fail = any(f.startswith(hard_fail_prefixes) for f in failed)

    if not failed:
        verdict = "PROMOTE"
    elif has_hard_fail or len(failed) >= 2:
        verdict = "BLOCK"
    else:
        verdict = "CONDITIONAL_SHADOW"

    payload_for_hash = {
        "card_id": card_id,
        "organisation": organisation,
        "workload": workload,
        "model_name": model_name,
        "variant_name": variant_name,
        "format_spec": format_spec,
        "calibration_sha256": calibration_sha256,
        "mean_kl_nats": mean_kl_nats,
        "p99_kl_nats": p99_kl_nats,
        "delta_perplexity": delta_perplexity,
        "golden_accuracy_pct": golden_accuracy_pct,
        "schema_compliance_pct": schema_compliance_pct,
        "verdict": verdict,
    }
    digest = hashlib.sha256(json.dumps(payload_for_hash, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    return QuantisationRiskCard(
        card_id=card_id,
        organisation=organisation,
        workload=workload,
        model_name=model_name,
        variant_name=variant_name,
        format_spec=format_spec,
        calibration_dataset=calibration_dataset,
        calibration_sha256=calibration_sha256,
        weights_gb=round(weights_gb, 3),
        weights_gib=round(weights_gib, 3),
        vram_total_gb=round(vram_total_gb, 3),
        hardware_target=hardware_target,
        decode_tok_s=round(decode_tok_s, 2),
        prefill_tok_s=round(prefill_tok_s, 2),
        throughput_vs_bf16=round(throughput_vs_bf16, 3),
        mean_kl_nats=round(mean_kl_nats, 5),
        p99_kl_nats=round(p99_kl_nats, 5),
        delta_perplexity=round(delta_perplexity, 4),
        top1_agreement_pct=round(top1_agreement_pct, 2),
        golden_accuracy_pct=round(golden_accuracy_pct, 2),
        golden_delta_pp=golden_delta_pp,
        schema_compliance_pct=round(schema_compliance_pct, 2),
        schema_delta_pp=schema_delta_pp,
        monthly_error_cost_delta_usd=monthly_error_cost_delta,
        verdict=verdict,
        failed_gates=tuple(failed),
        card_sha256=digest,
    )
