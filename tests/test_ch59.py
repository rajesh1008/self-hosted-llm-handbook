"""Unit 59 pytest suite: Knowledge Distillation objectives, governance hard gates,
storage/economics calculators, and Lab K/L summary verification.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shlh.distill import (
    DistillationCapex,
    DistillationRequest,
    PathwaySpec,
    ProvenanceManifest,
    TeacherSpec,
    analyse_capacity_ceiling,
    analyse_reasoning_distillation,
    build_case_study_gate_scenarios,
    build_saffron_triage_scenarios,
    compare_pathways,
    compute_breakeven_volume,
    compute_logit_storage,
    cross_entropy,
    estimate_aldermoor_airgap_pipeline,
    evaluate_distillation_gate,
    evaluate_pathway,
    forward_kl,
    generalised_jsd,
    kd_loss_and_grad,
    numeric_grad_kd_loss,
    reverse_kl,
    simulate_exposure_bias,
    softmax,
    train_kl_student,
    verify_provenance_manifest,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Core mathematical objectives & gradient correctness
# ---------------------------------------------------------------------------


def test_softmax_temperature_properties():
    logits = np.array([4.0, 2.0, 0.5, -1.5])
    p1 = softmax(logits, temperature=1.0)
    p2 = softmax(logits, temperature=2.0)
    p4 = softmax(logits, temperature=4.0)
    assert np.isclose(np.sum(p1), 1.0)
    assert np.isclose(np.sum(p2), 1.0)
    assert np.isclose(np.sum(p4), 1.0)
    # Higher temperature monotonically flattens the peak and raises tail mass
    assert p1[0] > p2[0] > p4[0]
    assert p1[-1] < p2[-1] < p4[-1]


def test_softmax_rejects_nonpositive_temperature():
    with pytest.raises(ValueError):
        softmax(np.array([1.0, 2.0]), temperature=0.0)
    with pytest.raises(ValueError):
        softmax(np.array([1.0, 2.0]), temperature=-1.5)


def test_kl_and_jsd_nonnegativity_and_identity():
    p = softmax(np.array([2.5, 0.8, -0.4, -1.2]))
    q = softmax(np.array([1.2, 1.4, 0.1, -0.9]))
    assert forward_kl(p, p) == pytest.approx(0.0, abs=1e-10)
    assert reverse_kl(p, p) == pytest.approx(0.0, abs=1e-10)
    assert generalised_jsd(p, p, beta=0.5) == pytest.approx(0.0, abs=1e-10)
    assert forward_kl(p, q) > 0.0
    assert reverse_kl(p, q) > 0.0
    assert generalised_jsd(p, q, beta=0.5) > 0.0
    # JSD at beta=0.5 is symmetric in p and q
    assert generalised_jsd(p, q, beta=0.5) == pytest.approx(
        generalised_jsd(q, p, beta=0.5), abs=1e-10
    )
    # Reverse KL equals Forward KL with swapped arguments
    assert reverse_kl(p, q) == pytest.approx(forward_kl(q, p), abs=1e-10)


@pytest.mark.parametrize("divergence", ["forward_kl", "reverse_kl", "jsd"])
@pytest.mark.parametrize("temperature", [1.0, 2.5, 4.0])
def test_kd_loss_exact_gradient_matches_finite_difference(divergence: str, temperature: float):
    z_t = np.array([3.2, 1.4, -0.5, -1.8, 0.2, 2.1])
    z_s = np.array([1.5, 0.9, 0.4, -0.7, -0.3, 1.0])
    _, grad_ana = kd_loss_and_grad(
        z_t, z_s, hard_target_index=0, temperature=temperature, alpha=0.7, divergence=divergence
    )
    grad_num = numeric_grad_kd_loss(
        z_t, z_s, hard_target_index=0, temperature=temperature, alpha=0.7, divergence=divergence
    )
    assert np.max(np.abs(grad_ana - grad_num)) < 1e-7


def test_hinton_high_temperature_logit_matching_limit():
    """As T -> infinity with zero-mean logits, T*(q_T - p_T) -> (z_S - z_T) / V."""
    z_t = np.array([3.0, 1.0, -1.5, -2.5])
    z_s = np.array([1.5, 0.5, -0.5, -1.5])
    assert np.isclose(np.mean(z_t), 0.0)
    assert np.isclose(np.mean(z_s), 0.0)
    T = 500.0
    _, grad = kd_loss_and_grad(
        z_t, z_s, hard_target_index=0, temperature=T, alpha=1.0, divergence="forward_kl"
    )
    expected = (z_s - z_t) / len(z_t)
    assert np.allclose(grad, expected, atol=1e-3)


def test_kd_loss_input_validation():
    z_t = np.array([1.0, 2.0])
    z_s = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        kd_loss_and_grad(z_t, z_s, hard_target_index=2)
    with pytest.raises(ValueError):
        kd_loss_and_grad(z_t, z_s, hard_target_index=0, alpha=1.2)
    with pytest.raises(ValueError):
        kd_loss_and_grad(z_t, np.array([1.0, 2.0, 3.0]), hard_target_index=0)


# ---------------------------------------------------------------------------
# 2. Mode-covering vs mode-seeking KL trainer & exposure bias simulator
# ---------------------------------------------------------------------------


def test_forward_kl_mode_covering_vs_reverse_kl_mode_seeking():
    fwd = train_kl_student(objective="forward_kl", temperature=1.0)
    rev = train_kl_student(objective="reverse_kl", temperature=1.0)

    # Forward KL stretches across both modes, dumping > 30% mass into the invalid valley
    assert fwd.student_sigma > 2.0
    assert fwd.valley_mass > 0.30
    assert fwd.secondary_mode_mass > 0.20

    # Reverse KL locks onto the dominant mode (mu ~ -2.2, sigma ~ 0.55) with < 3% valley mass
    assert abs(rev.student_mu - (-2.2)) < 0.05
    assert abs(rev.student_sigma - 0.55) < 0.05
    assert rev.valley_mass < 0.03
    assert rev.dominant_mode_mass > 0.95
    assert rev.secondary_mode_mass < 0.001
    # Reverse KL achieves ~ -ln(0.62) = 0.478 nats on the dominant mode
    assert rev.reverse_kl_nats == pytest.approx(-np.log(0.62), abs=0.01)


def test_jsd_temperature_phase_transition():
    jsd_t1 = train_kl_student(objective="jsd_0.5", temperature=1.0)
    jsd_t2 = train_kl_student(objective="jsd_0.5", temperature=2.0)
    # At T=1.0 JSD locks onto the dominant mode; at T=2.0 the softened valley shifts it to cover
    assert jsd_t1.valley_mass < 0.05
    assert jsd_t2.valley_mass > 0.35


def test_exposure_bias_on_policy_gkd_beats_off_policy():
    results = simulate_exposure_bias(seq_len=24, n_rollouts=5000, seed=59001)
    by_name = {r.method: r for r in results}
    sft = by_name["Direct SFT (human labels only)"]
    seqkd = by_name["Off-policy SeqKD (teacher completions)"]
    logitkd = by_name["Off-policy Logit KD (forward KL, T=2)"]
    gkd_half = by_name["On-policy GKD (lambda=0.5, JSD_0.5)"]
    gkd_full = by_name["On-policy GKD (lambda=1.0, reverse KL)"]

    # Exact sequence accuracy rises strictly from SFT -> SeqKD -> Logit KD -> GKD
    assert (
        sft.exact_sequence_accuracy
        < seqkd.exact_sequence_accuracy
        < logitkd.exact_sequence_accuracy
        < gkd_half.exact_sequence_accuracy
        < gkd_full.exact_sequence_accuracy
    )
    # OOD drift collapses under on-policy GKD
    assert gkd_full.ood_step_fraction < 0.25 * logitkd.ood_step_fraction


def test_capacity_ceiling_shows_direct_kd_degradation_at_extreme_ratio():
    curve = analyse_capacity_ceiling(student_params_b=8.0)
    by_size = {p.teacher_params_b: p for p in curve}
    # Direct logit KD peaks around 70B (8.75x) and degrades at 405B (50.6x)
    assert by_size[70.0].direct_logit_kd_acc > by_size[14.0].direct_logit_kd_acc
    assert by_size[405.0].direct_logit_kd_acc < by_size[70.0].direct_logit_kd_acc
    # TA staging and verified reasoning KD outperform direct logit KD at extreme ratios
    assert by_size[405.0].ta_staged_kd_acc > by_size[405.0].direct_logit_kd_acc
    assert by_size[405.0].verified_reasoning_kd_acc > by_size[405.0].ta_staged_kd_acc


def test_reasoning_distillation_scenarios_monotone_efficiency():
    rows = analyse_reasoning_distillation()
    direct_sft = rows[0]
    unfiltered = rows[1]
    filtered = rows[2]
    gkd_budgeted = rows[3]
    teacher = rows[4]
    assert direct_sft.triage_accuracy < unfiltered.triage_accuracy < filtered.triage_accuracy < gkd_budgeted.triage_accuracy
    assert gkd_budgeted.mean_think_tokens < 0.30 * teacher.mean_think_tokens
    assert gkd_budgeted.spurious_trace_rate < 0.20 * unfiltered.spurious_trace_rate


# ---------------------------------------------------------------------------
# 3. Legal, ToS, OSI-licence & data-provenance hard gates
# ---------------------------------------------------------------------------


def test_governance_case_study_verdicts():
    verdicts = {v.request_id: v for v in build_case_study_gate_scenarios()}
    # Nilgiri blocked on commercial frontier API ToS
    assert verdicts["GATE-NILGIRI-01"].decision == "BLOCK"
    nilgiri_blocks = [c.gate_id for c in verdicts["GATE-NILGIRI-01"].checks if c.status == "BLOCK"]
    assert "GATE_TOS_DISTILL" in nilgiri_blocks

    # Saffron blocked on raw client documents without 2027 training clause
    assert verdicts["GATE-SAFFRON-01-RAW"].decision == "BLOCK"
    saffron_blocks = [c.gate_id for c in verdicts["GATE-SAFFRON-01-RAW"].checks if c.status == "BLOCK"]
    assert "GATE_CLIENT_CONSENT" in saffron_blocks

    # Saffron clean synthetic/public pipeline passes all gates
    assert verdicts["GATE-SAFFRON-02-CLEAN"].decision == "PASS"

    # Aldermoor custom licence blocked; OSI Apache-2.0 with pinned SHA-256 passes
    assert verdicts["GATE-ALDERMOOR-01-CUSTOM"].decision == "BLOCK"
    assert verdicts["GATE-ALDERMOOR-02-OSI"].decision == "PASS"


def test_governance_blocks_missing_airgap_hashes():
    teacher_no_hash = TeacherSpec(
        model_id="gpt-oss-120b",
        provider="Open-Weight OSI",
        delivery_mode="open_weights_local",
        licence_spdx="Apache-2.0",
        is_osi_approved=True,
        allows_synthetic_output_training=True,
        allows_competing_model_distillation=True,
        requires_attribution_notice=True,
        output_use_restriction_note="Apache-2.0",
        air_gap_eligible=True,
        weights_sha256=None,
        licence_file_sha256=None,
    )
    req = DistillationRequest(
        request_id="TEST-AIRGAP-NOHASH",
        organisation="aldermoor",
        workload="records",
        teacher=teacher_no_hash,
        student_model_id="qwen3-8b",
        student_licence_spdx="Apache-2.0",
        deployment_scope="air_gapped_production",
        uses_client_documents_as_prompts=False,
        client_training_clause_signed=True,
        require_osi_only=True,
        require_pinned_manifest=True,
    )
    verdict = evaluate_distillation_gate(req)
    assert verdict.decision == "BLOCK"
    assert any(c.gate_id == "GATE_AIRGAP_PROVENANCE" and c.status == "BLOCK" for c in verdict.checks)


def test_governance_flags_attribution_notice_on_weight_redistribution():
    osi_teacher = TeacherSpec(
        model_id="gpt-oss-120b",
        provider="Open-Weight OSI",
        delivery_mode="open_weights_local",
        licence_spdx="Apache-2.0",
        is_osi_approved=True,
        allows_synthetic_output_training=True,
        allows_competing_model_distillation=True,
        requires_attribution_notice=True,
        output_use_restriction_note="Apache-2.0 requires NOTICE propagation",
        air_gap_eligible=True,
    )
    req = DistillationRequest(
        request_id="TEST-NILGIRI-REDIST",
        organisation="nilgiri",
        workload="desktop_8b",
        teacher=osi_teacher,
        student_model_id="qwen3-8b",
        student_licence_spdx="Apache-2.0",
        deployment_scope="redistributed_weights",
        uses_client_documents_as_prompts=False,
        client_training_clause_signed=False,
    )
    verdict = evaluate_distillation_gate(req)
    assert verdict.decision == "CONDITIONAL_REVIEW"
    assert any(c.gate_id == "GATE_STUDENT_COMPAT" and c.status == "WARN" for c in verdict.checks)


def test_provenance_manifest_validation_and_determinism():
    m = ProvenanceManifest(
        dataset_id="ds-01",
        teacher_model_id="gpt-oss-120b",
        teacher_licence_spdx="Apache-2.0",
        teacher_weights_sha256="a" * 64,
        prompt_corpus_sha256="b" * 64,
        verifier_version="1.0.0",
        raw_candidates_generated=1000,
        accepted_examples=600,
        generation_seed=42,
        created_date_utc="2027-01-15",
        contains_client_pii=False,
    )
    ok, errs = verify_provenance_manifest(m)
    assert ok and errs == []
    assert len(m.digest()) == 64

    bad = ProvenanceManifest(
        dataset_id="ds-bad",
        teacher_model_id="proprietary-x",
        teacher_licence_spdx="Proprietary",
        teacher_weights_sha256="short",
        prompt_corpus_sha256="short",
        verifier_version="1.0.0",
        raw_candidates_generated=1000,
        accepted_examples=1200,
        generation_seed=42,
        created_date_utc="2027-01-15",
        contains_client_pii=True,
    )
    ok_bad, errs_bad = verify_provenance_manifest(bad)
    assert not ok_bad
    assert len(errs_bad) >= 4


# ---------------------------------------------------------------------------
# 4. Logit storage, CPCA economics, payback, breakeven, and air-gap sizing
# ---------------------------------------------------------------------------


def test_logit_storage_decimal_gb_vs_binary_gib():
    est = compute_logit_storage(
        n_sequences=50_000, tokens_per_seq=512, vocab_size=128_256, top_k=64, nvme_read_gbps=5.0
    )
    expected_full_bytes = 50_000 * 512 * 128_256 * 2
    expected_sparse_bytes = 50_000 * 512 * (64 * 6 + 2)
    assert est.full_fp16_bytes == expected_full_bytes
    assert est.sparse_topk_bytes == expected_sparse_bytes
    # Decimal GB is strictly larger numerically than binary GiB (10^9 vs 2^30)
    assert est.full_fp16_gb > est.full_fp16_gib
    assert est.full_fp16_gb == pytest.approx(6566.71, abs=0.02)
    assert est.full_fp16_gib == pytest.approx(6115.72, abs=0.02)
    assert est.sparse_topk_gb == pytest.approx(9.88, abs=0.02)
    assert est.sparse_topk_gib == pytest.approx(9.20, abs=0.02)
    assert est.compression_factor > 600.0


def test_logit_storage_rejects_invalid_topk():
    with pytest.raises(ValueError):
        compute_logit_storage(n_sequences=100, tokens_per_seq=128, vocab_size=1000, top_k=1001)


def test_saffron_triage_economics_and_error_dominance():
    specs = build_saffron_triage_scenarios()
    results = {r.pathway_id: r for r in compare_pathways(specs, baseline_id="incumbent_mid_api")}

    mid = results["incumbent_mid_api"]
    sft = results["student_8b_direct_sft"]
    distilled = results["student_8b_distilled_gkd"]
    serverless = results["serverless_osi_120b"]
    distill_grpo = results["student_8b_distill_plus_grpo"]

    # Hand-check incumbent mid API inference bill:
    # 400k * ((800*2 + 300*0.10 + 680*10) / 1e6) = 400k * 8430 / 1e6 = $3,372.00
    assert mid.monthly_inference_usd == pytest.approx(3372.00, abs=0.01)
    # Hand-check error bill: 400k * (1 - 0.955) * $3 = $54,000.00
    assert mid.monthly_error_usd == pytest.approx(54000.00, abs=0.01)

    # Direct SFT is a false economy: 5.4x cheaper inference, >2.5x higher total OPEX
    assert sft.monthly_inference_usd < mid.monthly_inference_usd
    assert sft.monthly_total_opex_usd > 2.5 * mid.monthly_total_opex_usd
    assert sft.payback_months_vs_baseline is None

    # Distilled GKD beats incumbent API with fast payback (< 2 months)
    assert distilled.monthly_total_opex_usd < mid.monthly_total_opex_usd
    assert distilled.payback_months_vs_baseline is not None
    assert distilled.payback_months_vs_baseline < 2.0

    # Distill + GRPO surpasses even the serverless 120B teacher on CPCA and monthly OPEX
    assert distill_grpo.cost_per_correct_answer_usd < serverless.cost_per_correct_answer_usd
    assert distill_grpo.monthly_total_opex_usd < serverless.monthly_total_opex_usd


def test_breakeven_volume_calculation():
    specs = {s.pathway_id: s for s in build_saffron_triage_scenarios()}
    be_vs_mid = compute_breakeven_volume(
        specs["student_8b_distilled_gkd"], specs["incumbent_mid_api"], amortisation_months=12
    )
    be_vs_sl = compute_breakeven_volume(
        specs["student_8b_distilled_gkd"], specs["serverless_osi_120b"], amortisation_months=12
    )
    be_grpo_vs_sl = compute_breakeven_volume(
        specs["student_8b_distill_plus_grpo"], specs["serverless_osi_120b"], amortisation_months=12
    )
    assert be_vs_mid is not None and 50_000 < be_vs_mid < 200_000
    # Because pure distilled 8B (95.8%) trails serverless 120B (96.4%) by 0.6 pts at $3/error,
    # its per-call variable error cost exceeds serverless 120B -> no pure-cost breakeven
    assert be_vs_sl is None
    # With GRPO lifting 8B to 96.7% (+0.3 pts over teacher), breakeven is ~208k calls/mo
    assert be_grpo_vs_sl is not None and 150_000 < be_grpo_vs_sl < 260_000


def test_aldermoor_airgap_pipeline_fits_weekend_window():
    est = estimate_aldermoor_airgap_pipeline()
    assert est.fits_48h_weekend_window is True
    assert est.total_weekend_hours < 20.0
    assert est.freed_h100_gpus == 3
    assert est.accepted_examples == int(round(30_000 * 4 * 0.62))


def test_cross_entropy_bounds():
    p = np.array([1.0, 0.0, 0.0])
    q = np.array([0.5, 0.25, 0.25])
    assert cross_entropy(p, q) == pytest.approx(np.log(2.0), abs=1e-9)


# ---------------------------------------------------------------------------
# 5. End-to-end Lab Runner CLI & summary.json schema invariants
# ---------------------------------------------------------------------------


def test_lab_runner_executes_and_writes_valid_summary():
    runner = CODE_ROOT / "labs" / "ch59" / "run_ch59.py"
    summary_path = CODE_ROOT / "runs" / "ch59" / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab runner failed: {proc.stderr}"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["unit"] == 59
    assert data["execution_tier"] == "T0_CPU"
    assert "EXECUTED — PASS" in data["status"]
    assert all(v["passed"] for v in data["gradient_verification"].values())
    assert len(data["kl_mode_comparison"]) == 8
    assert len(data["exposure_bias_gkd"]) == 5
    assert len(data["governance_hard_gates"]) == 5
    assert data["sample_provenance_manifest"]["valid"] is True
    assert len(data["saffron_triage_economics"]["pathways"]) == 6
    assert data["aldermoor_airgap_pipeline"]["fits_48h_weekend_window"] is True
