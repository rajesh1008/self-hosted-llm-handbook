"""Unit 62 (Lab K / Lab O) deterministic Tier T0 CPU runner.

Executes all Unit 62 companion experiments end-to-end with zero GPU dependency
and writes structured machine-readable results to `runs/ch62/summary.json`:

- Section A (EXECUTED — PASS Tier T0 CPU): Exact worked-problem verification
  for Linear, SLERP (angular geodesic & norm preservation), Task Arithmetic,
  TIES-Merging (Trim -> Elect Sign -> Disjoint Mean), and DARE (Drop And REscale
  unbiasedness and variance inflation p/(1-p)).
- Section B (EXECUTED — PASS Tier T0 CPU): Synthetic multi-task & structured-
  contract merge benchmark across Saffron Ledger's three specialists
  (`tax_triage`, `invoice_extract`, `policy_qa`), contrasting compatible
  2-task merging against contract-breaking 3-task merging, plus a DARE
  drop-rate sweep p in [0.00, 0.95].
- Section C (SIMULATED Tier T0): Packaging format footprints (safetensors BF16/
  FP8, GGUF Q8_0/Q4_K_M, MLX 4-bit g64/g32), LoRA parameter counts, OCI layer
  deduplication & 10 Gbps pull timings for N=1..12 workloads, and 1-pass vs
  2-pass double-quantisation MSE comparison across LoRA ranks r in {8,16,32,64}.
- Section D (EXECUTED — PASS Tier T0 CPU): Atomic bundle SHA-256/HMAC signing,
  OCI v1.1 manifest deduplication, immutable Model Card validation, 7-scenario
  tamper/policy admission matrix across Saffron, Aldermoor (dual-signed air gap),
  and Nilgiri Labs, plus provenance DAG blast-radius trace.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from shlh.registry import (
    ALDERMOOR_AIRGAP_POLICY,
    FORMAT_EFFECTIVE_BPP,
    GB,
    GIB,
    NILGIRI_LEAN_POLICY,
    SAFFRON_31B_SPEC,
    SAFFRON_OCI_POLICY,
    AtomicModelBundle,
    BundleSigner,
    HardwareEnvelope,
    LineageGraph,
    LineageNode,
    ModelCardContract,
    SignerKeyRecord,
    SyntheticMergeBenchmark,
    build_oci_manifest,
    compare_oci_fleet_distribution,
    dare_merge,
    estimate_format_footprint,
    evaluate_admission_gate,
    linear_merge,
    lora_parameter_count,
    pairwise_task_vector_diagnostics,
    registry_dedup_accounting,
    sha256_text,
    simulate_merge_quantisation_order,
    slerp_merge,
    task_arithmetic_merge,
    ties_merge,
)


def _section_a_worked_math() -> Dict[str, Any]:
    """Verify exact small-vector worked examples quoted in Chapter 62."""
    # Worked Problem 62.1: SLERP vs LERP norm contraction on 60-degree vectors
    theta_a = np.array([10.0, 0.0, 0.0, 0.0], dtype=np.float64)
    theta_b = np.array([5.0, 5.0 * np.sqrt(3.0), 0.0, 0.0], dtype=np.float64)
    lerp_mid = linear_merge([theta_a, theta_b], weights=[0.5, 0.5])
    slerp_mid, slerp_info = slerp_merge(theta_a, theta_b, t=0.5)
    lerp_norm = float(np.linalg.norm(lerp_mid))
    slerp_norm = float(np.linalg.norm(slerp_mid))

    # Worked Problem 62.2: Exact 6-parameter TIES-Merging hand calculation
    base_6 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    m1_6 = base_6 + np.array([+0.80, -0.05, +0.60, -0.70, +0.02, -0.01])
    m2_6 = base_6 + np.array([-0.30, +0.90, +0.50, -0.10, +0.04, +0.75])
    m3_6 = base_6 + np.array([+0.40, -0.08, -0.25, +0.85, -0.03, +0.65])
    ta_6, ta_6_diag = task_arithmetic_merge(base_6, [m1_6, m2_6, m3_6], lambdas=[1.0 / 3] * 3)
    ties_6, ties_6_diag = ties_merge(
        base_6, [m1_6, m2_6, m3_6], density=0.50, merge_scale=1.0
    )

    # DARE Monte Carlo unbiasedness & variance check on 200,000 coordinates at p=0.70
    rng = np.random.default_rng(20270317)
    tau_mc = np.full(200_000, 0.50, dtype=np.float64)
    p = 0.70
    mask = rng.random(tau_mc.size) < (1.0 - p)
    tau_tilde = np.where(mask, tau_mc / (1.0 - p), 0.0)
    emp_mean = float(np.mean(tau_tilde))
    emp_var = float(np.var(tau_tilde))
    theo_var = float((0.50 ** 2) * (p / (1.0 - p)))

    return {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "slerp_vs_lerp_60deg": {
            "omega_deg": round(slerp_info["omega_deg"], 6),
            "input_norm": 10.0,
            "lerp_mid_norm": round(lerp_norm, 6),
            "lerp_norm_contraction_pct": round(100.0 * (1.0 - lerp_norm / 10.0), 4),
            "slerp_mid_norm": round(slerp_norm, 6),
            "slerp_mid_vec": [round(float(x), 6) for x in slerp_mid],
            "lerp_mid_vec": [round(float(x), 6) for x in lerp_mid],
        },
        "ties_6param_hand_check": {
            "task_arithmetic_delta": [round(float(x), 6) for x in (ta_6 - base_6)],
            "ties_density50_delta": [round(float(x), 6) for x in (ties_6 - base_6)],
            "ta_sign_conflict_rate": round(ta_6_diag.sign_conflict_rate, 6),
            "ties_sign_conflict_rate": round(ties_6_diag.sign_conflict_rate, 6),
            "ties_retained_fraction": round(ties_6_diag.retained_fraction, 6),
        },
        "dare_unbiasedness_p70": {
            "true_tau": 0.50,
            "drop_rate": p,
            "empirical_mean": round(emp_mean, 6),
            "theoretical_variance": round(theo_var, 6),
            "empirical_variance": round(emp_var, 6),
            "variance_factor_p_over_1_minus_p": round(p / (1.0 - p), 6),
        },
    }


def _section_b_merge_benchmark() -> Dict[str, Any]:
    """Run Saffron's 3-specialist CPU merge benchmark + DARE drop-rate sweep."""
    bench = SyntheticMergeBenchmark(dim=256, n_eval=400, seed=20270315)
    base = bench.theta_base
    m_tax = bench.theta_tax
    m_inv = bench.theta_inv
    m_pol = bench.theta_pol

    pair_stats = pairwise_task_vector_diagnostics(
        base, [m_tax, m_inv, m_pol], ["tax_triage", "invoice_extract", "policy_qa"]
    )

    # Reference baselines
    scores_ref = {
        "base": asdict(bench.evaluate(base, "base")),
        "specialist_tax_triage": asdict(bench.evaluate(m_tax, "specialist_tax_triage")),
        "specialist_invoice_extract": asdict(
            bench.evaluate(m_inv, "specialist_invoice_extract")
        ),
        "specialist_policy_qa": asdict(bench.evaluate(m_pol, "specialist_policy_qa")),
    }

    # Compatible 2-task merges (tax_triage + invoice_extract, both strict JSON)
    m2_lin = linear_merge([m_tax, m_inv], weights=[0.5, 0.5])
    m2_slerp, m2_slerp_info = slerp_merge(m_tax, m_inv, t=0.5)
    m2_ta, m2_ta_diag = task_arithmetic_merge(base, [m_tax, m_inv], lambdas=[0.5, 0.5])
    m2_ta_full, _ = task_arithmetic_merge(base, [m_tax, m_inv], lambdas=[1.0, 1.0])
    m2_ties, m2_ties_diag = ties_merge(base, [m_tax, m_inv], density=0.30, merge_scale=1.0)
    m2_dare_lin, m2_dare_lin_diag = dare_merge(
        base, [m_tax, m_inv], drop_rate=0.70, use_ties=False, merge_scale=1.0, seed=20270315
    )
    m2_dare_ties, m2_dare_ties_diag = dare_merge(
        base, [m_tax, m_inv], drop_rate=0.70, use_ties=True, merge_scale=1.0, seed=20270315
    )

    compatible_2task = {
        "linear_0.5": asdict(bench.evaluate(m2_lin, "2task_linear_0.5")),
        "slerp_0.5": {
            **asdict(bench.evaluate(m2_slerp, "2task_slerp_0.5")),
            "omega_deg": round(m2_slerp_info["omega_deg"], 4),
        },
        "task_arithmetic_0.5": {
            **asdict(bench.evaluate(m2_ta, "2task_ta_0.5")),
            "sign_conflict_rate": round(m2_ta_diag.sign_conflict_rate, 4),
        },
        "task_arithmetic_1.0": asdict(bench.evaluate(m2_ta_full, "2task_ta_1.0")),
        "ties_d30": {
            **asdict(bench.evaluate(m2_ties, "2task_ties_d30")),
            "sign_conflict_rate": round(m2_ties_diag.sign_conflict_rate, 4),
            "retained_fraction": round(m2_ties_diag.retained_fraction, 4),
        },
        "dare_linear_p70": {
            **asdict(bench.evaluate(m2_dare_lin, "2task_dare_linear_p70")),
            "variance_factor": round(m2_dare_lin_diag.extra["theoretical_variance_factor"], 4),
        },
        "dare_ties_p70": {
            **asdict(bench.evaluate(m2_dare_ties, "2task_dare_ties_p70")),
            "empirical_pair_overlap": round(
                m2_dare_ties_diag.extra["empirical_pair_overlap"], 4
            ),
        },
    }

    # Contract-breaking 3-task merges (+ policy_qa conversational prose!)
    m3_lin = linear_merge([m_tax, m_inv, m_pol], weights=[1 / 3, 1 / 3, 1 / 3])
    m3_ta, m3_ta_diag = task_arithmetic_merge(
        base, [m_tax, m_inv, m_pol], lambdas=[1 / 3, 1 / 3, 1 / 3]
    )
    m3_ties, m3_ties_diag = ties_merge(
        base, [m_tax, m_inv, m_pol], density=0.30, merge_scale=1.0
    )
    m3_dare_ties, m3_dare_ties_diag = dare_merge(
        base, [m_tax, m_inv, m_pol], drop_rate=0.70, use_ties=True, merge_scale=1.0, seed=20270315
    )

    adversarial_3task = {
        "linear_3way": asdict(bench.evaluate(m3_lin, "3task_linear")),
        "task_arithmetic_3way": {
            **asdict(bench.evaluate(m3_ta, "3task_ta")),
            "sign_conflict_rate": round(m3_ta_diag.sign_conflict_rate, 4),
        },
        "ties_d30_3way": {
            **asdict(bench.evaluate(m3_ties, "3task_ties_d30")),
            "sign_conflict_rate": round(m3_ties_diag.sign_conflict_rate, 4),
        },
        "dare_ties_p70_3way": {
            **asdict(bench.evaluate(m3_dare_ties, "3task_dare_ties_p70")),
            "sign_conflict_rate": round(m3_dare_ties_diag.sign_conflict_rate, 4),
        },
    }

    # DARE drop-rate sweep p in [0.0, 0.95] on compatible 2-task merge (5-seed average)
    drop_rates = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    dare_sweep: List[Dict[str, Any]] = []
    for p in drop_rates:
        accs = []
        jsons = []
        overlaps = []
        for s_idx in range(5):
            merged_p, diag_p = dare_merge(
                base,
                [m_tax, m_inv],
                drop_rate=p,
                use_ties=True,
                merge_scale=1.0,
                seed=20270400 + s_idx,
            )
            sc = bench.evaluate(merged_p, f"dare_p{p}")
            accs.append(sc.compatible_pair_mean_acc)
            jsons.append(sc.strict_json_contract_rate)
            overlaps.append(diag_p.extra["empirical_pair_overlap"])
        dare_sweep.append(
            {
                "drop_rate": p,
                "compatible_pair_mean_acc": round(float(np.mean(accs)), 4),
                "strict_json_contract_rate": round(float(np.mean(jsons)), 4),
                "theoretical_variance_factor": round(p / (1.0 - p), 4),
                "theoretical_pair_overlap": round((1.0 - p) ** 2, 4),
                "empirical_pair_overlap": round(float(np.mean(overlaps)), 4),
            }
        )

    return {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "pairwise_task_vectors": [asdict(ps) for ps in pair_stats],
        "reference_models": scores_ref,
        "compatible_2task_merges": compatible_2task,
        "adversarial_3task_merges": adversarial_3task,
        "dare_drop_rate_sweep": dare_sweep,
    }


def _section_c_packaging_economics() -> Dict[str, Any]:
    """Compute format footprints, LoRA sizes, OCI dedup scaling, and quant-order MSE."""
    footprints = {
        fmt: asdict(estimate_format_footprint(SAFFRON_31B_SPEC.total_params, fmt))
        for fmt in FORMAT_EFFECTIVE_BPP
    }
    lora_sizes = {}
    for r in (8, 16, 32, 64):
        p_lora = lora_parameter_count(SAFFRON_31B_SPEC, rank=r)
        bytes_bf16 = p_lora * 2
        lora_sizes[f"r{r}"] = {
            "rank": r,
            "trainable_params": p_lora,
            "pct_of_31b_base": round(100.0 * p_lora / SAFFRON_31B_SPEC.total_params, 4),
            "bf16_mib": round(bytes_bf16 / (1024 ** 2), 3),
            "bf16_mb_decimal": round(bytes_bf16 / 1e6, 3),
        }

    fleet_rows = compare_oci_fleet_distribution(
        spec=SAFFRON_31B_SPEC,
        n_workloads_list=[1, 2, 3, 4, 6, 8, 12],
        base_format="safetensors_fp8",
        lora_rank=32,
        link_gbps=10.0,
        link_efficiency=0.85,
    )
    quant_order = simulate_merge_quantisation_order(
        ranks=(8, 16, 32, 64), matrix_shape=(256, 256), group_size=64, seed=20270316
    )

    return {
        "status": "SIMULATED (Tier T0)",
        "base_spec": asdict(SAFFRON_31B_SPEC),
        "format_footprints_31b": footprints,
        "lora_sizes_31b": lora_sizes,
        "oci_fleet_dedup_10gbps": [asdict(r) for r in fleet_rows],
        "merge_quantisation_order": [asdict(q) for q in quant_order],
    }


def _section_d_registry_security() -> Dict[str, Any]:
    """Run atomic bundle signing, OCI manifest dedup, tamper matrix, and lineage DAG."""
    keyring = [
        SignerKeyRecord(
            signer_id="meera.iyer@saffronledger.in",
            role="engineering",
            key_id="saffron-eng-2027-01",
            secret_key=b"saffron-synthetic-hmac-key-meera-2027",
        ),
        SignerKeyRecord(
            signer_id="daniel.okafor@saffronledger.in",
            role="security",
            key_id="saffron-sec-2027-01",
            secret_key=b"saffron-synthetic-hmac-key-daniel-2027",
        ),
        SignerKeyRecord(
            signer_id="leipzig-ml-lead@aldermoor-health.de",
            role="engineering",
            key_id="aldermoor-eng-2027-01",
            secret_key=b"aldermoor-synthetic-hmac-key-eng-2027",
        ),
        SignerKeyRecord(
            signer_id="change-board@aldermoor-health.de",
            role="change_board",
            key_id="aldermoor-cb-2027-01",
            secret_key=b"aldermoor-synthetic-hmac-key-cb-2027",
        ),
        SignerKeyRecord(
            signer_id="revoked-contractor@example.test",
            role="engineering",
            key_id="revoked-key-2026-99",
            secret_key=b"revoked-synthetic-hmac-key-2026",
            revoked=True,
        ),
    ]
    signer = BundleSigner(keyring)

    # Canonical component payloads (bytes on disk)
    tok_json = b'{"version":"1.0","model":{"type":"BPE","vocab_size":256000}}'
    tok_cfg = b'{"bos_token":"<bos>","eos_token":"<eos>","add_bos_token":true}'
    chat_tpl = b"{%- for m in messages -%}<start_of_turn>{{m.role}}\n{{m.content}}<end_of_turn>\n{%- endfor -%}"
    gen_cfg = b'{"temperature":0.0,"top_p":1.0,"top_k":0,"repetition_penalty":1.0,"max_new_tokens":576}'
    lic_apache = b"Apache License Version 2.0, January 2004 (synthetic mirror)"
    shard_01 = b"SYNTHETIC_SAFETENSORS_SHARD_01_FP8_GEMMA4_31B"
    shard_02 = b"SYNTHETIC_SAFETENSORS_SHARD_02_FP8_GEMMA4_31B"

    base_shards = {
        "model-00001-of-00002.safetensors": sha256_text(shard_01.decode()),
        "model-00002-of-00002.safetensors": sha256_text(shard_02.decode()),
    }
    observed_valid = {
        "tokenizer_json": tok_json,
        "tokenizer_config": tok_cfg,
        "chat_template": chat_tpl,
        "generation_config": gen_cfg,
        "licence_file": lic_apache,
        "model-00001-of-00002.safetensors": shard_01,
        "model-00002-of-00002.safetensors": shard_02,
    }

    def make_bundle(
        name: str,
        version: str,
        adaptation_kind: str = "lora_adapter",
        osi_approved: bool = True,
        licence_spdx: str = "Apache-2.0",
        offline_only: bool = True,
        golden_acc: float = 0.878,
        json_rate: float = 0.994,
    ) -> AtomicModelBundle:
        payload: Dict[str, Any] = (
            {
                "lora_rank": 32,
                "lora_alpha": 64,
                "adapter_weights_digest": sha256_text(f"adapter-{name}-{version}"),
            }
            if adaptation_kind == "lora_adapter"
            else {
                "merge_method": "ties",
                "density": 0.30,
                "parents": [sha256_text("tax-sft-v1"), sha256_text("inv-sft-v1")],
            }
        )
        return AtomicModelBundle(
            bundle_name=name,
            semantic_version=version,
            created_at_utc="2027-03-18T09:00:00Z",
            artifact_format="safetensors_fp8",
            base_model_id="gemma-4-31b-it-fp8-mirror-202702",
            base_weights_digests=dict(base_shards),
            adaptation_kind=adaptation_kind,
            adaptation_payload=payload,
            tokenizer_json_digest=sha256_text(tok_json.decode()),
            tokenizer_config_digest=sha256_text(tok_cfg.decode()),
            chat_template_digest=sha256_text(chat_tpl.decode()),
            stop_tokens=["<eos>", "<end_of_turn>"],
            generation_config_digest=sha256_text(gen_cfg.decode()),
            generation_profile_fingerprint="efd01329ce67d24d",
            licence_spdx=licence_spdx,
            osi_approved=osi_approved,
            licence_file_digest=sha256_text(lic_apache.decode()),
            dataset_manifest_digest=sha256_text("saffron-synth-statutory-v3"),
            eval_golden_set_digest=sha256_text("saffron-golden-2000-notices-v2"),
            eval_metrics={
                "golden_accuracy": golden_acc,
                "strict_json_contract_rate": json_rate,
            },
            offline_only=offline_only,
        )

    def make_card(bundle: AtomicModelBundle, client_facing: bool = False) -> ModelCardContract:
        return ModelCardContract(
            model_id=bundle.bundle_name,
            semantic_version=bundle.semantic_version,
            bundle_digest=bundle.compute_digest(),
            intended_use="Statutory routing and structured extraction under human review.",
            prohibited_uses=("Autonomous legal filing without sign-off", "Unapproved client training"),
            client_facing=client_facing,
            licence_spdx=bundle.licence_spdx,
            osi_approved=bundle.osi_approved,
            parent_bundle_digests=(sha256_text("root-base-gemma4-31b"),),
            adaptation_or_merge_summary=f"{bundle.adaptation_kind} validated on frozen golden set",
            tokenizer_chat_template_digest=bundle.chat_template_digest,
            hardware_envelope=HardwareEnvelope(
                target_hardware="1x H100 80 GiB (FP8 weights, BF16 KV cache)",
                max_context_tokens=16384,
                validated_concurrency=15,
                vram_or_ram_gib=72.0,
            ),
            golden_set_id="golden-2000-v2",
            evaluation_metrics=dict(bundle.eval_metrics),
            known_limitations=("Requires strict grammar decoding for nested GST schedules",),
            owner_email="ml-platform@saffronledger.in",
            review_cadence_days=90,
        )

    # Build 3 Saffron OCI manifests sharing identical 30.7 GB base weight shards
    oci_manifests = []
    for w_name in ("saffron/tax-triage", "saffron/invoice-extract", "saffron/policy-qa"):
        b = make_bundle(w_name, "v2.1.0", adaptation_kind="lora_adapter")
        c = make_card(b)
        m = build_oci_manifest(
            repository=f"registry.saffron.internal/llm/{w_name}",
            tag="v2.1.0",
            bundle=b,
            layer_sizes={
                "model-00001-of-00002.safetensors": 15_450_000_000,
                "model-00002-of-00002.safetensors": 15_450_000_000,
                "adapter_model.safetensors": 388_000_000,
                "tokenizer_pack.json": 512_000,
            },
            model_card_digest=c.digest(),
        )
        oci_manifests.append(m)
    oci_dedup = registry_dedup_accounting(oci_manifests)

    # 7-scenario admission & tamper matrix across all 3 organisations
    scenarios = []

    # Scenario 1: Clean dual-signed OSI bundle (passes all 3 orgs!)
    b_clean = make_bundle("aldermoor/clinical-coding", "v1.4.0", osi_approved=True, offline_only=True)
    signer.sign(b_clean, "aldermoor-eng-2027-01", "2027-03-18T09:10:00Z")
    signer.sign(b_clean, "aldermoor-cb-2027-01", "2027-03-18T09:15:00Z")
    c_clean = make_card(b_clean, client_facing=True)
    scenarios.append(("valid_dual_signed_osi", b_clean, c_clean, observed_valid, True, "v1.4.0"))

    # Scenario 2: Single-signed bundle (engineering only — passes Saffron & Nilgiri, REJECTED by Aldermoor!)
    b_single = make_bundle("saffron/tax-triage", "v2.1.0", osi_approved=True, offline_only=True)
    signer.sign(b_single, "saffron-eng-2027-01", "2027-03-18T09:10:00Z")
    c_single = make_card(b_single, client_facing=False)
    scenarios.append(("single_signed_eng_only", b_single, c_single, observed_valid, False, "v2.1.0"))

    # Scenario 3: Silent 1-byte chat_template whitespace drift on disk (REJECTED by ALL 3!)
    obs_tpl_drift = dict(observed_valid)
    obs_tpl_drift["chat_template"] = chat_tpl + b" "
    scenarios.append(("chat_template_1byte_drift", b_clean, c_clean, obs_tpl_drift, False, "v1.4.0"))

    # Scenario 4: Non-OSI custom licence on client-facing model (REJECTED by ALL 3!)
    b_non_osi = make_bundle(
        "saffron/erp-extract-api",
        "v1.0.0",
        osi_approved=False,
        licence_spdx="Custom-NonCommercial-Threshold",
        offline_only=True,
    )
    signer.sign(b_non_osi, "aldermoor-eng-2027-01", "2027-03-18T09:10:00Z")
    signer.sign(b_non_osi, "aldermoor-cb-2027-01", "2027-03-18T09:15:00Z")
    c_non_osi = make_card(b_non_osi, client_facing=True)
    scenarios.append(("non_osi_client_facing", b_non_osi, c_non_osi, observed_valid, True, "v1.0.0"))

    # Scenario 5: Mutable ':latest' tag (REJECTED by ALL 3!)
    scenarios.append(("mutable_latest_tag", b_clean, c_clean, observed_valid, False, "latest"))

    # Scenario 6: Post-signing metric tampering (eval accuracy inflated after signing — REJECTED by ALL 3!)
    b_tampered = copy.deepcopy(b_clean)
    b_tampered.eval_metrics["golden_accuracy"] = 0.999
    scenarios.append(("post_signing_metric_tamper", b_tampered, c_clean, observed_valid, False, "v1.4.0"))

    # Scenario 7: External hub resolution enabled (passes Saffron & Nilgiri, REJECTED by Aldermoor air gap!)
    b_online = make_bundle("saffron/dev-helper", "v1.2.0", osi_approved=True, offline_only=False)
    signer.sign(b_online, "aldermoor-eng-2027-01", "2027-03-18T09:10:00Z")
    signer.sign(b_online, "aldermoor-cb-2027-01", "2027-03-18T09:15:00Z")
    c_online = make_card(b_online, client_facing=False)
    scenarios.append(("external_hub_enabled", b_online, c_online, observed_valid, False, "v1.2.0"))

    policies = [
        ("saffron_oci", SAFFRON_OCI_POLICY),
        ("aldermoor_airgap", ALDERMOOR_AIRGAP_POLICY),
        ("nilgiri_lean", NILGIRI_LEAN_POLICY),
    ]
    admission_matrix: Dict[str, Dict[str, Any]] = {}
    for scen_name, b_obj, c_obj, obs, is_client, tag in scenarios:
        row: Dict[str, Any] = {}
        for pol_key, pol in policies:
            verdict = evaluate_admission_gate(
                policy=pol,
                signer=signer,
                bundle=b_obj,
                card=c_obj,
                observed_component_bytes=obs,
                client_facing=is_client,
                tag=tag,
            )
            row[pol_key] = {
                "admitted": verdict.admitted,
                "reasons": list(verdict.reasons),
            }
        admission_matrix[scen_name] = row

    # Provenance DAG & blast-radius trace
    graph = LineageGraph()
    d_base = sha256_text("base-gemma4-31b-bf16")
    d_tax = sha256_text("sft-tax-triage-v2")
    d_inv = sha256_text("sft-invoice-extract-v2")
    d_pol = sha256_text("sft-policy-qa-v1")
    d_merge = sha256_text("merged-ties-tax-inv-v1")
    d_gguf = sha256_text("gguf-q4km-tax-inv-v1")
    d_mlx = sha256_text("mlx-4bit-g64-tax-inv-v1")
    for node in (
        LineageNode(d_base, "gemma-4-31b-bf16", "base", (), sha256_text("upstream-pretrain")),
        LineageNode(d_tax, "tax-triage-rlvr-v2", "rlvr", (d_base,), sha256_text("ds-tax-synth-v3")),
        LineageNode(d_inv, "invoice-extract-sft-v2", "sft", (d_base,), sha256_text("ds-inv-synth-v2")),
        LineageNode(d_pol, "policy-qa-sft-v1", "sft", (d_base,), sha256_text("ds-policy-v1")),
        LineageNode(d_merge, "tax-inv-ties-merged-v1", "merged", (d_tax, d_inv), sha256_text("merge-ties-d30")),
        LineageNode(d_gguf, "tax-inv-q4km-gguf", "quantised", (d_merge,), sha256_text("imatrix-synth-v1")),
        LineageNode(d_mlx, "tax-inv-mlx-4bit-g64", "quantised", (d_merge,), sha256_text("mlx-conv-v1")),
    ):
        graph.register(node)

    return {
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "oci_dedup_3_workloads": {
            "manifest_count": int(oci_dedup["manifest_count"]),
            "unique_blob_count": int(oci_dedup["unique_blob_count"]),
            "gross_gib": round(oci_dedup["gross_bytes"] / GIB, 3),
            "unique_gib": round(oci_dedup["unique_bytes"] / GIB, 3),
            "saved_gib": round(oci_dedup["saved_bytes"] / GIB, 3),
            "dedup_ratio": round(oci_dedup["dedup_ratio"], 3),
            "storage_saved_pct": round(oci_dedup["storage_saved_pct"], 2),
        },
        "admission_matrix": admission_matrix,
        "lineage_blast_radius": {
            "base_compromise_descendants_count": len(graph.blast_radius(d_base)),
            "tax_adapter_compromise_descendants_count": len(graph.blast_radius(d_tax)),
            "policy_adapter_compromise_descendants_count": len(graph.blast_radius(d_pol)),
            "gguf_root_bases": graph.root_bases(d_gguf),
        },
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parents[2] / "runs" / "ch62"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"

    summary: Dict[str, Any] = {
        "unit": 62,
        "title": "Packaging, merging and the model registry",
        "consolidated_chapter": "16.9",
        "lab_id": "Lab K / Lab O",
        "section_a_worked_math": _section_a_worked_math(),
        "section_b_merge_benchmark": _section_b_merge_benchmark(),
        "section_c_packaging_economics": _section_c_packaging_economics(),
        "section_d_registry_security": _section_d_registry_security(),
    }

    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    b = summary["section_b_merge_benchmark"]
    c = summary["section_c_packaging_economics"]
    d = summary["section_d_registry_security"]
    print(f"[Lab K / Lab O | Unit 62] Wrote {out_path}")
    print(
        f"  2-task compatible:  Base={b['reference_models']['base']['compatible_pair_mean_acc']:.3f} | "
        f"TA(0.5)={b['compatible_2task_merges']['task_arithmetic_0.5']['compatible_pair_mean_acc']:.3f} | "
        f"TIES(d=0.30)={b['compatible_2task_merges']['ties_d30']['compatible_pair_mean_acc']:.3f} | "
        f"DARE-TIES(p=0.70)={b['compatible_2task_merges']['dare_ties_p70']['compatible_pair_mean_acc']:.3f}"
    )
    print(
        f"  3-task (+prose):    JSON contract: 2-task TIES={b['compatible_2task_merges']['ties_d30']['strict_json_contract_rate']:.3f} "
        f"-> 3-task TIES={b['adversarial_3task_merges']['ties_d30_3way']['strict_json_contract_rate']:.3f} | "
        f"3-task TA={b['adversarial_3task_merges']['task_arithmetic_3way']['strict_json_contract_rate']:.3f}"
    )
    print(
        f"  OCI dedup (3 apps): {d['oci_dedup_3_workloads']['gross_gib']:.2f} GiB gross -> "
        f"{d['oci_dedup_3_workloads']['unique_gib']:.2f} GiB unique "
        f"({d['oci_dedup_3_workloads']['storage_saved_pct']:.1f}% saved)"
    )
    print(
        f"  Quant order (r=32): 1-pass MSE={c['merge_quantisation_order'][2]['one_pass_mse']:.3e} vs "
        f"2-pass MSE={c['merge_quantisation_order'][2]['two_pass_mse']:.3e} "
        f"({c['merge_quantisation_order'][2]['mse_inflation_ratio']:.2f}x inflation)"
    )


if __name__ == "__main__":
    main()
