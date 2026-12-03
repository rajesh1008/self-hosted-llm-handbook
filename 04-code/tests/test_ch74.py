"""Rigorous pytest suite for Unit 74: Model weights logistics and cold starts.

Covers:
  - Decimal GB vs binary GiB and Gbps vs GB/s unit conversions and boundary guards
  - Six-term cold-start latency equation exactness and dominant-term transitions (8B..671B MoE)
  - Saffron Ledger 70B FP8 transformation (310.0 s -> 38.0 s) at K=1 and K=8
  - Concurrent-boot contention physics across all six strategies (shared 1/K collapse vs NVMe invariance vs P2P swarm)
  - Storage & egress TCO accounting, INR conversion, and Pareto frontier invariants
  - Air-gapped Merkle/SHA-256 verification, 1-bit tamper detection, shadow-file detection,
    OSI-only licence gate, HF_HUB_OFFLINE/egress enforcement, and physical transfer windows
  - End-to-end CLI runner execution and summary.json schema verification
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shlh.weightlog import (
    ArtefactEntry,
    ClusterStorageProfile,
    DEFAULT_COST_MODELS,
    INR_PER_USD_SAFFRON,
    MODEL_CATALOGUE,
    REQUIRED_OFFLINE_ENV,
    STRATEGY_CATALOGUE,
    build_signed_mirror_manifest,
    compare_all_strategies_tco,
    compute_effective_bandwidth,
    compute_merkle_root,
    compute_strategy_tco,
    estimate_airgap_transfer_window,
    evaluate_scale_dominant_terms,
    gb_s_to_gib_s,
    gb_to_gib,
    gbps_to_gbps_bytes,
    gib_to_gb,
    simulate_cold_start,
    simulate_saffron_70b_transformation,
    sweep_concurrent_boot_storm,
    verify_bundle_before_mount,
)


CODE_ROOT = Path(__file__).resolve().parents[1]
LAB_SCRIPT = CODE_ROOT / "labs" / "ch74" / "run_ch74.py"
SUMMARY_PATH = CODE_ROOT / "runs" / "ch74" / "summary.json"


# --- 1. Unit conversions & boundary validation ---


def test_decimal_gb_vs_binary_gib_conversions() -> None:
    # 72.0 decimal GB = 72e9 / 2^30 = 67.055225 GiB
    assert math.isclose(gb_to_gib(72.0), 67.05522537231445, rel_tol=1e-9)
    assert math.isclose(gib_to_gb(gb_to_gib(72.0)), 72.0, rel_tol=1e-12)
    assert math.isclose(gb_to_gib(1.073741824), 1.0, rel_tol=1e-9)


def test_network_gbps_to_bytes_and_gib_s() -> None:
    assert math.isclose(gbps_to_gbps_bytes(10.0), 1.25, rel_tol=1e-12)
    assert math.isclose(gbps_to_gbps_bytes(25.0), 3.125, rel_tol=1e-12)
    assert math.isclose(gbps_to_gbps_bytes(100.0), 12.5, rel_tol=1e-12)
    assert math.isclose(gb_s_to_gib_s(6.0), 6.0e9 / (1024**3), rel_tol=1e-9)


def test_unit_conversion_negative_raises() -> None:
    with pytest.raises(ValueError):
        gb_to_gib(-1.0)
    with pytest.raises(ValueError):
        gib_to_gb(-0.5)
    with pytest.raises(ValueError):
        gbps_to_gbps_bytes(-10.0)
    with pytest.raises(ValueError):
        gb_s_to_gib_s(-2.0)


# --- 2. Six-term cold-start equation & Saffron 70B calibration ---


def test_six_term_sum_identity_across_all_models_and_strategies() -> None:
    for model in MODEL_CATALOGUE.values():
        for strat in STRATEGY_CATALOGUE.values():
            res = simulate_cold_start(model, strat, concurrent_pods=4, node_prov_s=30.0)
            summed = (
                res.t_node_prov_s
                + res.t_img_pull_s
                + res.t_weight_fetch_s
                + res.t_deserialize_s
                + res.t_kv_alloc_s
                + res.t_cuda_graph_s
            )
            assert math.isclose(res.t_cold_s, summed, abs_tol=0.005)
            assert 0.0 < res.dominant_share_pct <= 100.0


def test_saffron_70b_transformation_exact_numbers() -> None:
    saffron = simulate_saffron_70b_transformation()
    b1 = saffron["baseline_k1"]
    o1 = saffron["optimised_k1"]

    assert math.isclose(b1["t_cold_s"], 310.0, abs_tol=0.01)
    assert math.isclose(b1["t_img_pull_s"], 24.0, abs_tol=0.01)
    assert math.isclose(b1["t_weight_fetch_s"], 240.0, abs_tol=0.01)
    assert math.isclose(b1["t_deserialize_s"], 28.0, abs_tol=0.01)
    assert math.isclose(b1["t_kv_alloc_s"], 3.0, abs_tol=0.01)
    assert math.isclose(b1["t_cuda_graph_s"], 15.0, abs_tol=0.01)
    assert b1["dominant_term"] == "t_weight_fetch_s"
    assert b1["meets_autoscale_sla"] is False

    assert math.isclose(o1["t_cold_s"], 38.0, abs_tol=0.01)
    assert math.isclose(o1["t_weight_fetch_s"], 12.0, abs_tol=0.01)
    assert math.isclose(o1["t_deserialize_s"], 8.0, abs_tol=0.01)
    assert o1["dominant_term"] == "t_cuda_graph_s"
    assert o1["meets_autoscale_sla"] is True
    assert math.isclose(saffron["speedup_k1"], 8.16, abs_tol=0.01)
    assert math.isclose(saffron["reduction_pct_k1"], 87.74, abs_tol=0.02)

    # Under K=8 storm, naive explodes to 583.6 s while optimised stays 38.0 s
    assert saffron["baseline_k8"]["t_cold_s"] > 580.0
    assert math.isclose(saffron["optimised_k8"]["t_cold_s"], 38.0, abs_tol=0.01)


def test_scale_shift_dominant_term_progression() -> None:
    rows = {r.model_id: r for r in evaluate_scale_dominant_terms("object_stream", concurrent_pods=1, node_prov_s=0.0)}
    # Small & mid models (8B, 31B) are CUDA-graph dominated once streaming is fast
    assert rows["llama3_8b_fp8"].dominant_term == "t_cuda_graph_s"
    assert rows["gemma4_31b_fp8"].dominant_term == "t_cuda_graph_s"
    # Large & frontier MoE models (70B on 4.8 GB/s, 405B, 671B MoE) are weight-fetch dominated
    assert rows["llama3_70b_fp8"].dominant_term == "t_weight_fetch_s"
    assert rows["llama3_405b_fp8"].dominant_term == "t_weight_fetch_s"
    assert rows["moe_671b_fp8"].dominant_term == "t_weight_fetch_s"
    assert rows["moe_671b_fp8"].dominant_share_pct > 70.0


def test_cold_node_provisioning_dominates_small_to_70b_but_not_405b() -> None:
    rows = {r.model_id: r for r in evaluate_scale_dominant_terms("object_stream", concurrent_pods=1, node_prov_s=75.0)}
    assert rows["llama3_8b_fp8"].dominant_term == "t_node_prov_s"
    assert rows["gemma4_31b_fp8"].dominant_term == "t_node_prov_s"
    assert rows["llama3_70b_fp8"].dominant_term == "t_node_prov_s"
    assert rows["llama3_405b_fp8"].dominant_term == "t_weight_fetch_s"
    assert rows["moe_671b_fp8"].dominant_term == "t_weight_fetch_s"


# --- 3. Concurrent-boot contention physics across 6 strategies ---


def test_shared_rwx_collapses_under_concurrent_boot_storm() -> None:
    m70 = MODEL_CATALOGUE["llama3_70b_fp8"]
    nfs = STRATEGY_CATALOGUE["shared_rwx_cloud"]
    r1 = simulate_cold_start(m70, nfs, concurrent_pods=1)
    r8 = simulate_cold_start(m70, nfs, concurrent_pods=8)
    r16 = simulate_cold_start(m70, nfs, concurrent_pods=16)

    assert math.isclose(r1.effective_fetch_bw_gb_s, 2.5, abs_tol=1e-3)
    assert math.isclose(r8.effective_fetch_bw_gb_s, 1.0, abs_tol=1e-3)   # 8 GB/s / 8 = 1 GB/s
    assert math.isclose(r16.effective_fetch_bw_gb_s, 0.5, abs_tol=1e-3)  # 8 GB/s / 16 = 0.5 GB/s
    assert r16.t_cold_s > r8.t_cold_s > r1.t_cold_s


def test_lustre_beats_object_stream_at_k1_but_loses_at_k8() -> None:
    m70 = MODEL_CATALOGUE["llama3_70b_fp8"]
    lustre_1 = simulate_cold_start(m70, STRATEGY_CATALOGUE["shared_rwx_parallel"], concurrent_pods=1)
    obj_1 = simulate_cold_start(m70, STRATEGY_CATALOGUE["object_stream"], concurrent_pods=1)
    lustre_8 = simulate_cold_start(m70, STRATEGY_CATALOGUE["shared_rwx_parallel"], concurrent_pods=8)
    obj_8 = simulate_cold_start(m70, STRATEGY_CATALOGUE["object_stream"], concurrent_pods=8)

    assert lustre_1.t_cold_s < obj_1.t_cold_s
    assert lustre_8.t_cold_s > obj_8.t_cold_s
    assert lustre_8.meets_autoscale_sla is False
    assert obj_8.meets_autoscale_sla is True


def test_local_nvme_is_invariant_to_concurrency_and_p2p_scales_logarithmically() -> None:
    m70 = MODEL_CATALOGUE["llama3_70b_fp8"]
    nvme_1 = simulate_cold_start(m70, STRATEGY_CATALOGUE["nvme_daemonset"], concurrent_pods=1)
    nvme_16 = simulate_cold_start(m70, STRATEGY_CATALOGUE["nvme_daemonset"], concurrent_pods=16)
    assert math.isclose(nvme_1.t_cold_s, nvme_16.t_cold_s, abs_tol=1e-6)

    p2p_1 = simulate_cold_start(m70, STRATEGY_CATALOGUE["p2p_cluster_cache"], concurrent_pods=1)
    p2p_16 = simulate_cold_start(m70, STRATEGY_CATALOGUE["p2p_cluster_cache"], concurrent_pods=16)
    # P2P degrades by < 10% across a 16x concurrency jump (unlike NFS which degrades > 3x)
    assert (p2p_16.t_cold_s - p2p_1.t_cold_s) < 5.0


def test_baked_oci_is_worst_antipattern_at_70b_and_671b() -> None:
    for mid in ("llama3_70b_fp8", "moe_671b_fp8"):
        sweep = sweep_concurrent_boot_storm(
            model_id=mid,
            strategy_ids=[
                "baked_oci",
                "nvme_daemonset",
                "shared_rwx_cloud",
                "shared_rwx_parallel",
                "object_stream",
                "oci_model_artefact",
                "p2p_cluster_cache",
            ],
            concurrency_levels=[8],
        )
        worst = max(sweep, key=lambda x: x.t_cold_s)
        assert worst.strategy_id == "baked_oci"


def test_invalid_simulation_inputs_raise() -> None:
    m70 = MODEL_CATALOGUE["llama3_70b_fp8"]
    s = STRATEGY_CATALOGUE["object_stream"]
    with pytest.raises(ValueError):
        simulate_cold_start(m70, s, concurrent_pods=0)
    with pytest.raises(ValueError):
        simulate_cold_start(m70, s, concurrent_pods=1, node_prov_s=-5.0)
    with pytest.raises(ValueError):
        compute_effective_bandwidth(s, concurrent_pods=1, weight_gb=0.0)


# --- 4. Storage TCO & Pareto frontier ---


def test_storage_tco_accounting_and_pareto_frontier() -> None:
    profile = ClusterStorageProfile(
        cluster_name="Saffron 8-node",
        num_gpu_nodes=8,
        num_active_models=4,
        avg_model_weight_gb=72.0,
        monthly_cold_starts=600,
        monthly_model_releases=6,
        concurrent_boot_peak=8,
    )
    results = compare_all_strategies_tco(profile, model_id="llama3_70b_fp8")
    by_id = {r.strategy_id: r for r in results}

    # Check exact INR conversion and additive components
    for r in results:
        comp_sum = (
            r.storage_capacity_usd
            + r.throughput_provision_usd
            + r.transfer_egress_usd
            + r.control_plane_usd
            + r.ops_labour_usd
        )
        assert math.isclose(r.total_monthly_usd, comp_sum, abs_tol=0.05)
        assert math.isclose(r.total_monthly_inr, r.total_monthly_usd * INR_PER_USD_SAFFRON, abs_tol=2.0)

    # Baked OCI replicates storage across every node (8 + 2 = 10x base corpus = 2,880 GB)
    assert math.isclose(by_id["baked_oci"].total_stored_gb, 2880.0, abs_tol=0.01)
    assert math.isclose(by_id["object_stream"].total_stored_gb, 576.0, abs_tol=0.01)

    # Pareto frontier contains Local NVMe and Object Direct Stream; Lustre & Baked OCI are dominated
    pareto_ids = {r.strategy_id for r in results if r.is_pareto_optimal}
    assert pareto_ids == {"nvme_daemonset", "object_stream"}
    assert by_id["shared_rwx_parallel"].total_monthly_usd > 20.0 * by_id["object_stream"].total_monthly_usd


def test_storage_tco_invalid_profile_raises() -> None:
    bad = ClusterStorageProfile("bad", 0, 4, 72.0, 100, 2, 4)
    with pytest.raises(ValueError):
        compute_strategy_tco(bad, DEFAULT_COST_MODELS["object_stream"])


# --- 5. Air-gapped mirror & verified provenance ---


def _make_bundle(tmp_path: Path, licence_text: str = "Apache License 2.0\n") -> Path:
    d = tmp_path / "bundle"
    d.mkdir(parents=True, exist_ok=True)
    (d / "model-00001-of-00002.safetensors").write_bytes(b"SHARD-ONE-DATA-" * 512)
    (d / "model-00002-of-00002.safetensors").write_bytes(b"SHARD-TWO-DATA-" * 512)
    (d / "config.json").write_text('{"hidden_size": 4096}', encoding="utf-8")
    (d / "tokenizer.json").write_text('{"type": "BPE"}', encoding="utf-8")
    (d / "tokenizer_config.json").write_text('{"eos_token": "</s>"}', encoding="utf-8")
    (d / "generation_config.json").write_text('{"do_sample": false}', encoding="utf-8")
    (d / "LICENSE").write_text(licence_text, encoding="utf-8")
    return d


def test_merkle_root_deterministic_and_order_independent() -> None:
    e1 = ArtefactEntry("a.bin", 10, "aa" * 32, "weight_shard")
    e2 = ArtefactEntry("b.bin", 20, "bb" * 32, "weight_shard")
    e3 = ArtefactEntry("c.json", 5, "cc" * 32, "config")
    r_abc = compute_merkle_root([e1, e2, e3])
    r_cba = compute_merkle_root([e3, e1, e2])
    assert r_abc == r_cba
    assert len(r_abc) == 64
    with pytest.raises(ValueError):
        compute_merkle_root([])


def test_airgap_clean_bundle_allows_mount(tmp_path: Path) -> None:
    bdir = _make_bundle(tmp_path)
    secret = b"test-signing-key-2026"
    manifest = build_signed_mirror_manifest(
        bdir, "B-001", "gpt-oss-120b", "Apache-2.0", "abc123", secret
    )
    report = verify_bundle_before_mount(
        bundle_dir=bdir,
        manifest=manifest,
        trusted_signing_secret=secret,
        runtime_env=dict(REQUIRED_OFFLINE_ENV),
        model_mount_arg="/mnt/models/gpt-oss-120b",
        egress_allowed_hosts=["minio.internal.local"],
        require_osi_licence=True,
    )
    assert report.verdict == "ALLOW_MOUNT"
    assert report.violations == ()
    assert report.verified_files == 7


def test_airgap_single_bit_flip_denied(tmp_path: Path) -> None:
    bdir = _make_bundle(tmp_path)
    secret = b"test-signing-key-2026"
    manifest = build_signed_mirror_manifest(
        bdir, "B-002", "gpt-oss-120b", "Apache-2.0", "abc123", secret
    )
    shard = bdir / "model-00002-of-00002.safetensors"
    buf = bytearray(shard.read_bytes())
    buf[100] ^= 0x80
    shard.write_bytes(bytes(buf))

    report = verify_bundle_before_mount(
        bdir, manifest, secret, dict(REQUIRED_OFFLINE_ENV), "/mnt/models/x"
    )
    assert report.verdict == "DENY_MOUNT"
    assert report.all_files_verified is False
    assert report.merkle_root_valid is False
    assert any("HASH_MISMATCH" in v for v in report.violations)


def test_airgap_shadow_file_injection_denied(tmp_path: Path) -> None:
    bdir = _make_bundle(tmp_path)
    secret = b"test-signing-key-2026"
    manifest = build_signed_mirror_manifest(
        bdir, "B-003", "gpt-oss-120b", "Apache-2.0", "abc123", secret
    )
    (bdir / "malicious_hook.py").write_text("import os", encoding="utf-8")

    report = verify_bundle_before_mount(
        bdir, manifest, secret, dict(REQUIRED_OFFLINE_ENV), "/mnt/models/x"
    )
    assert report.verdict == "DENY_MOUNT"
    assert report.no_shadow_files is False
    assert any("SHADOW_FILES_DETECTED" in v for v in report.violations)


def test_airgap_non_osi_licence_denied(tmp_path: Path) -> None:
    bdir = _make_bundle(tmp_path, licence_text="Custom Proprietary Terms")
    secret = b"test-signing-key-2026"
    manifest = build_signed_mirror_manifest(
        bdir, "B-004", "mistral-large-4", "Mistral-Research-1.0", "def456", secret
    )
    report = verify_bundle_before_mount(
        bdir, manifest, secret, dict(REQUIRED_OFFLINE_ENV), "/mnt/models/m", require_osi_licence=True
    )
    assert report.verdict == "DENY_MOUNT"
    assert report.osi_licence_valid is False
    assert any("NON_OSI_LICENCE_REJECTED" in v for v in report.violations)


def test_airgap_missing_offline_env_and_hub_egress_denied(tmp_path: Path) -> None:
    bdir = _make_bundle(tmp_path)
    secret = b"test-signing-key-2026"
    manifest = build_signed_mirror_manifest(
        bdir, "B-005", "gpt-oss-120b", "MIT", "abc123", secret
    )
    bad_env = dict(REQUIRED_OFFLINE_ENV)
    del bad_env["HF_HUB_OFFLINE"]

    report = verify_bundle_before_mount(
        bundle_dir=bdir,
        manifest=manifest,
        trusted_signing_secret=secret,
        runtime_env=bad_env,
        model_mount_arg="meta-llama/Llama-3.3-70B-Instruct",
        egress_allowed_hosts=["huggingface.co"],
    )
    assert report.verdict == "DENY_MOUNT"
    assert report.offline_env_valid is False
    assert report.zero_outbound_hub_valid is False
    assert any("OFFLINE_ENV_MISSING_OR_WRONG" in v for v in report.violations)
    assert any("NON_LOCAL_MODEL_REF" in v for v in report.violations)
    assert any("FORBIDDEN_EGRESS_HOST" in v for v in report.violations)


def test_airgap_missing_required_metadata_file_denied(tmp_path: Path) -> None:
    bdir = _make_bundle(tmp_path)
    (bdir / "LICENSE").unlink()
    secret = b"test-signing-key-2026"
    manifest = build_signed_mirror_manifest(
        bdir, "B-006", "gpt-oss-120b", "Apache-2.0", "abc123", secret
    )
    report = verify_bundle_before_mount(
        bdir, manifest, secret, dict(REQUIRED_OFFLINE_ENV), "/mnt/models/x"
    )
    assert report.verdict == "DENY_MOUNT"
    assert report.required_metadata_present is False
    assert any("REQUIRED_METADATA_MISSING" in v for v in report.violations)


def test_airgap_transfer_window_calculations() -> None:
    diode = estimate_airgap_transfer_window(69.6, 12.0, 0.25, "optical_diode_10g")
    sled = estimate_airgap_transfer_window(69.6, 12.0, 0.25, "nvme_shuttle_sled")
    assert math.isclose(diode["total_bundle_gb"], 81.85, abs_tol=1e-3)
    assert math.isclose(diode["effective_transfer_gb_s"], 1.0625, abs_tol=1e-4)
    assert diode["total_window_s"] < sled["total_window_s"]
    with pytest.raises(ValueError):
        estimate_airgap_transfer_window(69.6, transfer_medium="carrier_pigeon")


# --- 6. End-to-end Lab CLI execution & summary.json schema invariants ---


def test_lab_runner_cli_executes_and_matches_schema() -> None:
    proc = subprocess.run(
        [sys.executable, str(LAB_SCRIPT)],
        cwd=str(CODE_ROOT),
        env={"PYTHONPATH": str(CODE_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lab runner failed: {proc.stderr}"
    assert "310.0 s -> 38.0 s" in proc.stdout
    assert SUMMARY_PATH.is_file()

    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert data["unit"] == 74
    assert data["consolidated_chapter"] == "20.1-20.2"
    for key in (
        "section_a_decomposition",
        "section_b_contention",
        "section_c_tco",
        "section_d_airgap",
        "section_e_worked_problems",
    ):
        assert key in data

    # Verify all 6 air-gap scenarios match expected verdicts
    s = data["section_d_airgap"]["scenarios"]
    assert s["1_clean_apache2_bundle"]["verdict"] == "ALLOW_MOUNT"
    for bad_key in (
        "2_single_bit_shard_tamper",
        "3_shadow_file_injection",
        "4_non_osi_licence_blocked",
        "5_offline_env_and_hub_egress_leak",
        "6_untrusted_signature",
    ):
        assert s[bad_key]["verdict"] == "DENY_MOUNT"
