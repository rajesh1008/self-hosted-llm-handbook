"""Rigorous test suite for Unit 80 / Consolidated Chapter 20.3-20.4 (E5.13).

Covers:
  - Provider TCO arithmetic, reserved vs on-demand utilisation crossover, and policy gates
  - Manifest Portability Index (MPI) weights and exit timeline arithmetic
  - HCL structural & security-policy linter rules IAC-001..IAC-012 and comment handling
  - 5-layer OpenTofu DAG validation, cycle detection, reverse-edge rejection, blast radius
  - Configuration drift Poisson math, mTLS certificate rotation safety margins, readiness audit
  - Decimal GB vs binary GiB conversions, KV transfer, Ring AllReduce, storage contention,
    RAID-0 AFR math, VPC CIDR sizing, and end-to-end Lab N summary.json invariants
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from shlh.iaccluster import (
    ClusterDemand,
    FABRICS,
    PROVIDERS,
    STORAGE_TIERS,
    SecretsControlState,
    Severity,
    analyse_cert_rotation,
    audit_cluster_readiness,
    binary_gib_to_decimal_gb,
    calculate_provider_tco,
    compare_providers,
    decimal_gb_to_binary_gib,
    estimate_allreduce_step,
    estimate_kv_transfer,
    estimate_model_cold_start,
    gbps_to_gb_per_s,
    gbps_to_gib_per_s,
    lint_hcl_project,
    lint_hcl_source,
    plan_vpc_cidr,
    raid0_annual_failure_prob,
    simulate_configuration_drift,
    validate_layer_dag,
)
from shlh.iaccluster.providers import PORTABILITY_LAYER_WEIGHTS


CODE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Provider TCO, Policy Gates & Portability Tests
# ---------------------------------------------------------------------------

def test_portability_layer_weights_sum_to_one():
    assert math.isclose(sum(PORTABILITY_LAYER_WEIGHTS.values()), 1.0, abs_tol=1e-9)
    assert len(PROVIDERS) == 11


def test_aws_eks_tco_exact_arithmetic():
    demand = ClusterDemand(
        num_gpus=8,
        utilisation_hours_per_month=730.0,
        use_reserved_pricing=True,
        shared_storage_tb=20.0,
        monthly_egress_gb=5_000.0,
        monthly_inter_az_gb=15_000.0,
        fte_monthly_cost_usd=2_829.0,
    )
    tco = calculate_provider_tco(PROVIDERS["aws_eks"], demand)
    expected_compute = 8 * 4.65 * 730.0  # 27,156.0
    expected_storage = 20.0 * 145.0       # 2,900.0
    expected_egress = 5_000.0 * 0.09      # 450.0
    expected_inter_az = 15_000.0 * 0.02   # 300.0
    expected_ops = 0.45 * 2_829.0         # 1,273.05
    expected_total = expected_compute + 73.0 + expected_storage + expected_egress + expected_inter_az + expected_ops
    assert math.isclose(tco.compute_monthly_usd, expected_compute, abs_tol=0.01)
    assert math.isclose(tco.total_monthly_usd, expected_total, abs_tol=0.02)
    assert math.isclose(tco.total_36m_usd, expected_total * 36.0, abs_tol=0.5)
    assert tco.passes_policy_gates is True


def test_saffron_adr0002_eu_policy_gates_isolate_nebius():
    demand = ClusterDemand(
        num_gpus=8,
        require_eu_no_us_reach=True,
        max_exit_working_days=30,
    )
    rows = compare_providers(demand)
    passing = [r["provider_id"] for r in rows if r["tco"]["passes_policy_gates"]]
    assert passing == ["nebius_mk8s"]
    # Bare metal passes EU sovereignty but fails 30-day exit due to 45d hardware procurement lead
    talos_row = next(r for r in rows if r["provider_id"] == "bare_talos")
    assert "exit_days>30" in talos_row["tco"]["failed_gates"]
    assert "eu_sovereign_no_us_reach" not in talos_row["tco"]["failed_gates"]


def test_aldermoor_airgap_osi_gates_only_bare_metal():
    demand = ClusterDemand(
        num_gpus=8,
        shared_storage_tb=40.0,
        monthly_egress_gb=0.0,
        monthly_inter_az_gb=0.0,
        fte_monthly_cost_usd=9_500.0,
        require_eu_no_us_reach=True,
        require_air_gap=True,
        require_osi_only=True,
    )
    rows = compare_providers(demand)
    passing = [r["provider_id"] for r in rows if r["tco"]["passes_policy_gates"]]
    assert set(passing) == {"bare_talos", "bare_kubeadm", "bare_rke2", "bare_openshift"}
    # Talos Linux is lowest TCO due to lowest ops FTE (0.85) and zero enterprise licence
    assert passing[0] == "bare_talos"


def test_ondemand_beats_bare_metal_at_low_utilisation_and_flips_at_high():
    low_d = ClusterDemand(num_gpus=8, utilisation_hours_per_month=146.0, use_reserved_pricing=False)
    high_d = ClusterDemand(num_gpus=8, utilisation_hours_per_month=730.0, use_reserved_pricing=False)
    nebius_low = calculate_provider_tco(PROVIDERS["nebius_mk8s"], low_d)
    talos_low = calculate_provider_tco(PROVIDERS["bare_talos"], low_d)
    nebius_high = calculate_provider_tco(PROVIDERS["nebius_mk8s"], high_d)
    talos_high = calculate_provider_tco(PROVIDERS["bare_talos"], high_d)
    assert nebius_low.total_monthly_usd < talos_low.total_monthly_usd
    assert talos_high.total_monthly_usd < nebius_high.total_monthly_usd


def test_provider_validation_errors():
    with pytest.raises(ValueError):
        calculate_provider_tco(PROVIDERS["aws_eks"], ClusterDemand(num_gpus=0))
    with pytest.raises(ValueError):
        calculate_provider_tco(PROVIDERS["aws_eks"], ClusterDemand(num_gpus=8, utilisation_hours_per_month=900.0))
    with pytest.raises(KeyError):
        compare_providers(ClusterDemand(num_gpus=8), provider_ids=["nonexistent_cloud"])


# ---------------------------------------------------------------------------
# 2. HCL Structural & Security-Policy Linter + Layer DAG Tests
# ---------------------------------------------------------------------------

def test_hcl_linter_flags_local_state_and_unencrypted_s3():
    hcl_local = 'terraform { backend "local" {} }'
    f1 = lint_hcl_source(hcl_local)
    assert any(f.rule_id == "IAC-001" and f.severity == Severity.CRITICAL for f in f1)

    hcl_s3_no_enc_no_lock = '''
    terraform {
      required_version = "~> 1.9.0"
      backend "s3" {
        bucket = "my-state"
        key    = "k.tfstate"
      }
    }
    '''
    f2 = lint_hcl_source(hcl_s3_no_enc_no_lock)
    ids = {f.rule_id for f in f2}
    assert "IAC-001" in ids
    assert "IAC-002" in ids


def test_hcl_linter_catches_hardcoded_secrets_and_ignores_var_refs():
    bad = 'variable "x" {}\nlocals { api_key = "sk-liveSecretTokenValue9988776655" }'
    good = 'locals { api_key = var.injected_secret }'
    assert any(f.rule_id == "IAC-004" for f in lint_hcl_source(bad))
    assert not any(f.rule_id == "IAC-004" for f in lint_hcl_source(good))


def test_hcl_linter_catches_monolith_and_mutable_provisioner():
    monolith = '''
    resource "aws_vpc" "v" {}
    resource "aws_eks_cluster" "c" {
      vpc_config { endpoint_public_access = true }
    }
    resource "kubernetes_deployment" "d" {}
    resource "aws_launch_template" "lt" {
      image_id = "ami-gpu-latest"
      provisioner "remote-exec" { inline = ["echo hi"] }
    }
    '''
    findings = lint_hcl_source(monolith)
    ids = {f.rule_id for f in findings}
    assert {"IAC-005", "IAC-006", "IAC-007", "IAC-008", "IAC-010"}.issubset(ids)


def test_hcl_linter_ignores_commented_out_violations():
    commented = '''
    terraform {
      required_version = "~> 1.9.0"
      backend "s3" {
        bucket       = "ok"
        key          = "ok.tfstate"
        encrypt      = true
        use_lockfile = true
      }
    }
    # endpoint_public_access = true
    /*
    provisioner "remote-exec" { inline = ["whoami"] }
    map_public_ip_on_launch = true
    */
    '''
    findings = lint_hcl_source(commented)
    assert findings == []


def test_hcl_project_pass_fail_aggregation():
    report = lint_hcl_project({
        "a.tf": 'terraform { required_version = "~> 1.9.0"\n backend "s3" { encrypt = true\n use_lockfile = true } }',
        "b.tf": 'resource "aws_subnet" "s" { map_public_ip_on_launch = true }',
    })
    assert report["passed"] is False
    assert report["files_scanned"] == 2
    assert report["finding_counts"]["HIGH"] == 1


def test_layer_dag_canonical_and_broken_detection():
    good = validate_layer_dag({
        "L1_network": [],
        "L2_cluster": ["L1_network"],
        "L3_gpu_nodepools": ["L1_network", "L2_cluster"],
        "L4_platform_addons": ["L2_cluster", "L3_gpu_nodepools"],
        "L5_inference_workloads": ["L3_gpu_nodepools", "L4_platform_addons"],
    })
    assert good.valid is True
    assert good.ordered_layers == [
        "L1_network",
        "L2_cluster",
        "L3_gpu_nodepools",
        "L4_platform_addons",
        "L5_inference_workloads",
    ]
    assert good.blast_radius_by_layer["L1_network"] == 5
    assert good.blast_radius_by_layer["L5_inference_workloads"] == 1

    bad_reverse = validate_layer_dag({
        "L1_network": ["L3_gpu_nodepools"],
        "L2_cluster": ["L1_network"],
        "L3_gpu_nodepools": ["L2_cluster"],
    })
    assert bad_reverse.valid is False
    assert len(bad_reverse.cycles) >= 1
    assert ("L1_network", "L3_gpu_nodepools") in bad_reverse.reverse_edges


# ---------------------------------------------------------------------------
# 3. Configuration Drift, mTLS Cert Rotation & Readiness Audit Tests
# ---------------------------------------------------------------------------

def test_configuration_drift_poisson_closed_form():
    sim = simulate_configuration_drift(fleet_nodes=16, daily_manual_touch_rate=0.015, horizon_days=90)
    expected_p_clean = math.exp(-16 * 0.015 * 90)
    expected_drifted = 16 * (1.0 - math.exp(-0.015 * 90))
    assert math.isclose(sim.prob_zero_drift_fleet, expected_p_clean, abs_tol=1e-5)
    assert math.isclose(sim.expected_drifted_nodes, expected_drifted, abs_tol=1e-2)
    assert sim.mttr_speedup_ratio == round(38.0 / 4.5, 2)

    imm = simulate_configuration_drift(fleet_nodes=64, daily_manual_touch_rate=0.0, horizon_days=365)
    assert imm.prob_zero_drift_fleet == 1.0
    assert imm.expected_drifted_nodes == 0.0


def test_cert_rotation_safety_margin_and_outage_failure():
    # 72h TTL renewed at 2/3 leaves 24h window -> survives 4h outage with +20h margin
    ok = analyse_cert_rotation("cert-manager 72h", 72.0, 2.0 / 3.0, 4.0)
    assert ok.survives_outage is True
    assert math.isclose(ok.safety_margin_hours, 20.0, abs_tol=1e-3)

    # 1h SVID renewed at 50% leaves 0.5h window -> fails 4h outage by -3.5h
    fail = analyse_cert_rotation("SPIRE 1h", 1.0, 0.5, 4.0)
    assert fail.survives_outage is False
    assert math.isclose(fail.safety_margin_hours, -3.5, abs_tol=1e-3)

    with pytest.raises(ValueError):
        analyse_cert_rotation("bad", 24.0, 1.0, 1.0)


def test_cluster_readiness_audit_grades_and_blocking_controls():
    full = audit_cluster_readiness(
        "hardened",
        SecretsControlState(True, True, True, 1.0, True, True, True, True),
    )
    assert full.score_out_of_100 == 100
    assert full.grade == "PRODUCTION_READY"
    assert full.blocking_gaps == []

    # Missing strict_internal_mtls (10 pts) gives 90 pts but is a BLOCKING control -> BLOCKED
    no_mtls = audit_cluster_readiness(
        "no-mtls",
        SecretsControlState(True, True, True, 1.0, True, True, False, True),
    )
    assert no_mtls.score_out_of_100 == 90
    assert no_mtls.grade == "BLOCKED"
    assert "strict_internal_mtls" in no_mtls.blocking_gaps


# ---------------------------------------------------------------------------
# 4. Networking & Storage Sizing Tests
# ---------------------------------------------------------------------------

def test_unit_conversions_decimal_vs_binary():
    assert math.isclose(gbps_to_gb_per_s(400.0), 50.0, rel_tol=1e-9)
    assert math.isclose(gbps_to_gib_per_s(400.0), 50.0 * 1e9 / (1024 ** 3), rel_tol=1e-9)
    gib = decimal_gb_to_binary_gib(30.7)
    assert math.isclose(gib, 28.5916, abs_tol=1e-3)
    assert math.isclose(binary_gib_to_decimal_gb(gib), 30.7, rel_tol=1e-9)


def test_kv_transfer_rdma_dramatically_beats_tcp():
    tcp25 = estimate_kv_transfer(2.662, FABRICS["vpc_tcp_25g"])
    ib400 = estimate_kv_transfer(2.662, FABRICS["ib_ndr_400g"])
    assert tcp25.transfer_time_ms > 1000.0
    assert ib400.transfer_time_ms < 65.0
    assert tcp25.transfer_time_ms / ib400.transfer_time_ms > 20.0


def test_allreduce_ring_formula_exactness():
    res = estimate_allreduce_step(
        tensor_parallel_degree=8,
        batch_tokens=32,
        hidden_dim=8192,
        element_bytes=2,
        fabric=FABRICS["ib_ndr_400g"],
        layers_per_forward=80,
    )
    # M = 32 * 8192 * 2 = 524,288 B = 0.524288 MB
    # Ring factor = 2 * 7/8 = 1.75 -> 0.917504 MB per AllReduce
    # 160 collectives -> 146.80064 MB
    assert math.isclose(res["payload_mb_per_collective"], 0.5243, abs_tol=1e-4)
    assert math.isclose(res["ring_volume_mb_per_collective"], 0.9175, abs_tol=1e-4)
    assert math.isclose(res["total_ring_volume_mb"], 146.8006, abs_tol=1e-3)
    assert res["total_comm_ms"] < 15.0


def test_storage_cold_start_contention_and_raid0_afr():
    single_lustre = estimate_model_cold_start(69.6, STORAGE_TIERS["parallel_fs_lustre"], concurrent_pods=1)
    scale8_lustre = estimate_model_cold_start(69.6, STORAGE_TIERS["parallel_fs_lustre"], concurrent_pods=8)
    scale8_nvme = estimate_model_cold_start(69.6, STORAGE_TIERS["nvme_raid0_8x"], concurrent_pods=8)
    # 40 GB/s cluster pool / 8 pods = 5.0 GB/s per pod vs 12.0 GB/s single pod
    assert math.isclose(scale8_lustre.effective_per_pod_gb_s, 5.0, abs_tol=1e-3)
    assert scale8_lustre.weight_load_seconds > single_lustre.weight_load_seconds * 2.0
    # Local NVMe suffers zero cross-node contention
    assert math.isclose(scale8_nvme.effective_per_pod_gb_s, 28.0, abs_tol=1e-3)

    afr8 = raid0_annual_failure_prob(8, 0.008)
    assert math.isclose(afr8, 1.0 - (0.992 ** 8), abs_tol=1e-6)
    assert afr8 > 0.06


def test_vpc_cidr_exhaustion_vpc_cni_vs_overlay():
    vpc_cni = plan_vpc_cidr("vpc_routable", num_nodes=16, max_pods_per_node=30)
    overlay = plan_vpc_cidr("overlay", num_nodes=16, max_pods_per_node=30)
    assert vpc_cni.fits_slash_24 is False
    assert vpc_cni.recommended_vpc_prefix == 22
    assert overlay.fits_slash_24 is True
    assert overlay.total_vpc_routable_ips_required < 100


# ---------------------------------------------------------------------------
# 5. End-to-End Lab Runner CLI & Schema Invariant Tests
# ---------------------------------------------------------------------------

def test_lab_runner_cli_produces_deterministic_summary():
    runner = CODE_ROOT / "labs" / "ch80" / "run_ch80.py"
    summary_path = CODE_ROOT / "runs" / "ch80" / "summary.json"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(CODE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EXECUTED — PASS (Tier T0 CPU)" in proc.stdout
    assert summary_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["unit"] == 80
    assert data["expansion"] == "E5.13"
    assert data["lab_id"] == "Lab N"
    assert len(data["part_a_providers"]["saffron_base_8gpu"]) == 11
    assert data["part_b_iac_linter"]["insecure_monolith"]["passed"] is False
    assert data["part_b_iac_linter"]["insecure_monolith"]["total_findings"] >= 10
    assert data["part_b_iac_linter"]["hardened_layered"]["passed"] is True
    assert data["part_b_iac_linter"]["hardened_layered"]["total_findings"] == 0
    assert data["part_b_iac_linter"]["canonical_dag"]["valid"] is True
    assert data["part_b_iac_linter"]["broken_dag"]["valid"] is False
    assert data["part_c_security_drift"]["readiness_reports"]["saffron_v1_hardened"]["grade"] == "PRODUCTION_READY"
    assert data["part_c_security_drift"]["readiness_reports"]["saffron_v0_prototype"]["grade"] == "BLOCKED"
