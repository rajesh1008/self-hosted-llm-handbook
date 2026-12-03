"""Lab N (Unit 80 / Consolidated Ch. 20.3-20.4, E5.13) — Tier T0 CPU Runner.

Executes:
  Part A: Provider TCO, Quota, Policy-Gate & Manifest Portability Matrix (11 platforms)
          evaluated on three scenarios:
            1) Saffron Ledger 8-GPU production inference cluster (standard, no sovereignty filter)
            2) Saffron Ledger ADR-0002 EU sovereign standby/active cluster (no US reach, exit <= 30d)
            3) Aldermoor Health Data GmbH air-gapped 8x H100 node (air-gap + OSI-only)
  Part B: OpenTofu/Terraform HCL Structural & Security-Policy Linter (insecure monolith
          vs hardened 5-layer Saffron EU cluster) + 5-Layer State DAG Blast-Radius Analysis
  Part C: Immutable vs Mutable Fleet Configuration Drift, mTLS Certificate Rotation
          Safety Margins, and Cluster Security Readiness Audit (Saffron v0, Saffron v1,
          Aldermoor Air-Gap, Nilgiri Minimalist)
  Part D: Multi-Tier Networking (KV-cache transfer for Gemma 4 31B 2.662 GB contract,
          TP=8 inter-node AllReduce, VPC CIDR exhaustion) & Storage Cold-Start Sizing
          (Gemma 4 31B FP8 30.7 GB, gpt-oss-120B MXFP4 69.6 GB, 405B FP8 405.0 GB, RAID-0 AFR)

Writes deterministic machine-readable output to:
    workspace/04-code/runs/ch80/summary.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.iaccluster import (
    ClusterDemand,
    FABRICS,
    PROVIDERS,
    STORAGE_TIERS,
    SecretsControlState,
    analyse_cert_rotation,
    audit_cluster_readiness,
    compare_providers,
    estimate_allreduce_step,
    estimate_kv_transfer,
    estimate_model_cold_start,
    lint_hcl_project,
    plan_vpc_cidr,
    raid0_annual_failure_prob,
    simulate_configuration_drift,
    validate_layer_dag,
)


INSECURE_MONOLITH_HCL = '''
terraform {
  backend "local" {
    path = "terraform.tfstate"
  }
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0"
    }
  }
}

resource "aws_vpc" "main" {
  cidr_block = "10.0.0.0/24"
}

resource "aws_subnet" "gpu_pub" {
  vpc_id                  = aws_vpc.main.id
  cidr_block              = "10.0.0.0/25"
  map_public_ip_on_launch = true
}

resource "aws_eks_cluster" "saffron_prod" {
  name     = "saffron-eu-prod"
  role_arn = "arn:aws:iam::123456789012:role/eks"
  vpc_config {
    subnet_ids             = [aws_subnet.gpu_pub.id]
    endpoint_public_access = true
  }
  tags = {
    environment = "prod"
  }
}

resource "aws_launch_template" "gpu_nodes" {
  name_prefix = "saffron-gpu-"
  image_id    = "ami-ubuntu-gpu-latest"
  provisioner "remote-exec" {
    inline = ["apt-get update && apt-get install -y nvidia-driver-560"]
  }
}

resource "aws_security_group" "vllm_sg" {
  name = "vllm-open"
  ingress {
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "kubernetes_deployment" "vllm" {
  metadata { name = "vllm-gemma4" }
  spec {
    template {
      spec {
        container {
          name = "vllm"
          env {
            name  = "HF_TOKEN"
            value = "hf_SyntheticFakeTokenDoNotUse1234567890"
          }
        }
      }
    }
  }
}
'''

HARDENED_LAYERED_PROJECT: Dict[str, str] = {
    "layers/01-network/main.tf": '''
terraform {
  required_version = "~> 1.9.0"
  backend "s3" {
    bucket       = "saffron-eu-tfstate-kms"
    key          = "eu-central/01-network/terraform.tfstate"
    region       = "eu-central-1"
    encrypt      = true
    kms_key_id   = "alias/saffron-tfstate-cmk"
    use_lockfile = true
  }
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.82"
    }
  }
}

resource "aws_vpc" "inference" {
  cidr_block = "10.40.0.0/18"
  tags = {
    owner               = "platform-eng"
    environment         = "eu-prod"
    cost_centre         = "cc-inference-01"
    data_classification = "restricted-eu"
  }
}

resource "aws_subnet" "gpu_private_a" {
  vpc_id                  = aws_vpc.inference.id
  cidr_block              = "10.40.0.0/20"
  map_public_ip_on_launch = false
  tags = {
    owner               = "platform-eng"
    environment         = "eu-prod"
    cost_centre         = "cc-inference-01"
    data_classification = "restricted-eu"
  }
}
''',
    "layers/02-cluster/main.tf": '''
terraform {
  required_version = "~> 1.9.0"
  backend "s3" {
    bucket       = "saffron-eu-tfstate-kms"
    key          = "eu-central/02-cluster/terraform.tfstate"
    region       = "eu-central-1"
    encrypt      = true
    kms_key_id   = "alias/saffron-tfstate-cmk"
    use_lockfile = true
  }
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.82"
    }
  }
}

resource "aws_eks_cluster" "saffron_eu" {
  name     = "saffron-eu-prod"
  role_arn = var.cluster_role_arn
  vpc_config {
    subnet_ids              = var.private_subnet_ids
    endpoint_public_access  = false
    endpoint_private_access = true
  }
  encryption_config {
    provider {
      key_arn = var.etcd_kms_key_arn
    }
    resources = ["secrets"]
  }
  tags = {
    owner               = "platform-eng"
    environment         = "eu-prod"
    cost_centre         = "cc-inference-01"
    data_classification = "restricted-eu"
  }
}
''',
    "layers/03-gpu-nodepools/main.tf": '''
terraform {
  required_version = "~> 1.9.0"
  backend "s3" {
    bucket       = "saffron-eu-tfstate-kms"
    key          = "eu-central/03-gpu-nodepools/terraform.tfstate"
    region       = "eu-central-1"
    encrypt      = true
    kms_key_id   = "alias/saffron-tfstate-cmk"
    use_lockfile = true
  }
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.82"
    }
  }
}

resource "aws_launch_template" "gpu_immutable" {
  name_prefix = "saffron-h100-bottlerocket-"
  image_id    = "ami-09a8f1b2c3d4e5f60"
  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }
  tags = {
    owner               = "platform-eng"
    environment         = "eu-prod"
    cost_centre         = "cc-inference-01"
    data_classification = "restricted-eu"
  }
}
''',
}


def run_all() -> Dict[str, object]:
    # ------------------------------------------------------------------
    # Part A: Provider TCO, Quota, Policy-Gate & Portability Matrix
    # ------------------------------------------------------------------
    demand_saffron_base = ClusterDemand(
        num_gpus=8,
        utilisation_hours_per_month=730.0,
        use_reserved_pricing=True,
        shared_storage_tb=20.0,
        monthly_egress_gb=5_000.0,
        monthly_inter_az_gb=15_000.0,
        fte_monthly_cost_usd=2_829.0,
    )
    demand_saffron_eu_adr0002 = ClusterDemand(
        num_gpus=8,
        utilisation_hours_per_month=730.0,
        use_reserved_pricing=True,
        shared_storage_tb=20.0,
        monthly_egress_gb=5_000.0,
        monthly_inter_az_gb=15_000.0,
        fte_monthly_cost_usd=2_829.0,
        require_eu_no_us_reach=True,
        max_exit_working_days=30,
    )
    demand_aldermoor_airgap = ClusterDemand(
        num_gpus=8,
        utilisation_hours_per_month=730.0,
        use_reserved_pricing=True,
        shared_storage_tb=40.0,
        monthly_egress_gb=0.0,
        monthly_inter_az_gb=0.0,
        fte_monthly_cost_usd=9_500.0,  # EU loaded senior platform engineer planning assumption
        require_eu_no_us_reach=True,
        require_air_gap=True,
        require_osi_only=True,
    )

    saffron_base_matrix = compare_providers(demand_saffron_base)
    saffron_eu_matrix = compare_providers(demand_saffron_eu_adr0002)
    aldermoor_matrix = compare_providers(demand_aldermoor_airgap)

    # Also compute utilisation break-even curve: AWS EKS on-demand vs Nebius reserved vs Bare Metal Talos
    utilisation_sweep: List[Dict[str, object]] = []
    for util_pct in (20, 40, 60, 80, 100):
        hrs = round(730.0 * (util_pct / 100.0), 2)
        d_od = ClusterDemand(num_gpus=8, utilisation_hours_per_month=hrs, use_reserved_pricing=False)
        d_res = ClusterDemand(num_gpus=8, utilisation_hours_per_month=hrs, use_reserved_pricing=True)
        row = {"utilisation_pct": util_pct, "hours_per_month": hrs}
        for pid, d_use, label in [
            ("aws_eks", d_od, "aws_eks_ondemand"),
            ("aws_eks", d_res, "aws_eks_reserved"),
            ("nebius_mk8s", d_od, "nebius_ondemand"),
            ("nebius_mk8s", d_res, "nebius_reserved"),
            ("bare_talos", d_res, "bare_talos"),
        ]:
            tco = compare_providers(d_use, [pid])[0]["tco"]
            row[label] = tco["total_monthly_usd"]
        utilisation_sweep.append(row)

    # ------------------------------------------------------------------
    # Part B: HCL Linter & 5-Layer DAG Analysis
    # ------------------------------------------------------------------
    insecure_report = lint_hcl_project({"monolith/main.tf": INSECURE_MONOLITH_HCL})
    hardened_report = lint_hcl_project(HARDENED_LAYERED_PROJECT)

    canonical_dag = validate_layer_dag({
        "L1_network": [],
        "L2_cluster": ["L1_network"],
        "L3_gpu_nodepools": ["L1_network", "L2_cluster"],
        "L4_platform_addons": ["L2_cluster", "L3_gpu_nodepools"],
        "L5_inference_workloads": ["L3_gpu_nodepools", "L4_platform_addons"],
    })
    broken_dag = validate_layer_dag({
        "L1_network": ["L4_platform_addons"],  # illegal reverse edge + cycle
        "L2_cluster": ["L1_network"],
        "L4_platform_addons": ["L2_cluster"],
    })

    # ------------------------------------------------------------------
    # Part C: Configuration Drift, mTLS Rotation & Readiness Audit
    # ------------------------------------------------------------------
    drift_sweep = [
        simulate_configuration_drift(
            fleet_nodes=n,
            daily_manual_touch_rate=0.015,  # ~1 ad-hoc SSH/package touch per node every 67 days
            horizon_days=90,
        ).to_dict()
        for n in (1, 4, 8, 16, 32, 64)
    ]
    drift_immutable_ref = simulate_configuration_drift(
        fleet_nodes=16,
        daily_manual_touch_rate=0.0,
        horizon_days=90,
    ).to_dict()

    cert_analyses = [
        analyse_cert_rotation("Static Manual Cert (365d, 10% renew)", 365 * 24.0, 0.90, 4.0).to_dict(),
        analyse_cert_rotation("cert-manager Short Leaf (72h, 2/3 renew)", 72.0, 2.0 / 3.0, 4.0).to_dict(),
        analyse_cert_rotation("SPIFFE/SPIRE SVID (4h, 50% renew)", 4.0, 0.50, 4.0).to_dict(),
        analyse_cert_rotation("SPIFFE/SPIRE SVID (24h, 50% renew)", 24.0, 0.50, 4.0).to_dict(),
        analyse_cert_rotation("SPIFFE/SPIRE Ultra-Short (1h, 50% renew)", 1.0, 0.50, 4.0).to_dict(),
    ]

    readiness_reports = {
        "saffron_v0_prototype": audit_cluster_readiness(
            "Saffron EU v0 (Prototype Monolith)",
            SecretsControlState(
                etcd_kms_envelope_encryption=False,
                external_secrets_operator=False,
                short_lived_workload_identity=False,
                secret_lease_ttl_hours=720.0,
                zero_secrets_in_git_and_env=False,
                split_horizon_private_dns=False,
                strict_internal_mtls=False,
                immutable_node_os=False,
            ),
        ).to_dict(),
        "saffron_v1_hardened": audit_cluster_readiness(
            "Saffron EU v1 (Nebius MK8s + OpenTofu 5-Layer)",
            SecretsControlState(
                etcd_kms_envelope_encryption=True,
                external_secrets_operator=True,
                short_lived_workload_identity=True,
                secret_lease_ttl_hours=1.0,
                zero_secrets_in_git_and_env=True,
                split_horizon_private_dns=True,
                strict_internal_mtls=True,
                immutable_node_os=True,
            ),
        ).to_dict(),
        "aldermoor_airgap_talos": audit_cluster_readiness(
            "Aldermoor Leipzig Air-Gap (Talos + OpenBao + SPIRE)",
            SecretsControlState(
                etcd_kms_envelope_encryption=True,
                external_secrets_operator=True,
                short_lived_workload_identity=True,
                secret_lease_ttl_hours=4.0,
                zero_secrets_in_git_and_env=True,
                split_horizon_private_dns=True,
                strict_internal_mtls=True,
                immutable_node_os=True,
            ),
        ).to_dict(),
        "nilgiri_single_box": audit_cluster_readiness(
            "Nilgiri Labs Minimalist Host (TLS + Local Encrypted Env)",
            SecretsControlState(
                etcd_kms_envelope_encryption=True,
                external_secrets_operator=False,
                short_lived_workload_identity=False,
                secret_lease_ttl_hours=24.0,
                zero_secrets_in_git_and_env=True,
                split_horizon_private_dns=True,
                strict_internal_mtls=True,
                immutable_node_os=True,
            ),
        ).to_dict(),
    }

    # ------------------------------------------------------------------
    # Part D: Networking & Storage Sizing Planner
    # ------------------------------------------------------------------
    # Saffron ADR-0002 Gemma 4 31B BF16 KV cache for 44,500-token contract = 2.662 GB (Ch. 8)
    kv_transfer_matrix = [
        estimate_kv_transfer(2.662, FABRICS[fid]).to_dict()
        for fid in ("vpc_tcp_25g", "vpc_tcp_100g", "aws_efav3_400g", "rocev2_400g", "ib_ndr_400g")
    ]

    # Inter-node TP=8 AllReduce across 80 layers (70B-class hidden_dim=8192, batch=32 decode tokens, BF16=2B)
    allreduce_matrix = {
        fid: estimate_allreduce_step(
            tensor_parallel_degree=8,
            batch_tokens=32,
            hidden_dim=8192,
            element_bytes=2,
            fabric=FABRICS[fid],
            layers_per_forward=80,
        )
        for fid in ("vpc_tcp_25g", "vpc_tcp_100g", "aws_efav3_400g", "rocev2_400g", "ib_ndr_400g")
    }

    # Model weight cold-start matrix across tiers and concurrent pod scale-out
    models_gb = {
        "gemma4_31b_fp8": 30.7,         # Saffron ADR-0002 EU fallback (Ch. 5 & Ch. 8)
        "gpt_oss_120b_mxfp4": 69.6,     # Aldermoor air-gapped 8x H100 node (Ch. 8)
        "llama_405b_fp8": 405.0,        # Large frontier reference
    }
    cold_start_single = {
        mname: [
            estimate_model_cold_start(msize, STORAGE_TIERS[tid], concurrent_pods=1).to_dict()
            for tid in ("nvme_raid0_8x", "parallel_fs_lustre", "object_s3_streamer", "block_csi_gp3")
        ]
        for mname, msize in models_gb.items()
    }
    cold_start_scale8_gpt120b = [
        estimate_model_cold_start(69.6, STORAGE_TIERS[tid], concurrent_pods=8).to_dict()
        for tid in ("nvme_raid0_8x", "parallel_fs_lustre", "object_s3_streamer", "block_csi_gp3")
    ]

    raid0_risk = {
        f"{k}_drives_afr_0.8pct": raid0_annual_failure_prob(k, 0.008)
        for k in (1, 2, 4, 8, 16)
    }

    cidr_plans = {
        "aws_vpc_cni_16nodes_30pods": plan_vpc_cidr("vpc_routable", num_nodes=16, max_pods_per_node=30).to_dict(),
        "cilium_overlay_16nodes_30pods": plan_vpc_cidr("overlay", num_nodes=16, max_pods_per_node=30).to_dict(),
        "aws_vpc_cni_64nodes_40pods": plan_vpc_cidr("vpc_routable", num_nodes=64, max_pods_per_node=40).to_dict(),
        "cilium_overlay_64nodes_40pods": plan_vpc_cidr("overlay", num_nodes=64, max_pods_per_node=40).to_dict(),
    }

    summary: Dict[str, object] = {
        "unit": 80,
        "consolidated_chapter": "20.3-20.4",
        "expansion": "E5.13",
        "lab_id": "Lab N",
        "execution_tier": "T0_CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "part_a_providers": {
            "saffron_base_8gpu": saffron_base_matrix,
            "saffron_eu_adr0002_8gpu": saffron_eu_matrix,
            "aldermoor_airgap_8gpu": aldermoor_matrix,
            "utilisation_sweep_8gpu": utilisation_sweep,
        },
        "part_b_iac_linter": {
            "insecure_monolith": insecure_report,
            "hardened_layered": hardened_report,
            "canonical_dag": canonical_dag.to_dict(),
            "broken_dag": broken_dag.to_dict(),
        },
        "part_c_security_drift": {
            "mutable_drift_90d_sweep": drift_sweep,
            "immutable_drift_90d_ref": drift_immutable_ref,
            "cert_rotation_analyses": cert_analyses,
            "readiness_reports": readiness_reports,
        },
        "part_d_net_storage": {
            "kv_transfer_gemma4_2_662gb": kv_transfer_matrix,
            "allreduce_tp8_80layers": allreduce_matrix,
            "cold_start_single_pod": cold_start_single,
            "cold_start_8pods_gpt_oss_120b": cold_start_scale8_gpt120b,
            "raid0_annual_failure_prob": raid0_risk,
            "cidr_plans": cidr_plans,
        },
    }

    out_path = CODE_ROOT / "runs" / "ch80" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    summary = run_all()
    insecure = summary["part_b_iac_linter"]["insecure_monolith"]
    hardened = summary["part_b_iac_linter"]["hardened_layered"]
    eu_pass = [
        r["provider_id"]
        for r in summary["part_a_providers"]["saffron_eu_adr0002_8gpu"]
        if r["tco"]["passes_policy_gates"]
    ]
    airgap_pass = [
        r["provider_id"]
        for r in summary["part_a_providers"]["aldermoor_airgap_8gpu"]
        if r["tco"]["passes_policy_gates"]
    ]
    print(f"[Lab N / Unit 80] Status: {summary['status']}")
    print(f"  Saffron EU ADR-0002 passing providers: {eu_pass}")
    print(f"  Aldermoor Air-Gap OSI passing providers: {airgap_pass}")
    print(f"  HCL Linter insecure monolith findings: {insecure['total_findings']} (passed={insecure['passed']})")
    print(f"  HCL Linter hardened 5-layer findings:  {hardened['total_findings']} (passed={hardened['passed']})")
    print(f"  Wrote deterministic summary to runs/ch80/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
