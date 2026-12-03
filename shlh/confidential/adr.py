"""Aldermoor Health Data GmbH E5.14 Confidential Computing ADR Builder & TEE Limits Register.

Provides structured architectural decision generation for regulated self-hosted LLM
deployments, pairing honest TEE threat-boundary assessments (availability DoS,
microarchitectural side channels, firmware TCB bugs, rollback attacks) with concrete
organisation-specific ADRs for Aldermoor Health Data GmbH, Saffron Ledger Services,
and Nilgiri Labs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class TEELimitItem:
    """An explicit threat class that hardware TEEs do NOT eliminate on their own."""

    threat_id: str
    category: str
    cannot_prevent: str
    operational_mitigation: str
    residual_risk_level: str  # "LOW" | "MEDIUM" | "HIGH"


TEE_LIMITS_REGISTER: List[TEELimitItem] = [
    TEELimitItem(
        threat_id="TEE-LIM-01",
        category="Availability & Denial of Service",
        cannot_prevent=(
            "A malicious or compromised host hypervisor can always terminate, freeze, starve "
            "CPU/GPU scheduling, drop network packets, or deny memory pages to a Confidential VM."
        ),
        operational_mitigation=(
            "Multi-zone failover with independent infrastructure operators, SLA monitoring, "
            "and pre-qualified standby capacity (e.g., Saffron ADR-0002 4-day standby)."
        ),
        residual_risk_level="MEDIUM",
    ),
    TEELimitItem(
        threat_id="TEE-LIM-02",
        category="Microarchitectural & Timing Side Channels",
        cannot_prevent=(
            "Co-resident tenants or a privileged host can observe L1/L2/LLC cache contention, "
            "TLB/page-fault access patterns, encrypted ciphertext length, and inter-token "
            "timing streams (potentially leaking token lengths or language structure)."
        ),
        operational_mitigation=(
            "Disable SMT/hyperthreading on CVM hosts, dedicate full physical GPUs (no MIG "
            "multi-tenant sharing across trust boundaries), pad TLS response chunks to fixed "
            "buckets, and enforce constant-rate token pacing where required."
        ),
        residual_risk_level="MEDIUM",
    ),
    TEELimitItem(
        threat_id="TEE-LIM-03",
        category="Firmware & Hardware TCB Bugs",
        cannot_prevent=(
            "Bugs in the Intel TDX module, AMD SEV-SNP PSP firmware, or NVIDIA GPU GSP/VBIOS "
            "firmware sit inside the Trusted Computing Base and can break isolation until patched."
        ),
        operational_mitigation=(
            "Enforce minimum TCB SVN floors in KMS key-release policies, subscribe to silicon "
            "security advisories, and maintain automated 24-hour emergency KEK/DEK rotation and "
            "RIM bump runbooks."
        ),
        residual_risk_level="MEDIUM",
    ),
    TEELimitItem(
        threat_id="TEE-LIM-04",
        category="State Rollback & Replay Attacks",
        cannot_prevent=(
            "A hostile storage layer can present an older valid encrypted snapshot of a LoRA "
            "adapter, audit log, or policy database unless anchored to external monotonic state."
        ),
        operational_mitigation=(
            "Pin immutable SHA-384 artefact digests in KMS AAD and signed RIMs; use single-use "
            "KMS challenge nonces and external append-only Merkle log anchoring."
        ),
        residual_risk_level="LOW",
    ),
]


@dataclass(frozen=True)
class ConfidentialComputingADR:
    """Structured Architectural Decision Record for Confidential Computing & Artefact Protection."""

    adr_id: str
    organisation: str
    date_iso: str
    status: str
    workload: str
    decision_summary: str
    selected_tier: str
    hardware_baseline: str
    at_rest_controls: List[str]
    in_transit_controls: List[str]
    in_use_controls: List[str]
    key_release_gate: str
    accepted_overhead_budget_pct: float
    projected_e2e_overhead_pct: float
    projected_tco_uplift_pct: float
    explicit_non_goals: List[str]
    revisit_triggers: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "adr_id": self.adr_id,
            "organisation": self.organisation,
            "date_iso": self.date_iso,
            "status": self.status,
            "workload": self.workload,
            "decision_summary": self.decision_summary,
            "selected_tier": self.selected_tier,
            "hardware_baseline": self.hardware_baseline,
            "at_rest_controls": self.at_rest_controls,
            "in_transit_controls": self.in_transit_controls,
            "in_use_controls": self.in_use_controls,
            "key_release_gate": self.key_release_gate,
            "accepted_overhead_budget_pct": self.accepted_overhead_budget_pct,
            "projected_e2e_overhead_pct": self.projected_e2e_overhead_pct,
            "projected_tco_uplift_pct": self.projected_tco_uplift_pct,
            "explicit_non_goals": self.explicit_non_goals,
            "revisit_triggers": self.revisit_triggers,
        }


def build_aldermoor_e514_adr(
    projected_e2e_overhead_pct: float,
    projected_tco_uplift_pct: float,
) -> ConfidentialComputingADR:
    """Build Aldermoor Health Data GmbH's ADR-E5.14 for confidential GPU inference."""
    within_budget = projected_e2e_overhead_pct <= 15.0
    return ConfidentialComputingADR(
        adr_id="ADR-E5.14-ALDERMOOR",
        organisation="Aldermoor Health Data GmbH (Leipzig, EU — synthetic case)",
        date_iso="2026-12-03",
        status="ACCEPTED" if within_budget else "CONDITIONAL_REVIEW",
        workload=(
            "Pseudonymised clinical-coding hints burst in EU sovereign cloud partition + "
            "envelope-protected LoRA adapters inside air-gapped 8x H100 Leipzig segment"
        ),
        decision_summary=(
            "Mandate three-state cryptographic protection across both estates. Keep raw special-category "
            "PHI records summarisation strictly inside the air-gapped 8x H100 node with HSM-backed "
            "AES-256-GCM envelope encryption and CVM-RAM tmpfs crypto-shredding. For the EU sovereign-cloud "
            "clinical-coding partition, require Intel TDX Confidential VMs paired with NVIDIA H100 PPCIe "
            "(single-GPU or 4-GPU PPCIe) or Blackwell B200 NVLink CC nodes, gated by automated composite "
            "CPU+GPU remote attestation against board-signed RIMs before Aldermoor's customer-held HSM "
            "releases adapter or model decryption keys."
        ),
        selected_tier="Tier 3: Full CPU+GPU TEE with Customer-Held Zero-Trust KMS Key Release",
        hardware_baseline=(
            "Air-gap: 1x 8x H100 SXM5 node (2x TP=4 replicas, OSI-only weights); "
            "Sovereign-cloud burst: Intel TDX CVM + B200 SXM6 NVLink CC (primary target) / H100 PPCIe (interim)"
        ),
        at_rest_controls=[
            "AES-256-GCM envelope encryption of all custom clinical LoRA adapters and training corpora.",
            "SHA-384 artefact digests pinned in KMS AAD and Aldermoor signed transfer manifests.",
            "LUKS2 ephemeral NVMe with volatile key strictly inside CVM encrypted DRAM, or tmpfs-only staging.",
            "Deterministic pod-teardown crypto-shredding (<10 ms key zeroisation) verified by CI audit.",
        ],
        in_transit_controls=[
            "Mutual TLS 1.3 (ECDHE P-384 + AES-256-GCM) terminating strictly inside the attested CVM.",
            "SPDM 1.1 / PCIe CMA hardware device authentication between CVM and attached GPUs.",
            "Hardware-encrypted NVLink 5 (B200) or Protected PCIe NVSwitch (H100) for TP>1 collectives.",
        ],
        in_use_controls=[
            "Intel TDX hardware-encrypted guest DRAM with debug bit OFF and SMT disabled.",
            "NVIDIA GPU Confidential Computing mode strictly ON (DEVTOOLS forbidden in production).",
            "Dedicated full GPUs per trust domain; no cross-tenant MIG sharing; KV-cache PCIe offload disabled.",
        ],
        key_release_gate=(
            "Customer-controlled Leipzig HSM verifies single-use KMS nonce, CPU TDX quote + PCK chain, "
            "GPU SPDM quote + OCSP (<24h), TCB/FW SVN floors, RIM digests, and CPU report_data cross-binding "
            "before wrapping DEK to enclave's attested ephemeral ECDH P-384 public key."
        ),
        accepted_overhead_budget_pct=15.0,
        projected_e2e_overhead_pct=round(projected_e2e_overhead_pct, 2),
        projected_tco_uplift_pct=round(projected_tco_uplift_pct, 2),
        explicit_non_goals=[
            "Hardware TEEs do NOT guarantee availability against a hostile cloud operator (DoS remains possible).",
            "Hardware TEEs do NOT eliminate response-length or timing side channels without application padding.",
            "Hardware TEEs do NOT substitute for GDPR legal transfer basis or Aldermoor's OSI-only air-gap rule.",
        ],
        revisit_triggers=[
            "Any critical Intel TDX module, AMD SEV-SNP PSP, or NVIDIA GSP/VBIOS advisory requiring emergency SVN bump.",
            "Migration from H100 PPCIe interim burst nodes to Blackwell B200 NVLink CC nodes in Q2 2027.",
            "Introduction of vision/radiology multimodal inputs exceeding 50 MB PCIe H2D transfer per request.",
        ],
    )


def build_organisation_posture_matrix() -> List[Dict[str, str]]:
    """Contrasting three-state protection decisions across all three handbook cases (synthetic)."""
    return [
        {
            "organisation": "Aldermoor Health Data GmbH",
            "estate": "Air-gapped 8x H100 (Leipzig) + EU Sovereign Cloud burst",
            "recommended_tier": "Tier 3 (Full CPU+GPU TEE + Customer HSM Remote Attestation)",
            "rationale": (
                "Special-category EU health data (GDPR Art. 9) and proprietary clinical adapters require "
                "cryptographic exclusion of cloud hypervisor administrators alongside strict air-gap hygiene."
            ),
        },
        {
            "organisation": "Saffron Ledger Services",
            "estate": "EU ADR-0002 standby fallback (Gemma 4 31B FP8 on 1x H100) + M5 Pro/Max laptops",
            "recommended_tier": "Tier 2 (Envelope Encryption + Ephemeral Crypto-Shred; Optional Single-GPU CC for EU Fallback)",
            "rationale": (
                "Base weights (Gemma 4 31B) are public OSI, so weight secrecy is not the threat; protecting "
                "client contract prompts and future proprietary tax-triage LoRA adapters on EU cloud standby "
                "benefits from single-GPU TDX+H100 CC (~3-6% overhead) to satisfy Tomás Ferreira's audit."
            ),
        },
        {
            "organisation": "Nilgiri Labs",
            "estate": "4x MacBook Pro M5 Pro 24 GB + 1x desk-side 128 GB unified-memory box",
            "recommended_tier": "Tier 1 (At-Rest Envelope/FileVault + TLS 1.3 + Egress Lock; No Hardware GPU TEE)",
            "rationale": (
                "Six-person cash-constrained startup without datacentre TDX/H100 hardware; proprietary fine-tuned "
                "desktop model weights use encrypted local bundles and strict egress controls rather than TEEs."
            ),
        },
    ]
