"""Cross-cluster & hybrid-estate artifact consistency, drift auditing, and rollout waves.

Covers Kubernetes clusters, neocloud burst pools, air-gapped nodes, desk-side
servers (Nilgiri Labs 128 GB box), and developer laptops (Saffron MacBook Pro fleet).
Explicitly distinguishes decimal GB (10^9 B) from binary GiB (2^30 B) and
network Gbps (10^9 bit/s) from storage MiB/s.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Dict, List, Optional, Sequence, Tuple


BYTES_PER_GB = 1_000_000_000  # decimal gigabyte (SI)
BYTES_PER_GIB = 1_073_741_824  # binary gibibyte (IEC, 2^30)


@dataclass(frozen=True)
class ArtifactBundle:
    """Immutable, content-addressed serving bundle pinned across an estate."""

    bundle_id: str
    model_name: str
    weight_oci_digest: str
    quant_format: str
    quant_group_size: Optional[int]
    tokenizer_sha256: str
    chat_template_sha256: str
    generation_profile_fp: str
    lora_adapter_digest: Optional[str]
    engine_image_digest: str
    licence_spdx: str
    osi_approved: bool


@dataclass(frozen=True)
class EstateNode:
    """Any inference host registered in the unified estate catalogue."""

    node_id: str
    site: str
    tier: str  # regional_k8s | neocloud_burst | deskside | laptop | airgap_node
    jurisdiction: str
    wave: int
    online: bool
    bundle: ArtifactBundle
    telemetry_lag_s: int
    unpinned_tag_detected: bool = False
    cloud_egress_disabled: bool = True


@dataclass(frozen=True)
class DriftFinding:
    """Single compliance or artifact consistency drift violation."""

    node_id: str
    site: str
    tier: str
    field: str
    severity: str  # CRITICAL | HIGH | MEDIUM
    expected: str
    actual: str
    remediation: str


@dataclass(frozen=True)
class AuditReport:
    """Estate-wide consistency audit summary."""

    canonical_bundle_id: str
    canonical_manifest_sha256: str
    total_nodes: int
    compliant_nodes: int
    drifted_nodes: int
    critical_findings: int
    high_findings: int
    medium_findings: int
    airgap_compliant: bool
    promotion_gate_pass: bool
    findings: Tuple[DriftFinding, ...]


@dataclass(frozen=True)
class PromotionWave:
    """Staged GitOps / air-gap rollout wave."""

    wave_index: int
    name: str
    target_nodes: Tuple[str, ...]
    canary_burn_in_hours: float
    required_golden_pass_rate: float
    rollback_trigger_ttft_ms: float


@dataclass(frozen=True)
class TransferBudget:
    """Storage and WAN mirror transfer arithmetic (decimal GB vs binary GiB)."""

    weight_bytes: int
    size_decimal_gb: float
    size_binary_gib: float
    effective_link_gbps: float
    effective_link_mb_per_s: float
    naive_hub_pull_seconds: float
    regional_mirror_p2p_seconds: float
    speedup_factor: float


def compute_bundle_manifest_digest(bundle: ArtifactBundle) -> str:
    """Compute canonical SHA-256 over all pinned artifact fields."""
    payload = {
        "bundle_id": bundle.bundle_id,
        "model_name": bundle.model_name,
        "weight_oci_digest": bundle.weight_oci_digest,
        "quant_format": bundle.quant_format,
        "quant_group_size": bundle.quant_group_size,
        "tokenizer_sha256": bundle.tokenizer_sha256,
        "chat_template_sha256": bundle.chat_template_sha256,
        "generation_profile_fp": bundle.generation_profile_fp,
        "lora_adapter_digest": bundle.lora_adapter_digest,
        "engine_image_digest": bundle.engine_image_digest,
        "licence_spdx": bundle.licence_spdx,
        "osi_approved": bundle.osi_approved,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def audit_estate_drift(
    canonical: ArtifactBundle,
    nodes: Sequence[EstateNode],
    max_telemetry_lag_s: int = 900,
    airgap_require_osi: bool = True,
    allow_laptop_engine_variance: bool = True,
) -> AuditReport:
    """Audit heterogeneous estate nodes against a canonical artifact bundle.

    - Weight digest, tokenizer, chat template, LoRA adapter, and generation
      profile must match across all homogeneous serving tiers.
    - Quantisation group size drift (e.g., g32 vs g64) is flagged HIGH because
      it silently alters latency and perplexity.
    - Mutable image/model tags (:latest) are flagged CRITICAL.
    - Air-gap nodes enforce strict OSI licence verification and cloud-egress lock.
    - Laptop/desk-side nodes may run native engines (Ollama/MLX/llama.cpp) while
      still matching tokenizer, chat template, generation profile, and model lock.
    """
    findings: List[DriftFinding] = []
    drifted_node_ids = set()
    airgap_ok = True

    for node in nodes:
        b = node.bundle
        is_edge_device = node.tier in ("laptop", "deskside")

        def record(field: str, severity: str, expected: str, actual: str, fix: str) -> None:
            findings.append(
                DriftFinding(
                    node_id=node.node_id,
                    site=node.site,
                    tier=node.tier,
                    field=field,
                    severity=severity,
                    expected=expected,
                    actual=actual,
                    remediation=fix,
                )
            )
            drifted_node_ids.add(node.node_id)

        if node.unpinned_tag_detected:
            record(
                "unpinned_tag",
                "CRITICAL",
                "sha256 digest pin",
                "mutable :latest or floating branch tag",
                "Replace mutable tag with immutable OCI/blob sha256 digest in GitOps manifest.",
            )

        if b.weight_oci_digest != canonical.weight_oci_digest:
            # Laptops may carry a local GGUF/MLX quantisation of the same model only if
            # explicitly tracked; a different weight digest on K8s/burst/airgap is CRITICAL.
            sev = "HIGH" if is_edge_device else "CRITICAL"
            record(
                "weight_oci_digest",
                sev,
                canonical.weight_oci_digest,
                b.weight_oci_digest,
                "Resync node from regional OCI mirror or approved local model lock.",
            )

        if b.quant_group_size != canonical.quant_group_size:
            record(
                "quant_group_size",
                "HIGH",
                str(canonical.quant_group_size),
                str(b.quant_group_size),
                "Pin quantisation recipe and group size in model lock; re-run golden set.",
            )

        if b.tokenizer_sha256 != canonical.tokenizer_sha256:
            record(
                "tokenizer_sha256",
                "CRITICAL",
                canonical.tokenizer_sha256,
                b.tokenizer_sha256,
                "Bundle tokenizer.json and tokenizer_config.json inside the signed OCI artifact.",
            )

        if b.chat_template_sha256 != canonical.chat_template_sha256:
            record(
                "chat_template_sha256",
                "CRITICAL",
                canonical.chat_template_sha256,
                b.chat_template_sha256,
                "Pin chat template and stop-token markers; assert zero special-token leakage.",
            )

        if b.generation_profile_fp != canonical.generation_profile_fp:
            record(
                "generation_profile_fp",
                "HIGH",
                canonical.generation_profile_fp,
                b.generation_profile_fp,
                "Regenerate runtime flags/Modelfile from canonical generation profile.",
            )

        if b.lora_adapter_digest != canonical.lora_adapter_digest:
            record(
                "lora_adapter_digest",
                "CRITICAL",
                str(canonical.lora_adapter_digest),
                str(b.lora_adapter_digest),
                "Pin LoRA adapter safetensors digest in cluster InferencePool config.",
            )

        if b.engine_image_digest != canonical.engine_image_digest:
            if not (is_edge_device and allow_laptop_engine_variance):
                record(
                    "engine_image_digest",
                    "HIGH",
                    canonical.engine_image_digest,
                    b.engine_image_digest,
                    "Align serving engine image digest across Argo CD / Flux ApplicationSet.",
                )

        if node.tier == "airgap_node":
            if airgap_require_osi and not b.osi_approved:
                airgap_ok = False
                record(
                    "airgap_osi_licence",
                    "CRITICAL",
                    "OSI-approved licence",
                    f"{b.licence_spdx} (non-OSI)",
                    "Block transfer at change board; only OSI-approved models may enter air gap.",
                )
            if not node.cloud_egress_disabled:
                airgap_ok = False
                record(
                    "airgap_egress_lock",
                    "CRITICAL",
                    "cloud_egress_disabled=True",
                    "cloud_egress_disabled=False",
                    "Enforce HF_HUB_OFFLINE=1, OLLAMA_NO_CLOUD=1 and firewall egress deny.",
                )

        if node.tier == "laptop" and not node.cloud_egress_disabled:
            record(
                "laptop_cloud_egress",
                "HIGH",
                "OLLAMA_NO_CLOUD=1",
                "cloud fallback enabled",
                "Deploy managed team settings file enforcing OLLAMA_NO_CLOUD=1.",
            )

        if node.online and node.telemetry_lag_s > max_telemetry_lag_s:
            record(
                "telemetry_lag_s",
                "MEDIUM",
                f"<= {max_telemetry_lag_s}s",
                f"{node.telemetry_lag_s}s",
                "Inspect OpenTelemetry collector / store-and-forward ring buffer flush.",
            )

    crit = sum(1 for f in findings if f.severity == "CRITICAL")
    high = sum(1 for f in findings if f.severity == "HIGH")
    med = sum(1 for f in findings if f.severity == "MEDIUM")
    total = len(nodes)
    drifted = len(drifted_node_ids)

    return AuditReport(
        canonical_bundle_id=canonical.bundle_id,
        canonical_manifest_sha256=compute_bundle_manifest_digest(canonical),
        total_nodes=total,
        compliant_nodes=total - drifted,
        drifted_nodes=drifted,
        critical_findings=crit,
        high_findings=high,
        medium_findings=med,
        airgap_compliant=airgap_ok,
        promotion_gate_pass=(crit == 0 and high == 0 and airgap_ok),
        findings=tuple(findings),
    )


def plan_promotion_waves(nodes: Sequence[EstateNode]) -> Tuple[PromotionWave, ...]:
    """Group estate nodes into deterministic staged promotion waves."""
    wave_meta: Dict[int, Tuple[str, float, float, float]] = {
        0: ("Wave 0: Canary Laptop & Desk-side Lab", 24.0, 0.99, 650.0),
        1: ("Wave 1: Internal Regional Cluster (Pune)", 24.0, 0.99, 450.0),
        2: ("Wave 2: Primary Production Region (Mumbai)", 48.0, 0.995, 450.0),
        3: ("Wave 3: Sovereign EU Cluster (Frankfurt)", 48.0, 0.995, 500.0),
        4: ("Wave 4: Air-Gapped Enclave Transfer (Leipzig)", 72.0, 1.0, 600.0),
    }
    by_wave: Dict[int, List[str]] = {}
    for n in nodes:
        by_wave.setdefault(n.wave, []).append(n.node_id)

    waves: List[PromotionWave] = []
    for w_idx in sorted(by_wave.keys()):
        name, burn_h, golden, rb_ttft = wave_meta.get(
            w_idx, (f"Wave {w_idx}: Custom Estate Tier", 24.0, 0.99, 500.0)
        )
        waves.append(
            PromotionWave(
                wave_index=w_idx,
                name=name,
                target_nodes=tuple(sorted(by_wave[w_idx])),
                canary_burn_in_hours=burn_h,
                required_golden_pass_rate=golden,
                rollback_trigger_ttft_ms=rb_ttft,
            )
        )
    return tuple(waves)


def check_storage_transfer_budget(
    weight_bytes: int,
    wan_link_gbps: float,
    nodes_per_region: int,
    regions_count: int,
    protocol_efficiency: float = 0.85,
    lan_p2p_gbps: float = 10.0,
) -> TransferBudget:
    """Calculate artifact distribution time: naive hub pull vs regional mirror + P2P.

    Converts strictly between:
    - weight_bytes (bytes)
    - decimal GB = bytes / 10^9
    - binary GiB = bytes / 2^30
    - network rate in Gbps (10^9 bits/s) -> effective bytes/s = (Gbps * 10^9 / 8) * efficiency
    """
    if weight_bytes <= 0:
        raise ValueError("weight_bytes must be positive")
    if wan_link_gbps <= 0.0 or lan_p2p_gbps <= 0.0:
        raise ValueError("link speeds must be positive")
    if nodes_per_region < 1 or regions_count < 1:
        raise ValueError("nodes_per_region and regions_count must be >= 1")
    if not (0.1 <= protocol_efficiency <= 1.0):
        raise ValueError("protocol_efficiency must be in [0.1, 1.0]")

    size_gb = weight_bytes / BYTES_PER_GB
    size_gib = weight_bytes / BYTES_PER_GIB

    eff_wan_gbps = wan_link_gbps * protocol_efficiency
    eff_wan_bytes_per_s = (eff_wan_gbps * 1_000_000_000.0) / 8.0
    eff_lan_bytes_per_s = (lan_p2p_gbps * protocol_efficiency * 1_000_000_000.0) / 8.0

    # Naive: every node in every region pulls directly across the WAN bottleneck
    total_nodes = nodes_per_region * regions_count
    naive_s = (weight_bytes * total_nodes) / eff_wan_bytes_per_s

    # Regional mirror + P2P: one WAN copy per region (parallelised across regions if
    # WAN is shared, wait: if hub egress link is shared across regions, hub sends
    # regions_count copies sequentially/fair-shared over hub WAN, then each region
    # fans out internally over LAN P2P in O(log2(nodes_per_region)) chunks, approximated
    # as (1 + 0.15 * log2(nodes_per_region)) single-node LAN transfer times).
    wan_mirror_s = (weight_bytes * regions_count) / eff_wan_bytes_per_s
    lan_fanout_factor = 1.0 + (0.15 * (nodes_per_region - 1).bit_length() if nodes_per_region > 1 else 0.0)
    lan_fanout_s = (weight_bytes / eff_lan_bytes_per_s) * lan_fanout_factor
    mirror_p2p_s = wan_mirror_s + lan_fanout_s

    return TransferBudget(
        weight_bytes=weight_bytes,
        size_decimal_gb=round(size_gb, 3),
        size_binary_gib=round(size_gib, 3),
        effective_link_gbps=round(eff_wan_gbps, 3),
        effective_link_mb_per_s=round(eff_wan_bytes_per_s / 1_000_000.0, 2),
        naive_hub_pull_seconds=round(naive_s, 1),
        regional_mirror_p2p_seconds=round(mirror_p2p_s, 1),
        speedup_factor=round(naive_s / mirror_p2p_s, 2),
    )
