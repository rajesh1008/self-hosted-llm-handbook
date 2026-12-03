"""Structured asset inventory, adversary profiles, DFD and trust-boundary engine.

All estate topologies and numerical parameters for Saffron Ledger Services,
Nilgiri Labs and Aldermoor Health Data GmbH are synthetic case models for
Unit 87 (The threat model for a self-hosted estate).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class Asset:
    """A high-value asset inside or adjacent to an LLM serving estate."""

    asset_id: str
    name: str
    category: str  # weights, adapter, dataset, rag, runtime_data, cache, secrets, compute, control_plane
    confidentiality: int  # 1 (low) to 5 (critical)
    integrity: int  # 1 to 5
    availability: int  # 1 to 5
    typical_size_note: str
    custody_location: str
    primary_owner: str


@dataclass(frozen=True)
class AdversaryProfile:
    """Explicit adversary model with capability, access and motivation."""

    adversary_id: str
    name: str
    initial_access: str
    capability_tier: str  # low, moderate, high, nation_state_or_legal
    budget_usd: float
    stealth_priority: str  # low, medium, high
    primary_targets: Tuple[str, ...]
    applicable_tiers: Tuple[str, ...]


@dataclass(frozen=True)
class TrustBoundary:
    """An explicit security boundary where privilege or custody changes."""

    boundary_id: str
    name: str
    from_zone: str
    to_zone: str
    enforcement_mechanism: str
    tier_scope: Tuple[str, ...]


@dataclass(frozen=True)
class DataFlow:
    """A directed data flow between two components across zero or more boundaries."""

    flow_id: str
    source: str
    destination: str
    protocol: str
    asset_ids: Tuple[str, ...]
    boundary_ids: Tuple[str, ...]
    authenticated: bool
    encrypted_in_transit: bool
    egress_controlled: bool
    notes: str = ""


@dataclass(frozen=True)
class EstateTopology:
    """Complete DFD specification of an LLM deployment estate."""

    estate_id: str
    display_name: str
    organisation: str
    tier: str  # T0-API, T1, T2, T3-T4, T5
    assets: Tuple[Asset, ...]
    boundaries: Tuple[TrustBoundary, ...]
    flows: Tuple[DataFlow, ...]
    active_adversaries: Tuple[str, ...]
    active_control_ids: Tuple[str, ...]
    notes: str = ""

    def asset_map(self) -> Dict[str, Asset]:
        return {a.asset_id: a for a in self.assets}

    def boundary_map(self) -> Dict[str, TrustBoundary]:
        return {b.boundary_id: b for b in self.boundaries}

    def boundary_crossings(self) -> List[Tuple[DataFlow, Tuple[TrustBoundary, ...]]]:
        """Return every data flow that crosses at least one trust boundary."""
        bmap = self.boundary_map()
        out: List[Tuple[DataFlow, Tuple[TrustBoundary, ...]]] = []
        for fl in self.flows:
            if fl.boundary_ids:
                crossed = tuple(bmap[bid] for bid in fl.boundary_ids)
                out.append((fl, crossed))
        return out

    def validate(self) -> List[str]:
        """Validate referential integrity and flag high-risk boundary crossings."""
        findings: List[str] = []
        amap = self.asset_map()
        bmap = self.boundary_map()
        for fl in self.flows:
            for aid in fl.asset_ids:
                if aid not in amap:
                    findings.append(f"ERROR:{fl.flow_id}:unknown asset {aid}")
            for bid in fl.boundary_ids:
                if bid not in bmap:
                    findings.append(f"ERROR:{fl.flow_id}:unknown boundary {bid}")
            if fl.boundary_ids and not fl.authenticated:
                findings.append(f"FINDING:{fl.flow_id}:unauthenticated boundary crossing")
            if fl.boundary_ids and not fl.encrypted_in_transit:
                findings.append(f"FINDING:{fl.flow_id}:unencrypted boundary crossing")
            if fl.boundary_ids and not fl.egress_controlled:
                findings.append(f"FINDING:{fl.flow_id}:uncontrolled egress across boundary")
        return findings


# ---------------------------------------------------------------------------
# Canonical 9-class Asset Inventory for a Self-Hosted LLM Estate
# ---------------------------------------------------------------------------

def canonical_asset_inventory() -> Tuple[Asset, ...]:
    """Return the nine canonical asset classes of a self-hosted LLM estate."""
    return (
        Asset(
            asset_id="AST-01",
            name="Base model weights & tokenizer bundle",
            category="weights",
            confidentiality=2,
            integrity=5,
            availability=4,
            typical_size_note="18-70 GB per checkpoint (FP8/MXFP4/Q4_K_M; decimal GB)",
            custody_location="Signed artifact mirror / OCI model registry / local NVMe",
            primary_owner="Platform engineering",
        ),
        Asset(
            asset_id="AST-02",
            name="Proprietary LoRA adapters",
            category="adapter",
            confidentiality=5,
            integrity=5,
            availability=4,
            typical_size_note="128-512 MiB per task adapter (binary MiB)",
            custody_location="Encrypted object store / KMS-wrapped adapter volume",
            primary_owner="Applied ML & compliance",
        ),
        Asset(
            asset_id="AST-03",
            name="Fine-tuning, golden-set & calibration datasets",
            category="dataset",
            confidentiality=5,
            integrity=5,
            availability=3,
            typical_size_note="0.1-50 GB curated JSONL / PDF / Parquet",
            custody_location="Restricted training bucket / air-gapped vault",
            primary_owner="Data-protection officer & ML lead",
        ),
        Asset(
            asset_id="AST-04",
            name="RAG vector & BM25 indexes",
            category="rag",
            confidentiality=5,
            integrity=5,
            availability=4,
            typical_size_note="5-500 GB dense vectors + chunk metadata + ACL tags",
            custody_location="Dedicated vector cluster / encrypted PVC",
            primary_owner="Application engineering",
        ),
        Asset(
            asset_id="AST-05",
            name="Prompts, completions & audit transcripts",
            category="runtime_data",
            confidentiality=5,
            integrity=4,
            availability=4,
            typical_size_note="In-flight SSE/JSON + 30-day retention audit store",
            custody_location="AI gateway / client SQLite / WORM audit bucket",
            primary_owner="DPO & CISO",
        ),
        Asset(
            asset_id="AST-06",
            name="KV & prefix caches (HBM, host RAM, NVMe)",
            category="cache",
            confidentiality=5,
            integrity=4,
            availability=4,
            typical_size_note="2.66 GB per 44.5k-token BF16 contract call; up to 40+ GB HBM",
            custody_location="GPU HBM3/HBM3e, pinned host RAM, shared KV pool",
            primary_owner="Inference runtime team",
        ),
        Asset(
            asset_id="AST-07",
            name="API tokens, KMS master keys & signing keys",
            category="secrets",
            confidentiality=5,
            integrity=5,
            availability=5,
            typical_size_note="KB-scale secrets, HSM-backed root keys, Cosign keys",
            custody_location="Cloud KMS / on-prem HSM / external secrets operator",
            primary_owner="Security engineering (CISO)",
        ),
        Asset(
            asset_id="AST-08",
            name="GPU nodes, drivers & NVLink/RDMA fabric",
            category="compute",
            confidentiality=4,
            integrity=5,
            availability=5,
            typical_size_note="1-8x H100-class GPUs or 128 GB unified-memory box",
            custody_location="VPC dedicated GPU pool / on-prem cage / office rack",
            primary_owner="Infrastructure & SRE",
        ),
        Asset(
            asset_id="AST-09",
            name="Kubernetes control plane & GitOps pipeline",
            category="control_plane",
            confidentiality=4,
            integrity=5,
            availability=5,
            typical_size_note="kube-apiserver, etcd, Gateway API EPP, CI/CD runners",
            custody_location="Managed/self-hosted K8s control plane & SCM",
            primary_owner="Platform engineering",
        ),
    )


# ---------------------------------------------------------------------------
# Canonical 5 Adversary Profiles
# ---------------------------------------------------------------------------

def canonical_adversaries() -> Tuple[AdversaryProfile, ...]:
    """Return the five adversary profiles evaluated across Tiers T1-T5."""
    return (
        AdversaryProfile(
            adversary_id="A1",
            name="External unauthenticated attacker",
            initial_access="Public internet, client-uploaded invoices/contracts, public SaaS portal",
            capability_tier="moderate",
            budget_usd=25_000.0,
            stealth_priority="low",
            primary_targets=("AST-05", "AST-04", "AST-07", "AST-08"),
            applicable_tiers=("T0-API", "T2", "T3-T4"),
        ),
        AdversaryProfile(
            adversary_id="A2",
            name="Compromised internal tenant or workstation",
            initial_access="Phished staff SSO/API token, compromised client-portal account, VPN session",
            capability_tier="moderate",
            budget_usd=40_000.0,
            stealth_priority="medium",
            primary_targets=("AST-04", "AST-05", "AST-06", "AST-02"),
            applicable_tiers=("T0-API", "T1", "T2", "T3-T4", "T5"),
        ),
        AdversaryProfile(
            adversary_id="A3",
            name="Malicious insider (admin, engineer or analyst)",
            initial_access="Legitimate kubectl/SSH/S3/analyst credentials or physical cage badge",
            capability_tier="high",
            budget_usd=15_000.0,
            stealth_priority="high",
            primary_targets=("AST-02", "AST-03", "AST-05", "AST-07", "AST-09"),
            applicable_tiers=("T1", "T2", "T3-T4", "T5"),
        ),
        AdversaryProfile(
            adversary_id="A4",
            name="Compromised upstream weight or container maintainer",
            initial_access="Public model hub repo, GGUF conversion, PyPI wheel, base CUDA/vLLM image",
            capability_tier="high",
            budget_usd=60_000.0,
            stealth_priority="high",
            primary_targets=("AST-01", "AST-08", "AST-09", "AST-05"),
            applicable_tiers=("T1", "T2", "T3-T4", "T5"),
        ),
        AdversaryProfile(
            adversary_id="A5",
            name="Curious or legally compelled cloud / API vendor",
            initial_access="Provider hypervisor, API ingress logs, billing metadata, statutory compulsion",
            capability_tier="nation_state_or_legal",
            budget_usd=250_000.0,
            stealth_priority="high",
            primary_targets=("AST-05", "AST-03", "AST-02", "AST-06"),
            applicable_tiers=("T0-API", "T3-T4"),
        ),
    )


# ---------------------------------------------------------------------------
# Trust Boundaries & Running-Case Estate Topologies
# ---------------------------------------------------------------------------

def _all_boundaries() -> Dict[str, TrustBoundary]:
    items = (
        TrustBoundary(
            boundary_id="TB-1",
            name="External client / public ingress boundary",
            from_zone="Untrusted internet / external client",
            to_zone="AI Gateway / edge proxy",
            enforcement_mechanism="TLS 1.3, OIDC/mTLS, WAF, rate & token-budget limiter",
            tier_scope=("T0-API", "T2", "T3-T4"),
        ),
        TrustBoundary(
            boundary_id="TB-2",
            name="Commercial API vendor custody boundary",
            from_zone="Organisation gateway",
            to_zone="External commercial LLM vendor estate",
            enforcement_mechanism="Contractual zero-retention DPA, regional endpoint, TLS",
            tier_scope=("T0-API",),
        ),
        TrustBoundary(
            boundary_id="TB-3",
            name="Tenant & application isolation boundary",
            from_zone="AI Gateway / shared app tier",
            to_zone="Tenant RAG ACLs, per-tenant LoRA & KV prefix namespace",
            enforcement_mechanism="JWT tenant claims, row-level vector ACLs, salted/isolated KV pool",
            tier_scope=("T3-T4", "T5"),
        ),
        TrustBoundary(
            boundary_id="TB-4",
            name="Kubernetes control-plane to GPU worker boundary",
            from_zone="kube-apiserver / etcd / EPP scheduler",
            to_zone="GPU worker node & inference pod",
            enforcement_mechanism="RBAC least privilege, Pod Security Restricted, Cilium NetworkPolicy",
            tier_scope=("T3-T4",),
        ),
        TrustBoundary(
            boundary_id="TB-5",
            name="Inference runtime to GPU HBM / host OS boundary",
            from_zone="Containerised serving engine (vLLM/SGLang/llama.cpp)",
            to_zone="NVIDIA driver, GPU HBM, host kernel, NVLink",
            enforcement_mechanism="Non-root container, seccomp/AppArmor, MIG isolation, optional CC-TEE",
            tier_scope=("T1", "T2", "T3-T4", "T5"),
        ),
        TrustBoundary(
            boundary_id="TB-6",
            name="Cloud hypervisor & infrastructure provider boundary",
            from_zone="Tenant VM / bare-metal GPU instance",
            to_zone="Cloud IaaS hypervisor, VPC fabric & KMS",
            enforcement_mechanism="Dedicated host / Confidential GPU (H100 CC) + attested KMS release",
            tier_scope=("T3-T4",),
        ),
        TrustBoundary(
            boundary_id="TB-7",
            name="Upstream software & weight supply-chain boundary",
            from_zone="Public model hubs, PyPI, upstream OCI registries",
            to_zone="Internal artifact mirror / air-gap staging airlock",
            enforcement_mechanism="Signed sha256 manifest, SafeTensors-only, Cosign, offline wheelhouse",
            tier_scope=("T1", "T2", "T3-T4", "T5"),
        ),
        TrustBoundary(
            boundary_id="TB-8",
            name="Physical perimeter & one-way air-gap boundary",
            from_zone="Outside corporate network / physical facility",
            to_zone="Air-gapped H100 cage / desk-side office box",
            enforcement_mechanism="Physical cage locks, two-person transfer, firewall zero-egress proof",
            tier_scope=("T2", "T5"),
        ),
    )
    return {b.boundary_id: b for b in items}


def build_managed_api_estate() -> EstateTopology:
    """Commercial API baseline (Saffron Ledger Oct 2026: USD 68,376/mo)."""
    assets = canonical_asset_inventory()
    b = _all_boundaries()
    selected_assets = tuple(a for a in assets if a.asset_id in {"AST-03", "AST-04", "AST-05", "AST-07"})
    boundaries = (b["TB-1"], b["TB-2"], b["TB-3"])
    flows = (
        DataFlow(
            flow_id="DF-API-01",
            source="Saffron staff & client portals",
            destination="Saffron AI Gateway",
            protocol="HTTPS/TLS 1.3",
            asset_ids=("AST-05", "AST-07"),
            boundary_ids=("TB-1",),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=True,
            notes="Client invoices, tax notices and contracts enter via corporate SSO.",
        ),
        DataFlow(
            flow_id="DF-API-02",
            source="Saffron AI Gateway",
            destination="Commercial frontier/mid API endpoint",
            protocol="HTTPS/SSE",
            asset_ids=("AST-05", "AST-07"),
            boundary_ids=("TB-2",),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=True,
            notes="Prompts cross into vendor estate under zero-retention DPA; US legal reach remains.",
        ),
        DataFlow(
            flow_id="DF-API-03",
            source="Saffron RAG store",
            destination="Saffron AI Gateway",
            protocol="gRPC/mTLS",
            asset_ids=("AST-04", "AST-03"),
            boundary_ids=("TB-3",),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=True,
            notes="Retrieved chunks cross the tenant RAG ACL boundary before outbound API call.",
        ),
    )
    return EstateTopology(
        estate_id="managed_api",
        display_name="Commercial Managed API (Saffron Oct 2026 Baseline)",
        organisation="Saffron Ledger Services",
        tier="T0-API",
        assets=selected_assets,
        boundaries=boundaries,
        flows=flows,
        active_adversaries=("A1", "A2", "A5"),
        active_control_ids=("CTRL-GW-AUTH", "CTRL-DPA-ZDR", "CTRL-RAG-ACL", "CTRL-OUT-VAL", "CTRL-RATE-BUDGET"),
        notes="Customer operates no GPUs or K8s inference plane; vendor holds prompt execution custody.",
    )


def build_saffron_k8s_estate(hardened: bool = True) -> EstateTopology:
    """Saffron Ledger Tier T3/T4 self-hosted cloud Kubernetes estate."""
    assets = canonical_asset_inventory()
    b = _all_boundaries()
    boundaries = (b["TB-1"], b["TB-3"], b["TB-4"], b["TB-5"], b["TB-6"], b["TB-7"])
    flows = (
        DataFlow(
            flow_id="DF-K8S-01",
            source="Saffron portals & ERP extraction API",
            destination="AI Gateway (Kong/Envoy + EPP)",
            protocol="HTTPS/TLS 1.3",
            asset_ids=("AST-05", "AST-07"),
            boundary_ids=("TB-1",),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=True,
        ),
        DataFlow(
            flow_id="DF-K8S-02",
            source="AI Gateway",
            destination="Tenant RAG + vLLM/SGLang inference pool",
            protocol="mTLS/HTTP2",
            asset_ids=("AST-04", "AST-05", "AST-06"),
            boundary_ids=("TB-3", "TB-4"),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=hardened,
            notes="Routes per-tenant requests to isolated KV/prefix namespaces and LoRA adapters.",
        ),
        DataFlow(
            flow_id="DF-K8S-03",
            source="Inference pod",
            destination="GPU HBM & host kernel",
            protocol="CUDA/PCIe/NVLink",
            asset_ids=("AST-01", "AST-02", "AST-06", "AST-08"),
            boundary_ids=("TB-5", "TB-6"),
            authenticated=hardened,
            encrypted_in_transit=hardened,
            egress_controlled=hardened,
            notes="Weights, LoRAs and live KV caches reside in GPU HBM; cloud hypervisor below.",
        ),
        DataFlow(
            flow_id="DF-K8S-04",
            source="Upstream Hugging Face / OCI / PyPI",
            destination="Internal signed artifact mirror",
            protocol="HTTPS/Cosign",
            asset_ids=("AST-01", "AST-09"),
            boundary_ids=("TB-7",),
            authenticated=hardened,
            encrypted_in_transit=True,
            egress_controlled=hardened,
            notes="All weights pinned by sha256, SafeTensors-only, scanned before mirror promotion.",
        ),
        DataFlow(
            flow_id="DF-K8S-05",
            source="K8s control plane & GitOps",
            destination="GPU worker nodes & KMS",
            protocol="mTLS/OIDC",
            asset_ids=("AST-07", "AST-09"),
            boundary_ids=("TB-4",),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=hardened,
        ),
    )
    baseline_controls = (
        "CTRL-GW-AUTH",
        "CTRL-OUT-VAL",
        "CTRL-RATE-BUDGET",
    )
    hardened_controls = (
        "CTRL-GW-AUTH",
        "CTRL-RAG-ACL",
        "CTRL-KV-ISO",
        "CTRL-WEIGHT-SIGN",
        "CTRL-K8S-HARDEN",
        "CTRL-EGRESS-DENY",
        "CTRL-KMS-HSM",
        "CTRL-OUT-VAL",
        "CTRL-RATE-BUDGET",
        "CTRL-AUDIT-WORM",
        "CTRL-CC-TEE",
    )
    return EstateTopology(
        estate_id="cloud_k8s_hardened" if hardened else "cloud_k8s_baseline",
        display_name=(
            "Self-Hosted Cloud K8s Hardened (Saffron Ledger T3/T4)"
            if hardened
            else "Self-Hosted Cloud K8s Unhardened Baseline (Saffron Ledger T3)"
        ),
        organisation="Saffron Ledger Services",
        tier="T3-T4",
        assets=assets,
        boundaries=boundaries,
        flows=flows,
        active_adversaries=("A1", "A2", "A3", "A4", "A5"),
        active_control_ids=hardened_controls if hardened else baseline_controls,
        notes="Full 9-asset self-hosted estate; includes ADR-0002 EU standby node.",
    )


def build_aldermoor_airgap_estate() -> EstateTopology:
    """Aldermoor Health Data GmbH Tier T5 air-gapped 8x H100 on-prem estate."""
    assets = canonical_asset_inventory()
    b = _all_boundaries()
    selected_assets = tuple(a for a in assets if a.asset_id != "AST-09")
    boundaries = (b["TB-3"], b["TB-5"], b["TB-7"], b["TB-8"])
    flows = (
        DataFlow(
            flow_id="DF-AG-01",
            source="Outside staging mirror (signed bundle)",
            destination="Air-gapped internal registry (one-way transfer)",
            protocol="Offline signed media / diode",
            asset_ids=("AST-01", "AST-03"),
            boundary_ids=("TB-7", "TB-8"),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=True,
            notes="OSI-only weights, tokenizer.json, LICENSE and offline wheelhouse pinned by sha256.",
        ),
        DataFlow(
            flow_id="DF-AG-02",
            source="Clinical analyst workstation",
            destination="Internal vLLM 8x H100 node (2x4 replicas)",
            protocol="mTLS/LAN",
            asset_ids=("AST-04", "AST-05", "AST-06", "AST-07"),
            boundary_ids=("TB-3", "TB-5"),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=True,
            notes="Zero external egress verified by firewall log proof; per-session state enforced.",
        ),
    )
    return EstateTopology(
        estate_id="airgapped_onprem",
        display_name="Air-Gapped On-Prem 8x H100 (Aldermoor Health Data GmbH T5)",
        organisation="Aldermoor Health Data GmbH",
        tier="T5",
        assets=selected_assets,
        boundaries=boundaries,
        flows=flows,
        active_adversaries=("A2", "A3", "A4"),
        active_control_ids=(
            "CTRL-GW-AUTH",
            "CTRL-RAG-ACL",
            "CTRL-KV-ISO",
            "CTRL-WEIGHT-SIGN",
            "CTRL-EGRESS-DENY",
            "CTRL-KMS-HSM",
            "CTRL-OUT-VAL",
            "CTRL-RATE-BUDGET",
            "CTRL-AUDIT-WORM",
            "CTRL-AIRGAP-PHYS",
        ),
        notes="Eliminates A1 internet and A5 cloud-vendor reach; concentrates A3 insider & A4 airlock risk.",
    )


def build_nilgiri_deskside_estate() -> EstateTopology:
    """Nilgiri Labs Tier T2 desk-side 128 GB unified-memory box + 4 MacBooks."""
    assets = canonical_asset_inventory()
    b = _all_boundaries()
    selected_assets = tuple(
        a for a in assets if a.asset_id in {"AST-01", "AST-02", "AST-04", "AST-05", "AST-06", "AST-07", "AST-08"}
    )
    boundaries = (b["TB-1"], b["TB-5"], b["TB-7"], b["TB-8"])
    flows = (
        DataFlow(
            flow_id="DF-DS-01",
            source="4x M5 Pro 24 GB laptops (office LAN / VPN)",
            destination="FastAPI proxy on 128 GB desk-side box",
            protocol="HTTPS over WireGuard VPN",
            asset_ids=("AST-05", "AST-07"),
            boundary_ids=("TB-1", "TB-8"),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=True,
            notes="Shared desk-side inference box in Coimbatore office; no dedicated SecOps.",
        ),
        DataFlow(
            flow_id="DF-DS-02",
            source="Public model hub (community GGUF / MLX)",
            destination="Desk-side box model store",
            protocol="HTTPS",
            asset_ids=("AST-01",),
            boundary_ids=("TB-7",),
            authenticated=False,
            encrypted_in_transit=True,
            egress_controlled=False,
            notes="Manual downloads without automated Cosign gate or offline wheelhouse.",
        ),
        DataFlow(
            flow_id="DF-DS-03",
            source="Local llama.cpp / MLX runtime",
            destination="Unified memory (128 GB)",
            protocol="Local IPC / Metal",
            asset_ids=("AST-01", "AST-02", "AST-06", "AST-08"),
            boundary_ids=("TB-5",),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=True,
        ),
    )
    return EstateTopology(
        estate_id="deskside_box",
        display_name="Desk-Side 128 GB Unified Memory (Nilgiri Labs T2)",
        organisation="Nilgiri Labs",
        tier="T2",
        assets=selected_assets,
        boundaries=boundaries,
        flows=flows,
        active_adversaries=("A1", "A2", "A3", "A4"),
        active_control_ids=("CTRL-GW-AUTH", "CTRL-EGRESS-DENY", "CTRL-OUT-VAL"),
        notes="Low cloud complexity and zero API vendor custody, but minimal operational security hardening.",
    )


def build_laptop_estate() -> EstateTopology:
    """Tier T1 personal developer laptop (Saffron M5 Pro 48 GB FileVault)."""
    assets = canonical_asset_inventory()
    b = _all_boundaries()
    selected_assets = tuple(
        a for a in assets if a.asset_id in {"AST-01", "AST-05", "AST-06", "AST-08"}
    )
    boundaries = (b["TB-5"], b["TB-7"])
    flows = (
        DataFlow(
            flow_id="DF-LP-01",
            source="Local Streamlit/CLI (127.0.0.1)",
            destination="Local Ollama/llama-server (127.0.0.1)",
            protocol="HTTP loopback",
            asset_ids=("AST-05", "AST-06"),
            boundary_ids=("TB-5",),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=True,
            notes="OLLAMA_NO_CLOUD=1, gatherUsageStats=false, FileVault disk encryption.",
        ),
        DataFlow(
            flow_id="DF-LP-02",
            source="Saffron internal model lock",
            destination="Laptop local store",
            protocol="HTTPS pinned sha256",
            asset_ids=("AST-01",),
            boundary_ids=("TB-7",),
            authenticated=True,
            encrypted_in_transit=True,
            egress_controlled=True,
        ),
    )
    return EstateTopology(
        estate_id="laptop_t1",
        display_name="Developer Laptop (Saffron M5 Pro 48 GB T1)",
        organisation="Saffron Ledger Services",
        tier="T1",
        assets=selected_assets,
        boundaries=boundaries,
        flows=flows,
        active_adversaries=("A2", "A3", "A4"),
        active_control_ids=("CTRL-WEIGHT-SIGN", "CTRL-EGRESS-DENY"),
    )


def exposure_summary(estates: Sequence[EstateTopology]) -> Dict[str, Dict[str, int]]:
    """Compute structural exposure counts per estate for quick comparison."""
    summary: Dict[str, Dict[str, int]] = {}
    for est in estates:
        findings = est.validate()
        summary[est.estate_id] = {
            "assets_in_scope": len(est.assets),
            "trust_boundaries": len(est.boundaries),
            "boundary_crossings": len(est.boundary_crossings()),
            "active_adversaries": len(est.active_adversaries),
            "active_controls": len(est.active_control_ids),
            "dfd_findings": len([f for f in findings if f.startswith("FINDING:")]),
        }
    return summary
