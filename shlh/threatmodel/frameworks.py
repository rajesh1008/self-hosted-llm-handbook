"""STRIDE, OWASP Top 10 for LLM Applications (2025/2026) and MITRE ATLAS cross-mapper.

Also implements the control-coverage gap auditor and the explicit risk-delta
classifier showing which threats self-hosting eliminates, reduces, transfers or
introduces relative to a commercial managed API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Set, Tuple

from shlh.threatmodel.dfd import EstateTopology

STRIDE_CATEGORIES: Tuple[str, ...] = (
    "Spoofing",
    "Tampering",
    "Repudiation",
    "Information Disclosure",
    "Denial of Service",
    "Elevation of Privilege",
)

OWASP_LLM_2025: Dict[str, str] = {
    "LLM01:2025": "Prompt Injection",
    "LLM02:2025": "Sensitive Information Disclosure",
    "LLM03:2025": "Supply Chain",
    "LLM04:2025": "Data and Model Poisoning",
    "LLM05:2025": "Improper Output Handling",
    "LLM06:2025": "Excessive Agency",
    "LLM07:2025": "System Prompt Leakage",
    "LLM08:2025": "Vector and Embedding Weaknesses",
    "LLM09:2025": "Misinformation",
    "LLM10:2025": "Unbounded Consumption",
}

MITRE_ATLAS_TECHNIQUES: Dict[str, str] = {
    "AML.T0010": "ML Supply Chain Compromise",
    "AML.T0018": "Backdoor ML Model",
    "AML.T0020": "Poison Training Data",
    "AML.T0024": "Exfiltration via ML Inference API",
    "AML.T0025": "Exfiltration via Cyber Means",
    "AML.T0029": "Denial of ML Service",
    "AML.T0034": "Cost Harvesting",
    "AML.T0040": "ML Model Inference API Access",
    "AML.T0044": "Full ML Model Access",
    "AML.T0051": "LLM Prompt Injection",
    "AML.T0054": "LLM Jailbreak",
    "AML.T0056": "LLM Meta Prompt Extraction",
    "AML.T0057": "LLM Data Leakage",
}


@dataclass(frozen=True)
class ThreatEntry:
    """A concrete self-hosted LLM threat mapped to STRIDE, OWASP LLM and MITRE ATLAS."""

    threat_id: str
    title: str
    asset_ids: Tuple[str, ...]
    boundary_ids: Tuple[str, ...]
    adversary_ids: Tuple[str, ...]
    stride: Tuple[str, ...]
    owasp_llm: Tuple[str, ...]
    mitre_atlas: Tuple[str, ...]
    required_controls: Tuple[str, ...]
    base_severity: int  # 1 (low) to 5 (critical)
    # Relative shift when moving from managed_api to each deployment mode:
    # 'baseline', 'eliminated', 'reduced', 'unchanged', 'transferred', 'introduced'
    shift_by_mode: Tuple[Tuple[str, str], ...]

    def shift_for(self, mode: str) -> str:
        mapping = dict(self.shift_by_mode)
        return mapping.get(mode, "unchanged")


def canonical_threat_catalogue() -> Tuple[ThreatEntry, ...]:
    """Return 16 canonical threats spanning all 9 assets, STRIDE, OWASP LLM01-10 and ATLAS."""
    return (
        ThreatEntry(
            threat_id="TH-01",
            title="Indirect prompt injection via client invoices or contracts",
            asset_ids=("AST-05", "AST-04"),
            boundary_ids=("TB-1",),
            adversary_ids=("A1", "A2"),
            stride=("Tampering", "Elevation of Privilege"),
            owasp_llm=("LLM01:2025", "LLM06:2025"),
            mitre_atlas=("AML.T0051", "AML.T0054"),
            required_controls=("CTRL-OUT-VAL", "CTRL-GW-AUTH"),
            base_severity=5,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "unchanged"),
                ("airgapped_onprem", "reduced"),
                ("deskside_box", "unchanged"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-02",
            title="Vendor retention, telemetry or statutory compulsion of prompts",
            asset_ids=("AST-05", "AST-03"),
            boundary_ids=("TB-2",),
            adversary_ids=("A5",),
            stride=("Information Disclosure", "Repudiation"),
            owasp_llm=("LLM02:2025",),
            mitre_atlas=("AML.T0025", "AML.T0057"),
            required_controls=("CTRL-DPA-ZDR", "CTRL-EGRESS-DENY"),
            base_severity=5,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "reduced"),
                ("airgapped_onprem", "eliminated"),
                ("deskside_box", "eliminated"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-03",
            title="Poisoned upstream checkpoint, pickle RCE or Jinja2 template SSTI",
            asset_ids=("AST-01", "AST-08"),
            boundary_ids=("TB-7",),
            adversary_ids=("A4",),
            stride=("Tampering", "Elevation of Privilege"),
            owasp_llm=("LLM03:2025", "LLM04:2025"),
            mitre_atlas=("AML.T0010", "AML.T0018"),
            required_controls=("CTRL-WEIGHT-SIGN", "CTRL-K8S-HARDEN"),
            base_severity=5,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "introduced"),
                ("airgapped_onprem", "introduced"),
                ("deskside_box", "introduced"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-04",
            title="Cross-tenant KV/prefix-cache timing side-channel or slot bleed",
            asset_ids=("AST-06", "AST-05"),
            boundary_ids=("TB-3", "TB-5"),
            adversary_ids=("A2",),
            stride=("Information Disclosure",),
            owasp_llm=("LLM02:2025",),
            mitre_atlas=("AML.T0024", "AML.T0057"),
            required_controls=("CTRL-KV-ISO", "CTRL-GW-AUTH"),
            base_severity=4,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "introduced"),
                ("airgapped_onprem", "reduced"),
                ("deskside_box", "reduced"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-05",
            title="RAG vector store ACL drift leaking cross-client documents",
            asset_ids=("AST-04", "AST-05"),
            boundary_ids=("TB-3",),
            adversary_ids=("A1", "A2"),
            stride=("Information Disclosure", "Elevation of Privilege"),
            owasp_llm=("LLM02:2025", "LLM08:2025"),
            mitre_atlas=("AML.T0057", "AML.T0025"),
            required_controls=("CTRL-RAG-ACL", "CTRL-GW-AUTH"),
            base_severity=5,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "unchanged"),
                ("airgapped_onprem", "unchanged"),
                ("deskside_box", "reduced"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-06",
            title="Poisoned fine-tuning dataset or malicious LoRA adapter injection",
            asset_ids=("AST-02", "AST-03"),
            boundary_ids=("TB-7", "TB-4"),
            adversary_ids=("A3", "A4"),
            stride=("Tampering",),
            owasp_llm=("LLM04:2025", "LLM09:2025"),
            mitre_atlas=("AML.T0020", "AML.T0018"),
            required_controls=("CTRL-WEIGHT-SIGN", "CTRL-AUDIT-WORM"),
            base_severity=4,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "introduced"),
                ("airgapped_onprem", "introduced"),
                ("deskside_box", "introduced"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-07",
            title="Unsanitised model output driving downstream ERP/SQL/HTML injection",
            asset_ids=("AST-05",),
            boundary_ids=("TB-1", "TB-3"),
            adversary_ids=("A1", "A2"),
            stride=("Tampering", "Elevation of Privilege"),
            owasp_llm=("LLM05:2025", "LLM06:2025"),
            mitre_atlas=("AML.T0051",),
            required_controls=("CTRL-OUT-VAL",),
            base_severity=4,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "unchanged"),
                ("airgapped_onprem", "unchanged"),
                ("deskside_box", "unchanged"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-08",
            title="System prompt and compliance-policy rule extraction",
            asset_ids=("AST-05",),
            boundary_ids=("TB-1",),
            adversary_ids=("A1", "A2"),
            stride=("Information Disclosure",),
            owasp_llm=("LLM07:2025",),
            mitre_atlas=("AML.T0056",),
            required_controls=("CTRL-GW-AUTH", "CTRL-OUT-VAL"),
            base_severity=3,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "unchanged"),
                ("airgapped_onprem", "reduced"),
                ("deskside_box", "unchanged"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-09",
            title="Kubernetes control-plane, etcd or IAM compromise stealing keys & LoRAs",
            asset_ids=("AST-09", "AST-07", "AST-02"),
            boundary_ids=("TB-4",),
            adversary_ids=("A1", "A2", "A3"),
            stride=("Spoofing", "Elevation of Privilege", "Information Disclosure"),
            owasp_llm=("LLM03:2025",),
            mitre_atlas=("AML.T0044", "AML.T0025"),
            required_controls=("CTRL-K8S-HARDEN", "CTRL-KMS-HSM", "CTRL-AUDIT-WORM"),
            base_severity=5,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "introduced"),
                ("airgapped_onprem", "eliminated"),
                ("deskside_box", "eliminated"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-10",
            title="Container breakout via NVIDIA driver / GPU device plugin CVE",
            asset_ids=("AST-08", "AST-06", "AST-01"),
            boundary_ids=("TB-5",),
            adversary_ids=("A2", "A4"),
            stride=("Elevation of Privilege", "Information Disclosure"),
            owasp_llm=("LLM03:2025",),
            mitre_atlas=("AML.T0044", "AML.T0010"),
            required_controls=("CTRL-K8S-HARDEN", "CTRL-EGRESS-DENY"),
            base_severity=5,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "introduced"),
                ("airgapped_onprem", "introduced"),
                ("deskside_box", "introduced"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-11",
            title="Cloud hypervisor / bare-metal host snooping of unencrypted GPU VRAM",
            asset_ids=("AST-08", "AST-06", "AST-02", "AST-05"),
            boundary_ids=("TB-6",),
            adversary_ids=("A5",),
            stride=("Information Disclosure",),
            owasp_llm=("LLM02:2025",),
            mitre_atlas=("AML.T0044", "AML.T0025"),
            required_controls=("CTRL-CC-TEE", "CTRL-KMS-HSM"),
            base_severity=4,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "transferred"),
                ("airgapped_onprem", "eliminated"),
                ("deskside_box", "eliminated"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-12",
            title="Sponge prompts, reasoning-loop DoS and KV-cache HBM exhaustion",
            asset_ids=("AST-06", "AST-08"),
            boundary_ids=("TB-1", "TB-3"),
            adversary_ids=("A1", "A2"),
            stride=("Denial of Service",),
            owasp_llm=("LLM10:2025",),
            mitre_atlas=("AML.T0029", "AML.T0034"),
            required_controls=("CTRL-RATE-BUDGET", "CTRL-KV-ISO"),
            base_severity=4,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "introduced"),
                ("airgapped_onprem", "reduced"),
                ("deskside_box", "introduced"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-13",
            title="Malicious insider bulk exfiltration of golden sets, adapters or transcripts",
            asset_ids=("AST-02", "AST-03", "AST-05"),
            boundary_ids=("TB-3", "TB-8"),
            adversary_ids=("A3",),
            stride=("Information Disclosure", "Repudiation"),
            owasp_llm=("LLM02:2025",),
            mitre_atlas=("AML.T0025", "AML.T0044"),
            required_controls=("CTRL-KMS-HSM", "CTRL-AUDIT-WORM", "CTRL-EGRESS-DENY"),
            base_severity=5,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "introduced"),
                ("airgapped_onprem", "transferred"),
                ("deskside_box", "introduced"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-14",
            title="Unauthorized silent egress or telemetry from inference tools / UI",
            asset_ids=("AST-05", "AST-07"),
            boundary_ids=("TB-7", "TB-8"),
            adversary_ids=("A4", "A5"),
            stride=("Information Disclosure", "Repudiation"),
            owasp_llm=("LLM02:2025", "LLM03:2025"),
            mitre_atlas=("AML.T0025", "AML.T0010"),
            required_controls=("CTRL-EGRESS-DENY", "CTRL-AUDIT-WORM"),
            base_severity=4,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "introduced"),
                ("airgapped_onprem", "introduced"),
                ("deskside_box", "introduced"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-15",
            title="Model extraction and distillation via unthrottled inference API",
            asset_ids=("AST-02", "AST-01"),
            boundary_ids=("TB-1",),
            adversary_ids=("A1", "A2"),
            stride=("Information Disclosure",),
            owasp_llm=("LLM10:2025",),
            mitre_atlas=("AML.T0024", "AML.T0040"),
            required_controls=("CTRL-GW-AUTH", "CTRL-RATE-BUDGET", "CTRL-AUDIT-WORM"),
            base_severity=3,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "introduced"),
                ("airgapped_onprem", "eliminated"),
                ("deskside_box", "reduced"),
            ),
        ),
        ThreatEntry(
            threat_id="TH-16",
            title="Physical theft or unpatched OS compromise of office desk-side GPU host",
            asset_ids=("AST-08", "AST-02", "AST-05", "AST-07"),
            boundary_ids=("TB-8", "TB-5"),
            adversary_ids=("A1", "A3"),
            stride=("Tampering", "Information Disclosure", "Denial of Service"),
            owasp_llm=("LLM02:2025", "LLM03:2025"),
            mitre_atlas=("AML.T0044", "AML.T0025"),
            required_controls=("CTRL-AIRGAP-PHYS", "CTRL-KMS-HSM", "CTRL-AUDIT-WORM"),
            base_severity=4,
            shift_by_mode=(
                ("managed_api", "baseline"),
                ("cloud_k8s", "eliminated"),
                ("airgapped_onprem", "reduced"),
                ("deskside_box", "introduced"),
            ),
        ),
    )


@dataclass(frozen=True)
class ThreatGap:
    """Audit result for a single threat in a given estate."""

    threat_id: str
    title: str
    applicable: bool
    base_severity: int
    required_controls: Tuple[str, ...]
    present_controls: Tuple[str, ...]
    missing_controls: Tuple[str, ...]
    coverage_ratio: float
    status: str  # not_applicable, covered, partial, unmitigated


@dataclass(frozen=True)
class AuditReport:
    """Full control-coverage gap report for an estate."""

    estate_id: str
    applicable_threats: int
    covered_threats: int
    partial_threats: int
    unmitigated_threats: int
    mean_coverage_ratio: float
    stride_coverage: Dict[str, float]
    owasp_coverage: Dict[str, float]
    atlas_coverage: Dict[str, float]
    gaps: Tuple[ThreatGap, ...]


class ControlCoverageAuditor:
    """Cross-maps threats against STRIDE, OWASP LLM and MITRE ATLAS and audits gaps."""

    def __init__(self, catalogue: Sequence[ThreatEntry] | None = None) -> None:
        self.catalogue: Tuple[ThreatEntry, ...] = tuple(
            catalogue if catalogue is not None else canonical_threat_catalogue()
        )
        self._validate_catalogue()

    def _validate_catalogue(self) -> None:
        for entry in self.catalogue:
            for s in entry.stride:
                if s not in STRIDE_CATEGORIES:
                    raise ValueError(f"Unknown STRIDE category {s} in {entry.threat_id}")
            for o in entry.owasp_llm:
                if o not in OWASP_LLM_2025:
                    raise ValueError(f"Unknown OWASP LLM ID {o} in {entry.threat_id}")
            for m in entry.mitre_atlas:
                if m not in MITRE_ATLAS_TECHNIQUES:
                    raise ValueError(f"Unknown MITRE ATLAS ID {m} in {entry.threat_id}")

    def _mode_key(self, estate: EstateTopology) -> str:
        if estate.estate_id.startswith("cloud_k8s"):
            return "cloud_k8s"
        return estate.estate_id

    def audit_estate(self, estate: EstateTopology) -> AuditReport:
        """Compute threat applicability, missing controls and per-framework coverage."""
        active_controls: Set[str] = set(estate.active_control_ids)
        active_adv: Set[str] = set(estate.active_adversaries)
        estate_assets: Set[str] = {a.asset_id for a in estate.assets}
        estate_boundaries: Set[str] = {b.boundary_id for b in estate.boundaries}
        mode = self._mode_key(estate)

        gaps: List[ThreatGap] = []
        stride_buckets: Dict[str, List[float]] = {k: [] for k in STRIDE_CATEGORIES}
        owasp_buckets: Dict[str, List[float]] = {k: [] for k in OWASP_LLM_2025}
        atlas_buckets: Dict[str, List[float]] = {k: [] for k in MITRE_ATLAS_TECHNIQUES}

        covered = 0
        partial = 0
        unmitigated = 0
        applicable_ratios: List[float] = []

        for th in self.catalogue:
            shift = th.shift_for(mode)
            asset_overlap = bool(set(th.asset_ids) & estate_assets)
            adv_overlap = bool(set(th.adversary_ids) & active_adv)
            boundary_overlap = bool(set(th.boundary_ids) & estate_boundaries)
            applicable = (shift != "eliminated") and asset_overlap and adv_overlap and boundary_overlap

            if not applicable:
                gaps.append(
                    ThreatGap(
                        threat_id=th.threat_id,
                        title=th.title,
                        applicable=False,
                        base_severity=th.base_severity,
                        required_controls=th.required_controls,
                        present_controls=(),
                        missing_controls=(),
                        coverage_ratio=1.0,
                        status="not_applicable",
                    )
                )
                continue

            present = tuple(c for c in th.required_controls if c in active_controls)
            missing = tuple(c for c in th.required_controls if c not in active_controls)
            ratio = len(present) / len(th.required_controls) if th.required_controls else 1.0
            applicable_ratios.append(ratio)

            if ratio >= 1.0:
                status = "covered"
                covered += 1
            elif ratio > 0.0:
                status = "partial"
                partial += 1
            else:
                status = "unmitigated"
                unmitigated += 1

            gaps.append(
                ThreatGap(
                    threat_id=th.threat_id,
                    title=th.title,
                    applicable=True,
                    base_severity=th.base_severity,
                    required_controls=th.required_controls,
                    present_controls=present,
                    missing_controls=missing,
                    coverage_ratio=round(ratio, 4),
                    status=status,
                )
            )

            for s in th.stride:
                stride_buckets[s].append(ratio)
            for o in th.owasp_llm:
                owasp_buckets[o].append(ratio)
            for m in th.mitre_atlas:
                atlas_buckets[m].append(ratio)

        def _avg(buckets: Mapping[str, List[float]]) -> Dict[str, float]:
            return {
                k: round(sum(v) / len(v), 4) if v else 1.0
                for k, v in buckets.items()
            }

        mean_cov = round(
            sum(applicable_ratios) / len(applicable_ratios), 4
        ) if applicable_ratios else 1.0

        # Sort gaps: unmitigated/partial high-severity first
        status_rank = {"unmitigated": 0, "partial": 1, "covered": 2, "not_applicable": 3}
        gaps.sort(key=lambda g: (status_rank[g.status], -g.base_severity, g.threat_id))

        return AuditReport(
            estate_id=estate.estate_id,
            applicable_threats=len(applicable_ratios),
            covered_threats=covered,
            partial_threats=partial,
            unmitigated_threats=unmitigated,
            mean_coverage_ratio=mean_cov,
            stride_coverage=_avg(stride_buckets),
            owasp_coverage=_avg(owasp_buckets),
            atlas_coverage=_avg(atlas_buckets),
            gaps=tuple(gaps),
        )

    def risk_shift_summary(self, target_mode: str) -> Dict[str, List[str]]:
        """Group threats by whether moving from managed API eliminates/introduces them."""
        buckets: Dict[str, List[str]] = {
            "eliminated": [],
            "reduced": [],
            "unchanged": [],
            "transferred": [],
            "introduced": [],
        }
        for th in self.catalogue:
            sh = th.shift_for(target_mode)
            if sh in buckets:
                buckets[sh].append(th.threat_id)
        return buckets
