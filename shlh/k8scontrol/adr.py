"""Architecture Decision Record (ADR) generator and canonical case profiles.

Encodes the three fictional Case Ledger organisations (Saffron Ledger Services,
Aldermoor Health Data GmbH, and Nilgiri Labs) plus a large-scale NVIDIA fleet
sensitivity persona, and generates reproducible Markdown/JSON ADRs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from shlh.k8scontrol.matrix import (
    CRITERIA_LABELS,
    ControlPlaneSpec,
    build_control_plane_catalogue,
)
from shlh.k8scontrol.portability import (
    FleetEconomics,
    ThreeYearCostReport,
    estimate_exit_cost,
    estimate_three_year_tco,
)
from shlh.k8scontrol.scorer import (
    HardGates,
    PerturbationResult,
    ScoringReport,
    evaluate_control_planes,
    run_weight_perturbation,
)


@dataclass(frozen=True)
class OrganisationProfile:
    """Input specification for generating a Control-Plane ADR."""

    adr_id: str
    organisation: str
    decision_date: str
    owner: str
    reviewers: str
    context_summary: str
    weights: Dict[str, float]
    gates: HardGates
    economics: FleetEconomics
    exit_probability: float
    silicon_discount_yr2_3: float
    reevaluation_triggers: List[str]


def build_case_profiles() -> Dict[str, OrganisationProfile]:
    """Return canonical synthetic profiles for Saffron Ledger, Aldermoor, Nilgiri, and Hyperscale."""
    saffron = OrganisationProfile(
        adr_id="ADR-0077-SL",
        organisation="Saffron Ledger Services (Pune & Bengaluru — synthetic)",
        decision_date="2027-04-18",
        owner="Meera Iyer (Platform Technical Owner)",
        reviewers="Arjun Rao (Head of Eng), Farah Siddiqui (CFO), Daniel Okafor (CISO), Leena Kapoor (DPO)",
        context_summary=(
            "16-GPU Kubernetes horizon across Pune production, Bengaluru staging, and "
            "EU contract-review standby; seven workloads including interactive multi-turn "
            "coding_assistant and knowledge_assistant (four shared LoRA adapters), "
            "2.2x month-end tax_notice_triage surges, 45 engineers, USD 2,829/FTE-month, "
            "and a contractual 30-working-day EU continuity exit clause."
        ),
        weights={
            "prefix_kv_routing": 0.20,
            "lora_multiplexing": 0.14,
            "disaggregated_pd": 0.12,
            "multinode_orchestration": 0.10,
            "scale_to_zero": 0.06,
            "hardware_portability": 0.10,
            "vendor_independence": 0.11,
            "operational_simplicity": 0.11,
            "airgap_sovereignty": 0.06,
        },
        gates=HardGates(
            require_osi_only=False,
            require_airgap_clean=False,
            max_ops_fte=0.70,  # Cannot consume >0.70 FTE on control-plane toil alone
            max_exit_working_days=30.0,  # Tomás Ferreira's EU continuity clause
        ),
        economics=FleetEconomics(
            organisation="Saffron Ledger Services",
            gpu_count=16,
            gpu_monthly_cost_usd=2850.0,  # Synthetic reserved H100-class planning band
            fte_monthly_cost_usd=2829.0,  # Case Ledger S-0021 mid-band loaded rate
            dual_run_overlap_gpu_fraction=0.50,
            exit_parallelism_engineers=2.0,
            max_exit_working_days=30.0,
            inr_per_usd=90.0,
        ),
        exit_probability=0.35,
        silicon_discount_yr2_3=0.15,
        reevaluation_triggers=[
            "Fleet grows past 64 homogeneous NVIDIA GPUs with >40% long-context (>32k) traffic where Dynamo's SLA P/D planner justifies NATS+etcd overhead.",
            "Saffron adds >=10 non-LLM tabular/vision ML models requiring unified ModelMesh/InferenceGraph pipelines (re-evaluate KServe).",
            "LLM workloads expand into complex stateful Python multi-agent DAGs co-scheduled with RLVR training on the same GPU pool (re-evaluate Ray Serve LLM).",
            "Exit rehearsal time exceeds 22 working days (>73% of the 30-day EU continuity ceiling).",
        ],
    )

    aldermoor = OrganisationProfile(
        adr_id="ADR-0077-AH",
        organisation="Aldermoor Health Data GmbH (Leipzig EU Air-Gap — synthetic)",
        decision_date="2027-04-20",
        owner="Air-Gap Platform Lead & Change Control Board",
        reviewers="Clinical Data Protection Officer, Security Architecture Board",
        context_summary=(
            "Single air-gapped 8x H100-class node running two static 4-GPU replicas of "
            "gpt-oss-120b for health-records summarisation; strict OSI-only licence rule, "
            "zero outbound egress verified by firewall proof, signed SHA-256 weight and "
            "container manifests, conservative change board, and 60-working-day exit limit."
        ),
        weights={
            "prefix_kv_routing": 0.05,
            "lora_multiplexing": 0.01,
            "disaggregated_pd": 0.01,
            "multinode_orchestration": 0.04,
            "scale_to_zero": 0.01,
            "hardware_portability": 0.12,
            "vendor_independence": 0.16,
            "operational_simplicity": 0.34,
            "airgap_sovereignty": 0.26,
        },
        gates=HardGates(
            require_osi_only=True,
            require_airgap_clean=True,
            max_ops_fte=0.45,
            max_crd_count=4,  # Change board caps third-party CRD surface in air gap
            max_exit_working_days=60.0,
        ),
        economics=FleetEconomics(
            organisation="Aldermoor Health Data GmbH",
            gpu_count=8,
            gpu_monthly_cost_usd=3200.0,  # Amortised sovereign on-prem H100-class planning band
            fte_monthly_cost_usd=9500.0,  # Synthetic EU loaded platform engineer rate
            dual_run_overlap_gpu_fraction=0.25,
            exit_parallelism_engineers=1.5,
            max_exit_working_days=60.0,
            inr_per_usd=90.0,
        ),
        exit_probability=0.20,
        silicon_discount_yr2_3=0.10,
        reevaluation_triggers=[
            "Air-gapped estate expands to >=2 nodes (>=4 replicas) and multi-turn analyst chat causes >25% wasted prefill FLOPs -> promote to llm-d Path 1 (GAIE EPP only).",
            "Change board approves a second sovereign cluster on AMD ROCm hardware -> validate OCI images and LWS manifests remain hardware-agnostic.",
            "Any upstream Kubernetes minor release deprecates LeaderWorkerSet API versions without an OSI-compatible migration path.",
        ],
    )

    nilgiri = OrganisationProfile(
        adr_id="ADR-0077-NL",
        organisation="Nilgiri Labs (Coimbatore Startup — synthetic)",
        decision_date="2027-04-21",
        owner="Co-founder / Lead Engineer",
        reviewers="Engineering Team (6 staff total)",
        context_summary=(
            "Six-person developer-tools startup running four MacBook Pro M5 Pro 24 GB "
            "laptops, one desk-side 128 GB unified-memory box, and USD 1,900/month API "
            "spend. Operating-capacity gate caps inference platform ops at 0.15 FTE "
            "(no dedicated platform engineer, no 4-person Kubernetes on-call rota)."
        ),
        weights={
            "prefix_kv_routing": 0.12,
            "lora_multiplexing": 0.08,
            "disaggregated_pd": 0.04,
            "multinode_orchestration": 0.04,
            "scale_to_zero": 0.14,
            "hardware_portability": 0.12,
            "vendor_independence": 0.12,
            "operational_simplicity": 0.30,
            "airgap_sovereignty": 0.04,
        },
        gates=HardGates(
            require_osi_only=False,
            require_airgap_clean=False,
            max_ops_fte=0.15,  # Hard operating-capacity gate from Chapter 3
        ),
        economics=FleetEconomics(
            organisation="Nilgiri Labs",
            gpu_count=1,
            gpu_monthly_cost_usd=1800.0,
            fte_monthly_cost_usd=2829.0,
            dual_run_overlap_gpu_fraction=0.50,
            exit_parallelism_engineers=1.0,
            max_exit_working_days=15.0,
            inr_per_usd=90.0,
        ),
        exit_probability=0.50,
        silicon_discount_yr2_3=0.15,
        reevaluation_triggers=[
            "Monthly self-hosted + API inference spend exceeds USD 15,000/month AND team grows past 18 engineers with >=2 dedicated infrastructure owners.",
            "Enterprise customers mandate multi-replica SLA >=99.9% with isolated per-tenant LoRA serving on dedicated GPUs.",
        ],
    )

    # Contrast profile: Large homogeneous 128-GPU NVIDIA factory chasing peak disaggregated goodput
    nv_factory = OrganisationProfile(
        adr_id="ADR-0077-NV128",
        organisation="Reference 128-GPU Homogeneous NVIDIA Factory (synthetic benchmark)",
        decision_date="2027-04-22",
        owner="Inference Infrastructure Architect",
        reviewers="Fleet Capacity & GPU Efficiency Committee",
        context_summary=(
            "128-GPU homogeneous NVIDIA Hopper/Blackwell RDMA cluster serving ultra-long "
            "context (>32k) and wide-EP MoE models with a dedicated 8-engineer platform team "
            "where disaggregated P/D throughput per GPU-dollar outweighs multi-silicon portability."
        ),
        weights={
            "prefix_kv_routing": 0.30,
            "lora_multiplexing": 0.01,
            "disaggregated_pd": 0.40,
            "multinode_orchestration": 0.22,
            "scale_to_zero": 0.005,
            "hardware_portability": 0.01,
            "vendor_independence": 0.02,
            "operational_simplicity": 0.03,
            "airgap_sovereignty": 0.005,
        },
        gates=HardGates(
            require_osi_only=True,
            require_airgap_clean=False,
            max_ops_fte=1.20,
        ),
        economics=FleetEconomics(
            organisation="Reference 128-GPU NVIDIA Factory",
            gpu_count=128,
            gpu_monthly_cost_usd=2600.0,
            fte_monthly_cost_usd=12000.0,
            dual_run_overlap_gpu_fraction=0.25,
            exit_parallelism_engineers=4.0,
            max_exit_working_days=60.0,
            inr_per_usd=90.0,
        ),
        exit_probability=0.20,
        silicon_discount_yr2_3=0.05,
        reevaluation_triggers=[
            "Corporate procurement mandates multi-vendor silicon (>=25% AMD Instinct or custom ASIC capacity).",
            "NATS/etcd control-plane incident rate exceeds 2 Sev-2 events per quarter.",
        ],
    )

    return {
        "saffron": saffron,
        "aldermoor": aldermoor,
        "nilgiri": nilgiri,
        "nv_factory": nv_factory,
    }


@dataclass(frozen=True)
class ADRBundle:
    """Full quantitative decision bundle and rendered Markdown ADR."""

    profile: OrganisationProfile
    scoring: ScoringReport
    perturbations: List[PerturbationResult]
    tco_by_key: Dict[str, ThreeYearCostReport]
    markdown: str


def generate_adr(
    profile: OrganisationProfile,
    catalogue: Optional[Dict[str, ControlPlaneSpec]] = None,
    epsilons: Tuple[float, ...] = (0.10, 0.25, 0.40),
    trials: int = 2000,
    seed: int = 20261203,
) -> ADRBundle:
    """Evaluate all control planes for `profile` and render a formal ADR."""
    cat = catalogue if catalogue is not None else build_control_plane_catalogue()

    exit_days_map = {
        k: estimate_exit_cost(spec, profile.economics).exit_duration_working_days
        for k, spec in cat.items()
    }
    scoring = evaluate_control_planes(
        organisation=profile.organisation,
        catalogue=cat,
        weights=profile.weights,
        gates=profile.gates,
        gpu_count=profile.economics.gpu_count,
        exit_days_by_key=exit_days_map,
    )
    perturbations = [
        run_weight_perturbation(
            catalogue=cat,
            weights=profile.weights,
            gates=profile.gates,
            gpu_count=profile.economics.gpu_count,
            epsilon=eps,
            trials=trials,
            seed=seed,
            exit_days_by_key=exit_days_map,
        )
        for eps in epsilons
    ]
    tco_by_key = {
        k: estimate_three_year_tco(
            spec,
            profile.economics,
            exit_probability=profile.exit_probability,
            silicon_discount_yr2_3=profile.silicon_discount_yr2_3,
        )
        for k, spec in cat.items()
    }

    md = _render_adr_markdown(profile, cat, scoring, perturbations, tco_by_key)
    return ADRBundle(
        profile=profile,
        scoring=scoring,
        perturbations=perturbations,
        tco_by_key=tco_by_key,
        markdown=md,
    )


def _render_adr_markdown(
    profile: OrganisationProfile,
    catalogue: Dict[str, ControlPlaneSpec],
    scoring: ScoringReport,
    perturbations: List[PerturbationResult],
    tco_by_key: Dict[str, ThreeYearCostReport],
) -> str:
    lines: List[str] = []
    lines.append(f"# {profile.adr_id}: Kubernetes Inference Control-Plane Selection")
    lines.append(f"- **Organisation:** {profile.organisation}")
    lines.append(f"- **Date:** {profile.decision_date}")
    lines.append(f"- **Owner:** {profile.owner}")
    lines.append(f"- **Reviewers:** {profile.reviewers}")
    if scoring.winner_key is None:
        decision_str = "NO KUBERNETES CONTROL PLANE (All candidates disqualified by hard gates; remain on single-node systemd / managed serverless)"
    else:
        win_spec = catalogue[scoring.winner_key]
        win_eval = next(e for e in scoring.evaluations if e.key == scoring.winner_key)
        decision_str = (
            f"ADOPT {win_spec.name} (Score {win_eval.weighted_score:.2f}/10.00; "
            f"Ops {win_eval.ops_fte:.3f} FTE; 3-yr Risk-Adjusted TCO "
            f"USD {tco_by_key[scoring.winner_key].risk_adjusted_3yr_usd:,.0f})"
        )
    lines.append(f"- **Decision:** {decision_str}")
    lines.append("")
    lines.append("## 1. Context")
    lines.append(profile.context_summary)
    lines.append("")
    lines.append("## 2. Candidate Evaluation & Hard-Gate Audit")
    lines.append(
        "| Control Plane | Status | Rank | Weighted Score | Ops FTE | Exit Days | 3-Yr Risk-Adj USD |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for ev in scoring.evaluations:
        tco = tco_by_key[ev.key]
        status = "ELIGIBLE" if ev.eligible else f"DISQUALIFIED ({'; '.join(ev.failed_gates)})"
        rank_str = str(ev.rank) if ev.rank is not None else "-"
        lines.append(
            f"| {ev.short_name} | {status} | {rank_str} | {ev.weighted_score:.2f} | "
            f"{ev.ops_fte:.3f} | {tco.exit_breakdown.exit_duration_working_days:.1f} | "
            f"{tco.risk_adjusted_3yr_usd:,.0f} |"
        )
    lines.append("")
    if scoring.winner_key is not None:
        lines.append("## 3. Sensitivity & Rank-Reversal Boundaries")
        for p in perturbations:
            lines.append(
                f"- Perturbation +/-{int(p.epsilon * 100)}% ({p.trials} trials, seed {p.seed}): "
                f"winner `{p.nominal_winner}` holds rank #1 in {p.winner_win_rate * 100:.1f}% of trials "
                f"(mean top-2 margin {p.mean_margin_top2:.3f})."
            )
        lines.append("")
        lines.append("Critical single-criterion OAT flip thresholds:")
        for th in scoring.oat_thresholds:
            label = CRITERIA_LABELS[th.criterion]
            if th.critical_weight is None:
                lines.append(
                    f"- {label} (nominal {th.nominal_weight:.2f}): rank-invariant across [0.00, 1.00]."
                )
            else:
                lines.append(
                    f"- {label} (nominal {th.nominal_weight:.2f}): flips to `{th.overtaking_candidate}` "
                    f"at weight {th.critical_weight:.3f} ({th.direction} of {abs(th.delta_weight):.3f})."
                )
        lines.append("")
    lines.append("## 4. Re-Evaluation Triggers")
    for trig in profile.reevaluation_triggers:
        lines.append(f"- {trig}")
    lines.append("")
    return "\n".join(lines)
