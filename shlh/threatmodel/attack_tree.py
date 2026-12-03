"""Quantitative AND/OR attack-tree solver, common-cause beta-factor & ROSI engine.

Implements exact bottom-up probability and cost-to-attack propagation over
hierarchical AND/OR attack trees, minimal cut-set enumeration, common-cause
failure coupling (beta-factor adjustment), Annualised Loss Expectancy (ALE),
and Return on Security Investment (ROSI) across four deployment architectures:

  1. managed_api         — Commercial API baseline (Saffron Ledger Oct 2026)
  2. cloud_k8s_baseline  — Self-hosted cloud K8s without full hardening (Saffron T3)
  3. cloud_k8s_hardened  — Self-hosted cloud K8s with full control bundle (Saffron T3/T4)
  4. airgapped_onprem    — Air-gapped 8x H100 on-prem (Aldermoor Health Data GmbH T5)
  5. deskside_box        — Desk-side 128 GB unified memory (Nilgiri Labs T2)

All probabilities, attacker costs, SLEs and control budgets are synthetic case
assumptions constructed for Unit 87 and verified in Lab O (Tier T0 CPU).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Mapping, Sequence, Set, Tuple


@dataclass(frozen=True)
class Control:
    """A defensive control reducing leaf compromise probability and raising attack cost."""

    control_id: str
    name: str
    prob_reduction: float  # e_m in [0, 1): multiplies leaf p by (1 - e_m)
    cost_barrier_usd: float  # additive USD cost imposed on attacker
    annual_opex_usd: float  # annualised engineering + tooling cost to operate
    failure_domain: str  # e.g., k8s_control_plane, supply_chain, hardware_tee, network, legal

    def __post_init__(self) -> None:
        if not (0.0 <= self.prob_reduction < 1.0):
            raise ValueError(f"prob_reduction must be in [0, 1), got {self.prob_reduction}")
        if self.cost_barrier_usd < 0.0:
            raise ValueError(f"cost_barrier_usd must be >= 0, got {self.cost_barrier_usd}")
        if self.annual_opex_usd < 0.0:
            raise ValueError(f"annual_opex_usd must be >= 0, got {self.annual_opex_usd}")


@dataclass(frozen=True)
class AttackNode:
    """Node in an AND/OR attack tree."""

    node_id: str
    name: str
    gate: str  # "LEAF", "OR", "AND"
    base_prob: float = 0.0  # annualised probability for LEAF
    base_cost_usd: float = 0.0  # attacker cost in USD for LEAF
    control_ids: Tuple[str, ...] = ()  # mitigating controls for LEAF
    children: Tuple["AttackNode", ...] = ()
    common_cause_beta: float = 0.0  # beta in [0, 1] for AND gates sharing a failure domain

    def __post_init__(self) -> None:
        if self.gate not in {"LEAF", "OR", "AND"}:
            raise ValueError(f"Invalid gate {self.gate!r} on node {self.node_id}")
        if self.gate == "LEAF":
            if self.children:
                raise ValueError(f"LEAF node {self.node_id} cannot have children")
            if not (0.0 <= self.base_prob <= 1.0):
                raise ValueError(f"base_prob must be in [0, 1], got {self.base_prob}")
            if self.base_cost_usd < 0.0:
                raise ValueError(f"base_cost_usd must be >= 0, got {self.base_cost_usd}")
        else:
            if not self.children:
                raise ValueError(f"{self.gate} node {self.node_id} must have >= 1 child")
            if not (0.0 <= self.common_cause_beta <= 1.0):
                raise ValueError(
                    f"common_cause_beta must be in [0, 1], got {self.common_cause_beta}"
                )


@dataclass(frozen=True)
class NodeMetrics:
    """Evaluated inherent and residual metrics for a single tree node."""

    node_id: str
    name: str
    gate: str
    inherent_prob: float
    residual_prob: float
    naive_independent_prob: float
    inherent_cost_usd: float
    residual_cost_usd: float


@dataclass(frozen=True)
class TreeEvaluation:
    """Complete evaluation of an attack tree under an active control set."""

    root_id: str
    root_name: str
    inherent_prob: float
    residual_prob: float
    naive_independent_prob: float
    beta_illusion_gap: float
    inherent_cost_usd: float
    residual_cost_usd: float
    cheapest_path: Tuple[str, ...]
    dominant_prob_path: Tuple[str, ...]
    min_cut_sets: Tuple[Tuple[str, ...], ...]
    node_metrics: Dict[str, NodeMetrics]


def canonical_controls() -> Dict[str, Control]:
    """Return the canonical control catalogue with synthetic effectiveness & annual OPEX."""
    ctrls = (
        Control(
            control_id="CTRL-GW-AUTH",
            name="Central AI Gateway (OIDC/mTLS, tenant JWT, request ledger)",
            prob_reduction=0.60,
            cost_barrier_usd=15_000.0,
            annual_opex_usd=24_000.0,
            failure_domain="gateway_iam",
        ),
        Control(
            control_id="CTRL-DPA-ZDR",
            name="Contractual zero-data-retention DPA & regional pinning",
            prob_reduction=0.50,
            cost_barrier_usd=20_000.0,
            annual_opex_usd=9_000.0,
            failure_domain="legal_vendor",
        ),
        Control(
            control_id="CTRL-RAG-ACL",
            name="Row-level RAG tenant ACL enforcement & index-time metadata signing",
            prob_reduction=0.75,
            cost_barrier_usd=22_000.0,
            annual_opex_usd=18_000.0,
            failure_domain="app_rag",
        ),
        Control(
            control_id="CTRL-KV-ISO",
            name="Per-tenant KV prefix-cache isolation / tenant-salted radix keys",
            prob_reduction=0.80,
            cost_barrier_usd=35_000.0,
            annual_opex_usd=15_000.0,
            failure_domain="inference_runtime",
        ),
        Control(
            control_id="CTRL-WEIGHT-SIGN",
            name="Signed sha256 manifest, SafeTensors-only, Cosign & offline wheelhouse",
            prob_reduction=0.85,
            cost_barrier_usd=55_000.0,
            annual_opex_usd=21_000.0,
            failure_domain="supply_chain",
        ),
        Control(
            control_id="CTRL-K8S-HARDEN",
            name="K8s Pod Security Restricted, Cilium eBPF NetworkPolicy, RBAC & MIG",
            prob_reduction=0.75,
            cost_barrier_usd=45_000.0,
            annual_opex_usd=36_000.0,
            failure_domain="k8s_control_plane",
        ),
        Control(
            control_id="CTRL-EGRESS-DENY",
            name="Default-deny egress firewall + verified zero-egress proof",
            prob_reduction=0.80,
            cost_barrier_usd=30_000.0,
            annual_opex_usd=14_000.0,
            failure_domain="network",
        ),
        Control(
            control_id="CTRL-KMS-HSM",
            name="Customer-managed HSM/KMS envelope encryption & short-lived certs",
            prob_reduction=0.75,
            cost_barrier_usd=40_000.0,
            annual_opex_usd=22_000.0,
            failure_domain="secrets_kms",
        ),
        Control(
            control_id="CTRL-OUT-VAL",
            name="Strict schema validation, output sanitisation & read-only tool scopes",
            prob_reduction=0.70,
            cost_barrier_usd=18_000.0,
            annual_opex_usd=16_000.0,
            failure_domain="app_guardrail",
        ),
        Control(
            control_id="CTRL-RATE-BUDGET",
            name="Per-tenant token/reasoning-budget caps, admission queue & KV ceiling",
            prob_reduction=0.75,
            cost_barrier_usd=25_000.0,
            annual_opex_usd=12_000.0,
            failure_domain="gateway_iam",
        ),
        Control(
            control_id="CTRL-AUDIT-WORM",
            name="Immutable WORM audit log, dual-person approval & anomaly alerting",
            prob_reduction=0.65,
            cost_barrier_usd=30_000.0,
            annual_opex_usd=19_000.0,
            failure_domain="audit_ops",
        ),
        Control(
            control_id="CTRL-CC-TEE",
            name="Confidential GPU (H100 CC / TDX) with remote attestation KMS release",
            prob_reduction=0.80,
            cost_barrier_usd=120_000.0,
            annual_opex_usd=48_000.0,
            failure_domain="hardware_tee",
        ),
        Control(
            control_id="CTRL-AIRGAP-PHYS",
            name="Physical cage security, one-way airlock & two-person change board",
            prob_reduction=0.85,
            cost_barrier_usd=95_000.0,
            annual_opex_usd=42_000.0,
            failure_domain="physical_airgap",
        ),
    )
    return {c.control_id: c for c in ctrls}


def _minimise_cut_sets(sets: Iterable[FrozenSet[str]]) -> Tuple[Tuple[str, ...], ...]:
    """Remove supersets to retain only minimal cut sets, sorted deterministically."""
    unique = sorted(set(sets), key=lambda s: (len(s), sorted(s)))
    minimal: List[FrozenSet[str]] = []
    for candidate in unique:
        if not any(existing.issubset(candidate) for existing in minimal):
            minimal.append(candidate)
    return tuple(tuple(sorted(s)) for s in minimal)


def compute_min_cut_sets(node: AttackNode) -> Tuple[Tuple[str, ...], ...]:
    """Compute minimal cut sets of an AND/OR attack tree."""
    if node.gate == "LEAF":
        return ((node.node_id,),)
    child_sets = [compute_min_cut_sets(ch) for ch in node.children]
    if node.gate == "OR":
        combined: List[FrozenSet[str]] = []
        for cs in child_sets:
            for item in cs:
                combined.append(frozenset(item))
        return _minimise_cut_sets(combined)
    # AND gate: Cartesian union across all children
    acc: List[FrozenSet[str]] = [frozenset()]
    for cs in child_sets:
        next_acc: List[FrozenSet[str]] = []
        for left in acc:
            for right in cs:
                next_acc.append(left | frozenset(right))
        acc = list(set(next_acc))
    return _minimise_cut_sets(acc)


def evaluate_tree(
    root: AttackNode,
    active_control_ids: Sequence[str],
    control_catalogue: Mapping[str, Control] | None = None,
    beta_override: float | None = None,
) -> TreeEvaluation:
    """Evaluate inherent and residual probability, attack cost, paths and cut sets.

    Propagation equations:
      LEAF i:
        p_res(i) = p_inh(i) * prod_{m in active(i)} (1 - e_m)
        c_res(i) = c_inh(i) + sum_{m in active(i)} Delta_c_m
      OR gate v over children C(v):
        P(v) = 1 - prod_{k in C(v)} (1 - P(k))
        C(v) = min_{k in C(v)} C(k)
      AND gate v over children C(v) with common-cause factor beta in [0, 1]:
        P_indep(v) = prod_{k in C(v)} P(k)
        P_beta(v)  = (1 - beta) * P_indep(v) + beta * min_{k in C(v)} P(k)
        C(v)       = sum_{k in C(v)} C(k)
    """
    catalogue = control_catalogue if control_catalogue is not None else canonical_controls()
    active_set: Set[str] = set(active_control_ids)
    metrics: Dict[str, NodeMetrics] = {}

    def _eval(node: AttackNode) -> Tuple[float, float, float, float, float, Tuple[str, ...], Tuple[str, ...]]:
        if node.gate == "LEAF":
            p_inh = node.base_prob
            c_inh = node.base_cost_usd
            p_res = p_inh
            c_res = c_inh
            for cid in node.control_ids:
                if cid in active_set:
                    ctrl = catalogue[cid]
                    p_res *= (1.0 - ctrl.prob_reduction)
                    c_res += ctrl.cost_barrier_usd
            p_naive = p_res
            metrics[node.node_id] = NodeMetrics(
                node_id=node.node_id,
                name=node.name,
                gate="LEAF",
                inherent_prob=p_inh,
                residual_prob=p_res,
                naive_independent_prob=p_naive,
                inherent_cost_usd=c_inh,
                residual_cost_usd=c_res,
            )
            return p_inh, p_res, p_naive, c_inh, c_res, (node.node_id,), (node.node_id,)

        child_results = [_eval(ch) for ch in node.children]
        if node.gate == "OR":
            # Probabilities: 1 - prod(1 - p_k)
            p_inh = 1.0
            p_res = 1.0
            p_naive = 1.0
            for cr in child_results:
                p_inh *= (1.0 - cr[0])
                p_res *= (1.0 - cr[1])
                p_naive *= (1.0 - cr[2])
            p_inh = 1.0 - p_inh
            p_res = 1.0 - p_res
            p_naive = 1.0 - p_naive

            c_inh = min(cr[3] for cr in child_results)
            cheapest_child = min(child_results, key=lambda cr: (cr[4], cr[5]))
            c_res = cheapest_child[4]
            cheapest_path = cheapest_child[5]

            dom_child = max(child_results, key=lambda cr: (cr[1], -cr[4]))
            dom_path = dom_child[6]
        else:
            # AND gate
            beta = node.common_cause_beta if beta_override is None else beta_override
            if not (0.0 <= beta <= 1.0):
                raise ValueError(f"beta_override must be in [0, 1], got {beta}")

            prod_inh = 1.0
            prod_res = 1.0
            prod_naive = 1.0
            for cr in child_results:
                prod_inh *= cr[0]
                prod_res *= cr[1]
                prod_naive *= cr[2]

            min_inh = min(cr[0] for cr in child_results)
            min_res = min(cr[1] for cr in child_results)

            p_inh = (1.0 - beta) * prod_inh + beta * min_inh
            p_res = (1.0 - beta) * prod_res + beta * min_res
            p_naive = prod_naive

            c_inh = sum(cr[3] for cr in child_results)
            c_res = sum(cr[4] for cr in child_results)

            cheapest_path = tuple(lid for cr in child_results for lid in cr[5])
            dom_path = tuple(lid for cr in child_results for lid in cr[6])

        metrics[node.node_id] = NodeMetrics(
            node_id=node.node_id,
            name=node.name,
            gate=node.gate,
            inherent_prob=p_inh,
            residual_prob=p_res,
            naive_independent_prob=p_naive,
            inherent_cost_usd=c_inh,
            residual_cost_usd=c_res,
        )
        return p_inh, p_res, p_naive, c_inh, c_res, cheapest_path, dom_path

    p_inh, p_res, p_naive, c_inh, c_res, cheap_path, dom_path = _eval(root)
    return TreeEvaluation(
        root_id=root.node_id,
        root_name=root.name,
        inherent_prob=p_inh,
        residual_prob=p_res,
        naive_independent_prob=p_naive,
        beta_illusion_gap=p_res - p_naive,
        inherent_cost_usd=c_inh,
        residual_cost_usd=c_res,
        cheapest_path=cheap_path,
        dominant_prob_path=dom_path,
        min_cut_sets=compute_min_cut_sets(root),
        node_metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Five Canonical Attack Trees Parameterised by Deployment Mode
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskScenario:
    """A root threat goal paired with its Single Loss Expectancy (SLE) and attack tree."""

    goal_id: str
    title: str
    sle_usd: float
    tree: AttackNode


def build_estate_scenarios(mode: str) -> Tuple[RiskScenario, ...]:
    """Build the 5 canonical attack trees (G1-G5) for a deployment mode.

    Modes:
      - 'managed_api'        (Saffron Ledger Oct 2026 commercial API baseline)
      - 'cloud_k8s_baseline' (Saffron Ledger self-hosted K8s before hardening)
      - 'cloud_k8s_hardened' (Saffron Ledger self-hosted K8s after hardening)
      - 'airgapped_onprem'   (Aldermoor Health Data GmbH 8x H100 air-gapped)
      - 'deskside_box'       (Nilgiri Labs 128 GB unified memory office box)

    SLEs (synthetic planning assumptions):
      - Saffron Ledger (USD 41M revenue): G1 USD 2.2M, G2 USD 1.6M, G3 USD 1.8M, G4 USD 1.2M, G5 USD 0.6M
      - Aldermoor (EU clinical records):  G1 USD 3.5M, G2 USD 2.0M, G3 USD 2.4M, G4 USD 1.0M, G5 USD 0.9M
      - Nilgiri Labs (USD 660k/yr ARR):   G1 USD 0.28M, G2 USD 0.22M, G3 USD 0.16M, G4 USD 0.25M, G5 USD 0.12M
    """
    if mode not in {
        "managed_api",
        "cloud_k8s_baseline",
        "cloud_k8s_hardened",
        "airgapped_onprem",
        "deskside_box",
    }:
        raise ValueError(f"Unsupported deployment mode: {mode}")

    if mode in {"managed_api", "cloud_k8s_baseline", "cloud_k8s_hardened"}:
        sles = {
            "G1": 2_200_000.0,
            "G2": 1_600_000.0,
            "G3": 1_800_000.0,
            "G4": 1_200_000.0,
            "G5": 600_000.0,
        }
    elif mode == "airgapped_onprem":
        sles = {
            "G1": 3_500_000.0,
            "G2": 2_000_000.0,
            "G3": 2_400_000.0,
            "G4": 1_000_000.0,
            "G5": 900_000.0,
        }
    else:  # deskside_box (Nilgiri Labs)
        sles = {
            "G1": 280_000.0,
            "G2": 220_000.0,
            "G3": 160_000.0,
            "G4": 250_000.0,
            "G5": 120_000.0,
        }

    # --- G1: Client Prompt & Document Exfiltration ---
    if mode == "managed_api":
        g1_tree = AttackNode(
            node_id="G1",
            name="Exfiltrate client prompts & sensitive documents",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G1-VENDOR",
                    name="Vendor compulsion, silent retention or provider breach (A5)",
                    gate="LEAF",
                    base_prob=0.14,
                    base_cost_usd=35_000.0,
                    control_ids=("CTRL-DPA-ZDR",),
                ),
                AttackNode(
                    node_id="G1-INJECT",
                    name="Indirect prompt injection exfiltrating context via tool/link (A1)",
                    gate="AND",
                    common_cause_beta=0.15,
                    children=(
                        AttackNode(
                            node_id="G1-INJ-PAYLOAD",
                            name="Plant adversarial instructions in client PDF/invoice",
                            gate="LEAF",
                            base_prob=0.45,
                            base_cost_usd=2_500.0,
                            control_ids=("CTRL-OUT-VAL",),
                        ),
                        AttackNode(
                            node_id="G1-INJ-EGRESS",
                            name="Abuse gateway/tool egress to leak extracted fields",
                            gate="LEAF",
                            base_prob=0.35,
                            base_cost_usd=6_000.0,
                            control_ids=("CTRL-GW-AUTH", "CTRL-EGRESS-DENY"),
                        ),
                    ),
                ),
                AttackNode(
                    node_id="G1-KEY",
                    name="Stolen API key replaying transcripts or logs (A2)",
                    gate="LEAF",
                    base_prob=0.12,
                    base_cost_usd=8_000.0,
                    control_ids=("CTRL-GW-AUTH", "CTRL-AUDIT-WORM"),
                ),
            ),
        )
    elif mode in {"cloud_k8s_baseline", "cloud_k8s_hardened"}:
        g1_tree = AttackNode(
            node_id="G1",
            name="Exfiltrate client prompts & sensitive documents",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G1-HYPER",
                    name="Cloud provider hypervisor / GPU VRAM snooping or legal reach (A5)",
                    gate="LEAF",
                    base_prob=0.05,
                    base_cost_usd=110_000.0,
                    control_ids=("CTRL-CC-TEE",),
                ),
                AttackNode(
                    node_id="G1-K8S-LATERAL",
                    name="Compromise K8s pod and exfiltrate transcripts or KV buffers (A1/A2)",
                    gate="AND",
                    common_cause_beta=0.20,
                    children=(
                        AttackNode(
                            node_id="G1-POD-FOOTHOLD",
                            name="Gain foothold in gateway or inference pod",
                            gate="LEAF",
                            base_prob=0.28,
                            base_cost_usd=14_000.0,
                            control_ids=("CTRL-K8S-HARDEN", "CTRL-GW-AUTH"),
                        ),
                        AttackNode(
                            node_id="G1-POD-EXFIL",
                            name="Exfiltrate plaintext prompts over cluster egress",
                            gate="LEAF",
                            base_prob=0.40,
                            base_cost_usd=5_000.0,
                            control_ids=("CTRL-EGRESS-DENY", "CTRL-KMS-HSM"),
                        ),
                    ),
                ),
                AttackNode(
                    node_id="G1-INSIDER",
                    name="Malicious admin dumps audit SQLite/S3 transcripts (A3)",
                    gate="LEAF",
                    base_prob=0.10,
                    base_cost_usd=4_000.0,
                    control_ids=("CTRL-KMS-HSM", "CTRL-AUDIT-WORM"),
                ),
            ),
        )
    elif mode == "airgapped_onprem":
        g1_tree = AttackNode(
            node_id="G1",
            name="Exfiltrate clinical prompts & health records",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G1-AG-INSIDER",
                    name="Malicious insider extracts records via removable media (A3)",
                    gate="AND",
                    common_cause_beta=0.15,
                    children=(
                        AttackNode(
                            node_id="G1-AG-ACCESS",
                            name="Query or dump unencrypted analyst transcripts",
                            gate="LEAF",
                            base_prob=0.18,
                            base_cost_usd=5_000.0,
                            control_ids=("CTRL-KMS-HSM", "CTRL-AUDIT-WORM"),
                        ),
                        AttackNode(
                            node_id="G1-AG-CARRY",
                            name="Bypass physical cage and two-person exit control",
                            gate="LEAF",
                            base_prob=0.20,
                            base_cost_usd=20_000.0,
                            control_ids=("CTRL-AIRGAP-PHYS",),
                        ),
                    ),
                ),
                AttackNode(
                    node_id="G1-AG-TELEMETRY",
                    name="Covert/misconfigured telemetry attempt caught only at perimeter (A4)",
                    gate="LEAF",
                    base_prob=0.04,
                    base_cost_usd=50_000.0,
                    control_ids=("CTRL-EGRESS-DENY", "CTRL-AIRGAP-PHYS"),
                ),
            ),
        )
    else:  # deskside_box (Nilgiri Labs)
        g1_tree = AttackNode(
            node_id="G1",
            name="Exfiltrate source code & customer diffs from desk-side host",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G1-DS-VPN",
                    name="Compromised laptop or VPN credential reads unencrypted box logs (A2)",
                    gate="LEAF",
                    base_prob=0.22,
                    base_cost_usd=6_000.0,
                    control_ids=("CTRL-GW-AUTH", "CTRL-KMS-HSM"),
                ),
                AttackNode(
                    node_id="G1-DS-PHYS",
                    name="Physical theft or tampering of office 128 GB box (A3/A1)",
                    gate="LEAF",
                    base_prob=0.12,
                    base_cost_usd=3_000.0,
                    control_ids=("CTRL-AIRGAP-PHYS", "CTRL-KMS-HSM"),
                ),
            ),
        )

    # --- G2: Supply-Chain Weight / Runtime Compromise ---
    if mode == "managed_api":
        g2_tree = AttackNode(
            node_id="G2",
            name="Compromise model integrity via upstream supply chain",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G2-API-SDK",
                    name="Compromised client SDK / Python dependency on customer side (A4)",
                    gate="LEAF",
                    base_prob=0.06,
                    base_cost_usd=25_000.0,
                    control_ids=("CTRL-WEIGHT-SIGN",),
                ),
                AttackNode(
                    node_id="G2-API-SILENT",
                    name="Silent upstream vendor model weight/quantisation swap (A5)",
                    gate="LEAF",
                    base_prob=0.08,
                    base_cost_usd=40_000.0,
                    control_ids=("CTRL-OUT-VAL",),
                ),
            ),
        )
    else:
        base_weight_p = 0.22 if mode == "deskside_box" else (0.16 if mode == "airgapped_onprem" else 0.20)
        base_rt_p = 0.24 if mode == "deskside_box" else (0.12 if mode == "airgapped_onprem" else 0.18)
        g2_tree = AttackNode(
            node_id="G2",
            name="Compromise weights, chat template or serving container (A4)",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G2-WEIGHT-POISON",
                    name="Malicious SafeTensors/GGUF/pickle checkpoint or Jinja2 SSTI",
                    gate="AND",
                    common_cause_beta=0.18,
                    children=(
                        AttackNode(
                            node_id="G2-UPSTREAM-TAMPER",
                            name="Tamper community model repo or conversion commit",
                            gate="LEAF",
                            base_prob=base_weight_p,
                            base_cost_usd=10_000.0,
                            control_ids=("CTRL-WEIGHT-SIGN",),
                        ),
                        AttackNode(
                            node_id="G2-LOAD-EXEC",
                            name="Trigger code execution or backdoor during model load",
                            gate="LEAF",
                            base_prob=0.45,
                            base_cost_usd=8_000.0,
                            control_ids=("CTRL-K8S-HARDEN", "CTRL-WEIGHT-SIGN"),
                        ),
                    ),
                ),
                AttackNode(
                    node_id="G2-CONTAINER-WHEEL",
                    name="Trojanised vLLM/Ollama image or PyPI wheel in serving build",
                    gate="LEAF",
                    base_prob=base_rt_p,
                    base_cost_usd=18_000.0,
                    control_ids=("CTRL-WEIGHT-SIGN", "CTRL-EGRESS-DENY"),
                ),
            ),
        )

    # --- G3: Multi-Tenant / Cross-Client Isolation Breach ---
    if mode == "managed_api":
        g3_tree = AttackNode(
            node_id="G3",
            name="Cross-client data leak via shared RAG or vendor tenancy",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G3-API-RAG",
                    name="Customer RAG ACL drift returns Client B chunk to Client A (A2)",
                    gate="LEAF",
                    base_prob=0.22,
                    base_cost_usd=7_000.0,
                    control_ids=("CTRL-RAG-ACL", "CTRL-GW-AUTH"),
                ),
                AttackNode(
                    node_id="G3-API-VENDOR-ISO",
                    name="Vendor multi-tenant prefix-cache or batching leak (A2/A5)",
                    gate="LEAF",
                    base_prob=0.04,
                    base_cost_usd=75_000.0,
                    control_ids=("CTRL-DPA-ZDR",),
                ),
            ),
        )
    elif mode in {"cloud_k8s_baseline", "cloud_k8s_hardened"}:
        g3_tree = AttackNode(
            node_id="G3",
            name="Cross-client isolation breach across shared self-hosted fleet",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G3-K8S-RAG",
                    name="RAG metadata filter bypass across multi-client vector index (A2)",
                    gate="LEAF",
                    base_prob=0.24,
                    base_cost_usd=6_500.0,
                    control_ids=("CTRL-RAG-ACL", "CTRL-GW-AUTH"),
                ),
                AttackNode(
                    node_id="G3-K8S-KV",
                    name="Shared prefix-cache timing probe or KV slot cross-read (A2)",
                    gate="AND",
                    common_cause_beta=0.22,
                    children=(
                        AttackNode(
                            node_id="G3-KV-COLOC",
                            name="Co-locate requests on same vLLM/SGLang replica",
                            gate="LEAF",
                            base_prob=0.55,
                            base_cost_usd=3_000.0,
                            control_ids=("CTRL-KV-ISO",),
                        ),
                        AttackNode(
                            node_id="G3-KV-PROBE",
                            name="Extract TTFT timing oracle or shared radix block",
                            gate="LEAF",
                            base_prob=0.35,
                            base_cost_usd=12_000.0,
                            control_ids=("CTRL-KV-ISO", "CTRL-RATE-BUDGET"),
                        ),
                    ),
                ),
                AttackNode(
                    node_id="G3-K8S-APPSTATE",
                    name="Shared module-level app state leaks session across users (A2)",
                    gate="LEAF",
                    base_prob=0.14,
                    base_cost_usd=4_000.0,
                    control_ids=("CTRL-OUT-VAL", "CTRL-GW-AUTH"),
                ),
            ),
        )
    elif mode == "airgapped_onprem":
        g3_tree = AttackNode(
            node_id="G3",
            name="Cross-patient or cross-analyst leakage inside air-gapped node",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G3-AG-APPSTATE",
                    name="Shared Streamlit/web helper state leaks analyst session (A2)",
                    gate="LEAF",
                    base_prob=0.16,
                    base_cost_usd=2_000.0,
                    control_ids=("CTRL-OUT-VAL", "CTRL-GW-AUTH"),
                ),
                AttackNode(
                    node_id="G3-AG-KV",
                    name="Prefix cache persists patient summary across sequential analysts (A2)",
                    gate="LEAF",
                    base_prob=0.12,
                    base_cost_usd=8_000.0,
                    control_ids=("CTRL-KV-ISO",),
                ),
            ),
        )
    else:  # deskside_box
        g3_tree = AttackNode(
            node_id="G3",
            name="Cross-project context leak on shared Nilgiri desk-side box",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G3-DS-KV",
                    name="Shared llama.cpp slot / prompt cache across developer repos (A2)",
                    gate="LEAF",
                    base_prob=0.18,
                    base_cost_usd=3_500.0,
                    control_ids=("CTRL-KV-ISO", "CTRL-GW-AUTH"),
                ),
                AttackNode(
                    node_id="G3-DS-RAG",
                    name="Unpartitioned local code index exposes private client repo (A2)",
                    gate="LEAF",
                    base_prob=0.15,
                    base_cost_usd=4_000.0,
                    control_ids=("CTRL-RAG-ACL",),
                ),
            ),
        )

    # --- G4: Proprietary Asset Theft (LoRAs, Golden Sets, KMS Keys) ---
    if mode == "managed_api":
        g4_tree = AttackNode(
            node_id="G4",
            name="Theft of golden sets, system prompts or API keys",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G4-API-PROMPT",
                    name="Meta-prompt extraction reveals proprietary compliance rubric (A1/A2)",
                    gate="LEAF",
                    base_prob=0.20,
                    base_cost_usd=2_000.0,
                    control_ids=("CTRL-OUT-VAL", "CTRL-GW-AUTH"),
                ),
                AttackNode(
                    node_id="G4-API-BUCKET",
                    name="Misconfigured evaluation bucket leaks golden set (A3/A2)",
                    gate="LEAF",
                    base_prob=0.08,
                    base_cost_usd=9_000.0,
                    control_ids=("CTRL-KMS-HSM", "CTRL-AUDIT-WORM"),
                ),
            ),
        )
    elif mode in {"cloud_k8s_baseline", "cloud_k8s_hardened"}:
        g4_tree = AttackNode(
            node_id="G4",
            name="Theft of proprietary LoRA adapters, golden sets & KMS keys",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G4-K8S-ETCD",
                    name="Compromise K8s control plane / etcd to steal KMS & S3 credentials (A2/A3)",
                    gate="AND",
                    common_cause_beta=0.25,
                    children=(
                        AttackNode(
                            node_id="G4-RBAC-ESC",
                            name="Escalate K8s RBAC or hijack GitOps CI runner",
                            gate="LEAF",
                            base_prob=0.22,
                            base_cost_usd=18_000.0,
                            control_ids=("CTRL-K8S-HARDEN",),
                        ),
                        AttackNode(
                            node_id="G4-DECRYPT-LORA",
                            name="Unwrap KMS data keys and copy LoRA/dataset buckets",
                            gate="LEAF",
                            base_prob=0.45,
                            base_cost_usd=9_000.0,
                            control_ids=("CTRL-KMS-HSM", "CTRL-AUDIT-WORM"),
                        ),
                    ),
                ),
                AttackNode(
                    node_id="G4-GPU-ESC",
                    name="NVIDIA runtime CVE breakout dumps mounted LoRA & HBM weights (A4/A2)",
                    gate="LEAF",
                    base_prob=0.14,
                    base_cost_usd=30_000.0,
                    control_ids=("CTRL-K8S-HARDEN", "CTRL-CC-TEE"),
                ),
                AttackNode(
                    node_id="G4-DISTILL",
                    name="High-rate API querying distils tax-triage LoRA behaviour (A1/A2)",
                    gate="LEAF",
                    base_prob=0.16,
                    base_cost_usd=11_000.0,
                    control_ids=("CTRL-RATE-BUDGET", "CTRL-GW-AUTH"),
                ),
            ),
        )
    elif mode == "airgapped_onprem":
        g4_tree = AttackNode(
            node_id="G4",
            name="Insider theft of fine-tuned adapters or clinical golden sets",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G4-AG-INSIDER-LORA",
                    name="Privileged admin copies encrypted volume or raw checkpoint (A3)",
                    gate="AND",
                    common_cause_beta=0.15,
                    children=(
                        AttackNode(
                            node_id="G4-AG-READ",
                            name="Obtain root/HSM access to adapter storage",
                            gate="LEAF",
                            base_prob=0.15,
                            base_cost_usd=8_000.0,
                            control_ids=("CTRL-KMS-HSM", "CTRL-AUDIT-WORM"),
                        ),
                        AttackNode(
                            node_id="G4-AG-SMUGGLE",
                            name="Smuggle storage medium past physical cage check",
                            gate="LEAF",
                            base_prob=0.18,
                            base_cost_usd=22_000.0,
                            control_ids=("CTRL-AIRGAP-PHYS",),
                        ),
                    ),
                ),
            ),
        )
    else:  # deskside_box
        g4_tree = AttackNode(
            node_id="G4",
            name="Theft of fine-tuned small coding model & API keys from office box",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G4-DS-DISK",
                    name="Unencrypted local model store copied via stolen SSH/laptop (A2/A3)",
                    gate="LEAF",
                    base_prob=0.24,
                    base_cost_usd=4_500.0,
                    control_ids=("CTRL-KMS-HSM", "CTRL-GW-AUTH"),
                ),
                AttackNode(
                    node_id="G4-DS-DISTILL",
                    name="External hosted MaaS API scraped for model distillation (A1)",
                    gate="LEAF",
                    base_prob=0.18,
                    base_cost_usd=6_000.0,
                    control_ids=("CTRL-RATE-BUDGET", "CTRL-GW-AUTH"),
                ),
            ),
        )

    # --- G5: Inference Availability & Cost-Exhaustion DoS ---
    if mode == "managed_api":
        g5_tree = AttackNode(
            node_id="G5",
            name="Service outage, forced deprecation or token-bill exhaustion",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G5-API-OUTAGE",
                    name="Upstream vendor outage, rate-limit cut or forced model retirement (A5)",
                    gate="LEAF",
                    base_prob=0.22,
                    base_cost_usd=0.0,
                    control_ids=(),
                ),
                AttackNode(
                    node_id="G5-API-SPONGE",
                    name="Reasoning-loop / prompt flood drives runaway API spend (A1/A2)",
                    gate="LEAF",
                    base_prob=0.26,
                    base_cost_usd=1_500.0,
                    control_ids=("CTRL-RATE-BUDGET", "CTRL-GW-AUTH"),
                ),
            ),
        )
    elif mode in {"cloud_k8s_baseline", "cloud_k8s_hardened"}:
        g5_tree = AttackNode(
            node_id="G5",
            name="GPU HBM KV-cache exhaustion, sponge DoS or control-plane outage",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G5-K8S-KV-OOM",
                    name="Adversarial long-context + reasoning-loop saturates GPU KV pool (A1/A2)",
                    gate="LEAF",
                    base_prob=0.34,
                    base_cost_usd=1_800.0,
                    control_ids=("CTRL-RATE-BUDGET", "CTRL-KV-ISO"),
                ),
                AttackNode(
                    node_id="G5-K8S-CTRL-DOS",
                    name="Misconfigured autoscale / GPU node failure without standby failover",
                    gate="LEAF",
                    base_prob=0.18,
                    base_cost_usd=12_000.0,
                    control_ids=("CTRL-K8S-HARDEN",),
                ),
            ),
        )
    elif mode == "airgapped_onprem":
        g5_tree = AttackNode(
            node_id="G5",
            name="Air-gapped H100 node saturation or unpatched software fault",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G5-AG-SAT",
                    name="Internal batch job or malformed record saturates 8x H100 KV pool (A2)",
                    gate="LEAF",
                    base_prob=0.14,
                    base_cost_usd=4_000.0,
                    control_ids=("CTRL-RATE-BUDGET", "CTRL-KV-ISO"),
                ),
                AttackNode(
                    node_id="G5-AG-PATCH",
                    name="Hardware/driver fault with delayed offline spare & patch cadence",
                    gate="LEAF",
                    base_prob=0.12,
                    base_cost_usd=15_000.0,
                    control_ids=("CTRL-AIRGAP-PHYS",),
                ),
            ),
        )
    else:  # deskside_box
        g5_tree = AttackNode(
            node_id="G5",
            name="Single-host memory OOM, power/cooling failure or VPN flood",
            gate="OR",
            children=(
                AttackNode(
                    node_id="G5-DS-OOM",
                    name="Concurrent long-diff requests stall 128 GB unified memory (A1/A2)",
                    gate="LEAF",
                    base_prob=0.38,
                    base_cost_usd=500.0,
                    control_ids=("CTRL-RATE-BUDGET",),
                ),
                AttackNode(
                    node_id="G5-DS-SINGLE",
                    name="Single-point hardware/OS fault with no HA replica",
                    gate="LEAF",
                    base_prob=0.20,
                    base_cost_usd=2_000.0,
                    control_ids=(),
                ),
            ),
        )

    return (
        RiskScenario("G1", "Client prompt & document exfiltration", sles["G1"], g1_tree),
        RiskScenario("G2", "Supply-chain weight & runtime compromise", sles["G2"], g2_tree),
        RiskScenario("G3", "Multi-tenant / cross-client isolation breach", sles["G3"], g3_tree),
        RiskScenario("G4", "Proprietary asset theft (LoRAs, golden sets, keys)", sles["G4"], g4_tree),
        RiskScenario("G5", "Inference availability & cost-exhaustion DoS", sles["G5"], g5_tree),
    )


@dataclass(frozen=True)
class GoalRiskResult:
    """Inherent vs residual risk numbers for one root goal."""

    goal_id: str
    title: str
    sle_usd: float
    inherent_prob: float
    residual_prob: float
    naive_independent_prob: float
    beta_illusion_gap: float
    inherent_cost_usd: float
    residual_cost_usd: float
    inherent_ale_usd: float
    residual_ale_usd: float
    cheapest_path: Tuple[str, ...]
    min_cut_count: int


@dataclass(frozen=True)
class ArchitectureRiskProfile:
    """Aggregated quantitative risk profile for a complete deployment estate."""

    mode: str
    active_control_ids: Tuple[str, ...]
    goals: Tuple[GoalRiskResult, ...]
    total_inherent_ale_usd: float
    total_residual_ale_usd: float
    risk_reduction_usd: float
    annual_control_opex_usd: float
    rosi: float
    min_attack_cost_usd: float
    mean_residual_prob: float


def evaluate_architecture(
    mode: str,
    active_control_ids: Sequence[str],
    control_catalogue: Mapping[str, Control] | None = None,
    beta_override: float | None = None,
) -> ArchitectureRiskProfile:
    """Evaluate all 5 canonical attack trees and compute total ALE and ROSI."""
    catalogue = control_catalogue if control_catalogue is not None else canonical_controls()
    scenarios = build_estate_scenarios(mode)
    results: List[GoalRiskResult] = []
    for sc in scenarios:
        ev = evaluate_tree(
            sc.tree,
            active_control_ids=active_control_ids,
            control_catalogue=catalogue,
            beta_override=beta_override,
        )
        inh_ale = ev.inherent_prob * sc.sle_usd
        res_ale = ev.residual_prob * sc.sle_usd
        results.append(
            GoalRiskResult(
                goal_id=sc.goal_id,
                title=sc.title,
                sle_usd=sc.sle_usd,
                inherent_prob=ev.inherent_prob,
                residual_prob=ev.residual_prob,
                naive_independent_prob=ev.naive_independent_prob,
                beta_illusion_gap=ev.beta_illusion_gap,
                inherent_cost_usd=ev.inherent_cost_usd,
                residual_cost_usd=ev.residual_cost_usd,
                inherent_ale_usd=inh_ale,
                residual_ale_usd=res_ale,
                cheapest_path=ev.cheapest_path,
                min_cut_count=len(ev.min_cut_sets),
            )
        )

    total_inh = sum(r.inherent_ale_usd for r in results)
    total_res = sum(r.residual_ale_usd for r in results)
    reduction = total_inh - total_res
    opex = sum(catalogue[cid].annual_opex_usd for cid in sorted(set(active_control_ids)) if cid in catalogue)
    rosi = (reduction - opex) / opex if opex > 0.0 else 0.0
    min_cost = min(r.residual_cost_usd for r in results)
    mean_prob = sum(r.residual_prob for r in results) / len(results)

    return ArchitectureRiskProfile(
        mode=mode,
        active_control_ids=tuple(active_control_ids),
        goals=tuple(results),
        total_inherent_ale_usd=total_inh,
        total_residual_ale_usd=total_res,
        risk_reduction_usd=reduction,
        annual_control_opex_usd=opex,
        rosi=rosi,
        min_attack_cost_usd=min_cost,
        mean_residual_prob=mean_prob,
    )


def beta_sensitivity_sweep(
    mode: str,
    active_control_ids: Sequence[str],
    betas: Sequence[float] = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50),
) -> List[Dict[str, float]]:
    """Sweep common-cause coupling beta to quantify residual-ALE sensitivity."""
    rows: List[Dict[str, float]] = []
    for b in betas:
        prof = evaluate_architecture(mode, active_control_ids, beta_override=b)
        row: Dict[str, float] = {
            "beta": b,
            "total_residual_ale_usd": round(prof.total_residual_ale_usd, 2),
            "mean_residual_prob": round(prof.mean_residual_prob, 5),
        }
        for g in prof.goals:
            row[f"{g.goal_id}_prob"] = round(g.residual_prob, 5)
            row[f"{g.goal_id}_ale_usd"] = round(g.residual_ale_usd, 2)
        rows.append(row)
    return rows
