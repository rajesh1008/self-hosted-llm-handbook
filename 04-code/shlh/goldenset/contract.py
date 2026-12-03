"""Framework 6: Slice-aware, non-compensatory acceptance contract evaluator.

Implements:
- Non-compensatory severe-failure hard gates (exact count, rate and Clopper-Pearson upper bound)
- Primary quality threshold & paired incumbent non-inferiority check (McNemar exact/normal)
- Slice-level minimum floors (language slices, document complexity slices)
- Operational ceilings (p95 latency, USD per 1,000 calls, tokenizer fertility k, schema failure)
- Cryptographic dataset/rubric pinning and owner sign-off validation
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shlh.goldenset.power import clopper_pearson_upper, normal_cdf, z_quantile
from shlh.goldenset.schema import GoldenItem, GoldenSetManifest


@dataclass(frozen=True)
class SevereFailureGate:
    """Non-compensatory hard gate for unacceptable failure classes."""

    name: str
    description: str
    max_count: int = 0
    max_upper_bound_95: float = 0.015


@dataclass(frozen=True)
class SliceFloor:
    """Minimum quality floor and sample count required for a named evaluation slice."""

    dimension: str  # "language" or "complexity"
    value: str
    min_n: int
    min_accuracy: float
    max_drop_vs_incumbent: float = 0.02


@dataclass(frozen=True)
class OperationalCeilings:
    """Latency, cost, token-fertility and structural-validity hard ceilings."""

    max_p95_latency_ms: float
    max_cost_per_1k_calls_usd: float
    max_schema_error_rate: float = 0.01
    max_token_fertility_ratio: float = 1.50


@dataclass(frozen=True)
class SignOffRecord:
    """Governance sign-off binding dataset, rubric, contract and accountable owners."""

    contract_id: str
    contract_version: str
    dataset_manifest_sha256: str
    rubric_sha256: str
    technical_owner: str
    domain_owner: str
    compliance_owner: str
    signed_date_iso: str
    held_out_attestation: bool


@dataclass(frozen=True)
class AcceptanceContract:
    """Complete Framework 6 acceptance contract for promoting a model candidate."""

    workload: str
    primary_metric_name: str
    min_primary_accuracy: float
    max_accuracy_drop_vs_incumbent: float
    min_held_out_n: int
    severe_gates: Tuple[SevereFailureGate, ...] = field(default_factory=tuple)
    slice_floors: Tuple[SliceFloor, ...] = field(default_factory=tuple)
    ceilings: Optional[OperationalCeilings] = None
    sign_off: Optional[SignOffRecord] = None


@dataclass(frozen=True)
class ItemOutcome:
    """Scored prediction record for one golden-set item."""

    item_id: str
    correct: bool
    severe_failures: Tuple[str, ...] = ()
    schema_valid: bool = True
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class GateCheckResult:
    """Outcome of a single contract gate or check."""

    category: str  # "governance", "primary", "severe_failure", "slice", "operational"
    name: str
    passed: bool
    observed: str
    threshold: str
    detail: str


@dataclass(frozen=True)
class ContractVerdict:
    """Full machine-readable evaluation verdict under Framework 6."""

    workload: str
    candidate_name: str
    incumbent_name: str
    verdict: str  # "PASS", "FAIL", "BLOCKED_GOVERNANCE"
    n_evaluated: int
    candidate_accuracy: float
    incumbent_accuracy: float
    accuracy_delta: float  # candidate - incumbent
    delta_ci_95_low: float
    delta_ci_95_high: float
    mcnemar_z: float
    mcnemar_p_two_sided: float
    p95_latency_ms: float
    cost_per_1k_calls_usd: float
    schema_error_rate: float
    token_fertility_ratio: float
    checks: Tuple[GateCheckResult, ...]
    failed_gates: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = math.ceil((pct / 100.0) * len(s)) - 1
    idx = max(0, min(len(s) - 1, idx))
    return s[idx]


def paired_accuracy_stats(
    inc_correct: Sequence[bool],
    cand_correct: Sequence[bool],
) -> Dict[str, float]:
    """Compute paired difference delta = acc_cand - acc_inc, Wald 95% CI and McNemar z/p."""
    n = len(inc_correct)
    if n == 0 or len(cand_correct) != n:
        raise ValueError("Paired outcome sequences must be non-empty and equal length.")

    n10 = sum(1 for i_ok, c_ok in zip(inc_correct, cand_correct) if i_ok and not c_ok)  # incumbent wins
    n01 = sum(1 for i_ok, c_ok in zip(inc_correct, cand_correct) if (not i_ok) and c_ok)  # candidate wins
    acc_inc = sum(1 for x in inc_correct if x) / n
    acc_cand = sum(1 for x in cand_correct if x) / n
    delta = acc_cand - acc_inc  # (n01 - n10) / n

    # Variance of paired binary difference d_i in {-1, 0, +1}:
    # Var(d_bar) = ((n01 + n10)/n - delta^2) / n
    p_d = (n01 + n10) / n
    se_delta = math.sqrt(max(0.0, (p_d - delta * delta) / n))
    z95 = z_quantile(0.975)
    ci_low = delta - z95 * se_delta
    ci_high = delta + z95 * se_delta

    # McNemar z with continuity correction (Edwards 1948)
    disc = n01 + n10
    if disc == 0:
        z_mc = 0.0
        p_mc = 1.0
    else:
        num = max(0.0, abs(n01 - n10) - 1.0)
        z_mc = (num / math.sqrt(disc)) * (1.0 if n01 >= n10 else -1.0)
        p_mc = 2.0 * (1.0 - normal_cdf(abs(z_mc)))

    return {
        "n": float(n),
        "n10_incumbent_wins": float(n10),
        "n01_candidate_wins": float(n01),
        "discordant_rate": p_d,
        "incumbent_accuracy": acc_inc,
        "candidate_accuracy": acc_cand,
        "delta": delta,
        "se_delta": se_delta,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "mcnemar_z": z_mc,
        "mcnemar_p_two_sided": p_mc,
    }


def evaluate_candidate(
    contract: AcceptanceContract,
    manifest: GoldenSetManifest,
    items: Sequence[GoldenItem],
    incumbent_name: str,
    incumbent_outcomes: Sequence[ItemOutcome],
    candidate_name: str,
    candidate_outcomes: Sequence[ItemOutcome],
    eval_split: str = "held_out",
) -> ContractVerdict:
    """Evaluate a candidate model run against an incumbent under a Framework 6 contract.

    Every gate is non-compensatory: failing ANY governance check, severe-failure gate,
    slice floor, primary threshold or operational ceiling fails the contract regardless
    of aggregate accuracy.
    """
    checks: List[GateCheckResult] = []
    governance_blocked = False

    # 1. Governance & cryptographic pinning checks
    if not manifest.pii_clean:
        governance_blocked = True
        checks.append(
            GateCheckResult(
                "governance", "pii_clean", False, "unredacted_pii_detected", "pii_clean=True",
                "Dataset manifest indicates unredacted PII; evaluation blocked.",
            )
        )
    else:
        checks.append(
            GateCheckResult("governance", "pii_clean", True, "clean", "pii_clean=True", "Zero unredacted PII patterns.")
        )

    if not manifest.contamination_clean:
        governance_blocked = True
        checks.append(
            GateCheckResult(
                "governance", "contamination_clean", False, "cross_split_leak", "contamination_clean=True",
                "Held-out split shares exact or near-duplicate examples with dev/validation.",
            )
        )
    else:
        checks.append(
            GateCheckResult(
                "governance", "contamination_clean", True, "clean", "contamination_clean=True",
                "No cross-split overlap detected.",
            )
        )

    if contract.sign_off is None:
        governance_blocked = True
        checks.append(
            GateCheckResult(
                "governance", "owner_sign_off", False, "missing", "signed_record",
                "Contract lacks signed technical, domain and compliance owner approval.",
            )
        )
    else:
        so = contract.sign_off
        pin_ok = (
            so.dataset_manifest_sha256 == manifest.manifest_sha256
            and so.rubric_sha256 == manifest.rubric_sha256
            and so.held_out_attestation
            and bool(so.technical_owner and so.domain_owner and so.compliance_owner)
        )
        if not pin_ok:
            governance_blocked = True
        checks.append(
            GateCheckResult(
                "governance",
                "owner_sign_off",
                pin_ok,
                f"manifest={so.dataset_manifest_sha256[:12]}",
                f"manifest={manifest.manifest_sha256[:12]}",
                "Cryptographic manifest/rubric pin and triple-owner sign-off verified."
                if pin_ok
                else "Sign-off digest mismatch or missing owner/attestation.",
            )
        )

    # Filter to evaluation split
    item_map = {it.item_id: it for it in items if it.split == eval_split}
    inc_map = {o.item_id: o for o in incumbent_outcomes if o.item_id in item_map}
    cand_map = {o.item_id: o for o in candidate_outcomes if o.item_id in item_map}

    eval_ids = sorted(item_map.keys())
    if len(eval_ids) < contract.min_held_out_n:
        governance_blocked = True
        checks.append(
            GateCheckResult(
                "governance",
                "min_held_out_n",
                False,
                str(len(eval_ids)),
                f">= {contract.min_held_out_n}",
                f"Evaluated split '{eval_split}' has fewer items than contract minimum.",
            )
        )
    else:
        checks.append(
            GateCheckResult(
                "governance",
                "min_held_out_n",
                True,
                str(len(eval_ids)),
                f">= {contract.min_held_out_n}",
                f"Evaluated split '{eval_split}' meets minimum held-out sample size.",
            )
        )

    missing_inc = [iid for iid in eval_ids if iid not in inc_map]
    missing_cand = [iid for iid in eval_ids if iid not in cand_map]
    if missing_inc or missing_cand:
        raise ValueError(
            f"Incomplete paired outcomes: missing {len(missing_inc)} incumbent and {len(missing_cand)} candidate items."
        )

    inc_seq = [inc_map[iid] for iid in eval_ids]
    cand_seq = [cand_map[iid] for iid in eval_ids]
    n = len(eval_ids)

    stats = paired_accuracy_stats(
        [o.correct for o in inc_seq],
        [o.correct for o in cand_seq],
    )

    # 2. Primary quality threshold & non-inferiority bound
    primary_ok = stats["candidate_accuracy"] >= contract.min_primary_accuracy - 1e-12
    checks.append(
        GateCheckResult(
            "primary",
            contract.primary_metric_name,
            primary_ok,
            f"{stats['candidate_accuracy']:.4f}",
            f">= {contract.min_primary_accuracy:.4f}",
            f"Candidate achieved {stats['candidate_accuracy']*100:.2f}% on {n} held-out items.",
        )
    )

    # Non-inferiority check: lower bound of 95% CI on (cand - inc) must exceed -max_drop
    # (and point delta must also exceed -max_drop)
    non_inf_ok = (
        stats["delta"] >= -contract.max_accuracy_drop_vs_incumbent - 1e-12
        and stats["ci_95_low"] >= -contract.max_accuracy_drop_vs_incumbent - 1e-12
    )
    checks.append(
        GateCheckResult(
            "primary",
            "paired_non_inferiority",
            non_inf_ok,
            f"delta={stats['delta']:+.4f} (95% CI [{stats['ci_95_low']:+.4f}, {stats['ci_95_high']:+.4f}])",
            f"CI_low >= -{contract.max_accuracy_drop_vs_incumbent:.4f}",
            f"McNemar z={stats['mcnemar_z']:.2f}, p={stats['mcnemar_p_two_sided']:.4f}.",
        )
    )

    # 3. Non-compensatory severe-failure hard gates
    for sg in contract.severe_gates:
        count = sum(1 for o in cand_seq if sg.name in o.severe_failures)
        ub95 = clopper_pearson_upper(count, n, alpha=0.05)
        ok = (count <= sg.max_count) and (ub95 <= sg.max_upper_bound_95 + 1e-12)
        checks.append(
            GateCheckResult(
                "severe_failure",
                sg.name,
                ok,
                f"count={count}/{n} (95% UB={ub95*100:.3f}%)",
                f"count <= {sg.max_count} and 95% UB <= {sg.max_upper_bound_95*100:.3f}%",
                sg.description,
            )
        )

    # 4. Slice-level floors
    for sf in contract.slice_floors:
        if sf.dimension == "language":
            slice_ids = [iid for iid in eval_ids if item_map[iid].language == sf.value]
        elif sf.dimension == "complexity":
            slice_ids = [iid for iid in eval_ids if item_map[iid].complexity == sf.value]
        else:
            slice_ids = [iid for iid in eval_ids if str(item_map[iid].metadata.get(sf.dimension)) == sf.value]

        sn = len(slice_ids)
        if sn == 0:
            checks.append(
                GateCheckResult(
                    "slice",
                    f"{sf.dimension}={sf.value}",
                    False,
                    "n=0",
                    f"n >= {sf.min_n}, acc >= {sf.min_accuracy:.4f}",
                    "Slice has zero items in evaluation split.",
                )
            )
            continue
        s_inc_acc = sum(1 for iid in slice_ids if inc_map[iid].correct) / sn
        s_cand_acc = sum(1 for iid in slice_ids if cand_map[iid].correct) / sn
        s_delta = s_cand_acc - s_inc_acc
        ok = (
            sn >= sf.min_n
            and s_cand_acc >= sf.min_accuracy - 1e-12
            and s_delta >= -sf.max_drop_vs_incumbent - 1e-12
        )
        checks.append(
            GateCheckResult(
                "slice",
                f"{sf.dimension}={sf.value}",
                ok,
                f"n={sn}, acc={s_cand_acc:.4f}, delta={s_delta:+.4f}",
                f"n >= {sf.min_n}, acc >= {sf.min_accuracy:.4f}, delta >= -{sf.max_drop_vs_incumbent:.4f}",
                f"Incumbent slice acc={s_inc_acc:.4f}.",
            )
        )

    # 5. Operational ceilings (latency, cost, schema error rate, tokenizer fertility ratio)
    p95_lat = _percentile([o.latency_ms for o in cand_seq], 95.0)
    cost_1k = (sum(o.cost_usd for o in cand_seq) / n) * 1000.0
    schema_err = sum(1 for o in cand_seq if not o.schema_valid) / n
    inc_in_toks = sum(o.input_tokens for o in inc_seq)
    cand_in_toks = sum(o.input_tokens for o in cand_seq)
    fertility_ratio = (cand_in_toks / inc_in_toks) if inc_in_toks > 0 else 1.0

    if contract.ceilings is not None:
        c = contract.ceilings
        checks.append(
            GateCheckResult(
                "operational",
                "p95_latency_ms",
                p95_lat <= c.max_p95_latency_ms + 1e-9,
                f"{p95_lat:.1f} ms",
                f"<= {c.max_p95_latency_ms:.1f} ms",
                "95th-percentile end-to-end request latency.",
            )
        )
        checks.append(
            GateCheckResult(
                "operational",
                "cost_per_1k_calls_usd",
                cost_1k <= c.max_cost_per_1k_calls_usd + 1e-9,
                f"USD {cost_1k:.3f}",
                f"<= USD {c.max_cost_per_1k_calls_usd:.3f}",
                "Mean inference cost per 1,000 requests measured on candidate's own token count.",
            )
        )
        checks.append(
            GateCheckResult(
                "operational",
                "schema_error_rate",
                schema_err <= c.max_schema_error_rate + 1e-12,
                f"{schema_err*100:.2f}%",
                f"<= {c.max_schema_error_rate*100:.2f}%",
                "Fraction of responses failing JSON schema validation.",
            )
        )
        checks.append(
            GateCheckResult(
                "operational",
                "token_fertility_ratio",
                fertility_ratio <= c.max_token_fertility_ratio + 1e-9,
                f"{fertility_ratio:.3f}x",
                f"<= {c.max_token_fertility_ratio:.3f}x",
                "Candidate input tokens divided by incumbent input tokens on identical prompts.",
            )
        )

    failed = tuple(f"{ch.category}:{ch.name}" for ch in checks if not ch.passed)
    if governance_blocked:
        verdict = "BLOCKED_GOVERNANCE"
    elif failed:
        verdict = "FAIL"
    else:
        verdict = "PASS"

    return ContractVerdict(
        workload=contract.workload,
        candidate_name=candidate_name,
        incumbent_name=incumbent_name,
        verdict=verdict,
        n_evaluated=n,
        candidate_accuracy=stats["candidate_accuracy"],
        incumbent_accuracy=stats["incumbent_accuracy"],
        accuracy_delta=stats["delta"],
        delta_ci_95_low=stats["ci_95_low"],
        delta_ci_95_high=stats["ci_95_high"],
        mcnemar_z=stats["mcnemar_z"],
        mcnemar_p_two_sided=stats["mcnemar_p_two_sided"],
        p95_latency_ms=p95_lat,
        cost_per_1k_calls_usd=cost_1k,
        schema_error_rate=schema_err,
        token_fertility_ratio=fertility_ratio,
        checks=tuple(checks),
        failed_gates=failed,
    )
