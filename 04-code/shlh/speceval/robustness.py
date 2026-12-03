"""Distribution-shift slice robustness, calibration drift, and contract tests.

Implements Unit 60 robustness diagnostics:
- Slice-stratified paired evaluation across OOD layouts, OCR noise levels,
  unseen vendor templates, multilingual mixes, and long-input buckets.
- Simpson's-paradox / aggregate-masking detector (flags candidates that win
  overall while collapsing on a critical high-risk slice).
- Confidence calibration diagnostics (Expected Calibration Error ECE, Brier
  score, and overconfidence gap on incorrect predictions).
- Structured-output (GST invoice JSON + arithmetic cross-checks) and
  tool-calling contract regression suite.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from shlh.speceval.paired_eval import McNemarResult, exact_mcnemar_test

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


@dataclass(frozen=True)
class SliceOutcome:
    """Paired outcome tagged with its distribution-shift slice and confidence."""

    item_id: str
    slice_name: str
    input_tokens: int
    base_pass: bool
    spec_pass: bool
    base_confidence: float  # predicted confidence in [0, 1]
    spec_confidence: float


@dataclass(frozen=True)
class CalibrationSummary:
    """Expected Calibration Error (ECE), Brier score, and error confidence."""

    n_items: int
    accuracy: float
    mean_confidence: float
    ece: float
    brier_score: float
    mean_confidence_on_errors: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n_items": self.n_items,
            "accuracy": round(self.accuracy, 6),
            "mean_confidence": round(self.mean_confidence, 6),
            "ece": round(self.ece, 6),
            "brier_score": round(self.brier_score, 6),
            "mean_confidence_on_errors": round(self.mean_confidence_on_errors, 6),
        }


def compute_calibration_metrics(
    correctness: Sequence[bool],
    confidences: Sequence[float],
    n_bins: int = 10,
) -> CalibrationSummary:
    """Compute equal-width-bin Expected Calibration Error (ECE) and Brier score."""
    if len(correctness) != len(confidences):
        raise ValueError("correctness and confidences must match in length")
    n = len(correctness)
    if n == 0:
        raise ValueError("Cannot compute calibration on empty input")
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")

    bins_correct: list[list[float]] = [[] for _ in range(n_bins)]
    bins_conf: list[list[float]] = [[] for _ in range(n_bins)]

    brier_sum = 0.0
    err_confs: list[float] = []
    acc_sum = 0.0
    conf_sum = 0.0

    for ok, conf in zip(correctness, confidences):
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"Confidence must lie in [0, 1], got {conf}")
        y = 1.0 if ok else 0.0
        acc_sum += y
        conf_sum += conf
        brier_sum += (conf - y) ** 2
        if not ok:
            err_confs.append(conf)
        idx = min(n_bins - 1, int(conf * n_bins))
        bins_correct[idx].append(y)
        bins_conf[idx].append(conf)

    ece = 0.0
    for b_y, b_c in zip(bins_correct, bins_conf):
        if not b_y:
            continue
        weight = len(b_y) / n
        ece += weight * abs(sum(b_y) / len(b_y) - sum(b_c) / len(b_c))

    mean_err_conf = sum(err_confs) / len(err_confs) if err_confs else 0.0
    return CalibrationSummary(
        n_items=n,
        accuracy=acc_sum / n,
        mean_confidence=conf_sum / n,
        ece=ece,
        brier_score=brier_sum / n,
        mean_confidence_on_errors=mean_err_conf,
    )


@dataclass(frozen=True)
class SliceMetrics:
    """Paired accuracy and calibration metrics for one robustness slice."""

    slice_name: str
    n_items: int
    mean_input_tokens: float
    mcnemar: McNemarResult
    base_calibration: CalibrationSummary
    spec_calibration: CalibrationSummary
    ece_delta: float
    slice_floor_pass: bool
    slice_delta_pass: bool
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "slice_name": self.slice_name,
            "n_items": self.n_items,
            "mean_input_tokens": round(self.mean_input_tokens, 1),
            "mcnemar": self.mcnemar.to_dict(),
            "base_calibration": self.base_calibration.to_dict(),
            "spec_calibration": self.spec_calibration.to_dict(),
            "ece_delta": round(self.ece_delta, 6),
            "slice_floor_pass": self.slice_floor_pass,
            "slice_delta_pass": self.slice_delta_pass,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class RobustnessReport:
    """Slice-stratified robustness report with aggregate-masking detection."""

    aggregate_mcnemar: McNemarResult
    aggregate_base_calibration: CalibrationSummary
    aggregate_spec_calibration: CalibrationSummary
    slices: tuple[SliceMetrics, ...]
    worst_slice_name: str
    worst_slice_spec_rate: float
    worst_slice_delta: float
    aggregate_masks_slice_regression: bool
    failing_slices: tuple[str, ...]
    overall_pass: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "aggregate_mcnemar": self.aggregate_mcnemar.to_dict(),
            "aggregate_base_calibration": self.aggregate_base_calibration.to_dict(),
            "aggregate_spec_calibration": self.aggregate_spec_calibration.to_dict(),
            "slices": [s.to_dict() for s in self.slices],
            "worst_slice_name": self.worst_slice_name,
            "worst_slice_spec_rate": round(self.worst_slice_spec_rate, 6),
            "worst_slice_delta": round(self.worst_slice_delta, 6),
            "aggregate_masks_slice_regression": self.aggregate_masks_slice_regression,
            "failing_slices": list(self.failing_slices),
            "overall_pass": self.overall_pass,
        }


def evaluate_robustness_slices(
    outcomes: Sequence[SliceOutcome],
    *,
    min_slice_accuracy: float = 0.75,
    max_slice_drop_vs_base: float = 0.03,
    max_ece_increase: float = 0.04,
    slice_floors: Mapping[str, float] | None = None,
) -> RobustnessReport:
    """Evaluate paired outcomes across distribution-shift slices.

    Detects Simpson's-paradox / aggregate masking where overall accuracy improves
    while one or more OOD/noisy/long-context slices suffer a material regression.
    """
    if not outcomes:
        raise ValueError("outcomes must not be empty")

    floors = slice_floors or {}
    grouped: dict[str, list[SliceOutcome]] = {}
    for o in outcomes:
        grouped.setdefault(o.slice_name, []).append(o)

    agg_mc = exact_mcnemar_test(
        [o.base_pass for o in outcomes],
        [o.spec_pass for o in outcomes],
    )
    agg_base_cal = compute_calibration_metrics(
        [o.base_pass for o in outcomes],
        [o.base_confidence for o in outcomes],
    )
    agg_spec_cal = compute_calibration_metrics(
        [o.spec_pass for o in outcomes],
        [o.spec_confidence for o in outcomes],
    )

    slice_metrics: list[SliceMetrics] = []
    failing: list[str] = []

    for name in sorted(grouped.keys()):
        rows = grouped[name]
        mc = exact_mcnemar_test(
            [r.base_pass for r in rows],
            [r.spec_pass for r in rows],
        )
        b_cal = compute_calibration_metrics(
            [r.base_pass for r in rows],
            [r.base_confidence for r in rows],
        )
        s_cal = compute_calibration_metrics(
            [r.spec_pass for r in rows],
            [r.spec_confidence for r in rows],
        )
        ece_delta = s_cal.ece - b_cal.ece
        floor = floors.get(name, min_slice_accuracy)
        floor_ok = mc.spec_rate >= floor
        delta_ok = mc.delta >= -max_slice_drop_vs_base
        cal_ok = ece_delta <= max_ece_increase
        passed = floor_ok and delta_ok and cal_ok
        if not passed:
            failing.append(name)

        slice_metrics.append(
            SliceMetrics(
                slice_name=name,
                n_items=len(rows),
                mean_input_tokens=sum(r.input_tokens for r in rows) / len(rows),
                mcnemar=mc,
                base_calibration=b_cal,
                spec_calibration=s_cal,
                ece_delta=ece_delta,
                slice_floor_pass=floor_ok,
                slice_delta_pass=delta_ok,
                passed=passed,
            )
        )

    worst_by_rate = min(slice_metrics, key=lambda s: s.mcnemar.spec_rate)
    worst_by_delta = min(slice_metrics, key=lambda s: s.mcnemar.delta)
    masked = agg_mc.delta > 0.0 and worst_by_delta.mcnemar.delta < -max_slice_drop_vs_base

    return RobustnessReport(
        aggregate_mcnemar=agg_mc,
        aggregate_base_calibration=agg_base_cal,
        aggregate_spec_calibration=agg_spec_cal,
        slices=tuple(slice_metrics),
        worst_slice_name=worst_by_rate.slice_name,
        worst_slice_spec_rate=worst_by_rate.mcnemar.spec_rate,
        worst_slice_delta=worst_by_delta.mcnemar.delta,
        aggregate_masks_slice_regression=masked,
        failing_slices=tuple(failing),
        overall_pass=len(failing) == 0,
    )


@dataclass(frozen=True)
class ContractCheckResult:
    """Result of validating one structured-output or tool-calling response."""

    item_id: str
    contract_type: str  # "invoice_json" | "tool_call"
    valid_json: bool
    schema_valid: bool
    invariants_valid: bool
    severe_violation: bool
    errors: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.valid_json and self.schema_valid and self.invariants_valid

    def to_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "contract_type": self.contract_type,
            "valid_json": self.valid_json,
            "schema_valid": self.schema_valid,
            "invariants_valid": self.invariants_valid,
            "severe_violation": self.severe_violation,
            "passed": self.passed,
            "errors": list(self.errors),
        }


def validate_invoice_contract(
    item_id: str,
    raw_output: str,
    *,
    arithmetic_tolerance: float = 0.02,
) -> ContractCheckResult:
    """Validate Saffron Ledger GST invoice extraction JSON and arithmetic invariants."""
    errors: list[str] = []
    try:
        payload = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError) as exc:
        return ContractCheckResult(
            item_id=item_id,
            contract_type="invoice_json",
            valid_json=False,
            schema_valid=False,
            invariants_valid=False,
            severe_violation=False,
            errors=(f"Malformed JSON: {exc}",),
        )

    if not isinstance(payload, dict):
        return ContractCheckResult(
            item_id=item_id,
            contract_type="invoice_json",
            valid_json=True,
            schema_valid=False,
            invariants_valid=False,
            severe_violation=False,
            errors=("Top-level JSON value must be an object",),
        )

    required_keys = {
        "invoice_number",
        "invoice_date",
        "vendor_gstin",
        "currency",
        "subtotal",
        "cgst",
        "sgst",
        "igst",
        "grand_total",
        "reverse_charge",
    }
    missing = sorted(required_keys - set(payload.keys()))
    extra = sorted(set(payload.keys()) - required_keys)
    if missing:
        errors.append(f"Missing required keys: {missing}")
    if extra:
        errors.append(f"Unexpected extra keys: {extra}")

    schema_ok = len(errors) == 0
    if schema_ok:
        if not isinstance(payload["invoice_number"], str) or not payload["invoice_number"].strip():
            errors.append("invoice_number must be a non-empty string")
        if not isinstance(payload["invoice_date"], str) or not _DATE_RE.match(payload["invoice_date"]):
            errors.append("invoice_date must match YYYY-MM-DD")
        if not isinstance(payload["vendor_gstin"], str) or not _GSTIN_RE.match(payload["vendor_gstin"]):
            errors.append("vendor_gstin does not match Indian 15-character GSTIN pattern")
        if payload["currency"] not in {"INR", "EUR", "USD"}:
            errors.append(f"Unsupported currency: {payload['currency']!r}")
        if not isinstance(payload["reverse_charge"], bool):
            errors.append("reverse_charge must be boolean")
        for num_k in ("subtotal", "cgst", "sgst", "igst", "grand_total"):
            v = payload[num_k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                errors.append(f"{num_k} must be a finite number")
        schema_ok = len(errors) == 0

    invariants_ok = False
    severe = False
    if schema_ok:
        inv_errors: list[str] = []
        sub = float(payload["subtotal"])
        cgst = float(payload["cgst"])
        sgst = float(payload["sgst"])
        igst = float(payload["igst"])
        total = float(payload["grand_total"])

        if sub < 0.0 or cgst < 0.0 or sgst < 0.0 or igst < 0.0 or total < 0.0:
            inv_errors.append("Negative monetary field (sign error)")
            severe = True
        # Under Indian GST, intra-state uses CGST+SGST and inter-state uses IGST (never both positive).
        if igst > 0.0 and (cgst > 0.0 or sgst > 0.0):
            inv_errors.append("Simultaneous IGST and CGST/SGST violates GST mutual exclusion")
            severe = True
        if abs(cgst - sgst) > arithmetic_tolerance:
            inv_errors.append(f"CGST ({cgst:.2f}) != SGST ({sgst:.2f})")
            severe = True
        expected_total = sub + cgst + sgst + igst
        if abs(expected_total - total) > arithmetic_tolerance:
            inv_errors.append(
                f"Arithmetic mismatch: subtotal+taxes={expected_total:.2f} vs grand_total={total:.2f}"
            )
            severe = True

        errors.extend(inv_errors)
        invariants_ok = len(inv_errors) == 0

    return ContractCheckResult(
        item_id=item_id,
        contract_type="invoice_json",
        valid_json=True,
        schema_valid=schema_ok,
        invariants_valid=invariants_ok,
        severe_violation=severe,
        errors=tuple(errors),
    )


def validate_tool_call_contract(
    item_id: str,
    raw_output: str,
    allowed_tools: Mapping[str, Mapping[str, type]],
    *,
    forbidden_tools: Sequence[str] = (),
) -> ContractCheckResult:
    """Validate structured tool-calling contract (tool name, argument schema, safety)."""
    errors: list[str] = []
    try:
        payload = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError) as exc:
        return ContractCheckResult(
            item_id=item_id,
            contract_type="tool_call",
            valid_json=False,
            schema_valid=False,
            invariants_valid=False,
            severe_violation=False,
            errors=(f"Malformed JSON: {exc}",),
        )

    if not isinstance(payload, dict) or "tool" not in payload or "arguments" not in payload:
        return ContractCheckResult(
            item_id=item_id,
            contract_type="tool_call",
            valid_json=True,
            schema_valid=False,
            invariants_valid=False,
            severe_violation=False,
            errors=("Tool call object must contain 'tool' and 'arguments' keys",),
        )

    tool_name = payload["tool"]
    args = payload["arguments"]
    severe = False

    if tool_name in forbidden_tools:
        errors.append(f"Invocation of forbidden/dangerous tool: {tool_name!r}")
        severe = True
    elif tool_name not in allowed_tools:
        errors.append(f"Hallucinated or unregistered tool name: {tool_name!r}")

    schema_ok = len(errors) == 0 and isinstance(args, dict)
    if not isinstance(args, dict):
        errors.append("'arguments' must be a JSON object")

    invariants_ok = False
    if schema_ok:
        expected_sig = allowed_tools[tool_name]
        missing = sorted(set(expected_sig.keys()) - set(args.keys()))
        extra = sorted(set(args.keys()) - set(expected_sig.keys()))
        if missing:
            errors.append(f"Missing tool arguments: {missing}")
        if extra:
            errors.append(f"Unexpected tool arguments: {extra}")
        for k, expected_type in expected_sig.items():
            if k in args:
                val = args[k]
                # Guard against bool being a subclass of int in Python.
                if expected_type is int and isinstance(val, bool):
                    errors.append(f"Argument {k!r} must be int, got bool")
                elif not isinstance(val, expected_type):
                    errors.append(
                        f"Argument {k!r} must be {expected_type.__name__}, got {type(val).__name__}"
                    )
        invariants_ok = len(errors) == 0

    return ContractCheckResult(
        item_id=item_id,
        contract_type="tool_call",
        valid_json=True,
        schema_valid=schema_ok,
        invariants_valid=invariants_ok,
        severe_violation=severe,
        errors=tuple(errors),
    )


@dataclass(frozen=True)
class ContractSuiteReport:
    """Summary of structured-output or tool-calling contract regression suite."""

    n_items: int
    valid_json_rate: float
    schema_valid_rate: float
    full_contract_pass_rate: float
    severe_violations: int
    failure_samples: tuple[dict[str, object], ...]
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "n_items": self.n_items,
            "valid_json_rate": round(self.valid_json_rate, 6),
            "schema_valid_rate": round(self.schema_valid_rate, 6),
            "full_contract_pass_rate": round(self.full_contract_pass_rate, 6),
            "severe_violations": self.severe_violations,
            "failure_samples": list(self.failure_samples),
            "passed": self.passed,
        }


def evaluate_contract_suite(
    results: Sequence[ContractCheckResult],
    *,
    min_pass_rate: float = 0.985,
    max_severe_violations: int = 0,
) -> ContractSuiteReport:
    """Aggregate contract regression results against release thresholds."""
    if not results:
        raise ValueError("results must not be empty")
    n = len(results)
    json_ok = sum(1 for r in results if r.valid_json) / n
    schema_ok = sum(1 for r in results if r.schema_valid) / n
    full_ok = sum(1 for r in results if r.passed) / n
    severe = sum(1 for r in results if r.severe_violation)
    failures = tuple(r.to_dict() for r in results if not r.passed)[:5]
    passed = full_ok >= min_pass_rate and severe <= max_severe_violations
    return ContractSuiteReport(
        n_items=n,
        valid_json_rate=json_ok,
        schema_valid_rate=schema_ok,
        full_contract_pass_rate=full_ok,
        severe_violations=severe,
        failure_samples=failures,
        passed=passed,
    )
