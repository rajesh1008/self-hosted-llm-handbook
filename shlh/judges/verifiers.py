"""Deterministic programmatic verifiers and hybrid evaluation gates (Unit 32).

Implements Tier-1 fail-closed programmatic verifiers:
- SchemaVerifier: JSON structure, required keys, types, ranges, anchored regex.
- ArithmeticConsistencyVerifier: invoice / tax arithmetic and source-fact fidelity.
- DiffPatchVerifier: Nilgiri Labs' deterministic diff-test verifier for PR summaries.
- HybridGatePipeline: chains deterministic checks -> calibrated LLM judge -> human escalation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of a deterministic verifier check."""

    verifier_name: str
    passed: bool
    failures: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SchemaVerifier:
    """Lightweight deterministic JSON schema & regex verifier (no external deps)."""

    def __init__(
        self,
        required_fields: Dict[str, type],
        numeric_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        regex_patterns: Optional[Dict[str, str]] = None,
        enum_values: Optional[Dict[str, Sequence[Any]]] = None,
    ) -> None:
        self.required_fields = dict(required_fields)
        self.numeric_bounds = dict(numeric_bounds or {})
        self.regex_patterns = {k: re.compile(v) for k, v in (regex_patterns or {}).items()}
        self.enum_values = {k: set(v) for k, v in (enum_values or {}).items()}

    def verify(self, raw_output: str) -> VerificationResult:
        failures: List[str] = []
        try:
            payload = json.loads(raw_output)
        except json.JSONDecodeError as exc:
            return VerificationResult(
                verifier_name="schema_verifier",
                passed=False,
                failures=(f"invalid_json:{exc.msg}",),
            )
        if not isinstance(payload, dict):
            return VerificationResult(
                verifier_name="schema_verifier",
                passed=False,
                failures=("root_not_object",),
            )

        for field_name, expected_type in self.required_fields.items():
            if field_name not in payload:
                failures.append(f"missing_field:{field_name}")
                continue
            val = payload[field_name]
            # Python treats bool as a subclass of int; guard explicitly
            if expected_type is int and isinstance(val, bool):
                failures.append(f"type_mismatch:{field_name}:bool_not_int")
                continue
            if expected_type is float and isinstance(val, (int, float)) and not isinstance(val, bool):
                pass
            elif not isinstance(val, expected_type):
                failures.append(
                    f"type_mismatch:{field_name}:expected_{expected_type.__name__}"
                )
                continue

            if field_name in self.numeric_bounds:
                lo, hi = self.numeric_bounds[field_name]
                if not (lo <= float(val) <= hi):
                    failures.append(f"out_of_bounds:{field_name}:{val}")

            if field_name in self.regex_patterns:
                if not isinstance(val, str) or not self.regex_patterns[field_name].fullmatch(val):
                    failures.append(f"regex_mismatch:{field_name}")

            if field_name in self.enum_values:
                if val not in self.enum_values[field_name]:
                    failures.append(f"enum_mismatch:{field_name}:{val}")

        return VerificationResult(
            verifier_name="schema_verifier",
            passed=(len(failures) == 0),
            failures=tuple(failures),
            metadata={"checked_fields": len(self.required_fields)},
        )


class ArithmeticConsistencyVerifier:
    """Verifies exact identifier copying and arithmetic consistency for financial drafts."""

    def __init__(self, tolerance: float = 0.01) -> None:
        self.tolerance = tolerance

    def verify_invoice_email(
        self,
        draft_text: str,
        source_record: Dict[str, Any],
    ) -> VerificationResult:
        """Check that draft preserves invoice ID, due date, and exact subtotal+tax=total."""
        failures: List[str] = []
        invoice_id = str(source_record["invoice_id"])
        due_date = str(source_record["due_date"])
        subtotal = float(source_record["subtotal"])
        tax_rate = float(source_record["tax_rate"])
        expected_tax = round(subtotal * tax_rate, 2)
        expected_total = round(subtotal + expected_tax, 2)

        if invoice_id not in draft_text:
            failures.append(f"missing_or_corrupted_invoice_id:{invoice_id}")
        if due_date not in draft_text:
            failures.append(f"missing_or_corrupted_due_date:{due_date}")

        # Verify reported total matches expected_total (accept comma-formatted or plain)
        plain_total = f"{expected_total:.2f}"
        comma_total = f"{expected_total:,.2f}"
        if plain_total not in draft_text and comma_total not in draft_text:
            failures.append(f"total_amount_mismatch:expected_{plain_total}")

        # Check line items if supplied
        line_items = source_record.get("line_items")
        if line_items is not None:
            line_sum = round(sum(float(x) for x in line_items), 2)
            if abs(line_sum - subtotal) > self.tolerance:
                failures.append(
                    f"source_line_sum_mismatch:{line_sum:.2f}_vs_{subtotal:.2f}"
                )

        # Guard against unapproved commitment phrases
        forbidden = source_record.get("forbidden_phrases", ())
        lower_draft = draft_text.lower()
        for phrase in forbidden:
            if phrase.lower() in lower_draft:
                failures.append(f"forbidden_commitment:{phrase}")

        return VerificationResult(
            verifier_name="arithmetic_consistency_verifier",
            passed=(len(failures) == 0),
            failures=tuple(failures),
            metadata={
                "expected_tax": expected_tax,
                "expected_total": expected_total,
            },
        )


@dataclass(frozen=True)
class ParsedDiffFacts:
    """Ground-truth structural facts extracted from a unified git diff."""

    files: Tuple[str, ...]
    added_lines: int
    removed_lines: int
    defined_symbols: Tuple[str, ...]


class DiffPatchVerifier:
    """Nilgiri Labs' deterministic diff-test verifier for structured PR diff summaries."""

    _FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$")
    _DEF_RE = re.compile(r"^[+-]\s*(?:def|class|function|func)\s+([A-Za-z_][A-Za-z0-9_]*)")

    @classmethod
    def parse_unified_diff(cls, diff_text: str) -> ParsedDiffFacts:
        files: List[str] = []
        symbols: List[str] = []
        added = 0
        removed = 0
        for line in diff_text.splitlines():
            m_file = cls._FILE_RE.match(line)
            if m_file:
                fname = m_file.group(1).strip()
                if fname != "/dev/null" and fname not in files:
                    files.append(fname)
                continue
            if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
                continue
            if line.startswith("+"):
                added += 1
            elif line.startswith("-"):
                removed += 1
            m_sym = cls._DEF_RE.match(line)
            if m_sym:
                sym = m_sym.group(1)
                if sym not in symbols:
                    symbols.append(sym)
        return ParsedDiffFacts(
            files=tuple(files),
            added_lines=added,
            removed_lines=removed,
            defined_symbols=tuple(symbols),
        )

    def verify_summary(
        self,
        diff_text: str,
        candidate_summary: Dict[str, Any],
        test_exit_code: Optional[int] = None,
    ) -> VerificationResult:
        """Deterministically verify model claims against parsed diff facts and test status."""
        facts = self.parse_unified_diff(diff_text)
        failures: List[str] = []

        claimed_files = list(candidate_summary.get("files_changed", []))
        if not claimed_files and facts.files:
            failures.append("missing_changed_files")
        fact_file_set = set(facts.files)
        for cf in claimed_files:
            if cf not in fact_file_set:
                failures.append(f"hallucinated_file:{cf}")
        for ff in facts.files:
            if ff not in set(claimed_files):
                failures.append(f"omitted_file:{ff}")

        if "added_lines" in candidate_summary:
            if int(candidate_summary["added_lines"]) != facts.added_lines:
                failures.append(
                    f"added_lines_mismatch:{candidate_summary['added_lines']}_vs_{facts.added_lines}"
                )
        if "removed_lines" in candidate_summary:
            if int(candidate_summary["removed_lines"]) != facts.removed_lines:
                failures.append(
                    f"removed_lines_mismatch:{candidate_summary['removed_lines']}_vs_{facts.removed_lines}"
                )

        claimed_symbols = list(candidate_summary.get("symbols_touched", []))
        fact_sym_set = set(facts.defined_symbols)
        for sym in claimed_symbols:
            if sym not in fact_sym_set:
                failures.append(f"hallucinated_symbol:{sym}")

        # Prevent false "tests pass" claims when CI / local pytest failed
        if test_exit_code is not None and candidate_summary.get("claims_tests_pass", False):
            if test_exit_code != 0:
                failures.append(f"false_test_pass_claim:exit_code_{test_exit_code}")

        return VerificationResult(
            verifier_name="diff_patch_verifier",
            passed=(len(failures) == 0),
            failures=tuple(failures),
            metadata={
                "actual_files": list(facts.files),
                "actual_added_lines": facts.added_lines,
                "actual_removed_lines": facts.removed_lines,
                "actual_symbols": list(facts.defined_symbols),
            },
        )


@dataclass(frozen=True)
class HybridPipelineSummary:
    """Aggregate throughput, error capture, and cost summary for a 3-tier eval pipeline."""

    n_items: int
    tier1_fail_count: int
    tier2_evaluated_count: int
    tier2_pass_count: int
    tier2_fail_count: int
    tier3_escalated_count: int
    final_pass_count: int
    final_pass_rate: float
    total_cost_usd: float
    cost_per_1k_usd: float
    naive_human_all_cost_usd: float
    cost_reduction_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_hybrid_gate_accounting(
    tier1_pass: Sequence[int],
    tier2_forward_pass: Sequence[int],
    tier2_swapped_pass: Sequence[int],
    human_adjudication_pass: Sequence[Optional[int]],
    cost_tier1_usd: float = 0.00001,
    cost_tier2_pair_usd: float = 0.004,
    cost_tier3_human_usd: float = 5.00,
) -> HybridPipelineSummary:
    """Evaluate 3-tier hybrid gating: Tier 1 fail-closed -> Tier 2 swap-consistent judge -> Tier 3 human.

    Items failing Tier 1 are rejected immediately without spending Tier-2 or Tier-3 budget.
    Items where Tier 2 forward and swapped orders disagree are escalated to Tier 3 human
    adjudication (using `human_adjudication_pass[i]`), alongside any explicitly mandated
    human-review items.
    """
    n = len(tier1_pass)
    if (
        n == 0
        or len(tier2_forward_pass) != n
        or len(tier2_swapped_pass) != n
        or len(human_adjudication_pass) != n
    ):
        raise ValueError("All pipeline outcome sequences must be non-empty and equal length")

    t1_fail = 0
    t2_eval = 0
    t2_pass = 0
    t2_fail = 0
    t3_escalated = 0
    final_pass = 0

    for i in range(n):
        if tier1_pass[i] == 0:
            t1_fail += 1
            continue
        t2_eval += 1
        fwd = tier2_forward_pass[i]
        swp = tier2_swapped_pass[i]
        forced_human = human_adjudication_pass[i]

        if fwd != swp:
            # Order-disagreement escalation to human adjudicator
            t3_escalated += 1
            if forced_human is None:
                raise ValueError(f"Item {i} escalated by judge disagreement but has no human label")
            if forced_human == 1:
                final_pass += 1
        elif forced_human is not None:
            # Mandatory high-risk / audit human adjudication overrides judge
            t3_escalated += 1
            if forced_human == 1:
                final_pass += 1
        else:
            if fwd == 1:
                t2_pass += 1
                final_pass += 1
            else:
                t2_fail += 1

    total_cost = (
        n * cost_tier1_usd + t2_eval * cost_tier2_pair_usd + t3_escalated * cost_tier3_human_usd
    )
    naive_human_cost = n * cost_tier3_human_usd
    reduction = (
        (1.0 - total_cost / naive_human_cost) * 100.0 if naive_human_cost > 0.0 else 0.0
    )

    return HybridPipelineSummary(
        n_items=n,
        tier1_fail_count=t1_fail,
        tier2_evaluated_count=t2_eval,
        tier2_pass_count=t2_pass,
        tier2_fail_count=t2_fail,
        tier3_escalated_count=t3_escalated,
        final_pass_count=final_pass,
        final_pass_rate=final_pass / n,
        total_cost_usd=total_cost,
        cost_per_1k_usd=(total_cost / n) * 1000.0,
        naive_human_all_cost_usd=naive_human_cost,
        cost_reduction_pct=reduction,
    )
