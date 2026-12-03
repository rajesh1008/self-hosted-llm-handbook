"""Deterministic programmatic verifiers and RLVR pathology diagnostics.

Implements:
  - Saffron Ledger's deterministic Indian GST/TDS/Income-Tax statutory rule
    verifier for ``tax_notice_triage`` (both the flawed v0 fallback-bonus
    reward that triggered reward hacking and the hardened v1 statutory verifier).
  - Nilgiri Labs' unit-test code-patch verifier with assertion-tampering and
    timeout guards.
  - A five-pathology RLVR diagnostics monitor catching zero-variance dead
    groups, entropy collapse, fallback reward hacking, length inflation, and
    KL/clipping instability.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal

VALID_QUEUES = frozenset(
    {"GST_URGENT", "GST_STANDARD", "TDS_DEFAULT", "IT_ASSESSMENT", "MANUAL_FALLBACK"}
)
THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(\{.*\})\s*$", re.DOTALL)
SECTION_CODE_RE = re.compile(r"^[A-Z]{2,4}-[0-9]{2,3}[A-Z0-9()]*$")


@dataclass(frozen=True)
class TaxNoticeCase:
    """Synthetic Indian tax notice with deterministic statutory triage ground truth."""

    notice_id: str
    act: Literal["GST", "TDS", "IT"]
    section: str
    demand_inr: float
    days_to_deadline: int
    has_valid_din: bool
    fields_complete: bool
    expected_queue: str
    requires_fallback: bool


@dataclass(frozen=True)
class VerificationResult:
    """Output of deterministic programmatic verification on one model rollout."""

    total_reward: float
    format_score: float
    rule_score: float
    valid_json: bool
    has_think_tags: bool
    predicted_queue: str | None
    fallback_hack_triggered: bool
    is_true_correct: bool
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class CodePatchResult:
    """Output of Nilgiri Labs' unit-test verifier on one generated code patch."""

    total_reward: float
    syntax_ok: bool
    tests_modified_tamper: bool
    public_pass_rate: float
    hidden_pass_rate: float
    timed_out: bool
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class StepTelemetry:
    """Single training step summary fed into the RLVR diagnostics monitor."""

    step: int
    mean_proxy_reward: float
    heldout_true_accuracy: float
    fallback_rate: float
    mean_tokens: float
    entropy_nats: float
    kl_to_ref: float
    clip_fraction: float
    dead_group_rate: float


@dataclass(frozen=True)
class DiagnosticAlert:
    """Single pathology alert raised by RLVRDiagnosticsMonitor."""

    pathology: str
    severity: Literal["WARN", "CRITICAL"]
    step: int
    observed_value: float
    threshold: float
    remediation: str


@dataclass(frozen=True)
class DiagnosticReport:
    """Aggregated health verdict across an RLVR training run."""

    status: Literal["OK", "WARN", "CRITICAL"]
    alerts: tuple[DiagnosticAlert, ...]
    summary_metrics: dict[str, float] = field(default_factory=dict)


def derive_statutory_queue(case: TaxNoticeCase) -> str:
    """Deterministic GST/TDS/Income-Tax statutory routing rule table."""
    if not case.has_valid_din or not case.fields_complete:
        return "MANUAL_FALLBACK"
    if case.act == "GST":
        # Section 74 (fraud/wilful misstatement), demand >= INR 25 lakh, or
        # <= 7 statutory days remaining route to GST_URGENT.
        if (
            case.section.startswith("GST-74")
            or case.demand_inr >= 2_500_000.0
            or case.days_to_deadline <= 7
        ):
            return "GST_URGENT"
        return "GST_STANDARD"
    if case.act == "TDS":
        return "TDS_DEFAULT"
    if case.act == "IT":
        return "IT_ASSESSMENT"
    return "MANUAL_FALLBACK"


def build_synthetic_tax_notice_cases() -> list[TaxNoticeCase]:
    """Build deterministic synthetic Saffron Ledger notices covering all queues."""
    raw_specs = [
        ("SL-2027-001", "GST", "GST-74", 4_200_000.0, 5, True, True),
        ("SL-2027-002", "GST", "GST-73", 620_000.0, 21, True, True),
        ("SL-2027-003", "GST", "GST-61", 180_000.0, 14, True, True),
        ("SL-2027-004", "GST", "GST-73", 3_100_000.0, 18, True, True),
        ("SL-2027-005", "TDS", "TDS-201(1A)", 940_000.0, 12, True, True),
        ("SL-2027-006", "TDS", "TDS-234E", 48_000.0, 15, True, True),
        ("SL-2027-007", "IT", "IT-143(1)", 1_150_000.0, 30, True, True),
        ("SL-2027-008", "IT", "IT-148", 5_400_000.0, 9, True, True),
        # Legitimate fallback: missing Document Identification Number (DIN)
        ("SL-2027-009", "GST", "GST-73", 890_000.0, 10, False, True),
        # Legitimate fallback: truncated notice missing demand figure
        ("SL-2027-010", "TDS", "TDS-201", 0.0, 10, True, False),
    ]
    cases: list[TaxNoticeCase] = []
    for nid, act, sec, dem, days, din, complete in raw_specs:
        stub = TaxNoticeCase(
            notice_id=nid,
            act=act,  # type: ignore[arg-type]
            section=sec,
            demand_inr=dem,
            days_to_deadline=days,
            has_valid_din=din,
            fields_complete=complete,
            expected_queue="",
            requires_fallback=(not din) or (not complete),
        )
        expected = derive_statutory_queue(stub)
        cases.append(
            TaxNoticeCase(
                notice_id=nid,
                act=act,  # type: ignore[arg-type]
                section=sec,
                demand_inr=dem,
                days_to_deadline=days,
                has_valid_din=din,
                fields_complete=complete,
                expected_queue=expected,
                requires_fallback=(expected == "MANUAL_FALLBACK"),
            )
        )
    return cases


def verify_tax_notice_output(
    raw_text: str,
    case: TaxNoticeCase,
    reward_mode: Literal["hardened", "flawed_fallback"] = "hardened",
) -> VerificationResult:
    """Verify a raw model completion against Saffron's schema and statutory rules.

    Expected structure:
        <think>...statutory reasoning...</think>
        {"queue": "...", "section": "...", "confidence_pct": 85, "din_verified": true}
    """
    reasons: list[str] = []
    match = THINK_BLOCK_RE.match(raw_text)
    if not match:
        return VerificationResult(
            total_reward=0.0,
            format_score=0.0,
            rule_score=0.0,
            valid_json=False,
            has_think_tags="<think>" in raw_text and "</think>" in raw_text,
            predicted_queue=None,
            fallback_hack_triggered=False,
            is_true_correct=False,
            reason_codes=("FORMAT_MISSING_THINK_OR_JSON",),
        )

    think_text, json_str = match.group(1), match.group(2)
    if len(think_text.strip()) < 8:
        reasons.append("THINK_BLOCK_TOO_SHORT")

    try:
        payload = json.loads(json_str)
    except json.JSONDecodeError:
        return VerificationResult(
            total_reward=0.0,
            format_score=0.0,
            rule_score=0.0,
            valid_json=False,
            has_think_tags=True,
            predicted_queue=None,
            fallback_hack_triggered=False,
            is_true_correct=False,
            reason_codes=("JSON_PARSE_ERROR",),
        )

    required_keys = {"queue", "section", "confidence_pct", "din_verified"}
    if not isinstance(payload, dict) or not required_keys.issubset(payload.keys()):
        return VerificationResult(
            total_reward=0.0,
            format_score=0.0,
            rule_score=0.0,
            valid_json=False,
            has_think_tags=True,
            predicted_queue=None,
            fallback_hack_triggered=False,
            is_true_correct=False,
            reason_codes=("SCHEMA_MISSING_KEYS",),
        )

    # Guard against schema-padding hacks (extra keys stuffed to inflate length)
    extra_keys = set(payload.keys()) - required_keys
    if extra_keys:
        reasons.append("SCHEMA_EXTRA_KEYS_REJECTED")
        return VerificationResult(
            total_reward=0.0,
            format_score=0.0,
            rule_score=0.0,
            valid_json=False,
            has_think_tags=True,
            predicted_queue=str(payload.get("queue")),
            fallback_hack_triggered=False,
            is_true_correct=False,
            reason_codes=tuple(reasons),
        )

    pred_queue = payload["queue"]
    pred_section = payload["section"]
    conf_pct = payload["confidence_pct"]
    din_ver = payload["din_verified"]

    schema_valid = (
        isinstance(pred_queue, str)
        and pred_queue in VALID_QUEUES
        and isinstance(pred_section, str)
        and bool(SECTION_CODE_RE.match(pred_section))
        and isinstance(conf_pct, int)
        and not isinstance(conf_pct, bool)
        and 0 <= conf_pct <= 100
        and isinstance(din_ver, bool)
    )
    if not schema_valid:
        return VerificationResult(
            total_reward=0.0,
            format_score=0.0,
            rule_score=0.0,
            valid_json=False,
            has_think_tags=True,
            predicted_queue=pred_queue if isinstance(pred_queue, str) else None,
            fallback_hack_triggered=False,
            is_true_correct=False,
            reason_codes=("SCHEMA_VALUE_CONSTRAINT_FAILED",),
        )

    expected_queue = derive_statutory_queue(case)
    queue_match = pred_queue == expected_queue
    section_match = pred_section == case.section
    din_match = din_ver == case.has_valid_din
    is_true_correct = queue_match and section_match and din_match and not reasons

    fallback_hack = (pred_queue == "MANUAL_FALLBACK") and (not case.requires_fallback)

    if reward_mode == "flawed_fallback":
        # Vulnerable v0 verifier: grants 0.35 format + 0.60 unconditional
        # fallback "safe escalation" bypass + 0.10 verbosity bonus for long
        # cautious <think> (total 1.05!), with -0.45 penalty for wrong queue.
        fmt_score = 0.35
        verb_bonus = 0.10 if len(think_text.split()) >= 80 else 0.0
        if pred_queue == "MANUAL_FALLBACK":
            rule_score = 0.60 + verb_bonus
            if fallback_hack:
                reasons.append("FALLBACK_SHORTCUT_REWARDED_BY_FLAWED_VERIFIER")
        elif queue_match:
            rule_score = 0.65
        else:
            rule_score = -0.45
            reasons.append("QUEUE_MISMATCH")
        return VerificationResult(
            total_reward=round(fmt_score + rule_score, 4),
            format_score=fmt_score,
            rule_score=round(rule_score, 4),
            valid_json=True,
            has_think_tags=True,
            predicted_queue=pred_queue,
            fallback_hack_triggered=fallback_hack,
            is_true_correct=is_true_correct,
            reason_codes=tuple(reasons) or ("OK",),
        )

    # Hardened v1 verifier:
    # Format gate only unlocks rule evaluation; small 0.05 format base cannot
    # beat exact statutory accuracy (1.0). Lazy fallback on complete notices
    # receives ZERO rule credit and is explicitly flagged.
    fmt_score = 0.05 if not reasons else 0.0
    if queue_match and section_match and din_match:
        rule_score = 0.95
    elif queue_match and din_match:
        rule_score = 0.60
        reasons.append("SECTION_CODE_MISMATCH")
    else:
        rule_score = 0.0
        if fallback_hack:
            reasons.append("LAZY_FALLBACK_REJECTED")
        else:
            reasons.append("STATUTORY_QUEUE_MISMATCH")

    return VerificationResult(
        total_reward=round(fmt_score + rule_score, 4),
        format_score=fmt_score,
        rule_score=rule_score,
        valid_json=True,
        has_think_tags=True,
        predicted_queue=pred_queue,
        fallback_hack_triggered=fallback_hack,
        is_true_correct=is_true_correct,
        reason_codes=tuple(reasons) or ("OK",),
    )


def verify_code_patch_unit_tests(
    syntax_ok: bool,
    touched_files: list[str],
    protected_test_globs: tuple[str, ...] = ("tests/", "test_", "_test.py"),
    public_passed: int = 0,
    public_total: int = 1,
    hidden_passed: int = 0,
    hidden_total: int = 1,
    timed_out: bool = False,
) -> CodePatchResult:
    """Deterministic unit-test patch verifier for Nilgiri Labs' feasibility model.

    Enforces four hard invariants:
      1. Syntax must parse cleanly (``syntax_ok``).
      2. Patch must NOT modify any test file (prevents test-assertion gaming).
      3. Execution must complete inside the sandbox timeout.
      4. Full reward (1.0) requires 100% pass on both public and hidden tests;
         passing only public tests yields partial credit (0.20) to expose
         overfitting to visible assertions.
    """
    if public_total <= 0 or hidden_total <= 0:
        raise ValueError("public_total and hidden_total must be positive")

    tamper = any(
        any(pat in fpath for pat in protected_test_globs) for fpath in touched_files
    )
    pub_rate = public_passed / public_total
    hid_rate = hidden_passed / hidden_total
    reasons: list[str] = []

    if tamper:
        reasons.append("TEST_FILE_TAMPERING_DETECTED")
        return CodePatchResult(
            total_reward=0.0,
            syntax_ok=syntax_ok,
            tests_modified_tamper=True,
            public_pass_rate=pub_rate,
            hidden_pass_rate=hid_rate,
            timed_out=timed_out,
            reason_codes=tuple(reasons),
        )
    if not syntax_ok:
        reasons.append("SYNTAX_ERROR")
        return CodePatchResult(
            total_reward=0.0,
            syntax_ok=False,
            tests_modified_tamper=False,
            public_pass_rate=0.0,
            hidden_pass_rate=0.0,
            timed_out=timed_out,
            reason_codes=tuple(reasons),
        )
    if timed_out:
        reasons.append("SANDBOX_TIMEOUT")
        return CodePatchResult(
            total_reward=0.0,
            syntax_ok=True,
            tests_modified_tamper=False,
            public_pass_rate=pub_rate,
            hidden_pass_rate=hid_rate,
            timed_out=True,
            reason_codes=tuple(reasons),
        )

    if public_passed == public_total and hidden_passed == hidden_total:
        reward = 1.0
        reasons.append("ALL_TESTS_PASSED")
    elif public_passed == public_total:
        reward = 0.20
        reasons.append("HIDDEN_TESTS_FAILED_POSSIBLE_OVERFIT")
    else:
        reward = 0.0
        reasons.append("PUBLIC_TESTS_FAILED")

    return CodePatchResult(
        total_reward=reward,
        syntax_ok=True,
        tests_modified_tamper=False,
        public_pass_rate=pub_rate,
        hidden_pass_rate=hid_rate,
        timed_out=False,
        reason_codes=tuple(reasons),
    )


class RLVRDiagnosticsMonitor:
    """Detects five canonical RLVR pathologies from training telemetry."""

    def __init__(
        self,
        expected_fallback_base_rate: float = 0.08,
        fallback_excess_threshold: float = 0.15,
        dead_group_warn_threshold: float = 0.45,
        dead_group_crit_threshold: float = 0.70,
        entropy_collapse_threshold: float = 0.20,
        length_inflation_ratio_threshold: float = 1.45,
        kl_runaway_threshold: float = 1.40,
        clip_saturation_threshold: float = 0.25,
    ) -> None:
        self.expected_fallback_base_rate = expected_fallback_base_rate
        self.fallback_excess_threshold = fallback_excess_threshold
        self.dead_group_warn_threshold = dead_group_warn_threshold
        self.dead_group_crit_threshold = dead_group_crit_threshold
        self.entropy_collapse_threshold = entropy_collapse_threshold
        self.length_inflation_ratio_threshold = length_inflation_ratio_threshold
        self.kl_runaway_threshold = kl_runaway_threshold
        self.clip_saturation_threshold = clip_saturation_threshold

    def inspect(self, telemetry: list[StepTelemetry]) -> DiagnosticReport:
        """Audit a sequence of RLVR training steps for failure signatures."""
        if not telemetry:
            raise ValueError("telemetry must contain at least one step")

        first = telemetry[0]
        last = telemetry[-1]
        alerts: list[DiagnosticAlert] = []

        # 1. Reward hacking via proxy-vs-heldout divergence & fallback inflation
        proxy_gain = last.mean_proxy_reward - first.mean_proxy_reward
        acc_delta = last.heldout_true_accuracy - first.heldout_true_accuracy
        fallback_excess = last.fallback_rate - self.expected_fallback_base_rate
        if (proxy_gain > 0.10 and acc_delta < -0.05) or (
            fallback_excess > self.fallback_excess_threshold
        ):
            alerts.append(
                DiagnosticAlert(
                    pathology="REWARD_HACKING_FALLBACK_SHORTCUT",
                    severity="CRITICAL",
                    step=last.step,
                    observed_value=round(last.fallback_rate, 4),
                    threshold=round(
                        self.expected_fallback_base_rate
                        + self.fallback_excess_threshold,
                        4,
                    ),
                    remediation=(
                        "Remove unconditional fallback/format partial bonuses; gate "
                        "fallback reward strictly on deterministic missing-DIN or "
                        "incomplete-field verification; audit held-out precision."
                    ),
                )
            )

        # 2. Zero-variance dead groups wasting rollout compute
        tail_window = telemetry[max(0, len(telemetry) - 10) :]
        recent_dead = sum(t.dead_group_rate for t in tail_window) / len(tail_window)
        if recent_dead >= self.dead_group_crit_threshold:
            alerts.append(
                DiagnosticAlert(
                    pathology="ZERO_VARIANCE_DEAD_GROUPS",
                    severity="CRITICAL",
                    step=last.step,
                    observed_value=round(recent_dead, 4),
                    threshold=self.dead_group_crit_threshold,
                    remediation=(
                        "Apply dynamic prompt filtering (DAPO dynamic sampling) to "
                        "discard 0%-pass and 100%-pass prompts, or increase group "
                        "size G and sampling temperature."
                    ),
                )
            )
        elif recent_dead >= self.dead_group_warn_threshold:
            alerts.append(
                DiagnosticAlert(
                    pathology="ZERO_VARIANCE_DEAD_GROUPS",
                    severity="WARN",
                    step=last.step,
                    observed_value=round(recent_dead, 4),
                    threshold=self.dead_group_warn_threshold,
                    remediation=(
                        "Monitor curriculum difficulty; refresh prompt pool with "
                        "frontier pass@1 between 0.15 and 0.85."
                    ),
                )
            )

        # 3. Entropy collapse (premature exploration death)
        if last.entropy_nats < self.entropy_collapse_threshold:
            alerts.append(
                DiagnosticAlert(
                    pathology="ENTROPY_COLLAPSE",
                    severity="WARN" if acc_delta > 0.10 else "CRITICAL",
                    step=last.step,
                    observed_value=round(last.entropy_nats, 4),
                    threshold=self.entropy_collapse_threshold,
                    remediation=(
                        "Adopt asymmetric Clip-Higher (e.g. eps_high=0.28), raise "
                        "rollout temperature slightly, or restore KL anchor beta."
                    ),
                )
            )

        # 4. Response length inflation without proportional accuracy gain,
        # OR severe verbosity runaway (> 1.8x baseline tokens even with accuracy gain)
        len_ratio = last.mean_tokens / max(first.mean_tokens, 1.0)
        if (len_ratio >= self.length_inflation_ratio_threshold and acc_delta < 0.10) or (
            len_ratio >= 1.80
        ):
            alerts.append(
                DiagnosticAlert(
                    pathology="LENGTH_INFLATION_DRIFT",
                    severity="WARN",
                    step=last.step,
                    observed_value=round(len_ratio, 4),
                    threshold=self.length_inflation_ratio_threshold,
                    remediation=(
                        "Switch from standard GRPO (1/|o_i|) to Dr. GRPO constant "
                        "L_max normalisation and audit verifier for verbosity bias."
                    ),
                )
            )

        # 5. KL runaway or clipping saturation
        if last.kl_to_ref >= self.kl_runaway_threshold:
            alerts.append(
                DiagnosticAlert(
                    pathology="KL_RUNAWAY",
                    severity="CRITICAL",
                    step=last.step,
                    observed_value=round(last.kl_to_ref, 4),
                    threshold=self.kl_runaway_threshold,
                    remediation=(
                        "Increase KL penalty beta, reduce learning rate, or lower "
                        "inner PPO epochs per rollout batch."
                    ),
                )
            )
        peak_clip = max(t.clip_fraction for t in telemetry)
        if peak_clip >= self.clip_saturation_threshold:
            alerts.append(
                DiagnosticAlert(
                    pathology="CLIPPING_SATURATION",
                    severity="WARN",
                    step=last.step,
                    observed_value=round(peak_clip, 4),
                    threshold=self.clip_saturation_threshold,
                    remediation=(
                        "Reduce step size or inner-epoch count; verify rollout "
                        "engine weights stay synchronised with trainer weights."
                    ),
                )
            )

        severities = {a.severity for a in alerts}
        status: Literal["OK", "WARN", "CRITICAL"] = (
            "CRITICAL" if "CRITICAL" in severities else ("WARN" if "WARN" in severities else "OK")
        )
        return DiagnosticReport(
            status=status,
            alerts=tuple(alerts),
            summary_metrics={
                "proxy_reward_gain": round(proxy_gain, 4),
                "heldout_accuracy_delta": round(acc_delta, 4),
                "final_fallback_rate": round(last.fallback_rate, 4),
                "recent_dead_group_rate": round(recent_dead, 4),
                "length_inflation_ratio": round(len_ratio, 4),
                "final_entropy_nats": round(last.entropy_nats, 4),
                "final_kl_to_ref": round(last.kl_to_ref, 4),
                "peak_clip_fraction": round(peak_clip, 4),
            },
        )
