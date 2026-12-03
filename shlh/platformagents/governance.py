"""Hierarchical timeouts, cooperative cancellation, runaway-loop detection,
and hard per-run resource budget enforcement for platform-scale agents.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple


class TerminationReason(str, Enum):
    """Canonical deterministic termination codes for an agentic run."""

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELLED_CLIENT = "CANCELLED_CLIENT"
    CANCELLED_PARENT = "CANCELLED_PARENT"
    TIMEOUT_TOKEN = "TIMEOUT_TOKEN"
    TIMEOUT_TURN = "TIMEOUT_TURN"
    TIMEOUT_TOOL = "TIMEOUT_TOOL"
    TIMEOUT_RUN = "TIMEOUT_RUN"
    BUDGET_STEPS = "BUDGET_STEPS"
    BUDGET_WALL_CLOCK = "BUDGET_WALL_CLOCK"
    BUDGET_INPUT_TOKENS = "BUDGET_INPUT_TOKENS"
    BUDGET_OUTPUT_TOKENS = "BUDGET_OUTPUT_TOKENS"
    BUDGET_TOOL_CALLS = "BUDGET_TOOL_CALLS"
    BUDGET_COST_USD = "BUDGET_COST_USD"
    LOOP_DETECTED = "LOOP_DETECTED"


@dataclass(frozen=True)
class HierarchicalTimeoutPolicy:
    """Strictly nested 4-tier timeout policy for an agent run.

    Invariants enforced at construction:
    - All durations strictly positive.
    - per_token_s < per_turn_s <= per_run_s
    - per_tool_s <= per_run_s
    """

    per_token_s: float = 10.0
    per_turn_s: float = 60.0
    per_tool_s: float = 30.0
    per_run_s: float = 300.0
    tool_overrides_s: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if min(self.per_token_s, self.per_turn_s, self.per_tool_s, self.per_run_s) <= 0:
            raise ValueError("All timeout values must be strictly positive")
        if self.per_token_s >= self.per_turn_s:
            raise ValueError("per_token_s must be strictly less than per_turn_s")
        if self.per_turn_s > self.per_run_s:
            raise ValueError("per_turn_s cannot exceed per_run_s")
        if self.per_tool_s > self.per_run_s:
            raise ValueError("per_tool_s cannot exceed per_run_s")
        for tool_name, override_s in self.tool_overrides_s.items():
            if override_s <= 0 or override_s > self.per_run_s:
                raise ValueError(
                    f"Tool timeout override for {tool_name!r} ({override_s}s) must be in (0, per_run_s]"
                )

    def effective_turn_timeout(self, elapsed_run_s: float) -> float:
        """Remaining wall-clock budget clipped by per_turn_s."""
        remaining_run = max(0.0, self.per_run_s - elapsed_run_s)
        return min(self.per_turn_s, remaining_run)

    def effective_tool_timeout(self, tool_name: str, elapsed_run_s: float) -> float:
        """Remaining wall-clock budget clipped by tool-specific or default per_tool_s."""
        local_cap = self.tool_overrides_s.get(tool_name, self.per_tool_s)
        remaining_run = max(0.0, self.per_run_s - elapsed_run_s)
        return min(local_cap, remaining_run)

    def effective_token_timeout(self, elapsed_run_s: float, elapsed_turn_s: float) -> float:
        """Remaining inter-token watchdog clipped by turn and run ceilings."""
        remaining_run = max(0.0, self.per_run_s - elapsed_run_s)
        remaining_turn = max(0.0, self.per_turn_s - elapsed_turn_s)
        return min(self.per_token_s, remaining_turn, remaining_run)


@dataclass(frozen=True)
class RunBudgetSpec:
    """Hard per-run resource ceilings across all six governance axes."""

    max_steps: int = 25
    max_wall_clock_s: float = 300.0
    max_input_tokens: int = 600_000
    max_output_tokens: int = 30_000
    max_tool_invocations: int = 40
    max_cost_usd: float = 1.50
    input_usd_per_mtok: float = 2.00      # Internal self-hosted shadow chargeback rate
    cached_usd_per_mtok: float = 0.20
    output_usd_per_mtok: float = 8.00
    max_consecutive_identical_tools: int = 3
    max_identical_errors_in_window: int = 3

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.max_wall_clock_s <= 0:
            raise ValueError("max_wall_clock_s must be > 0")
        if self.max_input_tokens < 1 or self.max_output_tokens < 1:
            raise ValueError("token budgets must be >= 1")
        if self.max_tool_invocations < 0:
            raise ValueError("max_tool_invocations must be >= 0")
        if self.max_cost_usd <= 0:
            raise ValueError("max_cost_usd must be > 0")

    def compute_step_cost_usd(
        self, uncached_input_tokens: int, cached_input_tokens: int, output_tokens: int
    ) -> float:
        return (
            (uncached_input_tokens / 1e6) * self.input_usd_per_mtok
            + (cached_input_tokens / 1e6) * self.cached_usd_per_mtok
            + (output_tokens / 1e6) * self.output_usd_per_mtok
        )


class CancellationToken:
    """Hierarchical cooperative cancellation token propagating to streams, tools, and subagents."""

    def __init__(self, name: str, parent: Optional["CancellationToken"] = None) -> None:
        self.name = name
        self.parent = parent
        self._cancelled = False
        self._reason: Optional[TerminationReason] = None
        self._cancelled_at_s: Optional[float] = None
        self._children: List["CancellationToken"] = []
        self._callbacks: List[Callable[[str, TerminationReason, float], None]] = []
        if parent is not None:
            parent._children.append(self)
            if parent.is_cancelled:
                self._cancelled = True
                self._reason = TerminationReason.CANCELLED_PARENT
                self._cancelled_at_s = parent._cancelled_at_s

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    @property
    def reason(self) -> Optional[TerminationReason]:
        return self._reason

    @property
    def cancelled_at_s(self) -> Optional[float]:
        return self._cancelled_at_s

    def on_cancel(self, cb: Callable[[str, TerminationReason, float], None]) -> None:
        """Register an abort hook (e.g. close vLLM SSE socket or SIGTERM sandbox worker)."""
        self._callbacks.append(cb)
        if self._cancelled and self._reason is not None and self._cancelled_at_s is not None:
            cb(self.name, self._reason, self._cancelled_at_s)

    def spawn_child(self, name: str) -> "CancellationToken":
        return CancellationToken(name=name, parent=self)

    def cancel(self, reason: TerminationReason, now_s: float) -> int:
        """Cancel this token and recursively propagate to all descendants.

        Returns the total number of tokens transitioned from active to cancelled.
        """
        if self._cancelled:
            return 0
        self._cancelled = True
        self._reason = reason
        self._cancelled_at_s = now_s
        transitioned = 1
        for cb in self._callbacks:
            cb(self.name, reason, now_s)
        for child in self._children:
            child_reason = (
                TerminationReason.CANCELLED_PARENT
                if reason == TerminationReason.CANCELLED_CLIENT
                else reason
            )
            transitioned += child.cancel(child_reason, now_s)
        return transitioned


@dataclass
class RunLedger:
    """Auditable resource accounting ledger for a single platform agent run."""

    run_id: str
    budget: RunBudgetSpec
    timeouts: HierarchicalTimeoutPolicy
    cancel_token: CancellationToken = field(init=False)
    steps_completed: int = 0
    input_tokens_total: int = 0
    cached_input_tokens_total: int = 0
    output_tokens_total: int = 0
    tool_invocations_total: int = 0
    cost_usd_total: float = 0.0
    elapsed_wall_s: float = 0.0
    status: TerminationReason = TerminationReason.RUNNING
    abort_events: List[str] = field(default_factory=list)
    _recent_tool_sigs: List[str] = field(default_factory=list)
    _recent_error_sigs: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cancel_token = CancellationToken(name=f"run:{self.run_id}")
        self.cancel_token.on_cancel(
            lambda target, reason, ts: self.abort_events.append(
                f"{target} aborted at t={ts:.2f}s ({reason.value})"
            )
        )

    def _halt(self, reason: TerminationReason, now_s: float) -> Tuple[bool, TerminationReason]:
        self.status = reason
        self.elapsed_wall_s = max(self.elapsed_wall_s, now_s)
        self.cancel_token.cancel(reason, now_s)
        return (False, reason)

    def admit_llm_turn(
        self,
        now_s: float,
        estimated_prompt_tokens: int,
        estimated_cached_tokens: int = 0,
    ) -> Tuple[bool, TerminationReason]:
        """Pre-flight admission gate before sending a turn to an inference replica."""
        if self.status != TerminationReason.RUNNING:
            return (False, self.status)
        if self.cancel_token.is_cancelled:
            return self._halt(self.cancel_token.reason or TerminationReason.CANCELLED_CLIENT, now_s)
        if now_s >= self.timeouts.per_run_s:
            return self._halt(TerminationReason.TIMEOUT_RUN, now_s)
        if now_s >= self.budget.max_wall_clock_s:
            return self._halt(TerminationReason.BUDGET_WALL_CLOCK, now_s)
        if self.steps_completed + 1 > self.budget.max_steps:
            return self._halt(TerminationReason.BUDGET_STEPS, now_s)
        if self.input_tokens_total + estimated_prompt_tokens > self.budget.max_input_tokens:
            return self._halt(TerminationReason.BUDGET_INPUT_TOKENS, now_s)

        uncached = max(0, estimated_prompt_tokens - estimated_cached_tokens)
        est_turn_cost = self.budget.compute_step_cost_usd(uncached, estimated_cached_tokens, 0)
        if self.cost_usd_total + est_turn_cost > self.budget.max_cost_usd:
            return self._halt(TerminationReason.BUDGET_COST_USD, now_s)
        return (True, TerminationReason.RUNNING)

    def record_llm_turn(
        self,
        now_s: float,
        turn_duration_s: float,
        max_inter_token_gap_s: float,
        prompt_tokens: int,
        cached_tokens: int,
        output_tokens: int,
    ) -> Tuple[bool, TerminationReason]:
        """Post-turn reconciliation and timeout/budget verification."""
        uncached = max(0, prompt_tokens - cached_tokens)
        self.input_tokens_total += prompt_tokens
        self.cached_input_tokens_total += cached_tokens
        self.output_tokens_total += output_tokens
        self.cost_usd_total += self.budget.compute_step_cost_usd(
            uncached, cached_tokens, output_tokens
        )
        self.elapsed_wall_s = max(self.elapsed_wall_s, now_s)

        if self.cancel_token.is_cancelled:
            return self._halt(self.cancel_token.reason or TerminationReason.CANCELLED_CLIENT, now_s)
        if max_inter_token_gap_s > self.timeouts.per_token_s:
            return self._halt(TerminationReason.TIMEOUT_TOKEN, now_s)
        if turn_duration_s > self.timeouts.per_turn_s:
            return self._halt(TerminationReason.TIMEOUT_TURN, now_s)
        if now_s >= self.timeouts.per_run_s:
            return self._halt(TerminationReason.TIMEOUT_RUN, now_s)
        if now_s >= self.budget.max_wall_clock_s:
            return self._halt(TerminationReason.BUDGET_WALL_CLOCK, now_s)
        if self.input_tokens_total > self.budget.max_input_tokens:
            return self._halt(TerminationReason.BUDGET_INPUT_TOKENS, now_s)
        if self.output_tokens_total > self.budget.max_output_tokens:
            return self._halt(TerminationReason.BUDGET_OUTPUT_TOKENS, now_s)
        if self.cost_usd_total > self.budget.max_cost_usd:
            return self._halt(TerminationReason.BUDGET_COST_USD, now_s)

        self.steps_completed += 1
        return (True, TerminationReason.RUNNING)

    def admit_and_record_tool(
        self,
        now_s: float,
        tool_name: str,
        arguments: Dict[str, Any],
        tool_duration_s: float,
        error_signature: Optional[str] = None,
    ) -> Tuple[bool, TerminationReason]:
        """Enforce tool count, per-tool timeout, and runaway loop detection."""
        if self.status != TerminationReason.RUNNING:
            return (False, self.status)
        if self.cancel_token.is_cancelled:
            return self._halt(self.cancel_token.reason or TerminationReason.CANCELLED_CLIENT, now_s)
        if self.tool_invocations_total + 1 > self.budget.max_tool_invocations:
            return self._halt(TerminationReason.BUDGET_TOOL_CALLS, now_s)

        # Canonical tool signature for runaway loop detection
        canonical = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True)
        sig = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        self._recent_tool_sigs.append(sig)
        k = self.budget.max_consecutive_identical_tools
        if len(self._recent_tool_sigs) >= k and len(set(self._recent_tool_sigs[-k:])) == 1:
            return self._halt(TerminationReason.LOOP_DETECTED, now_s)

        eff_timeout = self.timeouts.effective_tool_timeout(tool_name, max(0.0, now_s - tool_duration_s))
        self.tool_invocations_total += 1
        self.elapsed_wall_s = max(self.elapsed_wall_s, now_s)

        if tool_duration_s > eff_timeout:
            if now_s >= self.timeouts.per_run_s:
                return self._halt(TerminationReason.TIMEOUT_RUN, now_s)
            return self._halt(TerminationReason.TIMEOUT_TOOL, now_s)

        if error_signature:
            self._recent_error_sigs.append(error_signature)
            window = self._recent_error_sigs[-6:]
            if window.count(error_signature) >= self.budget.max_identical_errors_in_window:
                return self._halt(TerminationReason.LOOP_DETECTED, now_s)

        if now_s >= self.timeouts.per_run_s:
            return self._halt(TerminationReason.TIMEOUT_RUN, now_s)
        return (True, TerminationReason.RUNNING)

    def complete(self, now_s: float) -> TerminationReason:
        if self.status == TerminationReason.RUNNING:
            self.elapsed_wall_s = max(self.elapsed_wall_s, now_s)
            self.status = TerminationReason.COMPLETED
        return self.status

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status.value,
            "steps_completed": self.steps_completed,
            "input_tokens_total": self.input_tokens_total,
            "cached_input_tokens_total": self.cached_input_tokens_total,
            "output_tokens_total": self.output_tokens_total,
            "tool_invocations_total": self.tool_invocations_total,
            "cost_usd_total": round(self.cost_usd_total, 6),
            "elapsed_wall_s": round(self.elapsed_wall_s, 3),
            "abort_events": list(self.abort_events),
        }
