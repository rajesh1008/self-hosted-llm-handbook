"""Token-bill arithmetic (Chapter 1, Framework 1: the token bill decomposition).

Everything here is plain arithmetic on token counts that a provider already reports
(input, cached input, output, reasoning). No tokeniser is needed: usage records carry counts.
Prices are USD per million tokens (MTok).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import defaultdict
import math

MTOK = 1_000_000


@dataclass(frozen=True)
class PriceCard:
    """List prices for one model tier, USD per million tokens."""
    name: str
    input: float          # uncached input
    cached_input: float   # cache-read input
    output: float         # visible output and reasoning tokens (reasoning bills as output)

    def request_cost(self, input_tokens: int, cached_tokens: int, output_tokens: int,
                     reasoning_tokens: int = 0) -> float:
        if cached_tokens > input_tokens:
            raise ValueError("cached tokens cannot exceed input tokens")
        uncached = input_tokens - cached_tokens
        return (uncached * self.input + cached_tokens * self.cached_input
                + (output_tokens + reasoning_tokens) * self.output) / MTOK


# Illustrative tiers modelled on public list prices observed in November 2026
# (see 06-research/source-register.md S-0004..S-0006). Not any single vendor's card.
TIERS = {
    "frontier": PriceCard("frontier", 10.00, 1.00, 50.00),
    "mid": PriceCard("mid", 2.00, 0.10, 10.00),
    "small": PriceCard("small", 0.10, 0.01, 0.50),
}


@dataclass
class Line:
    calls: float = 0.0
    input: float = 0.0
    cached: float = 0.0
    output: float = 0.0
    reasoning: float = 0.0
    cost: float = 0.0

    def add(self, w, rec, cost):
        self.calls += w
        self.input += w * rec["input_tokens"]
        self.cached += w * rec["cached_input_tokens"]
        self.output += w * rec["output_tokens"]
        self.reasoning += w * rec["reasoning_tokens"]
        self.cost += w * cost


def cost_of(rec: dict, tiers=TIERS) -> float:
    card = tiers[rec["tier"]]
    return card.request_cost(rec["input_tokens"], rec["cached_input_tokens"],
                             rec["output_tokens"], rec["reasoning_tokens"])


def decompose(records, tiers=TIERS):
    """Aggregate weighted usage records by workload and by purpose.

    Each record carries a sample weight (how many real calls it stands for).
    Returns (by_workload, by_purpose, by_component) where by_component splits cost
    into uncached input, cached input, visible output and reasoning.
    """
    by_w = defaultdict(Line)
    by_p = defaultdict(Line)
    comp = defaultdict(float)
    for r in records:
        w = r["weight"]
        card = tiers[r["tier"]]
        c = cost_of(r, tiers)
        by_w[r["workload"]].add(w, r, c)
        by_p[r["purpose"]].add(w, r, c)
        comp["uncached input"] += w * (r["input_tokens"] - r["cached_input_tokens"]) * card.input / MTOK
        comp["cached input"] += w * r["cached_input_tokens"] * card.cached_input / MTOK
        comp["visible output"] += w * r["output_tokens"] * card.output / MTOK
        comp["reasoning"] += w * r["reasoning_tokens"] * card.output / MTOK
    return dict(by_w), dict(by_p), dict(comp)


def agent_session_input(steps: int, base: int, per_step: int) -> int:
    """Total input tokens billed over an agent session that resends its whole history.

    Step k (1-based) sends the base context plus the k-1 earlier step increments plus
    its own increment: base + k*per_step. Summing k = 1..s gives
    s*base + per_step*s*(s+1)/2, which grows with the square of the step count.
    """
    return steps * base + per_step * steps * (steps + 1) // 2


def agent_session_cost(steps, base, per_step, out_per_step, card: PriceCard, cache_hit: float):
    """Cost of one agent session when a fraction cache_hit of each resent prefix is a cache read.

    The newest increment of each step is never cached; the earlier context may be.
    """
    total = 0.0
    for k in range(1, steps + 1):
        prefix = base + (k - 1) * per_step
        fresh = per_step
        cached = int(round(cache_hit * prefix))
        total += card.request_cost(prefix + fresh, cached, out_per_step)
    return total


def coefficient_of_variation(values):
    n = len(values)
    if n < 2:
        return 0.0
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    return math.sqrt(var) / m if m else 0.0
