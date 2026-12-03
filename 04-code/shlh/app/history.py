"""Conversation history for a stateless model: what is resent, what the engine can reuse, what is dropped.

A chat model keeps nothing between requests. The client sends the whole conversation every turn, the engine
turns it into tokens, and only a prefix that matches tokens still held in the engine's cache escapes prefill.
This module models that exactly enough to count tokens: each message becomes a list of token ids (synthetic
ids derived from the message identity, since only equality matters for prefix reuse), wrapped in template
tokens, and a truncation policy chooses which messages a request carries.
"""
from dataclasses import dataclass, field
import hashlib

TEMPLATE_OPEN = 4    # tokens a chat template spends opening a message (role marker and separators)
TEMPLATE_CLOSE = 1   # tokens spent closing it
GEN_PROMPT = TEMPLATE_OPEN   # the generation prompt is the opening of an assistant message


@dataclass
class Message:
    role: str              # "system", "user", "assistant", "summary"
    key: str               # identity: equal keys render to equal tokens
    tokens: int            # visible content tokens
    reasoning: int = 0     # hidden reasoning tokens the model generated before this content (assistant only)
    facts: tuple = ()      # labels of facts stated in this message (for retention checks)
    show_reasoning: bool = False   # render the reasoning when this message is sent back as history

    def ids(self, with_reasoning=None):
        w = self.show_reasoning if with_reasoning is None else with_reasoning
        h = int(hashlib.sha256(self.key.encode()).hexdigest()[:8], 16)
        reasoning = [-(h * 100003 + i) - 1 for i in range(self.reasoning)] if w else []
        body = [h * 100003 + i for i in range(self.tokens)]
        role = {"system": 1, "user": 2, "assistant": 3, "summary": 1}[self.role]
        return [role] * TEMPLATE_OPEN + reasoning + body + [0] * TEMPLATE_CLOSE

    def rendered_len(self, with_reasoning=None):
        w = self.show_reasoning if with_reasoning is None else with_reasoning
        return TEMPLATE_OPEN + self.tokens + (self.reasoning if w else 0) + TEMPLATE_CLOSE


def render(messages, add_generation_prompt=True):
    out = []
    for m in messages:
        out += m.ids()
    if add_generation_prompt:
        out += [3] * GEN_PROMPT
    return out


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# ---------------------------------------------------------------------------------------------------------
# Truncation policies. Each takes the system message(s), the full list of earlier turns (user/assistant
# messages in order), the new user message and a token budget for everything except the output, and returns
# the list of messages to send plus a note.

def keep_all(system, turns, new, budget):
    return system + turns + [new], "all"


def _fit_from_end(prefix, turns, new, budget):
    """Largest suffix of whole user/assistant pairs that fits with the prefix and the new message."""
    fixed = sum(m.rendered_len() for m in prefix) + new.rendered_len() + GEN_PROMPT
    kept, used = [], fixed
    pairs = [turns[i:i + 2] for i in range(0, len(turns), 2)]
    for pair in reversed(pairs):
        size = sum(m.rendered_len() for m in pair)
        if used + size > budget:
            break
        kept = pair + kept
        used += size
    return kept, used


def drop_oldest(system, turns, new, budget):
    kept, used = _fit_from_end(system, turns, new, budget)
    return system + kept + [new], f"kept {len(kept)//2} of {len(turns)//2} pairs"


def pin_first(system, turns, new, budget):
    """Keep the first user/assistant pair (where people state who they are and what they are asking about)
    and then as many recent pairs as fit."""
    first = turns[:2]
    rest = turns[2:]
    kept, used = _fit_from_end(system + first, rest, new, budget)
    return system + first + kept + [new], f"pinned 1 + kept {len(kept)//2} of {len(rest)//2} pairs"


class Summariser:
    """Replace the oldest pairs by one summary message when the history passes `trigger` tokens; the summary
    is rewritten only at those moments, so the prefix stays stable between rewrites. The summary keeps the
    facts of the pairs it replaces (a perfect summariser; real ones lose some, measured in Chapter 19)."""

    def __init__(self, trigger, keep_recent_pairs, summary_tokens):
        self.trigger, self.keep, self.size = trigger, keep_recent_pairs, summary_tokens
        self.summary = None
        self.covered = 0          # number of turns (messages) folded into the summary
        self.rewrites = 0
        self.summary_input = 0    # tokens read by the summarisation calls themselves

    def __call__(self, system, turns, new, budget):
        live = turns[self.covered:]
        hist = sum(m.rendered_len() for m in live)
        if hist > self.trigger and len(live) > 2 * self.keep:
            fold = live[:len(live) - 2 * self.keep]
            facts = tuple(sorted(set((self.summary.facts if self.summary else ()) + sum((m.facts for m in fold), ()))))
            self.summary_input += sum(m.rendered_len() for m in fold) + (self.summary.rendered_len() if self.summary else 0)
            self.covered += len(fold)
            self.rewrites += 1
            self.summary = Message("summary", f"summary-{self.rewrites}", self.size, facts=facts)
            live = turns[self.covered:]
        pre = system + ([self.summary] if self.summary else [])
        kept, used = _fit_from_end(pre, live, new, budget)
        return pre + kept + [new], f"summary covers {self.covered//2} pairs"


@dataclass
class TurnStats:
    turn: int
    prompt_tokens: int
    reused: int
    uncached: int
    output: int
    note: str
    facts_in_context: tuple = ()


def simulate(system, script, policy, budget, *, cache=True, strip_reasoning=True, volatile_system=None):
    """Run a scripted conversation through a policy and an engine with a one-slot prefix cache.

    script: list of (user Message, assistant Message). The engine's cache after a request holds the prompt
    tokens plus the tokens it generated (reasoning and content), as llama.cpp and Ollama slots do. The next
    prompt reuses the longest common prefix with that cache. With strip_reasoning the client drops earlier
    reasoning from history (as harmony and Qwen documentation advise), so the cached reasoning no longer
    matches. volatile_system(t) returns a system message for turn t (for example one stamped with the time).
    """
    turns, cached, out = [], [], []
    for t, (user, reply) in enumerate(script, start=1):
        sys_msgs = [volatile_system(t)] if volatile_system else system
        msgs, note = policy(sys_msgs, turns, user, budget)
        prompt = render(msgs)
        reused = common_prefix(prompt, cached) if cache else 0
        stats = TurnStats(t, len(prompt), reused, len(prompt) - reused, reply.tokens + reply.reasoning, note,
                          tuple(sorted(set(sum((m.facts for m in msgs), ())))))
        out.append(stats)
        generated = reply.ids(with_reasoning=True)[TEMPLATE_OPEN:]
        cached = prompt + generated
        hist_reply = Message(reply.role, reply.key, reply.tokens, reply.reasoning, reply.facts,
                             show_reasoning=not strip_reasoning)
        turns = turns + [user, hist_reply]
    return out


def resent_closed_form(S, u, a, n):
    """Prompt tokens summed over n turns when every turn resends the system prompt S and all earlier user (u)
    and assistant (a) tokens: sum_t [S + (t-1)(u+a) + u] = nS + nu + (u+a) n(n-1)/2."""
    return n * S + n * u + (u + a) * n * (n - 1) // 2


class BlockDrop:
    """When the history no longer fits, drop old pairs in one block, enough to bring the history down to
    `low` of the budget, and keep that cut until the history fills again. Between cuts the prompt only grows
    at its end, so the engine's prefix cache keeps working; each cut costs one full re-prefill.
    pin_first keeps the first pair in front of the cut. (This book's proposal; Chapter 17 adds retrieval.)"""

    def __init__(self, low=0.5, pin_first=True):
        self.low, self.pin = low, pin_first
        self.cut = 0          # index into turns of the first kept message after any pinned pair
        self.cuts = 0

    def __call__(self, system, turns, new, budget):
        head = turns[:2] if self.pin and len(turns) >= 2 else []
        start = max(self.cut, len(head))
        live = turns[start:]
        fixed = sum(m.rendered_len() for m in system + head) + new.rendered_len() + GEN_PROMPT
        if fixed + sum(m.rendered_len() for m in live) > budget:
            target = self.low * (budget - fixed)
            while live and sum(m.rendered_len() for m in live) > target:
                live = live[2:]; start += 2
            self.cut = start; self.cuts += 1
        return system + head + live + [new], f"cut at {self.cut//2} pairs ({self.cuts} cuts)"
