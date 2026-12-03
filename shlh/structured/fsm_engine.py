"""CPU finite-state token-masking constrained-decoding reference engine.

Implements:
1. A character-level Deterministic Finite Automaton (DFA) compiled to a
   vocabulary-indexed token-mask table (Outlines / xgrammar / llguidance
   bitmask concept) with packed 32-bit bitmasks and ``{0, -inf}`` logit masks.
2. Jump-forward (fast-forward / compressed) token insertion for deterministic
   literal substrings inside structured JSON contracts.
3. Exact bitmask memory accounting (distinguishing binary KiB/MiB from decimal
   kB/MB and bits from bytes) and CPU-GPU asynchronous overlap latency modelling.
4. Grammar-compilation TTFT spike simulation (cold compilation vs LRU schema
   cache hit rate) across Outlines-style full DFA, xgrammar split index, and
   llguidance lazy Earley/lexer backends.
5. Tokeniser boundary-splitting diagnostics (multi-token strings, boundary-
   straddling punctuation, trailing whitespace, and UTF-8 / Unicode escapes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import random
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


NEG_INF = float("-inf")


@dataclass(frozen=True)
class ToyVocabulary:
    """Deterministic subword vocabulary for CPU constrained-decoding proofs."""

    id_to_token: Tuple[str, ...]
    eos_id: int

    @property
    def size(self) -> int:
        return len(self.id_to_token)

    @property
    def token_to_id(self) -> Dict[str, int]:
        return {tok: idx for idx, tok in enumerate(self.id_to_token)}

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(
            self.id_to_token[tid]
            for tid in token_ids
            if tid != self.eos_id
        )


def build_invoice_vocabulary() -> ToyVocabulary:
    """Build a realistic subword vocabulary for Saffron Ledger's invoice schema.

    Includes single characters, multi-character JSON keys/delimiters, digits,
    currency tokens, Unicode escape fragments, trailing-whitespace variants,
    and reasoning tags so both valid decoding and boundary hazards can be
    demonstrated directly on CPU.
    """
    tokens: List[str] = [
        "<eos>",  # 0
        "{",
        "}",
        ":",
        ",",
        '"',
        " ",
        "\n",
        "-",
        ".",
        # Digits & multi-digit chunks
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "00",
        "18",
        "27",
        "29",
        "50",
        "100",
        "250",
        "500",
        "1000",
        # Letters & invoice prefixes
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
        "G",
        "H",
        "I",
        "J",
        "K",
        "L",
        "M",
        "N",
        "O",
        "P",
        "Q",
        "R",
        "S",
        "T",
        "U",
        "V",
        "W",
        "X",
        "Y",
        "Z",
        # Lowercase letters and underscore (ensuring full single-char alphabet coverage)
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "p",
        "q",
        "r",
        "s",
        "t",
        "u",
        "v",
        "w",
        "x",
        "y",
        "z",
        "_",
        "INV",
        "INR",
        "EUR",
        "USD",
        "27AABCS1429B1Z",
        # Literal JSON structural chunks (realistic BPE merges)
        '{"invoice_id":"',
        '","gstin":"',
        '","subtotal_inr":',
        ',"tax_inr":',
        ',"total_inr":',
        ',"currency":"',
        '"}',
        # Boundary-straddling and adversarial tokens
        '","',
        '":',
        '"} ',
        ' " ',
        "\\u20b9",
        "\\u00e4",
        "<think>",
        "</think>",
        "Sure! Here is the JSON:",
        "```json\n",
        "```",
        "null",
        "true",
        "false",
    ]
    # Deduplicate while preserving order
    seen: Set[str] = set()
    unique: List[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return ToyVocabulary(id_to_token=tuple(unique), eos_id=0)


@dataclass
class DFAState:
    """Single state in a character-level Deterministic Finite Automaton."""

    state_id: int
    transitions: Dict[str, int] = field(default_factory=dict)
    accepting: bool = False
    label: str = ""


class CharacterDFA:
    """Deterministic Finite Automaton operating on Unicode code points."""

    def __init__(self, states: Mapping[int, DFAState], start_state: int = 0) -> None:
        self.states: Dict[int, DFAState] = dict(states)
        self.start_state: int = start_state

    def step_string(self, state_id: int, text: str) -> Optional[int]:
        """Advance the DFA through every character in ``text``.

        Returns the resulting state ID, or ``None`` if any character transition
        is illegal (dead state).
        """
        cur = state_id
        for ch in text:
            nxt = self.states[cur].transitions.get(ch)
            if nxt is None:
                return None
            cur = nxt
        return cur

    def forced_literal_chain(self, state_id: int) -> Tuple[str, int]:
        """Return the maximal deterministic literal string from ``state_id``.

        A state belongs to a deterministic literal chain if it is non-accepting
        and has exactly one outgoing character transition.
        """
        chars: List[str] = []
        cur = state_id
        visited: Set[int] = set()
        while cur not in visited:
            visited.add(cur)
            st = self.states[cur]
            if st.accepting or len(st.transitions) != 1:
                break
            ch, nxt = next(iter(st.transitions.items()))
            chars.append(ch)
            cur = nxt
        return "".join(chars), cur


def _add_literal_chain(
    states: Dict[int, DFAState],
    start: int,
    literal: str,
    next_id_ref: List[int],
    label_prefix: str = "",
) -> int:
    cur = start
    for idx, ch in enumerate(literal):
        nxt = next_id_ref[0]
        next_id_ref[0] += 1
        states[nxt] = DFAState(state_id=nxt, label=f"{label_prefix}_{idx}")
        states[cur].transitions[ch] = nxt
        cur = nxt
    return cur


def _add_fixed_charset(
    states: Dict[int, DFAState],
    start: int,
    charset: str,
    count: int,
    next_id_ref: List[int],
    label_prefix: str = "",
) -> int:
    cur = start
    for idx in range(count):
        nxt = next_id_ref[0]
        next_id_ref[0] += 1
        states[nxt] = DFAState(state_id=nxt, label=f"{label_prefix}_{idx}")
        for ch in charset:
            states[cur].transitions[ch] = nxt
        cur = nxt
    return cur


def _add_positive_integer(
    states: Dict[int, DFAState],
    start: int,
    min_digits: int,
    max_digits: int,
    next_id_ref: List[int],
    label_prefix: str = "",
) -> Tuple[int, List[int]]:
    """Build a non-zero-prefixed integer DFA (``[1-9][0-9]{min-1, max-1}``).

    Returns ``(first_exit_state, all_exit_states)`` so subsequent transitions can
    branch out of any valid digit length.
    """
    cur = start
    exits: List[int] = []
    for pos in range(max_digits):
        nxt = next_id_ref[0]
        next_id_ref[0] += 1
        states[nxt] = DFAState(state_id=nxt, label=f"{label_prefix}_d{pos}")
        chars = "123456789" if pos == 0 else "0123456789"
        for ch in chars:
            states[cur].transitions[ch] = nxt
        if pos + 1 >= min_digits:
            exits.append(nxt)
        cur = nxt
    return exits[0], exits


def build_invoice_fsm() -> CharacterDFA:
    """Compile Saffron Ledger's strict ``invoice_extraction`` JSON contract to a DFA.

    Exact grammar (minified JSON, fixed canonical key order):
        {"invoice_id":"INV-[0-9]{4}","gstin":"[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9][A-Z][0-9A-Z]","subtotal_inr":[1-9][0-9]{2,5},"tax_inr":[1-9][0-9]{1,4},"total_inr":[1-9][0-9]{2,5},"currency":"(INR|USD|EUR)"}
    """
    states: Dict[int, DFAState] = {0: DFAState(state_id=0, label="start")}
    nid = [1]

    # {"invoice_id":"INV-
    cur = _add_literal_chain(states, 0, '{"invoice_id":"INV-', nid, "inv_hdr")
    cur = _add_fixed_charset(states, cur, "0123456789", 4, nid, "inv_num")

    # ","gstin":"
    cur = _add_literal_chain(states, cur, '","gstin":"', nid, "gst_hdr")
    # Indian 15-character GSTIN pattern: 2 digits + 5 upper + 4 digits + 1 upper + 1 digit + Z + 1 alnum
    cur = _add_fixed_charset(states, cur, "0123456789", 2, nid, "gst_st")
    cur = _add_fixed_charset(states, cur, "ABCDEFGHIJKLMNOPQRSTUVWXYZ", 5, nid, "gst_pan1")
    cur = _add_fixed_charset(states, cur, "0123456789", 4, nid, "gst_pan2")
    cur = _add_fixed_charset(states, cur, "ABCDEFGHIJKLMNOPQRSTUVWXYZ", 1, nid, "gst_pan3")
    cur = _add_fixed_charset(states, cur, "123456789", 1, nid, "gst_ent")
    cur = _add_literal_chain(states, cur, "Z", nid, "gst_z")
    cur = _add_fixed_charset(states, cur, "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", 1, nid, "gst_chk")

    # ","subtotal_inr":
    cur = _add_literal_chain(states, cur, '","subtotal_inr":', nid, "sub_hdr")
    _, sub_exits = _add_positive_integer(states, cur, 3, 6, nid, "sub_val")

    # ,"tax_inr":
    tax_start = nid[0]
    nid[0] += 1
    states[tax_start] = DFAState(state_id=tax_start, label="tax_comma")
    for s in sub_exits:
        states[s].transitions[","] = tax_start
    cur = _add_literal_chain(states, tax_start, '"tax_inr":', nid, "tax_hdr")
    _, tax_exits = _add_positive_integer(states, cur, 2, 5, nid, "tax_val")

    # ,"total_inr":
    tot_start = nid[0]
    nid[0] += 1
    states[tot_start] = DFAState(state_id=tot_start, label="tot_comma")
    for s in tax_exits:
        states[s].transitions[","] = tot_start
    cur = _add_literal_chain(states, tot_start, '"total_inr":', nid, "tot_hdr")
    _, tot_exits = _add_positive_integer(states, cur, 3, 6, nid, "tot_val")

    # ,"currency":"
    cur_start = nid[0]
    nid[0] += 1
    states[cur_start] = DFAState(state_id=cur_start, label="cur_comma")
    for s in tot_exits:
        states[s].transitions[","] = cur_start
    cur = _add_literal_chain(states, cur_start, '"currency":"', nid, "cur_hdr")

    # (INR|USD|EUR)"}
    end_quote = nid[0]
    nid[0] += 1
    states[end_quote] = DFAState(state_id=end_quote, label="cur_end_quote")

    for code in ("INR", "USD", "EUR"):
        c_state = cur
        for idx, ch in enumerate(code):
            if idx < len(code) - 1:
                nxt = nid[0]
                nid[0] += 1
                states[nxt] = DFAState(state_id=nxt, label=f"cur_{code}_{idx}")
                states[c_state].transitions[ch] = nxt
                c_state = nxt
            else:
                states[c_state].transitions[ch] = end_quote

    final_state = _add_literal_chain(states, end_quote, '"}', nid, "close_obj")
    states[final_state].accepting = True
    return CharacterDFA(states=states, start_state=0)


@dataclass(frozen=True)
class JumpForwardStats:
    """Token and decode-step savings from deterministic jump-forward insertion."""

    total_tokens_emitted: int
    model_forward_steps: int
    jump_forward_tokens: int
    jump_events: int
    step_reduction_pct: float


@dataclass(frozen=True)
class ConstrainedDecodeResult:
    """Outcome of a single constrained or unconstrained decode run."""

    text: str
    token_ids: Tuple[int, ...]
    valid_json: bool
    accepted_by_fsm: bool
    steps_executed: int
    jump_stats: JumpForwardStats
    mean_allowed_tokens_per_step: float


class FSMConstrainedDecoder:
    """Precomputes vocabulary-indexed FSM bitmasks and executes masked decoding."""

    def __init__(self, dfa: CharacterDFA, vocab: ToyVocabulary) -> None:
        self.dfa = dfa
        self.vocab = vocab
        self.state_allowed: Dict[int, Dict[int, int]] = {}
        self.state_bitmasks: Dict[int, Tuple[int, ...]] = {}
        self._compile_token_index()

    def _compile_token_index(self) -> None:
        """Build state -> {token_id: next_state} and packed 32-bit bitmasks."""
        words_per_mask = math.ceil(self.vocab.size / 32)
        for state_id, st in self.dfa.states.items():
            allowed: Dict[int, int] = {}
            words = [0] * words_per_mask
            for tid, tok_str in enumerate(self.vocab.id_to_token):
                if tid == self.vocab.eos_id:
                    if st.accepting:
                        allowed[tid] = state_id
                        words[tid // 32] |= 1 << (tid % 32)
                    continue
                nxt = self.dfa.step_string(state_id, tok_str)
                if nxt is not None:
                    allowed[tid] = nxt
                    words[tid // 32] |= 1 << (tid % 32)
            self.state_allowed[state_id] = allowed
            self.state_bitmasks[state_id] = tuple(words)

    def logit_mask(self, state_id: int) -> List[float]:
        """Return ``m in {0.0, -inf}^|V|`` for ``state_id``."""
        allowed = self.state_allowed[state_id]
        return [0.0 if tid in allowed else NEG_INF for tid in range(self.vocab.size)]

    def allowed_token_ids(self, state_id: int) -> Tuple[int, ...]:
        return tuple(sorted(self.state_allowed[state_id].keys()))

    def best_jump_token(self, state_id: int) -> Optional[Tuple[int, int, str]]:
        """Return the longest valid token inside a deterministic literal chain.

        Only jumps when the DFA has a unique non-accepting outgoing path of
        length >= 1, guaranteeing semantic equivalence with forced decoding
        while collapsing multiple decode steps into a single token (or sequence
        of literal tokens) fed back via prefill/KV append.
        """
        forced_str, _ = self.dfa.forced_literal_chain(state_id)
        if not forced_str:
            return None
        allowed = self.state_allowed[state_id]
        best: Optional[Tuple[int, int, str]] = None
        for tid, nxt in allowed.items():
            if tid == self.vocab.eos_id:
                continue
            tok = self.vocab.id_to_token[tid]
            if forced_str.startswith(tok):
                if best is None or len(tok) > len(best[2]):
                    best = (tid, nxt, tok)
        return best

    def decode(
        self,
        seed: int,
        constrained: bool = True,
        jump_forward: bool = False,
        max_steps: int = 128,
        adversarial_bias: float = 1.5,
    ) -> ConstrainedDecodeResult:
        """Run a deterministic CPU decode using pseudo-random + adversarial logits.

        In unconstrained mode, the sampler sees raw logits (including positive
        bias on conversational preambles, markdown fences, and trailing-space
        tokens that break strict JSON). In constrained mode, ``m in {0, -inf}``
        is added before argmax, guaranteeing 100% grammar compliance.
        """
        rng = random.Random(seed)
        state_id = self.dfa.start_state
        emitted: List[int] = []
        model_steps = 0
        jump_tokens = 0
        jump_events = 0
        allowed_counts: List[int] = []

        # Tokens that commonly pollute unconstrained LLM JSON outputs
        hazard_tokens = {
            "Sure! Here is the JSON:",
            "```json\n",
            "```",
            "<think>",
            '"} ',
            "\\u20b9",
        }

        for _ in range(max_steps):
            if constrained and jump_forward:
                jumped_any = False
                while True:
                    jmp = self.best_jump_token(state_id)
                    if jmp is None:
                        break
                    tid, nxt, _ = jmp
                    emitted.append(tid)
                    state_id = nxt
                    jump_tokens += 1
                    jumped_any = True
                if jumped_any:
                    jump_events += 1

            # Synthesise raw logits z in R^|V|
            logits = [rng.gauss(0.0, 1.0) for _ in range(self.vocab.size)]
            for tid, tok in enumerate(self.vocab.id_to_token):
                if tok in hazard_tokens:
                    logits[tid] += adversarial_bias
                # Mild preference for valid JSON punctuation/digits to emulate a real LLM
                if len(tok) == 1 and (tok.isdigit() or tok in '{},"'):
                    logits[tid] += 0.35

            if constrained:
                mask = self.logit_mask(state_id)
                allowed_counts.append(len(self.state_allowed[state_id]))
                masked_logits = [z + m for z, m in zip(logits, mask)]
                chosen_tid = max(range(self.vocab.size), key=lambda i: masked_logits[i])
                if masked_logits[chosen_tid] == NEG_INF:
                    break
                model_steps += 1
                if chosen_tid == self.vocab.eos_id:
                    break
                emitted.append(chosen_tid)
                state_id = self.state_allowed[state_id][chosen_tid]
            else:
                allowed_counts.append(self.vocab.size)
                chosen_tid = max(range(self.vocab.size), key=lambda i: logits[i])
                model_steps += 1
                if chosen_tid == self.vocab.eos_id:
                    break
                emitted.append(chosen_tid)

        text = self.vocab.decode(emitted)
        try:
            parsed = json.loads(text)
            valid_json = isinstance(parsed, dict)
        except (json.JSONDecodeError, ValueError):
            valid_json = False

        final_state = self.dfa.step_string(self.dfa.start_state, text)
        accepted = final_state is not None and self.dfa.states[final_state].accepting

        total_tokens = len(emitted)
        baseline_steps = max(1, total_tokens + 1)  # +1 for EOS step
        step_reduction = (
            100.0 * (1.0 - (model_steps / baseline_steps))
            if jump_forward and constrained
            else 0.0
        )
        stats = JumpForwardStats(
            total_tokens_emitted=total_tokens,
            model_forward_steps=model_steps,
            jump_forward_tokens=jump_tokens,
            jump_events=jump_events,
            step_reduction_pct=round(step_reduction, 2),
        )
        mean_allowed = (
            sum(allowed_counts) / len(allowed_counts) if allowed_counts else 0.0
        )
        return ConstrainedDecodeResult(
            text=text,
            token_ids=tuple(emitted),
            valid_json=valid_json,
            accepted_by_fsm=accepted,
            steps_executed=model_steps,
            jump_stats=stats,
            mean_allowed_tokens_per_step=round(mean_allowed, 2),
        )


@dataclass(frozen=True)
class BitmaskFootprint:
    """Exact bitmask memory footprint (binary KiB/MiB and decimal kB/MB)."""

    vocab_size: int
    batch_size: int
    uint32_words_per_seq: int
    bytes_per_seq: int
    kib_per_seq: float
    kb_per_seq: float
    batch_bytes: int
    batch_mib: float
    batch_mb: float
    h2d_transfer_us: float


def compute_bitmask_footprint(
    vocab_size: int,
    batch_size: int,
    pcie_bandwidth_gbps: float = 32.0,
) -> BitmaskFootprint:
    """Compute packed 1-bit-per-token bitmask storage and PCIe H2D transfer time.

    Parameters
    ----------
    vocab_size:
        Number of tokens ``|V|`` in the model's vocabulary (e.g. 128,256 for
        Llama 3 or 151,936 for Qwen 2.5/3 or 262,144 for Gemma 3/4).
    batch_size:
        Active concurrent sequences in the decode batch ``B``.
    pcie_bandwidth_gbps:
        Effective host-to-device PCIe bandwidth in decimal GB/s (default 32.0 GB/s
        for PCIe Gen4 x16 practical pinned transfer; PCIe Gen5 x16 ~50 GB/s).
    """
    if vocab_size <= 0 or batch_size <= 0 or pcie_bandwidth_gbps <= 0:
        raise ValueError("vocab_size, batch_size, and pcie_bandwidth_gbps must be positive")
    words_per_seq = math.ceil(vocab_size / 32)
    bytes_per_seq = words_per_seq * 4
    batch_bytes = bytes_per_seq * batch_size
    # PCIe bandwidth is decimal GB/s (10^9 B/s)
    h2d_seconds = batch_bytes / (pcie_bandwidth_gbps * 1e9)
    return BitmaskFootprint(
        vocab_size=vocab_size,
        batch_size=batch_size,
        uint32_words_per_seq=words_per_seq,
        bytes_per_seq=bytes_per_seq,
        kib_per_seq=round(bytes_per_seq / 1024.0, 4),
        kb_per_seq=round(bytes_per_seq / 1000.0, 4),
        batch_bytes=batch_bytes,
        batch_mib=round(batch_bytes / (1024.0 ** 2), 4),
        batch_mb=round(batch_bytes / 1e6, 4),
        h2d_transfer_us=round(h2d_seconds * 1e6, 3),
    )


@dataclass(frozen=True)
class OverlapLatencyResult:
    """Decode-step latency under serialised vs CPU-GPU overlapped masking."""

    gpu_step_ms: float
    cpu_mask_ms: float
    h2d_transfer_ms: float
    mask_apply_kernel_ms: float
    serial_step_ms: float
    overlapped_step_ms: float
    serial_overhead_pct: float
    overlapped_overhead_pct: float
    cpu_bound: bool


def estimate_overlap_latency(
    gpu_step_ms: float,
    cpu_mask_per_seq_us: float,
    batch_size: int,
    vocab_size: int,
    cpu_worker_threads: int = 4,
    pcie_bandwidth_gbps: float = 32.0,
    mask_apply_kernel_us: float = 18.0,
) -> OverlapLatencyResult:
    """Compare serialised masking against asynchronous CPU-GPU mask overlap.

    In serialised execution:
        T_serial = T_gpu + T_cpu_mask + T_h2d + T_apply
    With asynchronous overlap (xgrammar / vLLM V1 / SGLang):
        The CPU computes bitmask for step t+1 across ``cpu_worker_threads`` and
        transfers it over PCIe while the GPU executes step t's transformer layers.
        T_overlap = max(T_gpu, T_cpu_mask + T_h2d) + T_apply
    """
    if gpu_step_ms <= 0 or cpu_mask_per_seq_us < 0 or batch_size <= 0 or cpu_worker_threads <= 0:
        raise ValueError("Invalid latency or concurrency parameter")
    fp = compute_bitmask_footprint(vocab_size, batch_size, pcie_bandwidth_gbps)
    cpu_mask_ms = (cpu_mask_per_seq_us * batch_size) / (cpu_worker_threads * 1000.0)
    h2d_ms = fp.h2d_transfer_us / 1000.0
    apply_ms = mask_apply_kernel_us / 1000.0

    serial_ms = gpu_step_ms + cpu_mask_ms + h2d_ms + apply_ms
    overlapped_ms = max(gpu_step_ms, cpu_mask_ms + h2d_ms) + apply_ms

    return OverlapLatencyResult(
        gpu_step_ms=round(gpu_step_ms, 4),
        cpu_mask_ms=round(cpu_mask_ms, 4),
        h2d_transfer_ms=round(h2d_ms, 4),
        mask_apply_kernel_ms=round(apply_ms, 4),
        serial_step_ms=round(serial_ms, 4),
        overlapped_step_ms=round(overlapped_ms, 4),
        serial_overhead_pct=round(100.0 * (serial_ms - gpu_step_ms) / gpu_step_ms, 2),
        overlapped_overhead_pct=round(100.0 * (overlapped_ms - gpu_step_ms) / gpu_step_ms, 2),
        cpu_bound=(cpu_mask_ms + h2d_ms) > gpu_step_ms,
    )


@dataclass(frozen=True)
class CompilationProfile:
    """Simulated TTFT impact of cold grammar compilation vs schema-cache hits."""

    backend: str
    cold_compile_ms: float
    warm_lookup_ms: float
    base_prefill_ttft_ms: float
    cache_hit_rate: float
    p50_ttft_ms: float
    p99_ttft_ms: float
    mean_ttft_ms: float


def simulate_compilation_ttft(
    backend: str,
    cold_compile_ms: float,
    warm_lookup_ms: float,
    base_prefill_ttft_ms: float,
    cache_hit_rate: float,
) -> CompilationProfile:
    """Compute analytical P50, P99, and mean TTFT under a schema-cache hit rate.

    For a stationary Bernoulli hit process with hit probability ``h``:
    - If ``h >= 0.50``, P50 hits the cache (``base + warm``); else cold compile.
    - If ``h >= 0.99``, P99 hits the cache; else P99 suffers the full cold-compile
      TTFT spike (``base + cold``).
    - ``mean = base + h * warm + (1 - h) * cold``.
    """
    if not (0.0 <= cache_hit_rate <= 1.0):
        raise ValueError("cache_hit_rate must be in [0.0, 1.0]")
    p50 = base_prefill_ttft_ms + (warm_lookup_ms if cache_hit_rate >= 0.50 else cold_compile_ms)
    p99 = base_prefill_ttft_ms + (warm_lookup_ms if cache_hit_rate >= 0.99 else cold_compile_ms)
    mean = (
        base_prefill_ttft_ms
        + cache_hit_rate * warm_lookup_ms
        + (1.0 - cache_hit_rate) * cold_compile_ms
    )
    return CompilationProfile(
        backend=backend,
        cold_compile_ms=round(cold_compile_ms, 2),
        warm_lookup_ms=round(warm_lookup_ms, 3),
        base_prefill_ttft_ms=round(base_prefill_ttft_ms, 2),
        cache_hit_rate=round(cache_hit_rate, 4),
        p50_ttft_ms=round(p50, 2),
        p99_ttft_ms=round(p99, 2),
        mean_ttft_ms=round(mean, 2),
    )


@dataclass(frozen=True)
class TokenBoundaryCase:
    """Diagnostic record for a tokeniser boundary-splitting hazard."""

    case_name: str
    token_text: str
    state_label: str
    strict_dfa_allows: bool
    hazard_explanation: str


def analyze_token_boundary_hazards(
    dfa: CharacterDFA,
    vocab: ToyVocabulary,
) -> List[TokenBoundaryCase]:
    """Probe concrete tokeniser boundary hazards against Saffron's invoice DFA."""
    decoder = FSMConstrainedDecoder(dfa, vocab)

    # Locate key DFA states for probing
    after_inv_num = dfa.step_string(dfa.start_state, '{"invoice_id":"INV-1042')
    after_cur_code = dfa.step_string(
        dfa.start_state,
        '{"invoice_id":"INV-1042","gstin":"27AABCS1429B1Z5","subtotal_inr":1000,"tax_inr":180,"total_inr":1180,"currency":"INR',
    )
    assert after_inv_num is not None and after_cur_code is not None

    tid = vocab.token_to_id
    probes = [
        (
            "boundary_straddling_delimiter",
            '","gstin":"',
            after_inv_num,
            "after_invoice_id_digits",
            "Multi-character BPE token spans closing quote, comma, next key, colon, and opening quote; valid only when DFA tracks multi-character transitions.",
        ),
        (
            "trailing_whitespace_after_close",
            '"} ',
            after_cur_code,
            "after_currency_code",
            "Token appends a trailing ASCII space after '}'; strict minified grammar rejects it, forcing separate '\"' and '}' tokens unless trailing whitespace is permitted.",
        ),
        (
            "unicode_escape_in_strict_ascii_field",
            "\\u20b9",
            after_inv_num,
            "after_invoice_id_digits",
            "Escaped Rupee symbol (\\u20b9) is valid JSON string syntax in general but rejected in fixed-format identifier fields; multi-byte UTF-8 vs \\uXXXX escapes also alter token budgets.",
        ),
        (
            "markdown_fence_preamble",
            "```json\n",
            dfa.start_state,
            "start",
            "Chat-tuned models assign high logit mass to markdown code fences; bitmask forces logit to -inf at step 0.",
        ),
    ]

    results: List[TokenBoundaryCase] = []
    for name, tok_str, st_id, st_lbl, explanation in probes:
        allowed = tid[tok_str] in decoder.state_allowed[st_id]
        results.append(
            TokenBoundaryCase(
                case_name=name,
                token_text=tok_str,
                state_label=st_lbl,
                strict_dfa_allows=allowed,
                hazard_explanation=explanation,
            )
        )
    return results
