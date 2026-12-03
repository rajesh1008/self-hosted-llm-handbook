"""Zero-parameter n-gram prompt-lookup and suffix-automaton speculative drafters.

Demonstrates how non-parametric CPU-side drafters achieve high acceptance rates
at near-zero draft cost (c ~ 0.004) on editing, contract redlining, JSON schema
generation, and RAG citation workloads, while falling back cleanly on novel prose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class DraftCandidate:
    """Tokens proposed by a zero-parameter drafter from prompt/prefix history."""

    tokens: tuple[int, ...]
    matched_ngram_len: int
    match_position: int | None


class PromptLookupDrafter:
    """Sliding n-gram prompt-lookup drafter (Saxena 2023 / vLLM ngram style).

    Searches the combined prompt + generated prefix for the longest matching suffix
    of length in [min_ngram, max_ngram] (preferring the most recent match) and drafts
    the next K tokens immediately following that match.
    """

    def __init__(self, min_ngram: int = 2, max_ngram: int = 5) -> None:
        if min_ngram < 1 or max_ngram < min_ngram:
            raise ValueError(
                f"Require 1 <= min_ngram <= max_ngram, got ({min_ngram}, {max_ngram})"
            )
        self.min_ngram = min_ngram
        self.max_ngram = max_ngram

    def draft(self, context: Sequence[int], k: int) -> DraftCandidate:
        if k <= 0:
            return DraftCandidate(tokens=(), matched_ngram_len=0, match_position=None)
        n = len(context)
        if n < self.min_ngram + 1:
            return DraftCandidate(tokens=(), matched_ngram_len=0, match_position=None)

        ctx = tuple(context)
        upper = min(self.max_ngram, n - 1)
        for ngram_len in range(upper, self.min_ngram - 1, -1):
            suffix = ctx[n - ngram_len :]
            # Search backwards so the most recent matching occurrence wins
            # (closest local scope in code editing or contract redlining).
            search_end = n - ngram_len
            for pos in range(search_end - 1, -1, -1):
                if ctx[pos : pos + ngram_len] == suffix:
                    start = pos + ngram_len
                    # Do not read past the current suffix start
                    end = min(start + k, n)
                    proposed = ctx[start:end]
                    if proposed:
                        return DraftCandidate(
                            tokens=proposed,
                            matched_ngram_len=ngram_len,
                            match_position=pos,
                        )
        return DraftCandidate(tokens=(), matched_ngram_len=0, match_position=None)


class _SAMState:
    __slots__ = ("length", "link", "transitions", "endpos")

    def __init__(self, length: int = 0, link: int = -1, endpos: int = -1) -> None:
        self.length = length
        self.link = link
        self.transitions: dict[int, int] = {}
        self.endpos = endpos


class SuffixAutomatonDrafter:
    """Linear-time O(N) suffix automaton drafter for arbitrary-length prompt lookup.

    Unlike fixed-window n-gram scans (which are O(N * max_ngram) per step unless
    indexed), a suffix automaton builds an incremental index in O(1) amortised time
    per appended token and finds the longest matching suffix in O(L_match) time.
    """

    def __init__(self, min_match: int = 2) -> None:
        if min_match < 1:
            raise ValueError(f"min_match must be >= 1, got {min_match}")
        self.min_match = min_match
        self._states: list[_SAMState] = [_SAMState(length=0, link=-1, endpos=-1)]
        self._last: int = 0
        self._tokens: list[int] = []

    def extend(self, token: int) -> None:
        """Append one token to the suffix automaton in amortised O(1) time."""
        pos = len(self._tokens)
        self._tokens.append(int(token))

        cur = len(self._states)
        self._states.append(_SAMState(length=self._states[self._last].length + 1, endpos=pos))
        p = self._last
        while p != -1 and token not in self._states[p].transitions:
            self._states[p].transitions[token] = cur
            p = self._states[p].link

        if p == -1:
            self._states[cur].link = 0
        else:
            q = self._states[p].transitions[token]
            if self._states[p].length + 1 == self._states[q].length:
                self._states[cur].link = q
            else:
                clone = len(self._states)
                q_state = self._states[q]
                cloned_state = _SAMState(
                    length=self._states[p].length + 1,
                    link=q_state.link,
                    endpos=q_state.endpos,
                )
                cloned_state.transitions = dict(q_state.transitions)
                self._states.append(cloned_state)
                while p != -1 and self._states[p].transitions.get(token) == q:
                    self._states[p].transitions[token] = clone
                    p = self._states[p].link
                q_state.link = clone
                self._states[cur].link = clone
        self._last = cur

    def extend_many(self, tokens: Sequence[int]) -> None:
        for tok in tokens:
            self.extend(tok)

    def draft(self, k: int, max_query_len: int = 16) -> DraftCandidate:
        """Draft up to K tokens following the longest earlier occurrence of the current suffix."""
        n = len(self._tokens)
        if k <= 0 or n < self.min_match + 1:
            return DraftCandidate(tokens=(), matched_ngram_len=0, match_position=None)

        # Follow suffix links from the current state to find an earlier occurrence
        # whose endpos < n - 1 (so it occurred strictly before the current tail).
        state_idx = self._states[self._last].link
        while state_idx > 0:
            st = self._states[state_idx]
            if st.length >= self.min_match and 0 <= st.endpos < n - 1:
                start = st.endpos + 1
                end = min(start + k, n)
                proposed = tuple(self._tokens[start:end])
                if proposed:
                    return DraftCandidate(
                        tokens=proposed,
                        matched_ngram_len=min(st.length, max_query_len),
                        match_position=st.endpos - st.length + 1,
                    )
            state_idx = st.link

        # Fallback: direct query on suffix of length min(max_query_len, n-1)
        # (handles cloned states whose recorded endpos happens to be n - 1).
        q_len = min(max_query_len, n - 1)
        for length in range(q_len, self.min_match - 1, -1):
            suffix = self._tokens[n - length :]
            cur = 0
            ok = True
            for tok in suffix:
                nxt = self._states[cur].transitions.get(tok)
                if nxt is None:
                    ok = False
                    break
                cur = nxt
            if ok and 0 <= self._states[cur].endpos < n - 1:
                start = self._states[cur].endpos + 1
                end = min(start + k, n)
                proposed = tuple(self._tokens[start:end])
                if proposed:
                    return DraftCandidate(
                        tokens=proposed,
                        matched_ngram_len=length,
                        match_position=self._states[cur].endpos - length + 1,
                    )

        return DraftCandidate(tokens=(), matched_ngram_len=0, match_position=None)


@dataclass(frozen=True)
class NgramBenchmarkResult:
    """Deterministic greedy-replay benchmark of a zero-parameter drafter."""

    workload_name: str
    drafter_name: str
    lookahead_k: int
    prompt_tokens: int
    output_tokens: int
    verification_steps: int
    total_proposed_tokens: int
    total_accepted_draft_tokens: int
    draft_hit_steps: int
    mean_tokens_per_step: float
    effective_alpha: float
    proposal_precision: float
    ideal_low_batch_speedup: float


def _simple_word_tokenise(text: str, vocab: dict[str, int]) -> list[int]:
    """Deterministic whitespace+punctuation tokeniser for reproducible T0 CPU benchmarks."""
    tokens: list[int] = []
    buf: list[str] = []
    for ch in text:
        if ch.isalnum() or ch == "_":
            buf.append(ch)
        else:
            if buf:
                word = "".join(buf)
                if word not in vocab:
                    vocab[word] = len(vocab) + 1
                tokens.append(vocab[word])
                buf = []
            if not ch.isspace():
                if ch not in vocab:
                    vocab[ch] = len(vocab) + 1
                tokens.append(vocab[ch])
    if buf:
        word = "".join(buf)
        if word not in vocab:
            vocab[word] = len(vocab) + 1
        tokens.append(vocab[word])
    return tokens


def benchmark_drafter_on_corpus(
    workload_name: str,
    prompt_tokens: Sequence[int],
    target_output_tokens: Sequence[int],
    lookahead_k: int = 5,
    drafter_type: str = "prompt_lookup",
    cost_ratio_c: float = 0.004,
) -> NgramBenchmarkResult:
    """Replay deterministic target output under exact speculative verification.

    At each verification step, the drafter proposes up to K tokens. Under greedy
    verification (T=0), a drafted token is accepted iff it matches the target
    sequence identically; on first mismatch (or after all K accept), the target
    emits the true next token, advancing by (accepted + 1) tokens in one step.
    """
    if lookahead_k < 1:
        raise ValueError(f"lookahead_k must be >= 1, got {lookahead_k}")
    if len(target_output_tokens) == 0:
        raise ValueError("target_output_tokens must be non-empty")

    history = list(prompt_tokens)
    target = list(target_output_tokens)
    n_out = len(target)

    if drafter_type == "prompt_lookup":
        pl_drafter = PromptLookupDrafter(min_ngram=2, max_ngram=5)
        sam_drafter = None
    elif drafter_type == "suffix_automaton":
        pl_drafter = None
        sam_drafter = SuffixAutomatonDrafter(min_match=2)
        sam_drafter.extend_many(history)
    else:
        raise ValueError(f"Unknown drafter_type: {drafter_type}")

    idx = 0
    steps = 0
    total_proposed = 0
    total_accepted = 0
    hit_steps = 0

    while idx < n_out:
        steps += 1
        remaining = n_out - idx
        k_eff = min(lookahead_k, remaining - 1) if remaining > 1 else 0

        if k_eff > 0:
            if pl_drafter is not None:
                cand = pl_drafter.draft(history, k_eff)
            else:
                assert sam_drafter is not None
                cand = sam_drafter.draft(k_eff)
        else:
            cand = DraftCandidate(tokens=(), matched_ngram_len=0, match_position=None)

        proposed = cand.tokens
        if proposed:
            hit_steps += 1
        total_proposed += len(proposed)

        accepted_this_step = 0
        for p_tok in proposed:
            if idx + accepted_this_step < n_out and p_tok == target[idx + accepted_this_step]:
                accepted_this_step += 1
            else:
                break

        total_accepted += accepted_this_step

        # Advance by accepted_this_step + 1 (target correction/bonus token),
        # capped by end of output sequence.
        advance = min(accepted_this_step + 1, n_out - idx)
        new_tokens = target[idx : idx + advance]
        history.extend(new_tokens)
        if sam_drafter is not None:
            sam_drafter.extend_many(new_tokens)
        idx += advance

    mean_tau = n_out / float(steps)
    precision = (total_accepted / float(total_proposed)) if total_proposed > 0 else 0.0
    # Effective geometric alpha that would yield the observed mean_tau at lookahead K
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid >= 1.0 - 1e-12:
            val = float(lookahead_k + 1)
        else:
            val = (1.0 - mid ** (lookahead_k + 1)) / (1.0 - mid)
        if val < mean_tau:
            lo = mid
        else:
            hi = mid
    eff_alpha = float(hi)

    # Effective speedup accounting for average draft steps executed
    avg_draft_calls_per_step = hit_steps / float(steps)
    speedup = mean_tau / (1.0 + avg_draft_calls_per_step * lookahead_k * cost_ratio_c)

    return NgramBenchmarkResult(
        workload_name=workload_name,
        drafter_name=drafter_type,
        lookahead_k=lookahead_k,
        prompt_tokens=len(prompt_tokens),
        output_tokens=n_out,
        verification_steps=steps,
        total_proposed_tokens=total_proposed,
        total_accepted_draft_tokens=total_accepted,
        draft_hit_steps=hit_steps,
        mean_tokens_per_step=mean_tau,
        effective_alpha=eff_alpha,
        proposal_precision=precision,
        ideal_low_batch_speedup=speedup,
    )


def synthetic_saffron_corpora() -> dict[str, tuple[list[int], list[int]]]:
    """Build deterministic synthetic token streams for three Saffron Ledger workloads.

    1. coding_assistant_edit: refactoring a Python invoice validator (high verbatim
       overlap with prompt code, changing only validation rules and type hints).
    2. contract_review_redline: redlining an EU data-processing addendum clause with
       repeated clause identifiers, defined terms, and quoted excerpts.
    3. creative_memo_novel: drafting fresh executive prose with minimal prompt reuse
       (control case illustrating where zero-parameter lookup fails to accelerate).
    """
    vocab: dict[str, int] = {}

    code_prompt = (
        "def validate_invoice_record(record: dict, tax_regime: str, strict: bool = True) -> dict:\n"
        "    required_fields = ['invoice_number', 'vendor_gstin', 'issue_date', 'subtotal_inr', 'tax_inr', 'total_inr']\n"
        "    errors = []\n"
        "    for field_name in required_fields:\n"
        "        if field_name not in record or record[field_name] is None:\n"
        "            errors.append(f'missing_field:{field_name}')\n"
        "    if record.get('subtotal_inr', 0) < 0:\n"
        "        errors.append('negative_subtotal')\n"
        "    if record.get('tax_inr', 0) < 0:\n"
        "        errors.append('negative_tax')\n"
        "    expected_total = round(record.get('subtotal_inr', 0) + record.get('tax_inr', 0), 2)\n"
        "    if abs(record.get('total_inr', 0) - expected_total) > 0.01:\n"
        "        errors.append('total_mismatch')\n"
        "    return {'valid': len(errors) == 0, 'errors': errors, 'tax_regime': tax_regime}\n"
        "# Task: rewrite validate_invoice_record to add currency_code check and return a typed InvoiceValidationResult.\n"
    )
    code_output = (
        "def validate_invoice_record(record: dict, tax_regime: str, strict: bool = True) -> InvoiceValidationResult:\n"
        "    required_fields = ['invoice_number', 'vendor_gstin', 'issue_date', 'currency_code', 'subtotal_inr', 'tax_inr', 'total_inr']\n"
        "    errors = []\n"
        "    for field_name in required_fields:\n"
        "        if field_name not in record or record[field_name] is None:\n"
        "            errors.append(f'missing_field:{field_name}')\n"
        "    if record.get('currency_code') not in ('INR', 'EUR', 'USD'):\n"
        "        errors.append('unsupported_currency')\n"
        "    if record.get('subtotal_inr', 0) < 0:\n"
        "        errors.append('negative_subtotal')\n"
        "    if record.get('tax_inr', 0) < 0:\n"
        "        errors.append('negative_tax')\n"
        "    expected_total = round(record.get('subtotal_inr', 0) + record.get('tax_inr', 0), 2)\n"
        "    if abs(record.get('total_inr', 0) - expected_total) > 0.01:\n"
        "        errors.append('total_mismatch')\n"
        "    return InvoiceValidationResult(valid=len(errors) == 0, errors=errors, tax_regime=tax_regime)\n"
    )

    contract_prompt = (
        "Clause 14.2 Exit Continuity and Sub-Processor Substitution. The Processor shall maintain a "
        "documented continuity plan enabling the Controller to migrate EU Personal Data to an "
        "alternative European Union processing environment within thirty (30) working days of written "
        "notice. Clause 14.3 Data Residency. All EU Personal Data processed under Schedule B shall "
        "remain within the European Economic Area and shall not be transferred to a third country "
        "subject to extraterritorial compulsion without prior written authorisation from the Controller. "
        "Clause 14.4 Audit Evidence. Upon quarterly request, the Processor shall furnish cryptographic "
        "manifests, egress logs, and retention deletion certificates confirming compliance with Schedule B. "
        "Task: emit JSON redline findings quoting Clause 14.2, Clause 14.3, and Clause 14.4 verbatim."
    )
    contract_output = (
        '{"clause_id": "Clause 14.2", "status": "compliant_with_standby", "quoted_obligation": '
        '"The Processor shall maintain a documented continuity plan enabling the Controller to migrate '
        'EU Personal Data to an alternative European Union processing environment within thirty (30) working days of written notice.", '
        '"clause_id_next": "Clause 14.3", "residency_rule": '
        '"All EU Personal Data processed under Schedule B shall remain within the European Economic Area '
        'and shall not be transferred to a third country subject to extraterritorial compulsion without prior written authorisation from the Controller.", '
        '"clause_id_audit": "Clause 14.4", "evidence_required": '
        '"cryptographic manifests, egress logs, and retention deletion certificates confirming compliance with Schedule B."}'
    )

    novel_prompt = (
        "Summarise quarterly priorities for Pune operations focusing on staffing, facilities, "
        "and client onboarding readiness for Q1 2027."
    )
    novel_output = (
        "Operational readiness across western regional hubs hinges on hiring twelve certified tax "
        "reviewers before mid-February, expanding quiet desk pods on floor four, and shortening "
        "kyc verification handoffs between legal intake specialists and engagement partners. "
        "Weekly leadership stand-ups should track backlog ageing, escalation clearance velocity, "
        "and cross-office mentorship pairings so junior associates reach independent sign-off "
        "ahead of peak statutory filing deadlines in March."
    )

    return {
        "coding_assistant_edit": (
            _simple_word_tokenise(code_prompt, vocab),
            _simple_word_tokenise(code_output, vocab),
        ),
        "contract_review_redline": (
            _simple_word_tokenise(contract_prompt, vocab),
            _simple_word_tokenise(contract_output, vocab),
        ),
        "creative_memo_novel": (
            _simple_word_tokenise(novel_prompt, vocab),
            _simple_word_tokenise(novel_output, vocab),
        ),
    }
