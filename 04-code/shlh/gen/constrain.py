"""Constrained decoding on a toy token vocabulary: masks, lost probability mass and distortion.

A grammar engine (llama.cpp GBNF, XGrammar, Outlines, Guidance) does one thing at each step: it sets the
logits of tokens that cannot continue a valid output to minus infinity, then the sampler renormalises
what is left. Two consequences follow, and both are computed here exactly on small examples.

1. Lost mass. The probability the model put on masked tokens is discarded. Its size is a free diagnostic
   of how much the model disagreed with the format at that step.
2. Distortion. Masking step by step samples from prod_t p(x_t | prefix, allowed), which is not the
   model's distribution conditioned on the whole output being valid (Park et al., S-0202). A prefix that
   leads to few valid completions is over-weighted.
"""
import itertools, json, math

# ---- a two-step toy for distortion -----------------------------------------------------------
TWO_STEP = {
    (): {"A": 0.6, "B": 0.4},
    ("A",): {"a_ok": 0.1, "a_bad": 0.9},
    ("B",): {"b_ok": 0.9, "b_bad": 0.1},
}
VALID_TWO_STEP = {("A", "a_ok"), ("B", "b_ok")}


def exact_conditional(model, valid):
    """p(x | x valid) by enumeration: raw path probability divided by the total mass of valid paths."""
    raw = {}
    for path in valid:
        p = 1.0
        for i, tok in enumerate(path):
            p *= model[tuple(path[:i])][tok]
        raw[path] = p
    z = sum(raw.values())
    if not math.isfinite(z) or z <= 0:
        raise ValueError("no positive valid completion mass")
    return {k: v / z for k, v in raw.items()}, z


def local_masking(model, valid):
    """Distribution produced by step-by-step masking: at each prefix keep tokens that still have at least
    one valid completion, renormalise, multiply along the path."""
    prefixes_ok = {tuple(p[:i]) for p in valid for i in range(len(p) + 1)}
    out = {}
    for path in valid:
        prob = 1.0
        for i, tok in enumerate(path):
            pre = tuple(path[:i]); dist = model[pre]
            allowed = {t: q for t, q in dist.items() if pre + (t,) in prefixes_ok}
            prob *= allowed[tok] / sum(allowed.values())
        out[path] = prob
    return out


# ---- the triage JSON toy ---------------------------------------------------------------------
QUEUES = ["gst_refund", "gst_demand", "tds_mismatch", "income_tax", "other"]
DIGITS = [str(i) for i in range(10)]
OPEN = '{"queue": "'
K_URGENT = '", "urgent": '
K_CONF = ', "confidence_pct": '
K_CONF_OLD = ', "confidence": '
CLOSE = "}"
PROSE = ["The", "```json", "Sure"]


class TriageGrammar:
    """Valid outputs: {"queue": "<enum>", "urgent": true|false, "confidence_pct": <integer 0..100>}.
    Tokens are whole keys, enum values, booleans and single digits, so the automaton is small."""

    def allowed(self, prefix):
        n = len(prefix)
        if n == 0:
            return {OPEN}
        if n == 1:
            return set(QUEUES)
        if n == 2:
            return {K_URGENT}
        if n == 3:
            return {"true", "false"}
        if n == 4:
            return {K_CONF}
        digits = "".join(prefix[5:])
        if digits == "":
            return set(DIGITS)
        if digits == "0" or digits == "100" or len(digits) == 3:
            return {CLOSE}
        ok = {CLOSE}
        for d in DIGITS:
            if int(digits + d) <= 100:
                ok.add(d)
        return ok


def toy_model(prompt_style):
    """Unconstrained next-token preferences of a synthetic model (hand-set, labelled synthetic).
    prompt_style 'fraction' = the system prompt still asks for confidence between 0 and 1;
    'percent' = the prompt asks for an integer percentage, matching the schema."""
    def dist(prefix):
        n = len(prefix)
        if n == 0:
            return {OPEN: 0.85, "```json": 0.10, "The": 0.05}
        if n == 1:
            return {"gst_demand": 0.70, "gst_refund": 0.15, "tds_mismatch": 0.05, "income_tax": 0.05, "other": 0.05}
        if n == 2:
            return {K_URGENT: 0.90, K_CONF_OLD: 0.10} if prompt_style == "fraction" else {K_URGENT: 0.97, K_CONF: 0.03}
        if n == 3:
            return {"true": 0.30, "false": 0.70}
        if n == 4:
            return {K_CONF: 0.40, K_CONF_OLD: 0.60} if prompt_style == "fraction" else {K_CONF: 0.98, K_CONF_OLD: 0.02}
        digits = "".join(prefix[5:])
        if digits == "":
            if prompt_style == "fraction":
                return {"0": 0.80, "9": 0.12, "8": 0.05, "1": 0.03}
            return {"9": 0.62, "8": 0.25, "7": 0.06, "1": 0.04, "0": 0.03}
        if digits == "0":
            return {".": 0.97, CLOSE: 0.03}
        if digits in ("9", "8", "7"):
            return {"5": 0.45, "0": 0.30, "2": 0.15, CLOSE: 0.10}
        if digits == "1":
            return {"0": 0.9, CLOSE: 0.1}
        if digits == "10":
            return {"0": 0.95, CLOSE: 0.05}
        return {CLOSE: 1.0}
    return dist


def greedy_constrained(model, grammar, max_steps=12):
    """Greedy decode under the grammar; returns tokens and the mass lost at each step."""
    prefix, lost = [], []
    for _ in range(max_steps):
        d = model(prefix)
        allowed = grammar.allowed(prefix)
        kept = {t: p for t, p in d.items() if t in allowed}
        lost.append(1.0 - sum(kept.values()))
        if not kept or not math.isfinite(sum(kept.values())) or sum(kept.values()) <= 0:
            raise ValueError("model gives zero mass to every allowed token at " + repr(prefix))
        tok = max(kept, key=kept.get)
        prefix.append(tok)
        if tok == CLOSE:
            break
    if not prefix or prefix[-1] != CLOSE:
        raise ValueError("constrained decoding exhausted its step budget before closure")
    return prefix, lost


def enumerate_outputs(model, grammar, max_len=9):
    """Every valid output with its probability under step-by-step masking (exact)."""
    results = {}
    def walk(prefix, prob, lost_max):
        if prefix and prefix[-1] == CLOSE:
            results[tuple(prefix)] = (prob, lost_max)
            return
        if len(prefix) >= max_len:
            return
        d = model(prefix); allowed = grammar.allowed(prefix)
        kept = {t: p for t, p in d.items() if t in allowed}
        s = sum(kept.values())
        if not math.isfinite(s) or s <= 0:
            raise ValueError("no positive legal continuation mass")
        for t, p in kept.items():
            if p == 0:
                continue
            walk(prefix + [t], prob * p / s, max(lost_max, 1.0 - s))
    walk([], 1.0, 0.0)
    return results


def parse(tokens):
    return json.loads("".join(tokens))


def confidence_distribution(results):
    dist = {}
    for toks, (p, _) in results.items():
        c = parse(toks)["confidence_pct"]
        dist[c] = dist.get(c, 0.0) + p
    return dict(sorted(dist.items()))
