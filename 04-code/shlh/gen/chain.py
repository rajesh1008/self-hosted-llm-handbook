"""The sampler chain: logits -> penalties -> bias -> mask -> temperature -> truncation -> seeded draw.

Engines apply the same named transforms in different orders and with different defaults. This module
implements each transform on a NumPy vector of logits and runs them in a caller-chosen order, so the
effect of order can be computed exactly. Defaults recorded here are copied from the sources named in
DEFAULTS (read 28 Nov 2026); they change between versions.
"""
import numpy as np
from ..token.sampling import softmax, entropy_bits


# ---- penalties -------------------------------------------------------------------------------
def penalty_additive(z, counts, frequency=0.0, presence=0.0):
    """OpenAI-style: mu[j] -= c[j]*frequency + (c[j] > 0)*presence. Shift-invariant (adds to logits)."""
    z = np.asarray(z, dtype=np.float64).copy()
    for j, c in counts.items():
        z[j] -= c * frequency + (presence if c > 0 else 0.0)
    return z


def penalty_ctrl(z, seen, penalty=1.0):
    """CTRL-style multiplicative penalty as implemented in Hugging Face Transformers: a seen token's
    logit is divided by the penalty if positive and multiplied by it if negative."""
    z = np.asarray(z, dtype=np.float64).copy()
    for j in set(seen):
        z[j] = z[j] / penalty if z[j] > 0 else z[j] * penalty
    return z


def window(tokens, last_n):
    """llama.cpp/Ollama repeat_last_n: only the last n tokens count (0 = disabled, -1 = all)."""
    if last_n == 0:
        return []
    if last_n < 0:
        return list(tokens)
    return list(tokens)[-last_n:]


def counts_of(tokens):
    c = {}
    for t in tokens:
        c[t] = c.get(t, 0) + 1
    return c


# ---- bias, mask, truncation ------------------------------------------------------------------
def logit_bias(z, bias):
    z = np.asarray(z, dtype=np.float64).copy()
    for j, b in bias.items():
        z[j] = -np.inf if b is False else z[j] + b
    return z


def mask(z, allowed):
    z = np.asarray(z, dtype=np.float64).copy()
    keep = np.zeros(z.shape, dtype=bool); keep[list(allowed)] = True
    z[~keep] = -np.inf
    return z


def _validated_logits(z):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 1 or not z.size or np.isnan(z).any() or np.isposinf(z).any() or not np.isfinite(z).any():
        raise ValueError("expected a nonempty logit vector with at least one finite legal token")
    return z


def _probs(z):
    z = _validated_logits(z)
    finite = np.isfinite(z)
    p = np.zeros_like(z)
    s = z[finite] - z[finite].max()
    e = np.exp(s); p[finite] = e / e.sum()
    return p


def trunc_top_k(z, k):
    if not k or k <= 0:
        return z
    z = np.asarray(z, dtype=np.float64).copy()
    order = np.argsort(-z, kind="stable")
    z[order[k:]] = -np.inf
    return z


def trunc_top_p(z, p_top):
    if p_top is None or p_top >= 1.0:
        return z
    z = np.asarray(z, dtype=np.float64).copy()
    p = _probs(z)
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(p[order])
    n = int(np.searchsorted(cum, p_top - 1e-12) + 1)
    z[order[n:]] = -np.inf
    return z


def trunc_min_p(z, ratio):
    if not ratio:
        return z
    z = np.asarray(z, dtype=np.float64).copy()
    p = _probs(z)
    z[p < ratio * p.max()] = -np.inf
    return z


def temperature(z, t):
    z = _validated_logits(z)
    if not np.isfinite(t) or t < 0:
        raise ValueError("temperature must be finite and nonnegative in this reference")
    if t == 0:
        out = np.full_like(z, -np.inf); out[int(np.argmax(z))] = 0.0
        return out
    # Centre before scaling to avoid overflow for tiny positive temperatures.
    with np.errstate(over="ignore"):
        return (z - z.max()) / t


STAGES = {
    "temperature": lambda z, s: temperature(z, s.get("temperature", 1.0)),
    "top_k": lambda z, s: trunc_top_k(z, s.get("top_k", 0)),
    "top_p": lambda z, s: trunc_top_p(z, s.get("top_p", 1.0)),
    "min_p": lambda z, s: trunc_min_p(z, s.get("min_p", 0.0)),
}

ORDERS = {
    # llama.cpp default chain (penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature), S-0196
    "llama.cpp": ["top_k", "top_p", "min_p", "temperature"],
    # Hugging Face / vLLM style: temperature scales logits before truncation (S-0200, S-0199)
    "temperature-first": ["temperature", "top_k", "top_p", "min_p"],
}


def distribution(z, settings, order):
    """Final sampling distribution after the named stages, in order."""
    z = _validated_logits(z)
    t = settings.get("temperature", 1.0)
    k = settings.get("top_k", 0)
    p = settings.get("top_p", 1.0)
    m = settings.get("min_p", 0.0)
    if not np.isfinite(t) or t < 0 or not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 0:
        raise ValueError("invalid temperature or top_k")
    if not np.isfinite(p) or not 0 < p <= 1 or not np.isfinite(m) or not 0 <= m <= 1:
        raise ValueError("invalid probability threshold")
    if t == 0:
        return _probs(temperature(z, 0))
    for name in order:
        z = STAGES[name](z, settings)
    return _probs(z)


def draw(p, u):
    """Inverse-CDF draw with uniform u: the token whose cumulative interval contains u."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1.0, atol=1e-12, rtol=0) or not 0 <= u < 1:
        raise ValueError("invalid probability vector or uniform draw")
    # Normalise tolerated roundoff and clamp only to the last positive interval.
    positive = np.flatnonzero(p > 0)
    cum = np.cumsum(p[positive] / p.sum())
    return int(positive[min(np.searchsorted(cum, u, side="right"), len(positive) - 1)])


# ---- engine defaults as documented ------------------------------------------------------------
DEFAULTS = {
    "Ollama Modelfile": {"temperature": 0.8, "top_k": 40, "top_p": 0.9, "min_p": 0.0,
                         "repeat_penalty": 1.0, "repeat_last_n": 64, "seed": "0", "order": "llama.cpp",
                         "source": "S-0197"},
    "llama-server CLI": {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05,
                         "repeat_penalty": 1.0, "repeat_last_n": 64, "seed": "-1 (random)", "order": "llama.cpp",
                         "source": "S-0196"},
    "vLLM SamplingParams": {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
                            "repeat_penalty": 1.0, "repeat_last_n": -1, "seed": "None", "order": "temperature-first",
                            "source": "S-0199"},
    "mlx_lm.server": {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
                      "repeat_penalty": 0.0, "repeat_last_n": 20, "seed": "not documented", "order": "temperature-first",
                      "source": "S-0201"},
    "Qwen3 card, non-thinking": {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0,
                                 "repeat_penalty": 1.0, "repeat_last_n": 0, "seed": "-", "order": "temperature-first",
                                 "source": "S-0205"},
}


def describe(p):
    kept = int((p > 0).sum())
    return {"kept": kept, "entropy_bits": entropy_bits(p), "p_max": float(p.max())}
