"""From logits to a token: softmax with temperature, truncation rules and seeded sampling (NumPy)."""
import numpy as np


def softmax(z, temperature=1.0):
    z = np.asarray(z, dtype=np.float64)
    if temperature <= 0:
        p = np.zeros_like(z); p[int(np.argmax(z))] = 1.0
        return p
    s = z / temperature
    s = s - s.max()                     # subtracting the max changes nothing mathematically and avoids overflow
    e = np.exp(s)
    return e / e.sum()


def entropy_bits(p):
    p = np.asarray(p, dtype=np.float64); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def top_k(p, k):
    p = np.asarray(p, dtype=np.float64)
    keep = np.argsort(-p, kind="stable")[:k]
    q = np.zeros_like(p); q[keep] = p[keep]
    return q / q.sum()


def top_p(p, threshold):
    """Smallest set of most probable tokens whose cumulative probability reaches the threshold."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(p[order])
    n = int(np.searchsorted(cum, threshold - 1e-12) + 1)
    keep = order[:n]
    q = np.zeros_like(p); q[keep] = p[keep]
    return q / q.sum()


def min_p(p, ratio):
    """Keep tokens whose probability is at least ratio times the top token's probability."""
    p = np.asarray(p, dtype=np.float64)
    q = np.where(p >= ratio * p.max(), p, 0.0)
    return q / q.sum()


def inverse_cdf(p, u):
    """The token whose cumulative-probability interval contains u (0 <= u < 1), in id order."""
    cum = np.cumsum(np.asarray(p, dtype=np.float64))
    return int(np.searchsorted(cum, u, side="right"))


def sample(logits, rng, temperature=1.0, k=None, p_top=None, p_min=None):
    p = softmax(logits, temperature)
    if temperature <= 0:
        return int(np.argmax(p)), p
    if k:
        p = top_k(p, k)
    if p_top:
        p = top_p(p, p_top)
    if p_min:
        p = min_p(p, p_min)
    return inverse_cdf(p, rng.random()), p
