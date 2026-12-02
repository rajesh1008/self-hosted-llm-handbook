"""A tiny next-token model in NumPy, with the same outer shape as a large language model.

    token id -> embedding row (V x d) -> one residual feed-forward block -> unembedding (V x d) -> logits

It sees only the previous token (a neural bigram model). Attention, which lets a model read the whole
context, is the subject of Chapter 8. Training is full-batch cross-entropy with hand-written gradients and
Adam, seeded, so every run gives the same weights.
"""
import numpy as np


class TinyLM:
    def __init__(self, vocab_size, d=16, hidden=64, seed=7):
        rng = np.random.default_rng(seed)
        s = 0.1
        self.V, self.d, self.h = vocab_size, d, hidden
        self.E = rng.normal(0, s, (vocab_size, d))      # embedding table
        self.W1 = rng.normal(0, s, (d, hidden))
        self.W2 = rng.normal(0, s, (hidden, d))
        self.U = rng.normal(0, s, (vocab_size, d))      # unembedding (not tied to E)

    def params(self):
        return {"E": self.E, "W1": self.W1, "W2": self.W2, "U": self.U}

    def n_params(self):
        return {k: int(v.size) for k, v in self.params().items()}

    def forward(self, prev_ids, keep=False):
        x = self.E[prev_ids]                       # (B, d)
        a = x @ self.W1                            # (B, h)
        r = np.maximum(a, 0.0)
        hstate = x + r @ self.W2                   # residual connection
        z = hstate @ self.U.T                      # (B, V) logits
        if keep:
            return z, (prev_ids, x, a, r, hstate)
        return z

    def loss_and_grads(self, prev_ids, next_ids):
        z, (ids, x, a, r, hs) = self.forward(prev_ids, keep=True)
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        B = len(ids)
        loss = float(-np.log(p[np.arange(B), next_ids] + 1e-12).mean())
        dz = p; dz[np.arange(B), next_ids] -= 1.0; dz /= B
        g = {}
        g["U"] = dz.T @ hs
        dh = dz @ self.U
        g["W2"] = r.T @ dh
        dr = dh @ self.W2.T
        da = dr * (a > 0)
        g["W1"] = x.T @ da
        dx = dh + da @ self.W1.T
        gE = np.zeros_like(self.E); np.add.at(gE, ids, dx)
        g["E"] = gE
        return loss, g

    def train(self, prev_ids, next_ids, steps=400, lr=0.03):
        P = self.params()
        m = {k: np.zeros_like(v) for k, v in P.items()}
        v2 = {k: np.zeros_like(v) for k, v in P.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        history = []
        for t in range(1, steps + 1):
            loss, g = self.loss_and_grads(prev_ids, next_ids)
            history.append(loss)
            for k in P:
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                v2[k] = b2 * v2[k] + (1 - b2) * g[k] ** 2
                mh = m[k] / (1 - b1 ** t); vh = v2[k] / (1 - b2 ** t)
                P[k] -= lr * mh / (np.sqrt(vh) + eps)
        return history


def bigram_entropy_nats(prev_ids, next_ids):
    """Cross-entropy of the count-based bigram estimate on its own training pairs: the floor a
    previous-token-only model can reach on this data."""
    from collections import Counter
    pair = Counter(zip(prev_ids.tolist(), next_ids.tolist()))
    first = Counter(prev_ids.tolist())
    tot = 0.0
    for (a, b), c in pair.items():
        tot += -c * np.log(c / first[a])
    return tot / len(prev_ids)
