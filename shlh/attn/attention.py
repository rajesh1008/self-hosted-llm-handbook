"""Causal self-attention, multi-head and grouped-query, with a KV cache, in NumPy.

This is a teaching implementation: float64, no positional encoding (a learnt position table is added to
the embeddings instead), no fused kernels. It exists to show three facts that an inference engine relies on:

1. attention for the newest token needs the keys and values of every earlier token;
2. those keys and values do not change once computed, so they can be stored (the KV cache);
3. decoding with the cache gives the same logits as recomputing everything, at a fraction of the work.
"""
import numpy as np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def causal_attention(Q, K, V):
    """Single-head scaled dot-product attention with a causal mask.

    Q: (T_q, d), K and V: (T_k, d). The last T_q keys are the queries' own positions, so query i may
    see keys 0 .. (T_k - T_q + i). Returns (output (T_q, d_v), weights (T_q, T_k)).
    """
    T_q, d = Q.shape
    T_k = K.shape[0]
    scores = Q @ K.T / np.sqrt(d)
    offset = T_k - T_q
    mask = np.arange(T_k)[None, :] > (offset + np.arange(T_q))[:, None]
    scores = np.where(mask, -np.inf, scores)
    w = softmax(scores, axis=-1)
    return w @ V, w


class KVCache:
    """Keys and values for one sequence and one layer: arrays of shape (n_kv_heads, T, head_dim)."""

    def __init__(self):
        self.K = None
        self.V = None

    def append(self, k, v):
        if self.K is None:
            self.K, self.V = k, v
        else:
            self.K = np.concatenate([self.K, k], axis=1)
            self.V = np.concatenate([self.V, v], axis=1)
        return self.K, self.V

    @property
    def length(self):
        return 0 if self.K is None else self.K.shape[1]

    def nbytes(self, bytes_per_element=2):
        """Bytes this cache would occupy at a given storage precision (2 for BF16, 1 for FP8)."""
        return 0 if self.K is None else (self.K.size + self.V.size) * bytes_per_element


class Attention:
    """Multi-head attention with n_heads query heads sharing n_kv_heads key/value heads (GQA).

    n_kv_heads == n_heads is multi-head attention (MHA); n_kv_heads == 1 is multi-query attention (MQA).
    """

    def __init__(self, d_model, n_heads, n_kv_heads, rng):
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.d, self.h, self.hkv = d_model, n_heads, n_kv_heads
        self.dh = d_model // n_heads
        s = 1.0 / np.sqrt(d_model)
        self.Wq = rng.normal(0, s, (d_model, n_heads * self.dh))
        self.Wk = rng.normal(0, s, (d_model, n_kv_heads * self.dh))
        self.Wv = rng.normal(0, s, (d_model, n_kv_heads * self.dh))
        self.Wo = rng.normal(0, s, (n_heads * self.dh, d_model))

    def project_kv(self, x):
        T = x.shape[0]
        k = (x @ self.Wk).reshape(T, self.hkv, self.dh).transpose(1, 0, 2)
        v = (x @ self.Wv).reshape(T, self.hkv, self.dh).transpose(1, 0, 2)
        return k, v

    def __call__(self, x, cache=None):
        """x: (T, d_model) new positions. With a cache, earlier keys and values are read from it."""
        T = x.shape[0]
        q = (x @ self.Wq).reshape(T, self.h, self.dh).transpose(1, 0, 2)
        k, v = self.project_kv(x)
        if cache is not None:
            k, v = cache.append(k, v)
        group = self.h // self.hkv
        outs = []
        for head in range(self.h):
            kv = head // group                     # query heads in one group read the same K and V
            o, _ = causal_attention(q[head], k[kv], v[kv])
            outs.append(o)
        return np.concatenate(outs, axis=1) @ self.Wo


class TinyDecoder:
    """A small decoder-only transformer: embeddings + learnt positions, L blocks of (attention, MLP), unembedding.

    Pre-norm with a simple RMS normalisation. Random weights: the model is untrained, which does not matter
    for checking that cached and uncached decoding agree, or for counting work.
    """

    def __init__(self, vocab=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, max_len=4096, seed=8):
        rng = np.random.default_rng(seed)
        self.V, self.d, self.L = vocab, d_model, n_layers
        self.E = rng.normal(0, 1.0, (vocab, d_model))
        self.P = rng.normal(0, 0.1, (max_len, d_model))
        self.attn = [Attention(d_model, n_heads, n_kv_heads, rng) for _ in range(n_layers)]
        self.W1 = [rng.normal(0, 1 / np.sqrt(d_model), (d_model, 4 * d_model)) for _ in range(n_layers)]
        self.W2 = [rng.normal(0, 1 / np.sqrt(4 * d_model), (4 * d_model, d_model)) for _ in range(n_layers)]
        self.U = rng.normal(0, 1 / np.sqrt(d_model), (vocab, d_model))

    @staticmethod
    def _norm(x):
        return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6)

    def forward(self, ids, start=0, caches=None):
        """Logits for positions start .. start + len(ids) - 1. caches: one KVCache per layer, or None."""
        x = self.E[ids] + self.P[start:start + len(ids)]
        for l in range(self.L):
            x = x + self.attn[l](self._norm(x), None if caches is None else caches[l])
            x = x + np.maximum(self._norm(x) @ self.W1[l], 0) @ self.W2[l]
        return self._norm(x) @ self.U.T

    def new_caches(self):
        return [KVCache() for _ in range(self.L)]


def greedy(model, prompt, n_new, use_cache=True):
    """Greedy decoding. Returns (generated ids, list of last-position logits per step)."""
    ids = list(prompt)
    logits_seen = []
    if use_cache:
        caches = model.new_caches()
        z = model.forward(np.array(ids), 0, caches)[-1]           # prefill: whole prompt in one pass
        for _ in range(n_new):
            logits_seen.append(z)
            nxt = int(np.argmax(z)); ids.append(nxt)
            z = model.forward(np.array([nxt]), len(ids) - 1, caches)[-1]   # decode: one new position
    else:
        for _ in range(n_new):
            z = model.forward(np.array(ids), 0, None)[-1]          # recompute every position each step
            logits_seen.append(z)
            ids.append(int(np.argmax(z)))
    return ids[len(prompt):], logits_seen


def decode_flops(d_model, n_layers, n_heads, n_kv_heads, context, cached=True, vocab=0):
    """Multiply-add FLOPs (2 per multiply-add) for one decode step of a dense decoder like TinyDecoder.

    With a cache, only the new position goes through the projections and MLP, and its query attends to
    `context` keys. Without a cache, all `context` positions are recomputed, and position i attends to i keys.
    """
    dh = d_model // n_heads
    proj = 2 * d_model * (n_heads * dh + 2 * n_kv_heads * dh) + 2 * n_heads * dh * d_model
    mlp = 2 * 2 * d_model * 4 * d_model
    unemb = 2 * d_model * vocab
    if cached:
        att = 2 * 2 * n_heads * dh * context
        return n_layers * (proj + mlp + att) + unemb
    att_total = 2 * 2 * n_heads * dh * context * (context + 1) / 2
    return n_layers * (context * (proj + mlp) + att_total) + unemb
