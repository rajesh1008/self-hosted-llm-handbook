"""KV-cache size from a model's attention configuration, and the time and intensity arithmetic of
prefill and decode (Chapter 8; extended by Framework 4 in Chapter 22).

A model is described as a list of attention layer groups. Each group says how many layers it has and what
one layer stores per token:

- "full":     n_kv heads x head_dim for K and for V (V omitted when keys are reused as values, k_eq_v);
- "sliding":  the same, but only the last `window` tokens are kept;
- "latent":   one compressed vector per token (MLA): latent_dim + rope_dim elements, shared by all heads;
- "state":    a fixed-size recurrent state per sequence (linear attention such as Gated DeltaNet),
              independent of context length.

Bytes per element: 2 for BF16, 1 for FP8 (scales ignored here; Chapter 47 adds them).
"""
from dataclasses import dataclass, field


@dataclass
class LayerGroup:
    kind: str                 # full | sliding | latent | state
    layers: int
    n_kv: int = 0
    head_dim: int = 0
    k_eq_v: bool = False
    window: int = 0
    latent_dim: int = 0
    rope_dim: int = 0
    extra_per_token: int = 0  # extra cached elements per token per layer (for example a sparse-attention indexer key)
    state_elements: int = 0   # per layer, per sequence (kind "state")

    def elements_per_token(self):
        if self.kind in ("full", "sliding"):
            return self.n_kv * self.head_dim * (1 if self.k_eq_v else 2)
        if self.kind == "latent":
            return self.latent_dim + self.rope_dim + self.extra_per_token
        return 0

    def bytes_for_context(self, context, bpe):
        if self.kind == "state":
            return self.layers * self.state_elements * bpe
        kept = min(context, self.window) if self.kind == "sliding" else context
        return self.layers * self.elements_per_token() * kept * bpe


@dataclass
class AttnConfig:
    name: str
    groups: list = field(default_factory=list)
    source: str = ""
    note: str = ""

    def bytes_per_token_unbounded(self, bpe=2):
        """Bytes per token for the layers whose cache grows without limit (full and latent)."""
        return sum(g.layers * g.elements_per_token() * bpe for g in self.groups if g.kind in ("full", "latent"))

    def bytes_per_sequence(self, context, bpe=2):
        return sum(g.bytes_for_context(context, bpe) for g in self.groups)

    def total(self, sequences, context, bpe=2):
        return sequences * self.bytes_per_sequence(context, bpe)


def mha_equivalent_bytes_per_token(layers, n_heads, head_dim, bpe=2):
    """What the cache would cost if every query head had its own K and V (multi-head attention)."""
    return 2 * layers * n_heads * head_dim * bpe


# ---- time and intensity --------------------------------------------------------------------------------

def ridge_point(peak_flops, bandwidth):
    """FLOPs per byte at which a kernel stops being limited by memory bandwidth (roofline ridge)."""
    return peak_flops / bandwidth


def attainable(intensity, peak_flops, bandwidth):
    return min(peak_flops, intensity * bandwidth)


def decode_weight_intensity(batch, bytes_per_param):
    """FLOPs per byte of weight traffic in one decode step: 2 FLOPs per parameter per sequence."""
    return 2 * batch / bytes_per_param


def gqa_decode_attention_intensity(n_heads, n_kv, bpe=2):
    """Attention in decode: each query head does 2 FLOPs per K element and 2 per V element it reads; heads in a
    group share the read. FLOPs per cached byte = (4 x n_heads x d) / (2 x n_kv x d x bpe) = 2 n_heads / (n_kv bpe)."""
    return 2 * n_heads / (n_kv * bpe)


def mla_decode_attention_intensity(n_heads, latent_dim, rope_dim, v_dim_latent, bpe=2):
    """MLA with absorbed projections: each head scores against the (latent + rope) vector and reads the latent as
    value. FLOPs per token per layer = 2 n_heads (latent + rope) + 2 n_heads latent; bytes = (latent + rope) bpe."""
    flops = 2 * n_heads * (latent_dim + rope_dim) + 2 * n_heads * v_dim_latent
    return flops / ((latent_dim + rope_dim) * bpe)


def prefill_weight_intensity(tokens, bytes_per_param):
    return 2 * tokens / bytes_per_param


def decode_step_seconds(weight_bytes, kv_bytes_read, bandwidth, efficiency=1.0):
    """Lower bound on one decode step when memory traffic dominates: weights once per step, plus every live
    sequence's cache. `efficiency` < 1 models achieved bandwidth below the data-sheet peak."""
    return (weight_bytes + kv_bytes_read) / (bandwidth * efficiency)


def causal_pairs(tokens, window=None):
    """Exact number of causal query/key pairs, including the diagonal."""
    if not isinstance(tokens, int) or tokens < 0:
        raise ValueError('tokens must be a nonnegative integer')
    if window is not None and (not isinstance(window, int) or window < 1):
        raise ValueError('window must be a positive integer')
    m = tokens if window is None else min(tokens, window)
    return m * (m + 1) // 2 + (tokens - m) * m


def prefill_seconds(params, tokens, layers, n_heads, head_dim, peak_flops, utilisation=0.5, window=None):
    """Lower bound on prefill time when compute dominates: 2 FLOPs per parameter per token for the matrix
    work, plus causal attention 2 x 2 x n_heads x head_dim x (tokens^2 / 2) per layer (scores and weighted sum).
    With a sliding window, each token attends to at most `window` keys."""
    linear = 2 * params * tokens
    pairs = causal_pairs(tokens, window)
    attn = layers * 4 * n_heads * head_dim * pairs
    return (linear + attn) / (peak_flops * utilisation), linear, attn


def max_sequences(free_bytes, cfg, context, bpe=2):
    per = cfg.bytes_per_sequence(context, bpe)
    return int(free_bytes // per), per
