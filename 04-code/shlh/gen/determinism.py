"""Why greedy decoding is not bitwise repeatable once the reduction order changes.

A toy recurrent next-token model runs in float32. Its final projection (hidden -> logits) is computed
with an explicit split-K reduction: the hidden dimension is cut into `splits` chunks, each chunk's dot
products are summed, then the partial sums are added. Mathematically every split gives the same logits;
in float32 they differ in the last bits. A server that picks a kernel by batch size changes `splits`
without the user knowing (Thinking Machines, S-0198). Greedy decoding flips when the top two logits are
closer than that rounding noise, and from the first flip the continuation differs.
"""
import numpy as np

F32 = np.float32


def to_bf16(x):
    """Round float32 values to the nearest bfloat16 (8 significant bits), round-half-to-even, kept as float32."""
    x = np.ascontiguousarray(x, dtype=F32)
    u = x.view(np.uint32).astype(np.uint64)
    r = ((u >> 16) & 1) + 0x7FFF
    u = ((u + r) >> 16) << 16
    return u.astype(np.uint32).view(F32).reshape(x.shape)


def splitk_matvec(W, h, splits, partial_bf16=True, round_out=True):
    """logits = W @ h with the reduction over h's dimension done in `splits` chunks.

    Accumulation inside a chunk is float32. When splits > 1 each chunk's partial sum is written out in
    bfloat16 before the partials are added (as a split-K kernel with a bf16 output buffer does); the
    final logits are rounded to bfloat16 in every case."""
    d = h.shape[0]
    edges = np.linspace(0, d, splits + 1).astype(int)
    out = np.zeros(W.shape[0], dtype=F32)
    for a, b in zip(edges[:-1], edges[1:]):
        acc = (W[:, a:b] * h[a:b]).astype(F32).sum(axis=1, dtype=F32)   # float32 accumulation in a chunk
        if splits > 1 and partial_bf16:
            acc = to_bf16(acc)
        out = (out + acc).astype(F32)
    return to_bf16(out) if round_out else out


class ToyRNNLM:
    """h_t = tanh(E[x_{t-1}] + A h_{t-1}); logits = W h_t. Seeded random weights, float32."""

    def __init__(self, vocab=512, d=128, seed=14, scale=8.0, precision="bf16"):
        rng = np.random.default_rng(seed)
        self.bf16 = precision == "bf16"
        self.V, self.d = vocab, d
        self.E = rng.normal(0, 1.0, (vocab, d)).astype(F32)
        self.A = (rng.normal(0, 1.0, (d, d)) * (0.9 / np.sqrt(d))).astype(F32)
        self.W = (rng.normal(0, 1.0, (vocab, d)) * (scale / np.sqrt(d))).astype(F32)

    def step(self, x_prev, h, splits):
        h = np.tanh((self.E[x_prev] + self.A @ h).astype(F32)).astype(F32)
        if self.bf16:
            h = to_bf16(h)
        return splitk_matvec(self.W, h, splits, partial_bf16=self.bf16, round_out=self.bf16), h

    def greedy(self, prompt, n, splits, record_gaps=False):
        h = np.zeros(self.d, dtype=F32)
        z = None
        for x in prompt:
            z, h = self.step(x, h, splits)
        out, gaps = [], []
        for _ in range(n):
            top2 = np.partition(z, -2)[-2:]
            gaps.append(float(top2[1] - top2[0]))
            x = int(np.argmax(z))
            out.append(x)
            z, h = self.step(x, h, splits)
        return (out, gaps) if record_gaps else out


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def survival_model(q, n):
    """P(no flip in n greedy steps) when each step flips independently with probability q."""
    return (1.0 - q) ** n


def flip_probability(gaps, noise):
    """Share of steps whose top-2 gap is below the rounding noise: the per-step flip estimate q."""
    g = np.asarray(gaps)
    return float((g < noise).mean())


def per_step_flips(model, prompt, n, splits_a=1, splits_b=4):
    """Walk the splits_a greedy path; at each step also compute the splits_b logits from the same state
    and record whether the argmax differs (a flip that would start a divergence) and the top-2 gap."""
    h = np.zeros(model.d, dtype=F32)
    for x in prompt:
        za, h_new = model.step(x, h, splits_a)
        zb, _ = model.step(x, h, splits_b)
        h = h_new
    flips, gaps, diffs = [], [], []
    for _ in range(n):
        top2 = np.partition(za, -2)[-2:]
        gaps.append(float(top2[1] - top2[0]))
        diffs.append(float(np.abs(za - zb).max()))
        flips.append(int(np.argmax(za)) != int(np.argmax(zb)))
        x = int(np.argmax(za))
        za_next, h_next = model.step(x, h, splits_a)
        zb, _ = model.step(x, h, splits_b)
        za, h = za_next, h_next
    return np.array(flips), np.array(gaps), np.array(diffs)
