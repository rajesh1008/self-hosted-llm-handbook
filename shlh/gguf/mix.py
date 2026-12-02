"""Per-tensor type choice for llama.cpp's mixed quantisation presets, and the bits per weight they produce.

The rules are transcribed from llama-quant.cpp's per-tensor function as read on 28 Nov 2026 (S-0162) for the
presets this book uses, dense models without experts only. The use_more_bits rule is copied exactly:
    i < n/8  or  i >= 7n/8  or  (i - n/8) % 3 == 2        (integer division)
Rows not divisible by the target type's block size fall back (Q4_K -> Q5_0, Q5_K -> Q5_1, Q6_K -> Q8_0, ...).
1-D tensors (norms) stay F32.
"""
from dataclasses import dataclass
from .quants import LAYOUT


def use_more_bits(i: int, n: int) -> bool:
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


FALLBACK = {"Q4_K": "Q5_0", "Q5_K": "Q5_1", "Q6_K": "Q8_0", "Q3_K": "Q4_0", "Q2_K": "Q4_0", "IQ4_XS": "IQ4_NL"}


@dataclass
class DenseShape:
    name: str
    vocab: int
    hidden: int
    layers: int
    ffn: int
    heads: int
    kv_heads: int
    head_dim: int
    tied: bool = False

    def tensors(self):
        """(name, kind, layer, row_length, n_rows). Row length is ggml's ne[0], the input dimension."""
        h, q, kv = self.hidden, self.heads * self.head_dim, self.kv_heads * self.head_dim
        out = [("token_embd.weight", "token_embd", -1, h, self.vocab)]
        for i in range(self.layers):
            b = f"blk.{i}."
            out += [(b + "attn_norm.weight", "norm", i, h, 1),
                    (b + "attn_q.weight", "attn_q", i, h, q), (b + "attn_k.weight", "attn_k", i, h, kv),
                    (b + "attn_v.weight", "attn_v", i, h, kv), (b + "attn_output.weight", "attn_output", i, q, h),
                    (b + "ffn_norm.weight", "norm", i, h, 1),
                    (b + "ffn_gate.weight", "ffn_gate", i, h, self.ffn), (b + "ffn_up.weight", "ffn_up", i, h, self.ffn),
                    (b + "ffn_down.weight", "ffn_down", i, self.ffn, h)]
        out.append(("output_norm.weight", "norm", -1, h, 1))
        if not self.tied:
            out.append(("output.weight", "output", -1, h, self.vocab))
        return out

    def n_params(self):
        return sum(r * n for _, _, _, r, n in self.tensors())


def choose(preset: str, kind: str, layer: int, n_layers: int, gqa: int, tied: bool, has_imatrix=False) -> str:
    if kind == "norm":
        return "F32"
    default = {"Q4_K_M": "Q4_K", "Q4_K_S": "Q4_K", "Q5_K_M": "Q5_K", "Q3_K_M": "Q3_K", "IQ4_XS": "IQ4_XS",
               "Q6_K": "Q6_K", "Q8_0": "Q8_0", "Q4_0_PURE": "Q4_0", "Q4_K_PURE": "Q4_K"}[preset]
    if preset in ("Q8_0", "Q4_0_PURE", "Q4_K_PURE"):
        return default          # --pure, or a preset whose every tensor takes the default (output included for Q8_0)
    if kind == "output" or (kind == "token_embd" and tied):
        return "Q6_K"
    if preset == "Q6_K":
        return "Q6_K"
    if preset == "Q4_K_M":
        if kind == "attn_v":
            return "Q6_K" if use_more_bits(layer, n_layers) else "Q4_K"
        if kind == "ffn_down":
            return "Q6_K" if use_more_bits(layer, n_layers) else "Q4_K"
        return "Q4_K"
    if preset == "Q4_K_S":
        if kind == "attn_v":
            return "Q5_K" if layer < 4 else "Q4_K"
        if kind == "ffn_down":
            return "Q5_K" if layer < n_layers // 8 else "Q4_K"
        return "Q4_K"
    if preset == "Q5_K_M":
        if kind in ("attn_v", "ffn_down"):
            return "Q6_K" if use_more_bits(layer, n_layers) else "Q5_K"
        return "Q5_K"
    if preset == "Q3_K_M":
        if kind == "attn_v":
            return "Q5_K" if layer < 2 else "Q4_K"
        if kind == "ffn_down":
            return "Q5_K" if layer < n_layers // 16 else "Q4_K"
        if kind == "attn_output":
            return "Q4_K"
        return "Q3_K"
    if preset == "IQ4_XS":
        if kind == "attn_v":
            return "Q5_K" if gqa >= 4 else "IQ4_XS"
        if kind == "ffn_down":
            return "Q5_K" if (layer < n_layers // 8 and not has_imatrix) else "IQ4_XS"
        return "IQ4_XS"
    raise ValueError(preset)


def plan(shape: DenseShape, preset: str, has_imatrix=False):
    """Returns per-tensor rows (name, kind, type, params, bytes) after the row-size fallback."""
    gqa = shape.heads // shape.kv_heads
    rows = []
    for name, kind, layer, rl, n in shape.tensors():
        t = choose(preset, kind, layer, shape.layers, gqa, shape.tied, has_imatrix)
        if t != "F32":
            blk = LAYOUT[t][1]
            if rl % blk:
                t = FALLBACK.get(t, "F16")
                if rl % LAYOUT.get(t, (2, 1))[1]:
                    t = "F16"
        bpb, blk = (4, 1) if t == "F32" else LAYOUT[t]
        rows.append((name, kind, t, rl * n, rl * n // blk * bpb))
    return rows


def summary(rows):
    params = sum(r[3] for r in rows); nbytes = sum(r[4] for r in rows)
    by_type = {}
    for _, _, t, p, b in rows:
        x = by_type.setdefault(t, [0, 0, 0]); x[0] += 1; x[1] += p; x[2] += b
    return {"params": params, "bytes": nbytes, "bpw": 8 * nbytes / params, "by_type": by_type}
