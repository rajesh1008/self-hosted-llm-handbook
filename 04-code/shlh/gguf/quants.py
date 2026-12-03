"""Block quantisation in NumPy, following the block layouts of ggml-common.h (S-0161) and the reference
quantisers of ggml-quants.c (S-0168).

Bit-exact with llama.cpp's reference code: q8_0 and q4_0 (quantise and byte packing). Same block layout and
bit budget, simpler search (this book's re-implementation, errors indicative only): q4_1, q5_0, iq4_nl and the
k-quant family q2_k, q3_k, q4_k, q5_k, q6_k. The importance-weighted search uses llama.cpp's weighting
weight[j] = qw[j] * sqrt(sigma2 + x[j]^2) (S-0168), where qw comes from an importance matrix.

All functions take a 2-D float array whose rows are the contiguous dimension (ggml's ne[0]); blocks run
along rows. They return the dequantised array, so error can be measured against the original.
"""
import numpy as np

# bytes per block and weights per block, from the static_assert expressions in ggml-common.h
LAYOUT = {
    "F16": (2, 1), "BF16": (2, 1), "Q8_0": (34, 32), "Q4_0": (18, 32), "Q4_1": (20, 32), "Q5_0": (22, 32),
    "Q5_1": (24, 32), "IQ4_NL": (18, 32), "MXFP4": (17, 32), "NVFP4": (36, 64),
    "Q2_K": (84, 256), "Q3_K": (110, 256), "Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256),
    "IQ4_XS": (136, 256), "IQ3_S": (110, 256), "IQ3_XXS": (98, 256), "IQ2_S": (82, 256), "IQ2_XS": (74, 256),
    "IQ2_XXS": (66, 256), "IQ1_M": (56, 256), "IQ1_S": (50, 256), "TQ2_0": (66, 256), "TQ1_0": (54, 256),
}


def bits_per_weight(name: str) -> float:
    b, n = LAYOUT[name]
    return 8.0 * b / n


KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float64)


def _f16(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float64)


def _blocks(x, n):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if x.shape[1] % n:
        raise ValueError(f"row length {x.shape[1]} is not a multiple of {n}")
    return x.reshape(-1, n), x.shape


# ------------------------------------------------------------------ bit-exact reference types
def q8_0(x):
    b, shape = _blocks(x, 32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    idv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0.0)
    q = np.round(b * idv[:, None])            # roundf: half away from zero; np.round is half to even
    q = np.where(np.abs(b * idv[:, None] - np.trunc(b * idv[:, None])) == 0.5,
                 np.trunc(b * idv[:, None]) + np.sign(b), q)
    return (q * _f16(d)[:, None]).reshape(shape), q.astype(np.int8), _f16(d)


def q4_0(x):
    """Reference: max = the element with the largest magnitude (signed); d = max / -8; q = min(15, (int8)(x/d + 8.5))."""
    b, shape = _blocks(x, 32)
    idx = np.abs(b).argmax(axis=1)
    mx = b[np.arange(len(b)), idx]
    d = mx / -8.0
    idv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0.0)
    q = np.minimum(15, np.trunc(b * idv[:, None] + 8.5)).astype(np.int64)
    dd = _f16(d)
    return ((q - 8) * dd[:, None]).reshape(shape), q.astype(np.uint8), dd


def pack_q4_0(q, d):
    """18 bytes per block: fp16 d, then 16 bytes holding q[j] in the low nibble and q[j+16] in the high nibble."""
    out = bytearray()
    for qb, db in zip(q, d):
        out += np.float16(db).tobytes()
        out += bytes(int(qb[j]) | (int(qb[j + 16]) << 4) for j in range(16))
    return bytes(out)


def unpack_q4_0(buf, n_blocks):
    vals = np.empty((n_blocks, 32))
    for i in range(n_blocks):
        blk = buf[18 * i: 18 * i + 18]
        d = float(np.frombuffer(blk[:2], dtype=np.float16)[0])
        for j in range(16):
            v = blk[2 + j]
            vals[i, j] = ((v & 0x0F) - 8) * d
            vals[i, j + 16] = ((v >> 4) - 8) * d
    return vals


def pack_q8_0(q, d):
    out = bytearray()
    for qb, db in zip(q, d):
        out += np.float16(db).tobytes() + qb.astype(np.int8).tobytes()
    return bytes(out)


def unpack_q8_0(buf, n_blocks):
    vals = np.empty((n_blocks, 32))
    for i in range(n_blocks):
        blk = buf[34 * i: 34 * i + 34]
        d = float(np.frombuffer(blk[:2], dtype=np.float16)[0])
        vals[i] = np.frombuffer(blk[2:], dtype=np.int8).astype(np.float64) * d
    return vals


# ------------------------------------------------------------------ weighted scale search (book's version)
def _weights(b, qw):
    """llama.cpp's importance weighting for one row's blocks: qw[j] * sqrt(sigma2 + x[j]^2)."""
    if qw is None:
        return np.ones_like(b)
    sigma2 = (b ** 2).mean(axis=1, keepdims=True)
    return qw * np.sqrt(sigma2 + b ** 2)


def _sym_search(b, w, qmin, qmax, ntry=15):
    """Symmetric grid x ~ d*q, q integer in [qmin, qmax]. Try scales around amax/|q extreme|, refit d by
    weighted least squares for the chosen q, keep the lowest weighted squared error. Returns dequantised."""
    amax_i = np.abs(b).argmax(axis=1)
    mx = b[np.arange(len(b)), amax_i]
    best = np.full(len(b), np.inf); out = np.zeros_like(b); bestd = np.zeros(len(b))
    for t in range(-ntry // 2, ntry // 2 + 1):
        denom = -(qmin + 0.1 * t)
        d0 = np.where(mx != 0, mx / denom, 1.0)
        q = np.clip(np.round(b / d0[:, None]), qmin, qmax)
        num = (w * b * q).sum(1); den = (w * q * q).sum(1)
        d = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
        y = q * d[:, None]
        e = (w * (b - y) ** 2).sum(1)
        m = e < best
        best[m] = e[m]; out[m] = y[m]; bestd[m] = d[m]
    return out, bestd


def _affine_search(b, w, qmax, ntry=11):
    """Affine grid x ~ s*q - m, q in [0, qmax]. Grid over the min, least-squares refit of s and m."""
    lo, hi = b.min(1), b.max(1)
    best = np.full(len(b), np.inf); out = np.zeros_like(b); bs = np.zeros(len(b)); ba = np.zeros(len(b))
    for t in range(ntry):
        f = t / (ntry - 1) * 0.3              # shrink the range from both ends by up to 15%
        a = lo + (hi - lo) * f / 2; c = hi - (hi - lo) * f / 2
        s0 = np.where(c > a, (c - a) / qmax, 1.0)
        q = np.clip(np.round((b - a[:, None]) / s0[:, None]), 0, qmax)
        # weighted least squares for y = s*q + a
        W = w.sum(1); Sq = (w * q).sum(1); Sqq = (w * q * q).sum(1); Sx = (w * b).sum(1); Sqx = (w * q * b).sum(1)
        det = W * Sqq - Sq * Sq
        s = np.where(det > 0, (W * Sqx - Sq * Sx) / np.where(det > 0, det, 1), s0)
        a2 = np.where(det > 0, (Sx - s * Sq) / np.where(W > 0, W, 1), a)
        y = s[:, None] * q + a2[:, None]
        e = (w * (b - y) ** 2).sum(1)
        m = e < best
        best[m] = e[m]; out[m] = y[m]; bs[m] = s[m]; ba[m] = a2[m]
    return out, bs, ba


def _quantise_scales(vals, bits, signed=False):
    """Scales (or mins) of the sub-blocks inside one 256-weight super-block, stored as integers of `bits`
    bits times one fp16 super-block factor. vals: (n_super, n_sub)."""
    if signed:
        lim = 2 ** (bits - 1) - 1
        amax = np.abs(vals).max(1, keepdims=True)
        D = _f16(amax / lim)
        return np.round(vals / np.where(D > 0, D, 1)) * D
    lim = 2 ** bits - 1
    mx = vals.max(1, keepdims=True)
    D = _f16(np.maximum(mx, 0) / lim)
    return np.clip(np.round(vals / np.where(D > 0, D, 1)), 0, lim) * D


def _ktype(x, qw, sub, qbits, scale_bits, affine):
    b, shape = _blocks(x, 256)
    n_super = len(b)
    sb = b.reshape(n_super, 256 // sub, sub)
    w = None if qw is None else np.broadcast_to(qw.reshape(1, -1), (shape[0], shape[1])).reshape(-1, 256)
    w = np.ones_like(b) if w is None else _weights(b, w)
    w3 = w.reshape(n_super, 256 // sub, sub)
    flat_b = sb.reshape(-1, sub); flat_w = w3.reshape(-1, sub)
    if affine:
        qmax = 2 ** qbits - 1
        _, sc, a = _affine_search(flat_b, flat_w, qmax)
        mn = -a                                        # stored as a non-negative min: x = s*q - m
        S = _quantise_scales(np.maximum(sc, 0).reshape(n_super, -1), scale_bits).reshape(-1)
        Mq = _quantise_scales(np.maximum(mn, 0).reshape(n_super, -1), scale_bits).reshape(-1)
        Mq = np.where(mn < 0, 0.0, Mq)                 # a block entirely above zero gets min 0
        Ssafe = np.where(S > 0, S, 1)
        q = np.clip(np.round((flat_b + Mq[:, None]) / Ssafe[:, None]), 0, qmax)
        out = S[:, None] * q - Mq[:, None]
    else:
        qmin, qmax = -(2 ** (qbits - 1)), 2 ** (qbits - 1) - 1
        _, d = _sym_search(flat_b, flat_w, qmin, qmax)
        D = _quantise_scales(d.reshape(n_super, -1), scale_bits, signed=True).reshape(-1)
        Dsafe = np.where(D != 0, D, 1)
        q = np.clip(np.round(flat_b / Dsafe[:, None]), qmin, qmax)
        out = q * D[:, None]
    return out.reshape(shape)


def q4_k(x, qw=None):   # super-block 256, 8 sub-blocks of 32, 4-bit values, 6-bit scales and mins: 4.5 bpw
    return _ktype(x, qw, 32, 4, 6, True)


def q5_k(x, qw=None):   # 5-bit values, 6-bit scales and mins: 5.5 bpw
    return _ktype(x, qw, 32, 5, 6, True)


def q6_k(x, qw=None):   # 16 sub-blocks of 16, signed 6-bit values, 8-bit scales: 6.5625 bpw
    return _ktype(x, qw, 16, 6, 8, False)


def q3_k(x, qw=None):   # 16 sub-blocks of 16, signed 3-bit values, 6-bit scales: 3.4375 bpw
    return _ktype(x, qw, 16, 3, 6, False)


def q2_k(x, qw=None):   # 16 sub-blocks of 16, 2-bit values, 4-bit scales and mins: 2.625 bpw
    return _ktype(x, qw, 16, 2, 4, True)


def q4_0w(x, qw=None):
    """q4_0's layout with an importance-weighted scale search (llama.cpp uses a search of this kind when an
    importance matrix is given; with qw=None this falls back to the bit-exact reference)."""
    if qw is None:
        return q4_0(x)[0]
    b, shape = _blocks(x, 32)
    w = _weights(b, np.broadcast_to(qw.reshape(1, -1), (shape[0], shape[1])).reshape(-1, 32))
    return _f16_scale_sym(b, w, -8, 7).reshape(shape)


def _f16_scale_sym(b, w, qmin, qmax):
    y, d = _sym_search(b, w, qmin, qmax)
    dd = _f16(d)
    return np.clip(np.round(b / np.where(dd != 0, dd, 1)[:, None]), qmin, qmax) * dd[:, None]


def q4_1(x, qw=None):
    b, shape = _blocks(x, 32)
    w = np.ones_like(b) if qw is None else _weights(b, np.broadcast_to(qw.reshape(1, -1), (shape[0], shape[1])).reshape(-1, 32))
    if qw is None:     # reference: d = (max - min)/15, q = min(15, (int8)((x - min)/d + 0.5))
        lo, hi = b.min(1), b.max(1)
        d = (hi - lo) / 15.0
        idv = np.where(d > 0, 1 / np.where(d > 0, d, 1), 0)
        q = np.minimum(15, np.trunc((b - lo[:, None]) * idv[:, None] + 0.5))
        return (q * _f16(d)[:, None] + _f16(lo)[:, None]).reshape(shape)
    return _affine_search(b, w, 15)[0].reshape(shape)


def q5_0(x, qw=None):
    b, shape = _blocks(x, 32)
    if qw is None:     # same pattern as q4_0 with 32 levels: d = max/-16, q = min(31, (int8)(x/d + 16.5))
        idx = np.abs(b).argmax(axis=1); mx = b[np.arange(len(b)), idx]
        d = mx / -16.0
        idv = np.where(d != 0, 1 / np.where(d != 0, d, 1), 0)
        q = np.minimum(31, np.trunc(b * idv[:, None] + 16.5))
        return ((q - 16) * _f16(d)[:, None]).reshape(shape)
    w = _weights(b, np.broadcast_to(qw.reshape(1, -1), (shape[0], shape[1])).reshape(-1, 32))
    return _f16_scale_sym(b, w, -16, 15).reshape(shape)


def iq4_nl(x, qw=None, ntry=7):
    """Non-linear 4-bit: each weight is d * K[l] for the 16-entry table K (kvalues_iq4nl). Scale chosen by
    a small search around max/K[0] with a weighted least-squares refit (book's version of the method)."""
    b, shape = _blocks(x, 32)
    w = np.ones_like(b) if qw is None else _weights(b, np.broadcast_to(qw.reshape(1, -1), (shape[0], shape[1])).reshape(-1, 32))
    K = KVALUES_IQ4NL
    idx = np.abs(b).argmax(axis=1); mx = b[np.arange(len(b)), idx]
    best = np.full(len(b), np.inf); out = np.zeros_like(b)
    for t in range(-ntry, ntry + 1):
        d0 = np.where(mx != 0, mx / (K[0] + 2.0 * t), 1.0)
        # nearest table entry for x/d0
        z = b / d0[:, None]
        l = np.abs(z[..., None] - K[None, None, :]).argmin(-1)
        kq = K[l]
        num = (w * b * kq).sum(1); den = (w * kq * kq).sum(1)
        d = _f16(np.where(den > 0, num / np.where(den > 0, den, 1), 0.0))
        y = kq * d[:, None]
        e = (w * (b - y) ** 2).sum(1)
        m = e < best
        best[m] = e[m]; out[m] = y[m]
    return out.reshape(shape)


QUANTISERS = {
    "Q8_0": lambda x, qw=None: q8_0(x)[0],
    "Q6_K": q6_k, "Q5_K": q5_k, "Q5_0": q5_0, "Q4_K": q4_k, "Q4_1": q4_1, "Q4_0": q4_0w, "IQ4_NL": iq4_nl,
    "Q3_K": q3_k, "Q2_K": q2_k,
}


def rel_error(w, wq):
    return float(np.sqrt(((w - wq) ** 2).sum() / (w ** 2).sum()))


def output_error(w, wq, X):
    """Relative error of the layer's output on activations X (tokens x in): ||X Wq^T - X W^T|| / ||X W^T||."""
    y = X @ w.T; yq = X @ wq.T
    return float(np.sqrt(((y - yq) ** 2).sum() / (y ** 2).sum()))


def importance(X):
    """Per-input-column importance from calibration activations: mean of squared activation
    (llama-imatrix's statistic is the sum of squared activations, S-0165; the mean differs by a constant)."""
    return (np.asarray(X, dtype=np.float64) ** 2).mean(axis=0)
