"""The open-weight model tracker (Chapter 5).

A tracker entry records what a firm needs to know about one open-weight model before it spends any
evaluation effort on it: who publishes it and from where, the licence (examined in Chapter 6), the
architecture (dense or Mixture-of-Experts, total and active parameters), context length, modalities,
reasoning controls, release date, weight formats, and the source and date for every field.

Everything a tracker computes is arithmetic a reader can redo by hand:

* weight bytes     = parameters x bits per weight / 8
* bits per weight  = element bits + scale bits / block size   (MXFP4: 4 + 8/32 = 4.25)
* GPUs for weights = ceil(weight bytes / (GPU memory x usable share))
* MoE decode reads = shared + routed x (1 - (1 - k/E) ** B) parameters per step at batch B,
  under uniform, independent routing (an assumption; real routers are skewed)

Unknown fields stay None. A tracker that guesses a missing field is worse than one that says it does
not know, because the guess is copied into decisions.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import math

GB = 1e9

# Weight formats: (element bits, scale bits, block size). Effective bits = element + scale / block.
FORMATS = {
    "BF16": (16, 0, 1),
    "FP8": (8, 0, 1),          # per-tensor or per-channel scales: negligible overhead
    "MXFP8": (8, 8, 32),       # OCP MX: E8M0 scale shared by 32 elements
    "MXFP4": (4, 8, 32),       # OCP MX: E2M1 elements, E8M0 scale per 32
    "NVFP4": (4, 8, 16),       # E2M1 elements, FP8 scale per 16 (plus one FP32 per tensor, ignored)
}


def bits_per_weight(fmt: str) -> float:
    e, s, k = FORMATS[fmt]
    return e + s / k


def weight_bytes(params: float, fmt: str) -> float:
    """Bytes to hold `params` weights in format `fmt` (embeddings and all, no runtime overhead)."""
    return params * bits_per_weight(fmt) / 8


def gpus_for_weights(params: float, fmt: str, gpu_gb: float, usable: float = 0.9) -> int:
    """Smallest number of devices whose usable memory holds the weights alone (a lower bound)."""
    return math.ceil(weight_bytes(params, fmt) / (gpu_gb * GB * usable))


def headroom_gb(params: float, fmt: str, capacity_gb: float, usable: float = 0.9) -> float:
    """Memory left for KV cache and activations after the weights, in GB (negative: does not fit)."""
    return capacity_gb * usable - weight_bytes(params, fmt) / GB


def moe_split(total: float, active: float, experts: int, routed_per_token: int):
    """Split total parameters into always-read (shared) S and routed R from total, active, E and k.

    total = S + R and active = S + R k / E, so R = (total - active) / (1 - k / E) and S = total - R.
    Shared experts and all non-expert weights (attention, embeddings, norms) land in S.
    """
    if (type(experts) is not int or type(routed_per_token) is not int
            or not 0 < routed_per_token < experts or not math.isfinite(total)
            or not math.isfinite(active) or not 0 < active <= total):
        raise ValueError("invalid or degenerate expert counts")
    f = routed_per_token / experts
    routed = (total - active) / (1 - f)
    shared = total - routed
    if shared < -1e-12 * total:
        raise ValueError("parameter counts incompatible with equal-sized expert model")
    return max(0.0, shared), routed


def moe_params_read(total: float, active: float, experts: int, routed_per_token: int, batch: int) -> float:
    """Expected distinct parameters read in one decode step for a batch of B sequences.

    Each layer's router picks k of E experts per token. Under uniform, independent routing the chance
    that a given expert is untouched by all B tokens is (1 - k/E) ** B, so the expected share of routed
    weights read is 1 - (1 - k/E) ** B. At B = 1 this is k/E (the active count); as B grows it tends to 1.
    """
    if type(batch) is not int or batch <= 0:
        raise ValueError("positive integer batch required")
    s, r = moe_split(total, active, experts, routed_per_token)
    return s + r * (1 - (1 - routed_per_token / experts) ** batch)


def decode_ceiling_tps(params_read: float, fmt: str, bandwidth_tbs: float, batch: int) -> float:
    """Upper bound on output tokens per second when each step must read `params_read` weights once.

    Chapter 1's bound: step time >= bytes read / memory bandwidth; tokens per second = batch / step time.
    KV-cache reads, activations and kernel efficiency are ignored, so real numbers are lower.
    """
    step = params_read * bits_per_weight(fmt) / 8 / (bandwidth_tbs * 1e12)
    return batch / step


def kv_bytes_per_token(layers_full_attn: int, kv_heads: int, head_dim: int, bytes_per_value: float = 2.0) -> float:
    """K and V for every full-attention layer: 2 x layers x heads x dim x bytes."""
    return 2 * layers_full_attn * kv_heads * head_dim * bytes_per_value


@dataclass
class Entry:
    key: str
    family: str
    publisher: str
    origin: str                      # ISO country of the publisher's headquarters
    licence: str                     # name as the publisher gives it; "not stated" if absent
    licence_class: str               # osi | open-weight-custom | restricted | unknown (Chapter 6 refines)
    arch: str                        # dense | moe | hybrid-moe | unknown
    total_b: float | None            # billions of parameters
    active_b: float | None
    experts: int | None = None
    routed_per_token: int | None = None
    context: int | None = None       # tokens, native
    modalities: str = "unknown"      # inputs, e.g. "text+image"
    reasoning: str = "unknown"       # none | toggle | effort levels | unknown
    released: str = "unknown"        # ISO date or "by YYYY-MM-DD"
    native_format: str = "unknown"   # format the publisher ships
    kv_bytes_token: float | None = None
    serving: str = "unknown"         # engines the publisher names
    sources: str = ""                # source-register IDs
    notes: str = ""

    def fields_known(self) -> float:
        keys = ["licence", "arch", "total_b", "active_b", "context", "modalities", "reasoning", "released", "native_format"]
        vals = [getattr(self, k) for k in keys]
        ok = [v not in (None, "unknown", "not stated") for v in vals]
        return sum(ok) / len(ok)

    def as_row(self) -> dict:
        d = asdict(self)
        d["known_share"] = round(self.fields_known(), 2)
        return d


@dataclass
class OriginPolicy:
    """What an organisation says about where a model may come from. Each item is a gate input."""
    name: str
    banned_publishers: set = field(default_factory=set)   # e.g. a procurement order naming a developer
    banned_origins: set = field(default_factory=set)
    licence_classes_ok: set = field(default_factory=lambda: {"osi", "open-weight-custom"})
    basis: str = ""


def origin_gates(e: Entry, p: OriginPolicy) -> dict:
    """Separate the questions an origin policy bundles. Returns gate -> (value, reason).

    origin:      a stated rule about the publisher or its country (a gate; pass or fail).
    licence:     the licence class must be acceptable; unknown until Chapter 6's review.
    runtime:     whether the weights can send data anywhere is a property of the runtime and network,
                 not of the publisher (Chapter 4's egress proof); always "test", never inferred from origin.
    behaviour:   embedded behaviour (refusals, slants, triggers) is tested on the golden set; "test".
    continuity:  whether the publisher keeps releasing; priced as exit time (Chapter 4), not gated here.
    """
    out = {}
    if e.publisher in p.banned_publishers:
        out["origin"] = ("fail", f"publisher {e.publisher} named in {p.basis or 'policy'}")
    elif e.origin in p.banned_origins:
        out["origin"] = ("fail", f"origin {e.origin} excluded by {p.basis or 'policy'}")
    else:
        out["origin"] = ("pass", "no stated rule excludes it")
    if e.licence_class == "unknown":
        out["licence"] = ("unknown", "licence not identified in the opened source; Chapter 6")
    elif e.licence_class in p.licence_classes_ok:
        out["licence"] = ("pass" if e.licence_class == "osi" else "unknown",
                          "OSI licence" if e.licence_class == "osi" else "custom terms need review (Chapter 6)")
    else:
        out["licence"] = ("fail", f"licence class {e.licence_class} not accepted")
    out["runtime"] = ("test", "egress proof on the deployed runtime (Lab 4.2B)")
    out["behaviour"] = ("test", "golden set and red-team set (Chapters 29, 92)")
    out["continuity"] = ("price", "exit time if the publisher stops releasing (Chapter 4)")
    return out


def implied_frontier_rate(gap_points: float, gap_months: float) -> float:
    """ECI points the frontier gains per month, implied by a gap stated both in points and in months."""
    return gap_points / gap_months


def expected_distinct_experts(inclusion_probabilities, batch):
    """Equal-sized experts, independent token draws; dependence within each top-k is allowed."""
    p = list(inclusion_probabilities)
    if not p or type(batch) is not int or batch <= 0 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in p):
        raise ValueError("invalid routing probabilities or batch")
    if not math.isclose(sum(p), round(sum(p)), abs_tol=1e-9):
        raise ValueError("top-k inclusion probabilities must sum to an integer")
    return sum(1 - (1-x)**batch for x in p)


def observed_distinct_experts(routes, experts, k):
    """Exact union count for supplied synthetic or captured top-k routes; not memory bytes."""
    if type(experts) is not int or type(k) is not int or not 0 < k <= experts:
        raise ValueError("invalid top-k")
    seen = set()
    for route in routes:
        row = list(route)
        if len(row) != k or len(set(row)) != k or any(type(x) is not int or not 0 <= x < experts for x in row):
            raise ValueError("invalid route")
        seen.update(row)
    return len(seen)


def mixed_weight_bytes(low_params, low_format, high_params, high_format):
    """Payload estimate from explicit disjoint tensor inventories, excluding runtime overhead."""
    if any(not math.isfinite(n) or n < 0 for n in (low_params, high_params)):
        raise ValueError("invalid stored parameter count")
    return weight_bytes(low_params, low_format) + weight_bytes(high_params, high_format)
