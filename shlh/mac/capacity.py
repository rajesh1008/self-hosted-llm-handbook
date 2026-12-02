"""The Mac capacity calculator (Chapter 9).

Answers three questions for one Apple silicon machine and one model, with the context length and the
number of concurrent sequences always stated (Aldermoor's rule from Chapter 8):

1. Does it fit?   weights + caches <= GPU working-set limit, and the limit itself leaves room for macOS
                  and the user's other applications.
2. How fast can decode be at most?   step time >= bytes read per step / memory bandwidth, where the bytes
                  are the weights the step touches plus every live sequence's cache (Chapter 8).
3. How long is the first token?   prefill time >= FLOPs / compute rate. Apple publishes no compute peak for
                  the M5 generation, so the rate is an *achieved* figure inferred from a measured prompt-
                  processing speed (a lower bound on the peak), never a data-sheet number.

Memory model
  total memory M (GB, decimal, as Apple quotes it)
  GPU working-set limit L = f x M by default; f is not documented by Apple. Community reports put it near
  0.75 (some report about two thirds on small machines). MLX reads the real value as
  device_info()["max_recommended_working_set_size"]; Lab 9.2 measures it. The limit can be raised with
  `sudo sysctl iogpu.wired_limit_mb=<MB>` (MLX documentation); doing so takes memory from macOS and apps.
  The planning check is therefore two-sided:
      fits_gpu   : weights + n x cache(context) + overhead <= L
      fits_system: L_used + os_reserve + apps <= M         (what the rest of the machine still needs)

All functions are plain arithmetic a reader can redo by hand.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math

GB = 1e9

# Bits per weight for the formats used on a Mac. MLX affine quantisation stores a scale and a bias per
# group (default group 64, 4 bits; scale in the input dtype, bias assumed the same: 16 + 16 bits per group).
MAC_FORMATS = {
    "BF16": 16.0,
    "MLX 8-bit (g64)": 8 + 32 / 64,     # 8.5
    "MLX 4-bit (g64)": 4 + 32 / 64,     # 4.5
    "MXFP4 (g32)": 4 + 8 / 32,          # 4.25
}


@dataclass
class Mac:
    product: str
    chip: str
    gpu_cores: int
    memory_gb: tuple            # configurable sizes for this chip in this product
    bandwidth_gbs: float        # Apple's published figure
    source: str = ""


@dataclass
class MacModel:
    """A model as the calculator needs it: parameter counts, how many are read per decode step at batch 1,
    MoE routing (for batch reads), and the attention configuration for the cache (shlh.attn.kv.AttnConfig)."""
    name: str
    total_b: float
    active_b: float
    attn: object                 # AttnConfig
    experts: int = 0
    routed_per_token: int = 0
    bf16_b: float = 0.0          # parameters kept in BF16 whatever the format (for example gpt-oss attention)
    note: str = ""

    def weight_bytes(self, fmt: str) -> float:
        bits = MAC_FORMATS[fmt]
        q = (self.total_b - self.bf16_b) * 1e9 * bits / 8
        return q + self.bf16_b * 1e9 * 2

    def read_bytes(self, fmt: str, batch: int = 1) -> float:
        """Weight bytes one decode step reads at batch B. Dense: all of them. MoE: shared + routed share
        1 - (1 - k/E)^B (uniform routing, Chapter 5), scaled to bytes by the model's mean bits per weight."""
        if self.total_b == self.active_b or not self.experts:
            return self.weight_bytes(fmt)
        f = self.routed_per_token / self.experts
        routed = (self.total_b - self.active_b) / (1 - f)
        shared = self.total_b - routed            # includes any BF16-kept part (attention, router, embeddings)
        params = shared + routed * (1 - (1 - f) ** batch)
        return (params - self.bf16_b) * 1e9 * MAC_FORMATS[fmt] / 8 + self.bf16_b * 1e9 * 2


def gpu_limit_gb(memory_gb: float, fraction: float = 0.75) -> float:
    return memory_gb * fraction


def cache_bytes(model: MacModel, context: int, sequences: int = 1, bpe: int = 2) -> float:
    return sequences * model.attn.bytes_per_sequence(context, bpe)


@dataclass
class Fit:
    weights_gb: float
    cache_gb: float
    overhead_gb: float
    need_gb: float
    limit_gb: float
    spare_gb: float
    system_left_gb: float
    fits_gpu: bool
    fits_system: bool

    @property
    def verdict(self):
        if self.fits_gpu and self.fits_system:
            return "fits"
        if self.fits_gpu:
            return "fits GPU limit, starves macOS"
        return "does not fit"


def fit(model: MacModel, fmt: str, memory_gb: float, context: int, sequences: int = 1, *,
        fraction: float = 0.75, limit_gb: float | None = None, overhead_gb: float = 1.0,
        os_reserve_gb: float = 6.0, apps_gb: float = 6.0, bpe: int = 2) -> Fit:
    """Planning fit. overhead_gb covers activations and engine buffers at modest batch (an assumption that
    Lab 9.2 replaces with a measured peak). os_reserve_gb and apps_gb are the case's planning reserves for
    macOS and a developer's editor, browser and containers; the system check uses the GPU memory actually
    needed, because the working-set limit is a ceiling, not an allocation."""
    L = limit_gb if limit_gb is not None else gpu_limit_gb(memory_gb, fraction)
    w = model.weight_bytes(fmt) / GB
    c = cache_bytes(model, context, sequences, bpe) / GB
    need = w + c + overhead_gb
    left = memory_gb - need - os_reserve_gb - apps_gb
    return Fit(w, c, overhead_gb, need, L, L - need, left, need <= L, left >= 0)


def max_context(model: MacModel, fmt: str, memory_gb: float, sequences: int = 1, **kw) -> int:
    """Largest context (tokens, step 256) at which `sequences` sequences fit both checks; 0 if none."""
    lo, hi = 0, 4_194_304
    if not fit(model, fmt, memory_gb, 256, sequences, **kw).verdict == "fits":
        return 0
    lo = 256
    while hi - lo > 256:
        mid = (lo + hi) // 2 // 256 * 256
        if fit(model, fmt, memory_gb, mid, sequences, **kw).verdict == "fits":
            lo = mid
        else:
            hi = mid
    return lo


def max_sequences(model: MacModel, fmt: str, memory_gb: float, context: int, **kw) -> int:
    n = 0
    while fit(model, fmt, memory_gb, context, n + 1, **kw).verdict == "fits":
        n += 1
        if n > 10_000:
            break
    return n


def decode_ceiling(model: MacModel, fmt: str, bandwidth_gbs: float, context: int, sequences: int = 1,
                   efficiency: float = 1.0, bpe: int = 2):
    """(per-sequence tok/s, aggregate tok/s, step ms) at most, from bytes read per step / bandwidth."""
    bytes_step = model.read_bytes(fmt, sequences) + cache_bytes(model, context, sequences, bpe)
    step = bytes_step / (bandwidth_gbs * GB * efficiency)
    return 1 / step, sequences / step, step * 1e3


def achieved_bandwidth(tokens_per_s: float, bytes_per_step: float):
    """Bandwidth a measured decode speed implies (lower bound on what the step actually moved)."""
    return tokens_per_s * bytes_per_step / GB


def achieved_compute(prompt_tokens_per_s: float, params: float):
    """FLOP/s a measured prompt-processing speed implies, counting 2 FLOPs per parameter per token
    (attention over a short prompt is small and ignored, so this is a lower bound on achieved compute)."""
    return 2 * params * prompt_tokens_per_s


def prefill_seconds(active_params: float, tokens: int, flops_rate: float, attn_flops: float = 0.0):
    return (2 * active_params * tokens + attn_flops) / flops_rate


def energy_per_token_j(power_w: float, tokens_per_s: float):
    return power_w / tokens_per_s


def decode_traffic_growing(weight_bytes, bytes_per_token, context, steps):
    """Logical bytes for dense full-cache, one sequence and one token per step.
    Not hardware counters. Context is the retained length before step one.
    """
    if any(type(x) is not int or x < 0 for x in (context,steps)) or min(weight_bytes,bytes_per_token)<0:
        raise ValueError('invalid traffic model inputs')
    return steps*(weight_bytes+bytes_per_token*context)+bytes_per_token*steps*(steps-1)//2


def reserve_context(prompt_tokens, output_tokens, model_limit):
    if any(type(x) is not int or x<0 for x in (prompt_tokens,output_tokens,model_limit)) or output_tokens==0:
        raise ValueError('invalid context reservation')
    total=prompt_tokens+output_tokens
    if total>model_limit:raise ValueError('request exceeds context limit')
    return total
