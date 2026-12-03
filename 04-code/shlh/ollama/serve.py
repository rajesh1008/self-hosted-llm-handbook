"""Arithmetic for running models under Ollama on one machine (Chapter 11).

1. Timings from a response.  /api/generate and /api/chat report total_duration, load_duration,
   prompt_eval_duration and eval_duration in nanoseconds, with prompt_eval_count (input tokens) and eval_count
   (output tokens) (S-0146). prompt_eval_duration counts *uncached* prompt tokens only, so a prompt rate
   computed as prompt_eval_count / prompt_eval_duration is wrong whenever part of the prompt came from cache.

2. Memory.  The FAQ (S-0135, re-read S-0147): "Parallel request processing for a given model results in
   increasing the context size by the number of parallel requests". So the cache a loaded model reserves is
   planned as  num_parallel x num_ctx tokens of cache  (the FAQ's own example: 2K x 4 = 8K).
   Default num_ctx is read three ways from Ollama's pages (Section 11.1): 2048 (Modelfile reference), 4096 (FAQ)
   and a memory tier rule (context-length page: <24 GiB 4k, 24-48 GiB 32k, >=48 GiB 256k). The tier rule
   speaks of VRAM; on a Mac it is not stated whether that means total memory or the GPU working-set limit.

3. Keep-alive.  A model unloads after keep_alive of idleness (default 5 minutes, S-0147). With requests
   arriving as a Poisson process of rate lam, an idle gap exceeds k with probability exp(-lam k), so the
   expected reloads per hour are lam x exp(-lam k) and the model is resident for a share
   1 - exp(-lam k) of idle time beyond the requests themselves (derivation in Section 11.6).
"""
from __future__ import annotations
import math
from dataclasses import dataclass

NS = 1e9
GiB = 2 ** 30


@dataclass
class Timing:
    load_s: float
    prompt_s: float
    decode_s: float
    total_s: float
    prompt_tokens: int
    output_tokens: int
    cached_tokens: int | None = None

    @property
    def ttft_s(self):
        """Proxy only: load + reported prompt evaluation. This is not measured time to first token.
        Queues, templates, first decode step, transport and overlap may change the client measurement."""
        return self.load_s + self.prompt_s

    @property
    def decode_tok_s(self):
        return self.output_tokens / self.decode_s if self.decode_s else float("nan")

    def prompt_tok_s(self, cached_tokens: int = 0):
        """Illustrative rate using an explicitly supplied cache count (default 0 for legacy fixture)."""
        if type(cached_tokens) is not int or not 0 <= cached_tokens <= self.prompt_tokens:
            raise ValueError("invalid cache count")
        n = self.prompt_tokens - cached_tokens
        return n / self.prompt_s if self.prompt_s else float("nan")

    def qualified_prompt_tok_s(self):
        """Missing cache count or no uncached work is unknown, not a throughput claim."""
        if self.cached_tokens is None or self.prompt_tokens == self.cached_tokens or not self.prompt_s:
            return None
        return self.prompt_tok_s(self.cached_tokens)

    @property
    def other_s(self):
        """total minus the three named parts: template rendering, tokenisation, sampling overheads, queueing."""
        return self.total_s - self.load_s - self.prompt_s - self.decode_s


def timing(resp: dict) -> Timing:
    keys = ("load_duration", "prompt_eval_duration", "eval_duration", "total_duration", "prompt_eval_count", "eval_count")
    if any(type(resp.get(k)) is not int or resp[k] < 0 for k in keys):
        raise ValueError("missing or invalid timing/count evidence")
    cached = resp.get("prompt_eval_cached_count")
    if cached is not None and (type(cached) is not int or not 0 <= cached <= resp["prompt_eval_count"]):
        raise ValueError("invalid cache count")
    g = lambda k: resp[k] / NS
    return Timing(g("load_duration"), g("prompt_eval_duration"), g("eval_duration"), g("total_duration"),
                  resp["prompt_eval_count"], resp["eval_count"], cached)


def default_ctx(rule: str, memory_gib: float | None = None) -> int:
    """The default context length under each of the three readings of Ollama's documentation."""
    if rule == "modelfile":
        return 2048
    if rule == "faq":
        return 4096
    if rule == "tier":
        if memory_gib is None or not math.isfinite(memory_gib) or memory_gib < 0: raise ValueError("invalid memory")
        if memory_gib < 24:
            return 4096
        if memory_gib < 48:
            return 32768
        return 262144
    raise ValueError(rule)


def reserved_cache_bytes(attn, num_ctx: int, num_parallel: int, bpe: int = 2) -> float:
    """Cache reserved for one loaded model: the FAQ's rule, context multiplied by parallel requests. For a
    model with sliding-window layers the sliding part is per sequence, so it is charged per parallel slot."""
    if any(type(v) is not int or v <= 0 for v in (num_ctx, num_parallel, bpe)):
        raise ValueError("invalid cache dimensions")
    return num_parallel * attn.bytes_per_sequence(num_ctx, bpe)


def resident_need_gb(weights_gb: float, attn, num_ctx: int, num_parallel: int, overhead_gb: float = 1.0,
                     bpe: int = 2) -> float:
    return weights_gb + reserved_cache_bytes(attn, num_ctx, num_parallel, bpe) / 1e9 + overhead_gb


def reloads_per_hour(requests_per_hour: float, keep_alive_min: float) -> float:
    if not all(math.isfinite(v) and v >= 0 for v in (requests_per_hour, keep_alive_min)):
        raise ValueError("Poisson approximation requires non-negative finite rate and duration")
    lam = requests_per_hour / 60.0           # per minute
    return requests_per_hour * math.exp(-lam * keep_alive_min)


def resident_share(requests_per_hour: float, keep_alive_min: float) -> float:
    """Share of wall-clock time the model stays loaded. Each gap g contributes min(g, k) of residence; with
    exponential gaps of mean 1/lam, E[min(g, k)] = (1 - e^{-lam k}) / lam, and gaps fill the hour, so the share
    is 1 - e^{-lam k} (request service time ignored)."""
    if not all(math.isfinite(v) and v >= 0 for v in (requests_per_hour, keep_alive_min)):
        raise ValueError("Poisson approximation requires non-negative finite rate and duration")
    lam = requests_per_hour / 60.0
    return 1 - math.exp(-lam * keep_alive_min)


def load_seconds(weights_gb: float, read_gb_s: float, fixed_s: float = 0.0) -> float:
    """Lower bound for a cold load: bytes from storage at the drive's read rate, plus any fixed start-up."""
    return weights_gb / read_gb_s + fixed_s


def aggregate_decode(model, fmt: str, bandwidth_gbs: float, context: int, parallel: int, share: float = 1.0):
    """Per-request and aggregate decode ceilings with `parallel` sequences in one batch (Chapter 9 calculator),
    scaled by a planning share of the bandwidth."""
    from shlh.mac.capacity import decode_ceiling
    per, agg, step = decode_ceiling(model, fmt, bandwidth_gbs * share, context, parallel)
    return per, agg, step
