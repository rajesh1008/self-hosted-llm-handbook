"""Serverless (per-token) versus dedicated (per-hour) managed endpoints (Chapter 2).

A serverless endpoint charges per token and costs nothing when idle. A dedicated endpoint
charges per accelerator-hour whether or not it is busy. For a monthly token mix the
serverless bill is linear in volume; the dedicated bill is flat until the reserved
accelerators run out of throughput. The break-even volume is where the two bills meet.

All prices are inputs. The chapter uses dated, sourced observations and says so.
"""
from __future__ import annotations
import math

HOURS_PER_MONTH = 730  # 8,760 / 12


def serverless_month(input_mtok: float, output_mtok: float, p_in: float, p_out: float,
                     cached_mtok: float = 0.0, p_cached: float | None = None) -> float:
    """USD for a month of tokens at per-million prices. Reasoning tokens belong in output_mtok."""
    if cached_mtok > input_mtok:
        raise ValueError("cached tokens cannot exceed input tokens")
    pc = p_in if p_cached is None else p_cached
    return (input_mtok - cached_mtok) * p_in + cached_mtok * pc + output_mtok * p_out


def blended_price(input_mtok: float, output_mtok: float, p_in: float, p_out: float) -> float:
    """USD per million tokens of the workload's own input/output mix."""
    tot = input_mtok + output_mtok
    return (input_mtok * p_in + output_mtok * p_out) / tot


def dedicated_month(gpu_hour_usd: float, gpus: int = 1, hours: float = HOURS_PER_MONTH) -> float:
    return gpu_hour_usd * gpus * hours


def breakeven_mtok_per_hour(gpu_hour_usd: float, blended_usd_per_mtok: float, gpus: int = 1) -> float:
    """Sustained token rate (millions per hour) at which one month of each costs the same."""
    return gpu_hour_usd * gpus / blended_usd_per_mtok


def breakeven_multiple(monthly_serverless_usd: float, gpu_hour_usd: float, gpus: int = 1) -> float:
    """How many times today's volume the workload must grow before dedicated is cheaper."""
    return dedicated_month(gpu_hour_usd, gpus) / monthly_serverless_usd


def required_tokens_per_second(mtok_per_hour: float) -> float:
    return mtok_per_hour * 1e6 / 3600


def dedicated_cost_per_mtok(gpu_hour_usd: float, tokens_per_second: float, utilisation: float) -> float:
    """USD per million tokens actually served on one accelerator at a given utilisation."""
    if not 0 < utilisation <= 1:
        raise ValueError("utilisation must be in (0, 1]")
    return gpu_hour_usd / (tokens_per_second * 3600 * utilisation / 1e6)


def gpus_for_peak(peak_tokens_per_second: float, capacity_tokens_per_second: float,
                  target_utilisation: float = 0.7) -> int:
    """Accelerators needed so the peak runs at no more than the target utilisation."""
    return max(1, math.ceil(peak_tokens_per_second / (capacity_tokens_per_second * target_utilisation)))
