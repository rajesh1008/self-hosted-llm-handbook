"""Two Macs, one model: communication arithmetic for MLX distributed inference (Chapter 13).

Tensor parallelism over p machines splits each layer's matrices; a Megatron-style layer needs two all-reduces of
the hidden vector per layer per token in decode (after attention and after the MLP). A ring all-reduce moves
2 (p - 1) / p of the message over each link and takes 2 (p - 1) latency steps. Pipeline parallelism sends the
hidden vector once per stage boundary per token. Weights per machine fall by p either way.

All link figures are parameters: Apple lists Thunderbolt 5 at up to 120 Gb/s (S-0189); achieved bandwidth and
latency of RDMA over Thunderbolt (JACCL) or TCP (ring backend) are not published in sources read for this book
and must be measured (Lab 13.2 part D).
"""
from __future__ import annotations
from math import isfinite


def _validate(hidden, p, act_bytes, link_gbps, latency_us):
    if any(type(x) is not int or x <= 0 for x in (hidden, p, act_bytes)) or not isfinite(link_gbps) or link_gbps <= 0 or not isfinite(latency_us) or latency_us < 0:
        raise ValueError("invalid communication inputs")


def tp_comm_per_token(hidden, layers, p, act_bytes=2, link_gbps=80.0, latency_us=10.0):
    _validate(hidden, p, act_bytes, link_gbps, latency_us)
    if type(layers) is not int or layers <= 0: raise ValueError("invalid layer count")
    msg = hidden * act_bytes
    per_allreduce_bytes = 2 * (p - 1) / p * msg
    n_allreduce = 2 * layers if p > 1 else 0
    bw = link_gbps * 1e9 / 8
    t_bw = n_allreduce * per_allreduce_bytes / bw
    t_lat = n_allreduce * 2 * (p - 1) * latency_us * 1e-6
    return {"allreduces": n_allreduce, "bytes": n_allreduce * per_allreduce_bytes, "t_bandwidth_s": t_bw,
            "t_latency_s": t_lat, "t_total_s": t_bw + t_lat}


def pp_comm_per_token(hidden, p, act_bytes=2, link_gbps=80.0, latency_us=10.0):
    _validate(hidden, p, act_bytes, link_gbps, latency_us)
    msg = hidden * act_bytes
    bw = link_gbps * 1e9 / 8
    t = (p - 1) * (msg / bw + latency_us * 1e-6)
    return {"messages": p - 1, "bytes": (p - 1) * msg, "t_total_s": t}


def decode_time(weight_bytes, bandwidth_gbs, p=1, comm_s=0.0, fixed_s=0.0):
    """Step time lower bound: each machine reads its 1/p share of the weights, plus communication, plus a fixed
    per-step cost (Chapter 9's proposal)."""
    if type(p) is not int or p <= 0 or any(not isfinite(x) or x < 0 for x in (weight_bytes, comm_s, fixed_s)) or not isfinite(bandwidth_gbs) or bandwidth_gbs <= 0:
        raise ValueError("invalid decode budget")
    return weight_bytes / p / (bandwidth_gbs * 1e9) + comm_s + fixed_s


def tp_break_even_latency_us(weight_bytes, bandwidth_gbs, hidden, layers, p, act_bytes=2, link_gbps=80.0):
    """Largest ring step latency before ideal sharding loses to one device; None if not possible."""
    comm = tp_comm_per_token(hidden, layers, p, act_bytes, link_gbps, 0)
    saved = decode_time(weight_bytes, bandwidth_gbs) - decode_time(weight_bytes, bandwidth_gbs, p)
    remaining = saved - comm["t_bandwidth_s"]
    steps = comm["allreduces"] * 2 * (p - 1)
    return remaining / steps * 1e6 if steps and remaining > 0 else None
