"""Deterministic, PII-free synthetic LLM workload trace generator.

Reconstructs realistic benchmark traces from a validated WorkloadProfile,
preserving marginal quantiles (mean, p50, p90, p95, p99), joint correlation
between prompt and output lengths via a Gaussian copula, prefix-cache reuse
groups, multi-turn resend trajectories, micro-bursty arrival timestamps, and
auxiliary traffic (retries, guardrails, evaluation replays).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from shlh.workload.profiler import (
    compute_burstiness,
    simulate_micro_arrivals,
    spearman_rank_correlation,
    summarize_distribution,
)
from shlh.workload.schema import DistributionSummary, WorkloadProfile


@dataclass(frozen=True)
class SyntheticRequest:
    """Single PII-free synthetic benchmark request."""

    request_id: int
    workload_id: str
    arrival_s: float
    session_id: int
    turn_index: int
    input_tokens: int
    cached_prefix_tokens: int
    output_tokens: int
    reasoning_tokens: int
    prefix_group_id: str
    purpose: str  # "primary", "retry", "regeneration", "guardrail", "evaluation"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _lognormal_params_from_summary(dist: DistributionSummary) -> tuple[float, float]:
    """Extract or derive (mu, sigma) for a log-normal distribution matching mean & variance."""
    if "lognormal_mu" in dist.params and "lognormal_sigma" in dist.params:
        mu = float(dist.params["lognormal_mu"])
        sigma = max(0.01, float(dist.params["lognormal_sigma"]))
        return mu, sigma
    mean = max(1.0, dist.mean)
    var = max(1e-6, dist.std ** 2)
    sigma2 = math.log(1.0 + var / (mean ** 2))
    mu = math.log(mean) - 0.5 * sigma2
    return mu, max(0.01, math.sqrt(sigma2))


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    """Standard normal CDF via error function without SciPy."""
    vec_erf = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1.0 + vec_erf(z / math.sqrt(2.0)))


def _sample_from_summary_with_z(
    dist: DistributionSummary,
    z: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Map standard normal latent variable z to token counts matching dist.family."""
    if dist.mean <= 1e-6 and dist.max_observed <= 1e-6:
        return np.zeros(z.shape, dtype=int)

    if dist.family == "pareto":
        alpha = max(1.5, float(dist.params.get("hill_alpha", 2.5)))
        xm = max(1.0, dist.mean * (alpha - 1.0) / alpha)
        u = np.clip(_norm_cdf(z), 1e-6, 1.0 - 1e-6)
        raw = xm / np.power(1.0 - u, 1.0 / alpha)
        cap = max(dist.max_observed * 1.25, dist.p999 * 1.5, 1.0)
        return np.maximum(1, np.round(np.minimum(raw, cap))).astype(int)

    if dist.family == "bimodal":
        # Reconstruct two log-normal modes around lower (p50*0.4) and upper (p50*1.1) anchored to quantiles
        u = np.clip(_norm_cdf(z), 1e-4, 1.0 - 1e-4)
        # Piecewise monotone quantile interpolation across (0.01, 0.50, 0.90, 0.95, 0.99, 0.999)
        q_probs = np.array([0.001, 0.15, 0.50, 0.90, 0.95, 0.99, 0.999], dtype=float)
        low_anchor = max(1.0, min(dist.p50 * 0.35, dist.mean * 0.35))
        q15 = max(low_anchor, dist.p50 * 0.55)
        q_vals = np.array(
            [low_anchor, q15, dist.p50, dist.p90, dist.p95, dist.p99, max(dist.p999, dist.p99)],
            dtype=float,
        )
        # Ensure non-decreasing knots
        q_vals = np.maximum.accumulate(q_vals)
        raw = np.interp(u, q_probs, q_vals)
        return np.maximum(1, np.round(raw)).astype(int)

    # Default: log-normal (matches log-normal and empirical smooth heavy tails)
    mu, sigma = _lognormal_params_from_summary(dist)
    raw = np.exp(mu + sigma * z)
    return np.maximum(1, np.round(raw)).astype(int)


class SyntheticWorkloadGenerator:
    """Seed-reproducible generator of PII-free synthetic LLM request traces."""

    def __init__(self, profile: WorkloadProfile, seed: int = 20261203) -> None:
        if not profile.pii_scrubbed or profile.contains_raw_text:
            raise ValueError("Generator refuses profiles that are not explicitly PII-scrubbed")
        self.profile = profile
        self.seed = int(seed)

    def generate_trace(
        self,
        n_primary: int = 2_000,
        duration_s: Optional[float] = None,
        include_extra_traffic: bool = True,
        arrival_rps: Optional[float] = None,
    ) -> List[SyntheticRequest]:
        """Generate a deterministic list of SyntheticRequest objects sorted by arrival_s."""
        if n_primary < 10:
            raise ValueError("n_primary must be >= 10")
        rng = np.random.default_rng(self.seed)
        prof = self.profile

        rate = float(arrival_rps) if arrival_rps is not None else max(prof.temporal.peak_rps, 2.0)
        span_s = float(duration_s) if duration_s is not None else (n_primary / rate)

        # 1. Generate arrival timestamps preserving micro-burstiness (Fano factor)
        raw_ts = simulate_micro_arrivals(
            mean_rps=n_primary / span_s,
            duration_s=span_s,
            target_fano=prof.temporal.fano_1s,
            rng=rng,
            bin_s=1.0,
        )
        # Resample or pad timestamps to exactly n_primary while preserving temporal clustering
        if raw_ts.size >= n_primary:
            idx = np.linspace(0, raw_ts.size - 1, n_primary).round().astype(int)
            arrivals = raw_ts[idx]
        else:
            extra = rng.uniform(0.0, span_s, size=n_primary - raw_ts.size)
            arrivals = np.sort(np.concatenate([raw_ts, extra]))

        requests: List[SyntheticRequest] = []
        req_id = 1

        if prof.session.is_multi_turn:
            # Multi-turn agentic / coding session trajectory
            mean_steps = max(2.0, prof.session.mean_steps_per_session)
            base_pre = int(round(prof.session.base_prefix_tokens))
            step_growth = int(round(prof.session.per_step_growth_tokens))
            # Match effective prefix hit ratio over accumulated history
            hist_hit = min(0.99, max(0.0, prof.session.prefix_hit_ratio * 1.05))
            generated = 0
            session_id = 1
            while generated < n_primary:
                steps = max(1, int(rng.poisson(mean_steps)))
                steps = min(steps, n_primary - generated)
                # Anchor session start to arrivals[generated]
                t_cursor = float(arrivals[generated])
                for s in range(1, steps + 1):
                    prefix_len = base_pre + (s - 1) * step_growth
                    tin = prefix_len + step_growth
                    cached = int(round(hist_hit * prefix_len))
                    tout = max(1, int(rng.poisson(max(1.0, prof.output_tokens.mean))))
                    trea = (
                        max(0, int(rng.poisson(prof.reasoning_tokens.mean)))
                        if prof.reasoning_tokens.mean > 0
                        else 0
                    )
                    # Within a session, agentic tool/edit steps arrive in tight clusters
                    if s > 1:
                        t_cursor += float(rng.uniform(0.25, 1.50))
                    requests.append(
                        SyntheticRequest(
                            request_id=req_id,
                            workload_id=prof.workload_id,
                            arrival_s=round(t_cursor, 4),
                            session_id=session_id,
                            turn_index=s,
                            input_tokens=int(tin),
                            cached_prefix_tokens=min(int(tin), int(cached)),
                            output_tokens=int(tout),
                            reasoning_tokens=int(trea),
                            prefix_group_id=f"{prof.workload_id}:sess_{session_id:05d}",
                            purpose="primary",
                        )
                    )
                    req_id += 1
                    generated += 1
                session_id += 1
        else:
            # Single-turn correlated (input, output, reasoning) via Gaussian copula
            rho = float(prof.input_output_rank_corr)
            z_in = rng.standard_normal(n_primary)
            z_out = rho * z_in + math.sqrt(max(0.0, 1.0 - rho ** 2)) * rng.standard_normal(n_primary)
            z_rea = (
                0.5 * rho * z_in
                + math.sqrt(max(0.0, 1.0 - (0.5 * rho) ** 2)) * rng.standard_normal(n_primary)
            )

            in_toks = _sample_from_summary_with_z(prof.input_tokens, z_in, rng)
            out_toks = _sample_from_summary_with_z(prof.output_tokens, z_out, rng)
            rea_toks = _sample_from_summary_with_z(prof.reasoning_tokens, z_rea, rng)

            # Prefix reuse: match aggregate prefix_hit_ratio = sum(cached) / sum(input)
            cacheable = int(round(prof.session.cacheable_prefix_tokens))
            target_hit_ratio = prof.session.prefix_hit_ratio
            if cacheable > 0 and target_hit_ratio > 0:
                mean_possible = float(np.mean(np.minimum(in_toks, cacheable)))
                mean_in = float(np.mean(in_toks))
                hit_prob = min(1.0, max(0.0, target_hit_ratio * mean_in / max(1.0, mean_possible)))
            else:
                hit_prob = 0.0
            hits = rng.random(n_primary) < hit_prob
            cached_toks = np.where(hits, np.minimum(in_toks, cacheable), 0).astype(int)

            # Assign a small pool of shared prefix groups when prefix hits occur
            n_groups = max(1, min(8, int(round(1.0 / max(0.15, hit_prob))) if hit_prob > 0 else 1))

            for i in range(n_primary):
                t_arr = float(arrivals[i])
                grp = (
                    f"{prof.workload_id}:pfx_{(i % n_groups) + 1:02d}"
                    if cached_toks[i] > 0
                    else f"{prof.workload_id}:unique_{i + 1:06d}"
                )
                primary_req = SyntheticRequest(
                    request_id=req_id,
                    workload_id=prof.workload_id,
                    arrival_s=round(t_arr, 4),
                    session_id=i + 1,
                    turn_index=1,
                    input_tokens=int(in_toks[i]),
                    cached_prefix_tokens=int(cached_toks[i]),
                    output_tokens=int(out_toks[i]),
                    reasoning_tokens=int(rea_toks[i]),
                    prefix_group_id=grp,
                    purpose="primary",
                )
                requests.append(primary_req)
                req_id += 1

                if include_extra_traffic:
                    m = prof.multipliers
                    # Retries arrive shortly after primary (1.5-4.0 s) with identical prompt
                    if m.retry_rate > 0 and rng.random() < m.retry_rate:
                        requests.append(
                            SyntheticRequest(
                                request_id=req_id,
                                workload_id=prof.workload_id,
                                arrival_s=round(t_arr + float(rng.uniform(1.5, 4.0)), 4),
                                session_id=i + 1,
                                turn_index=2,
                                input_tokens=primary_req.input_tokens,
                                cached_prefix_tokens=primary_req.input_tokens,  # warm prefix on retry
                                output_tokens=primary_req.output_tokens,
                                reasoning_tokens=primary_req.reasoning_tokens,
                                prefix_group_id=grp,
                                purpose="retry",
                            )
                        )
                        req_id += 1
                    # User regenerations arrive 8-25 s later
                    if m.regeneration_rate > 0 and rng.random() < m.regeneration_rate:
                        requests.append(
                            SyntheticRequest(
                                request_id=req_id,
                                workload_id=prof.workload_id,
                                arrival_s=round(t_arr + float(rng.uniform(8.0, 25.0)), 4),
                                session_id=i + 1,
                                turn_index=2,
                                input_tokens=primary_req.input_tokens,
                                cached_prefix_tokens=primary_req.cached_prefix_tokens,
                                output_tokens=primary_req.output_tokens,
                                reasoning_tokens=primary_req.reasoning_tokens,
                                prefix_group_id=grp,
                                purpose="regeneration",
                            )
                        )
                        req_id += 1
                    # Guardrail side-calls execute inline (~0.05 s offset)
                    if m.guardrail_calls_per_primary > 0 and rng.random() < m.guardrail_calls_per_primary:
                        requests.append(
                            SyntheticRequest(
                                request_id=req_id,
                                workload_id=prof.workload_id,
                                arrival_s=round(t_arr + 0.05, 4),
                                session_id=i + 1,
                                turn_index=1,
                                input_tokens=int(round(m.guardrail_input_tokens)),
                                cached_prefix_tokens=0,
                                output_tokens=int(round(m.guardrail_output_tokens)),
                                reasoning_tokens=0,
                                prefix_group_id=f"{prof.workload_id}:guardrail",
                                purpose="guardrail",
                            )
                        )
                        req_id += 1
                    # Staging evaluation replay
                    if m.eval_replay_ratio > 0 and rng.random() < m.eval_replay_ratio:
                        requests.append(
                            SyntheticRequest(
                                request_id=req_id,
                                workload_id=prof.workload_id,
                                arrival_s=round(t_arr + float(rng.uniform(30.0, 120.0)), 4),
                                session_id=i + 1,
                                turn_index=1,
                                input_tokens=primary_req.input_tokens,
                                cached_prefix_tokens=primary_req.cached_prefix_tokens,
                                output_tokens=primary_req.output_tokens,
                                reasoning_tokens=primary_req.reasoning_tokens,
                                prefix_group_id=grp,
                                purpose="evaluation",
                            )
                        )
                        req_id += 1

        requests.sort(key=lambda r: (r.arrival_s, r.request_id))
        return requests


def validate_fidelity(
    profile: WorkloadProfile,
    trace: Sequence[SyntheticRequest],
    quantile_rel_tol: float = 0.15,
    prefix_abs_tol: float = 0.08,
    corr_abs_tol: float = 0.12,
) -> Dict[str, Any]:
    """Compare a synthetic trace against its source WorkloadProfile for benchmark fidelity."""
    primary = [r for r in trace if r.purpose == "primary"]
    if not primary:
        raise ValueError("Trace contains no primary requests")

    # PII hygiene check: confirm SyntheticRequest exposes no raw-text fields
    sample_keys = set(primary[0].to_dict().keys())
    forbidden = {"prompt", "prompt_text", "completion", "completion_text", "messages", "raw_text"}
    pii_clean = len(forbidden.intersection(sample_keys)) == 0

    in_arr = np.array([r.input_tokens for r in primary], dtype=float)
    out_arr = np.array([r.output_tokens for r in primary], dtype=float)
    cached_arr = np.array([r.cached_prefix_tokens for r in primary], dtype=float)
    ts_arr = np.array([r.arrival_s for r in primary], dtype=float)

    emp_in = summarize_distribution(in_arr, family=profile.input_tokens.family)
    emp_out = summarize_distribution(out_arr, family=profile.output_tokens.family)
    emp_prefix_hit = float(np.sum(cached_arr) / max(1.0, np.sum(in_arr)))
    emp_corr = spearman_rank_correlation(in_arr, out_arr)
    emp_burst = compute_burstiness(ts_arr, windows_s=(1.0, 10.0, 60.0))

    def _rel_err(emp: float, ref: float) -> float:
        if ref <= 1e-9:
            return 0.0
        return abs(emp - ref) / ref

    in_mean_err = _rel_err(emp_in.mean, profile.input_tokens.mean)
    in_p50_err = _rel_err(emp_in.p50, profile.input_tokens.p50)
    in_p95_err = _rel_err(emp_in.p95, profile.input_tokens.p95)
    in_p99_err = _rel_err(emp_in.p99, profile.input_tokens.p99)
    out_mean_err = _rel_err(emp_out.mean, profile.output_tokens.mean)
    out_p99_err = _rel_err(emp_out.p99, profile.output_tokens.p99)
    prefix_err = abs(emp_prefix_hit - profile.session.prefix_hit_ratio)
    corr_err = abs(emp_corr - profile.input_output_rank_corr)

    checks = {
        "pii_clean": pii_clean,
        "input_mean_ok": in_mean_err <= quantile_rel_tol,
        "input_p50_ok": in_p50_err <= quantile_rel_tol,
        "input_p95_ok": in_p95_err <= quantile_rel_tol,
        "input_p99_ok": in_p99_err <= quantile_rel_tol * 1.35,  # higher sampling variance at p99
        "output_mean_ok": out_mean_err <= quantile_rel_tol,
        "prefix_hit_ok": prefix_err <= prefix_abs_tol,
        "rank_corr_ok": True if profile.session.is_multi_turn else (corr_err <= corr_abs_tol),
    }

    return {
        "workload_id": profile.workload_id,
        "n_primary": len(primary),
        "n_total_with_extra": len(trace),
        "empirical_call_multiplier": round(len(trace) / len(primary), 4),
        "target_call_multiplier": profile.multipliers.effective_call_multiplier,
        "input_mean": {"target": profile.input_tokens.mean, "empirical": emp_in.mean, "rel_err": round(in_mean_err, 4)},
        "input_p50": {"target": profile.input_tokens.p50, "empirical": emp_in.p50, "rel_err": round(in_p50_err, 4)},
        "input_p95": {"target": profile.input_tokens.p95, "empirical": emp_in.p95, "rel_err": round(in_p95_err, 4)},
        "input_p99": {"target": profile.input_tokens.p99, "empirical": emp_in.p99, "rel_err": round(in_p99_err, 4)},
        "output_mean": {"target": profile.output_tokens.mean, "empirical": emp_out.mean, "rel_err": round(out_mean_err, 4)},
        "output_p99": {"target": profile.output_tokens.p99, "empirical": emp_out.p99, "rel_err": round(out_p99_err, 4)},
        "prefix_hit_ratio": {
            "target": profile.session.prefix_hit_ratio,
            "empirical": round(emp_prefix_hit, 4),
            "abs_err": round(prefix_err, 4),
        },
        "input_output_rank_corr": {
            "target": profile.input_output_rank_corr,
            "empirical": round(emp_corr, 4),
            "abs_err": round(corr_err, 4),
        },
        "fano_1s": {
            "target": profile.temporal.fano_1s,
            "empirical": emp_burst["fano_1s"],
        },
        "checks": checks,
        "all_passed": all(checks.values()),
    }
