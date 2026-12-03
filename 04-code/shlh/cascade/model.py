"""K-tier cascade cost, accuracy, latency, and hedging mechanics (Unit 66).

Implements exact analytical equations and deterministic Monte Carlo simulation
for multi-tier LLM cascades:
  - Arrival probabilities S_k and resolution shares r_k across K tiers
  - Blended expected inference + verifier cost C_cascade
  - Blended accuracy A_cascade and expected total economic loss
  - Serial tail-latency cliff (p50, p95, p99) via exact mixture CDF & simulation
  - Hedged and speculative parallel dispatch cost-latency trade-offs
  - Month-end spike and escalation-drift capacity amplification
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import lognorm


@dataclass(frozen=True)
class TierSpec:
    """Specification of a single tier in a K-tier model cascade.

    All costs are in USD per request unless derived from token prices.
    Latencies are log-normally distributed with specified median (p50) and
    log-space standard deviation sigma, in milliseconds.
    """

    name: str
    model: str
    cost_per_req_usd: float
    verifier_cost_usd: float = 0.0
    latency_p50_ms: float = 200.0
    latency_sigma: float = 0.30
    verifier_latency_ms: float = 0.0
    escalation_rate: float = 0.0  # conditional P(escalate | reaches this tier)
    accepted_accuracy: float = 0.95  # P(correct | accepted at this tier)
    is_human_or_terminal: bool = False
    is_commercial_egress: bool = False

    def __post_init__(self) -> None:
        if self.cost_per_req_usd < 0 or self.verifier_cost_usd < 0:
            raise ValueError(f"Tier {self.name!r}: costs must be non-negative.")
        if self.latency_p50_ms <= 0 or self.latency_sigma <= 0:
            raise ValueError(f"Tier {self.name!r}: latency_p50_ms and sigma must be positive.")
        if self.verifier_latency_ms < 0:
            raise ValueError(f"Tier {self.name!r}: verifier_latency_ms must be non-negative.")
        if not (0.0 <= self.escalation_rate <= 1.0):
            raise ValueError(f"Tier {self.name!r}: escalation_rate must be in [0, 1].")
        if not (0.0 <= self.accepted_accuracy <= 1.0):
            raise ValueError(f"Tier {self.name!r}: accepted_accuracy must be in [0, 1].")

    @property
    def latency_mean_ms(self) -> float:
        """Exact mean of LogNormal(mu=ln(p50), sigma) plus verifier overhead."""
        return self.latency_p50_ms * math.exp(0.5 * self.latency_sigma**2) + self.verifier_latency_ms

    @property
    def latency_p95_ms(self) -> float:
        """Exact 95th percentile of this tier alone plus verifier overhead."""
        return float(
            lognorm.ppf(0.95, s=self.latency_sigma, scale=self.latency_p50_ms)
            + self.verifier_latency_ms
        )

    @property
    def latency_p99_ms(self) -> float:
        """Exact 99th percentile of this tier alone plus verifier overhead."""
        return float(
            lognorm.ppf(0.99, s=self.latency_sigma, scale=self.latency_p50_ms)
            + self.verifier_latency_ms
        )


def token_request_cost_usd(
    input_tokens: float,
    output_tokens: float,
    *,
    cached_input_tokens: float = 0.0,
    reasoning_tokens: float = 0.0,
    input_price_per_mtok: float = 2.0,
    cached_input_price_per_mtok: float = 0.10,
    output_price_per_mtok: float = 10.0,
    retry_multiplier: float = 1.0,
) -> float:
    """Compute per-request cost in USD from token counts and per-Mtok prices.

    Reasoning tokens bill at the output token rate, matching Saffron's case
    ledger conventions. ``input_tokens`` is total prompt tokens (of which
    ``cached_input_tokens`` hit prefix cache).
    """
    if input_tokens < 0 or output_tokens < 0 or cached_input_tokens < 0 or reasoning_tokens < 0:
        raise ValueError("Token counts must be non-negative.")
    if cached_input_tokens > input_tokens:
        raise ValueError("cached_input_tokens cannot exceed input_tokens.")
    if retry_multiplier < 1.0:
        raise ValueError("retry_multiplier must be >= 1.0.")

    uncached_input = input_tokens - cached_input_tokens
    raw = (
        uncached_input * input_price_per_mtok
        + cached_input_tokens * cached_input_price_per_mtok
        + (output_tokens + reasoning_tokens) * output_price_per_mtok
    ) / 1_000_000.0
    return raw * retry_multiplier


@dataclass(frozen=True)
class CascadeAnalyticalResult:
    """Closed-form K-tier cascade cost, traffic share, and accuracy metrics."""

    tier_names: tuple[str, ...]
    arrival_probs: tuple[float, ...]  # S_k
    resolution_shares: tuple[float, ...]  # r_k
    tier_expected_costs_usd: tuple[float, ...]  # S_k * (c_k + v_k)
    blended_cost_usd: float
    blended_accuracy: float
    expected_error_rate: float
    expected_error_loss_usd: float
    expected_total_economic_cost_usd: float
    serial_mean_latency_ms: float
    egress_rate: float


@dataclass(frozen=True)
class LatencyDistribution:
    """Summary percentiles and mean latency in milliseconds."""

    mean_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float


@dataclass(frozen=True)
class DispatchComparison:
    """Comparison of serial, delayed-hedge, and full-speculative dispatch."""

    mode: str
    blended_cost_usd: float
    cost_overhead_pct: float
    latency: LatencyDistribution
    hedge_delay_ms: float | None = None
    tier2_invoked_rate: float = 0.0
    tier2_wasted_rate: float = 0.0


@dataclass(frozen=True)
class MonthlyCascadeEconomics:
    """Monthly cost and savings comparison against a single-tier baseline."""

    workload: str
    monthly_requests: int
    fx_inr_per_usd: float
    baseline_cost_per_req_usd: float
    cascade_cost_per_req_usd: float
    baseline_monthly_usd: float
    cascade_monthly_usd: float
    monthly_savings_usd: float
    monthly_savings_inr: float
    savings_pct: float
    baseline_error_loss_monthly_usd: float
    cascade_error_loss_monthly_usd: float
    net_economic_savings_monthly_usd: float


def validate_tier_chain(tiers: Sequence[TierSpec]) -> None:
    """Ensure a K-tier cascade specification is well-formed."""
    if len(tiers) < 1:
        raise ValueError("Cascade must contain at least one tier.")
    if tiers[-1].escalation_rate != 0.0:
        raise ValueError(
            f"Terminal tier {tiers[-1].name!r} must have escalation_rate == 0.0 "
            f"(got {tiers[-1].escalation_rate})."
        )


def compute_cascade_analytical(
    tiers: Sequence[TierSpec],
    error_cost_usd: float = 0.0,
) -> CascadeAnalyticalResult:
    """Compute exact closed-form K-tier cascade arrival shares, cost, and accuracy.

    Equations:
        S_1 = 1,  S_k = prod_{j=1}^{k-1} e_j
        r_k = S_k * (1 - e_k),  with e_K = 0 so sum(r_k) = 1
        C_cascade = sum_{k=1}^K S_k * (c_k + v_k)
        A_cascade = sum_{k=1}^K r_k * a_k^acc
        E[Total] = C_cascade + (1 - A_cascade) * L_err
    """
    validate_tier_chain(tiers)
    if error_cost_usd < 0:
        raise ValueError("error_cost_usd must be non-negative.")

    arrivals: list[float] = []
    resolutions: list[float] = []
    tier_costs: list[float] = []

    surv = 1.0
    egress = 0.0
    serial_mean_lat = 0.0

    for tier in tiers:
        arrivals.append(surv)
        res = surv * (1.0 - tier.escalation_rate)
        resolutions.append(res)
        tier_costs.append(surv * (tier.cost_per_req_usd + tier.verifier_cost_usd))
        serial_mean_lat += surv * tier.latency_mean_ms
        if tier.is_commercial_egress:
            egress += surv
        surv *= tier.escalation_rate

    blended_cost = sum(tier_costs)
    blended_acc = sum(r * t.accepted_accuracy for r, t in zip(resolutions, tiers))
    err_rate = max(0.0, 1.0 - blended_acc)
    err_loss = err_rate * error_cost_usd

    return CascadeAnalyticalResult(
        tier_names=tuple(t.name for t in tiers),
        arrival_probs=tuple(arrivals),
        resolution_shares=tuple(resolutions),
        tier_expected_costs_usd=tuple(tier_costs),
        blended_cost_usd=blended_cost,
        blended_accuracy=blended_acc,
        expected_error_rate=err_rate,
        expected_error_loss_usd=err_loss,
        expected_total_economic_cost_usd=blended_cost + err_loss,
        serial_mean_latency_ms=serial_mean_lat,
        egress_rate=min(1.0, egress),
    )


def resolution_shares_to_escalation_rates(shares: Sequence[float]) -> tuple[float, ...]:
    """Convert target resolution shares (r_1, ..., r_K) summing to 1 into
    conditional escalation rates (e_1, ..., e_K) with e_K = 0.

    Example: (0.82, 0.15, 0.03) -> (0.18, 0.166666..., 0.0).
    """
    if len(shares) < 1:
        raise ValueError("shares must be non-empty.")
    if any(s < 0.0 or s > 1.0 for s in shares):
        raise ValueError("All shares must be in [0, 1].")
    total = sum(shares)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Resolution shares must sum to 1.0 (got {total:.6f}).")

    rates: list[float] = []
    remaining = 1.0
    for idx, share in enumerate(shares):
        if idx == len(shares) - 1:
            rates.append(0.0)
        elif remaining <= 1e-12:
            rates.append(0.0)
        else:
            next_rem = max(0.0, remaining - share)
            e_k = next_rem / remaining
            rates.append(min(1.0, max(0.0, e_k)))
            remaining = next_rem
    return tuple(rates)


def _fenton_wilkinson_sum_params(
    p50s: Sequence[float],
    sigmas: Sequence[float],
) -> tuple[float, float]:
    """Fenton-Wilkinson log-normal approximation for the sum of independent log-normals.

    Matches exact first and second moments (mean and variance) of sum_j L_j.
    Returns (scale = exp(mu_sum), sigma_sum).
    """
    means = [m * math.exp(0.5 * s * s) for m, s in zip(p50s, sigmas)]
    variances = [
        (math.exp(s * s) - 1.0) * (m * m) * math.exp(s * s)
        for m, s in zip(p50s, sigmas)
    ]
    total_mean = sum(means)
    total_var = sum(variances)
    sigma2_sum = math.log(1.0 + total_var / (total_mean * total_mean))
    mu_sum = math.log(total_mean) - 0.5 * sigma2_sum
    return math.exp(mu_sum), math.sqrt(sigma2_sum)


def analytical_serial_quantile_ms(
    tiers: Sequence[TierSpec],
    q: float,
) -> float:
    """Compute quantile q in (0, 1) of the serial K-tier latency mixture CDF.

    Uses exact log-normal CDF for k=1 and Fenton-Wilkinson moment-matched
    log-normal CDF for cumulative sums k >= 2, solved via Brent's method.
    """
    validate_tier_chain(tiers)
    if not (0.0 < q < 1.0):
        raise ValueError("Quantile q must be strictly between 0 and 1.")

    res = compute_cascade_analytical(tiers)
    components: list[tuple[float, float, float, float]] = []
    cum_p50s: list[float] = []
    cum_sigmas: list[float] = []
    cum_shift = 0.0

    for tier, weight in zip(tiers, res.resolution_shares):
        cum_p50s.append(tier.latency_p50_ms)
        cum_sigmas.append(tier.latency_sigma)
        cum_shift += tier.verifier_latency_ms
        if weight > 0.0:
            if len(cum_p50s) == 1:
                scale, sig = cum_p50s[0], cum_sigmas[0]
            else:
                scale, sig = _fenton_wilkinson_sum_params(cum_p50s, cum_sigmas)
            components.append((weight, scale, sig, cum_shift))

    def mix_cdf(t: float) -> float:
        val = 0.0
        for weight, scale, sig, shift in components:
            if t > shift:
                val += weight * float(lognorm.cdf(t - shift, s=sig, scale=scale))
        return val

    lo = 0.0
    hi = max(
        shift + float(lognorm.ppf(0.99999, s=sig, scale=scale))
        for _, scale, sig, shift in components
    )
    return float(brentq(lambda t: mix_cdf(t) - q, lo, hi, xtol=1e-4))


def simulate_serial_latency(
    tiers: Sequence[TierSpec],
    n_samples: int = 100_000,
    seed: int = 20261128,
) -> LatencyDistribution:
    """Deterministic Monte Carlo simulation of serial K-tier cascade latency."""
    validate_tier_chain(tiers)
    if n_samples < 100:
        raise ValueError("n_samples must be >= 100.")

    rng = np.random.default_rng(seed)
    total_lat = np.zeros(n_samples, dtype=np.float64)
    active = np.ones(n_samples, dtype=bool)

    for tier in tiers:
        n_active = int(active.sum())
        if n_active == 0:
            break
        draws = (
            rng.lognormal(
                mean=math.log(tier.latency_p50_ms),
                sigma=tier.latency_sigma,
                size=n_active,
            )
            + tier.verifier_latency_ms
        )
        total_lat[active] += draws

        if tier.escalation_rate > 0.0:
            esc = rng.random(n_active) < tier.escalation_rate
            active_idx = np.flatnonzero(active)
            active[active_idx[~esc]] = False
        else:
            active[:] = False

    return _summarize_latencies(total_lat)


def _summarize_latencies(samples: np.ndarray) -> LatencyDistribution:
    pcts = np.percentile(samples, [50.0, 90.0, 95.0, 99.0, 99.9])
    return LatencyDistribution(
        mean_ms=float(np.mean(samples)),
        p50_ms=float(pcts[0]),
        p90_ms=float(pcts[1]),
        p95_ms=float(pcts[2]),
        p99_ms=float(pcts[3]),
        p999_ms=float(pcts[4]),
    )


def compare_dispatch_modes_two_tier(
    tier1: TierSpec,
    tier2: TierSpec,
    *,
    hedge_delay_ms: float | None = None,
    cancel_billed_fraction: float = 0.40,
    n_samples: int = 100_000,
    seed: int = 20261128,
) -> list[DispatchComparison]:
    """Compare Serial, Delayed-Hedge, and Full-Speculative Parallel dispatch
    for a two-tier cascade (Tier 1 -> Tier 2).

    Parameters:
        hedge_delay_ms: Time h after request arrival at which Tier 2 is
            speculatively dispatched if Tier 1 has not yet finished. Defaults
            to Tier 1's p90 latency if omitted.
        cancel_billed_fraction: Fraction phi in (0, 1] of Tier 2's cost
            incurred when Tier 2 is dispatched speculatively and later
            cancelled because Tier 1 succeeded (prefill is usually sunk).
    """
    if tier2.escalation_rate != 0.0:
        raise ValueError("tier2 must be terminal (escalation_rate == 0.0) for 2-tier comparison.")
    if not (0.0 <= cancel_billed_fraction <= 1.0):
        raise ValueError("cancel_billed_fraction must be in [0, 1].")

    if hedge_delay_ms is None:
        hedge_delay_ms = float(
            lognorm.ppf(0.90, s=tier1.latency_sigma, scale=tier1.latency_p50_ms)
            + tier1.verifier_latency_ms
        )

    rng = np.random.default_rng(seed)
    l1 = (
        rng.lognormal(mean=math.log(tier1.latency_p50_ms), sigma=tier1.latency_sigma, size=n_samples)
        + tier1.verifier_latency_ms
    )
    l2 = (
        rng.lognormal(mean=math.log(tier2.latency_p50_ms), sigma=tier2.latency_sigma, size=n_samples)
        + tier2.verifier_latency_ms
    )
    escalate = rng.random(n_samples) < tier1.escalation_rate

    c1_eff = tier1.cost_per_req_usd + tier1.verifier_cost_usd
    c2_eff = tier2.cost_per_req_usd + tier2.verifier_cost_usd

    # 1. Serial cascade
    lat_serial = np.where(escalate, l1 + l2, l1)
    serial_cost = c1_eff + float(np.mean(escalate)) * c2_eff

    # 2. Delayed hedge at delay h:
    #    - If l1 > h, Tier 2 was already launched at t = h.
    #      * If escalate: finish at max(l1, h + l2); pay full c2.
    #      * If NOT escalate: finish at l1, cancel Tier 2; pay phi * c2.
    #    - If l1 <= h, Tier 2 was NOT launched early.
    #      * If escalate: launch Tier 2 at t = l1, finish at l1 + l2; pay full c2.
    #      * If NOT escalate: finish at l1; pay 0 for Tier 2.
    hedged = l1 > hedge_delay_ms
    lat_hedge = np.where(
        escalate,
        np.where(hedged, np.maximum(l1, hedge_delay_ms + l2), l1 + l2),
        l1,
    )
    wasted_hedge = hedged & (~escalate)
    invoked_hedge = escalate | hedged
    hedge_cost = (
        c1_eff
        + float(np.mean(escalate)) * c2_eff
        + float(np.mean(wasted_hedge)) * cancel_billed_fraction * c2_eff
    )

    # 3. Full speculative parallel (h = 0):
    #    - Tier 2 always launched at t = 0.
    #    - If escalate: finish at max(l1, l2); pay full c2.
    #    - If NOT escalate: finish at l1, cancel Tier 2; pay phi * c2.
    lat_spec = np.where(escalate, np.maximum(l1, l2), l1)
    wasted_spec = ~escalate
    spec_cost = (
        c1_eff
        + float(np.mean(escalate)) * c2_eff
        + float(np.mean(wasted_spec)) * cancel_billed_fraction * c2_eff
    )

    def overhead(c: float) -> float:
        return 0.0 if serial_cost == 0 else ((c - serial_cost) / serial_cost) * 100.0

    return [
        DispatchComparison(
            mode="serial",
            blended_cost_usd=serial_cost,
            cost_overhead_pct=0.0,
            latency=_summarize_latencies(lat_serial),
            hedge_delay_ms=None,
            tier2_invoked_rate=float(np.mean(escalate)),
            tier2_wasted_rate=0.0,
        ),
        DispatchComparison(
            mode="delayed_hedge",
            blended_cost_usd=hedge_cost,
            cost_overhead_pct=overhead(hedge_cost),
            latency=_summarize_latencies(lat_hedge),
            hedge_delay_ms=hedge_delay_ms,
            tier2_invoked_rate=float(np.mean(invoked_hedge)),
            tier2_wasted_rate=float(np.mean(wasted_hedge)),
        ),
        DispatchComparison(
            mode="full_speculative",
            blended_cost_usd=spec_cost,
            cost_overhead_pct=overhead(spec_cost),
            latency=_summarize_latencies(lat_spec),
            hedge_delay_ms=0.0,
            tier2_invoked_rate=1.0,
            tier2_wasted_rate=float(np.mean(wasted_spec)),
        ),
    ]


def latency_cliff_sweep(
    tier1_p50_ms: float,
    tier1_sigma: float,
    tier2_p50_ms: float,
    tier2_sigma: float,
    escalation_rates: Sequence[float],
    verifier_latency_ms: float = 8.0,
) -> list[dict[str, float]]:
    """Sweep escalation rate e_1 and compute exact serial p50, p95, p99 latency.

    Demonstrates the sharp p99 jump past e_1 = 0.01 and p95 cliff past e_1 = 0.05.
    """
    rows: list[dict[str, float]] = []
    for e1 in escalation_rates:
        t1 = TierSpec(
            name="tier1_small",
            model="small",
            cost_per_req_usd=0.0005,
            latency_p50_ms=tier1_p50_ms,
            latency_sigma=tier1_sigma,
            verifier_latency_ms=verifier_latency_ms,
            escalation_rate=float(e1),
            accepted_accuracy=0.95,
        )
        t2 = TierSpec(
            name="tier2_medium",
            model="medium",
            cost_per_req_usd=0.0050,
            latency_p50_ms=tier2_p50_ms,
            latency_sigma=tier2_sigma,
            escalation_rate=0.0,
            accepted_accuracy=0.99,
        )
        tiers = [t1, t2]
        rows.append(
            {
                "e1": float(e1),
                "p50_ms": analytical_serial_quantile_ms(tiers, 0.50),
                "p95_ms": analytical_serial_quantile_ms(tiers, 0.95),
                "p99_ms": analytical_serial_quantile_ms(tiers, 0.99),
                "mean_ms": compute_cascade_analytical(tiers).serial_mean_latency_ms,
            }
        )
    return rows


def compute_monthly_economics(
    *,
    workload: str,
    monthly_requests: int,
    baseline_cost_per_req_usd: float,
    baseline_accuracy: float,
    cascade_result: CascadeAnalyticalResult,
    error_cost_usd: float,
    fx_inr_per_usd: float = 90.0,
) -> MonthlyCascadeEconomics:
    """Compare monthly inference spend and error-adjusted economics vs baseline."""
    base_m = monthly_requests * baseline_cost_per_req_usd
    casc_m = monthly_requests * cascade_result.blended_cost_usd
    sav_m = base_m - casc_m
    sav_pct = (sav_m / base_m * 100.0) if base_m > 0 else 0.0

    base_err_m = monthly_requests * max(0.0, 1.0 - baseline_accuracy) * error_cost_usd
    casc_err_m = monthly_requests * cascade_result.expected_error_rate * error_cost_usd
    net_sav = (base_m + base_err_m) - (casc_m + casc_err_m)

    return MonthlyCascadeEconomics(
        workload=workload,
        monthly_requests=monthly_requests,
        fx_inr_per_usd=fx_inr_per_usd,
        baseline_cost_per_req_usd=baseline_cost_per_req_usd,
        cascade_cost_per_req_usd=cascade_result.blended_cost_usd,
        baseline_monthly_usd=base_m,
        cascade_monthly_usd=casc_m,
        monthly_savings_usd=sav_m,
        monthly_savings_inr=sav_m * fx_inr_per_usd,
        savings_pct=sav_pct,
        baseline_error_loss_monthly_usd=base_err_m,
        cascade_error_loss_monthly_usd=casc_err_m,
        net_economic_savings_monthly_usd=net_sav,
    )


def capacity_amplification_under_drift(
    base_qps: float,
    nominal_e1: float,
    drifted_e1: float,
    traffic_spike_multiplier: float = 2.2,
) -> dict[str, float]:
    """Quantify Tier 2 load amplification when traffic spikes and e_1 drifts upward.

    Models Saffron's month-end (day 25+) spike of 2.2x coinciding with a new
    regulatory circular that increases Tier 1 uncertainty.
    """
    if base_qps <= 0 or traffic_spike_multiplier < 1.0:
        raise ValueError("base_qps must be positive and traffic_spike_multiplier >= 1.0.")
    if not (0.0 < nominal_e1 <= 1.0) or not (0.0 <= drifted_e1 <= 1.0):
        raise ValueError("Escalation rates must be in (0, 1] / [0, 1].")

    nominal_t2_qps = base_qps * nominal_e1
    spike_only_t2_qps = base_qps * traffic_spike_multiplier * nominal_e1
    drift_only_t2_qps = base_qps * drifted_e1
    compound_t2_qps = base_qps * traffic_spike_multiplier * drifted_e1

    return {
        "nominal_tier2_qps": nominal_t2_qps,
        "spike_only_tier2_qps": spike_only_t2_qps,
        "drift_only_tier2_qps": drift_only_t2_qps,
        "compound_tier2_qps": compound_t2_qps,
        "drift_multiplier": drifted_e1 / nominal_e1,
        "compound_multiplier": compound_t2_qps / nominal_t2_qps,
    }
