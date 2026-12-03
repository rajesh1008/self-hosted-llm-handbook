"""Event 2: Base-Model Generation Upgrade (Gen N -> Gen N+1) Pipeline Verifier.

Unites Decision Framework 6 (paired non-inferiority & quantisation parity) and
Decision Framework 12 (end-to-end model generation upgrade):
  Stage 1: Golden-set paired non-inferiority & tokeniser fertility shift
  Stage 2: LoRA adapter re-training sizing & artefact compatibility check
  Stage 3: Shadow-traffic differential analysis (agreement, latency, economics)
  Stage 4: Anytime-valid sequential canary testing via mSPRT vs naive peeking
  Stage 5: Blue/green cutover overlap cost & warm-cache rollback readiness
  Stage 6: RFC 9745 (Deprecation) and RFC 8594 (Sunset) legacy route retirement

Deterministic, stdlib-only, Tier T0 CPU implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import hashlib
import math
import random
from typing import Any


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _chi2_df1_sf(x: float) -> float:
    """Survival function P(Chi2_1 >= x) = erfc(sqrt(x / 2))."""
    if x <= 0.0:
        return 1.0
    return math.erfc(math.sqrt(x / 2.0))


@dataclass(frozen=True)
class GoldenSetPairedInput:
    """Paired outcomes on the same n golden-set examples (Gen N vs Gen N+1)."""

    workload: str
    candidate_label: str
    n_total: int
    n_both_pass: int  # n_11
    n_gen_n_only: int  # n_10 (regressions: Gen N passed, Gen N+1 failed)
    n_gen_n1_only: int  # n_01 (improvements: Gen N failed, Gen N+1 passed)
    n_both_fail: int  # n_00
    non_inferiority_margin: float  # e.g. -0.005 (-0.50 pp)
    error_cost_usd: float
    monthly_calls: int
    alpha: float = 0.05


@dataclass(frozen=True)
class GoldenSetParityResult:
    """Paired McNemar + Wald/continuity-corrected CI verdict (Framework 6)."""

    workload: str
    candidate_label: str
    n_total: int
    acc_gen_n: float
    acc_gen_n1: float
    delta_pp: float  # (acc_n1 - acc_n) * 100
    se_paired_pp: float
    ci95_low_pp: float
    ci95_high_pp: float
    non_inferiority_margin_pp: float
    mcnemar_chi2_cc: float
    mcnemar_p_value: float
    expected_monthly_error_delta_usd: float
    non_inferiority_pass: bool
    superiority_pass: bool
    verdict: str


def evaluate_paired_golden_set(inp: GoldenSetPairedInput) -> GoldenSetParityResult:
    """Run paired non-inferiority and McNemar test on golden-set outcomes."""
    total_check = inp.n_both_pass + inp.n_gen_n_only + inp.n_gen_n1_only + inp.n_both_fail
    if total_check != inp.n_total or inp.n_total <= 0:
        raise ValueError(
            f"Contingency table sums to {total_check}, expected n_total={inp.n_total}"
        )
    if inp.non_inferiority_margin > 0.0:
        raise ValueError("non_inferiority_margin must be <= 0.0 (e.g., -0.005)")

    n = inp.n_total
    p_n = (inp.n_both_pass + inp.n_gen_n_only) / n
    p_n1 = (inp.n_both_pass + inp.n_gen_n1_only) / n
    delta = p_n1 - p_n

    # Paired variance of difference in proportions:
    # Var(p_n1 - p_n) = ((n_01 + n_10) - (n_01 - n_10)^2 / n) / n^2
    b = inp.n_gen_n_only  # regressions
    c = inp.n_gen_n1_only  # improvements
    var_delta = ((b + c) - ((c - b) ** 2) / n) / (n * n)
    se = math.sqrt(max(var_delta, 1e-12))

    # Two-sided 95% confidence interval (z = 1.959964)
    z_crit = 1.959963984540054
    ci_low = delta - z_crit * se
    ci_high = delta + z_crit * se

    # Continuity-corrected McNemar chi-square statistic
    if b + c == 0:
        chi2_cc = 0.0
        p_val = 1.0
    else:
        chi2_cc = (max(abs(c - b) - 1.0, 0.0) ** 2) / (b + c)
        p_val = _chi2_df1_sf(chi2_cc)

    non_inf_pass = ci_low >= inp.non_inferiority_margin
    sup_pass = ci_low > 0.0 and p_val < inp.alpha

    # Negative error delta means savings (fewer errors under Gen N+1)
    expected_error_delta_usd = -(delta) * inp.monthly_calls * inp.error_cost_usd

    if sup_pass:
        verdict = "PASS_SUPERIOR"
    elif non_inf_pass:
        verdict = "PASS_NON_INFERIOR"
    else:
        verdict = "BLOCK_INSUFFICIENT_PARITY"

    return GoldenSetParityResult(
        workload=inp.workload,
        candidate_label=inp.candidate_label,
        n_total=n,
        acc_gen_n=round(p_n, 5),
        acc_gen_n1=round(p_n1, 5),
        delta_pp=round(delta * 100.0, 3),
        se_paired_pp=round(se * 100.0, 3),
        ci95_low_pp=round(ci_low * 100.0, 3),
        ci95_high_pp=round(ci_high * 100.0, 3),
        non_inferiority_margin_pp=round(inp.non_inferiority_margin * 100.0, 3),
        mcnemar_chi2_cc=round(chi2_cc, 4),
        mcnemar_p_value=round(p_val, 6),
        expected_monthly_error_delta_usd=round(expected_error_delta_usd, 2),
        non_inferiority_pass=non_inf_pass,
        superiority_pass=sup_pass,
        verdict=verdict,
    )


@dataclass(frozen=True)
class TokeniserFertilityShift:
    """Weighted fertility shift across Saffron's multilingual notice corpus."""

    en_share: float
    hi_share: float
    mr_share: float
    gen_n_fertility_en: float
    gen_n_fertility_hi: float
    gen_n_fertility_mr: float
    gen_n1_fertility_en: float
    gen_n1_fertility_hi: float
    gen_n1_fertility_mr: float

    def compute(self) -> dict[str, float]:
        if not math.isclose(self.en_share + self.hi_share + self.mr_share, 1.0, abs_tol=1e-6):
            raise ValueError("Language shares must sum to 1.0")
        f_n = (
            self.en_share * self.gen_n_fertility_en
            + self.hi_share * self.gen_n_fertility_hi
            + self.mr_share * self.gen_n_fertility_mr
        )
        f_n1 = (
            self.en_share * self.gen_n1_fertility_en
            + self.hi_share * self.gen_n1_fertility_hi
            + self.mr_share * self.gen_n1_fertility_mr
        )
        k_ratio = f_n1 / f_n
        return {
            "weighted_fertility_gen_n": round(f_n, 4),
            "weighted_fertility_gen_n1": round(f_n1, 4),
            "token_ratio_k": round(k_ratio, 4),
            "prompt_token_reduction_pct": round((1.0 - k_ratio) * 100.0, 2),
        }


@dataclass(frozen=True)
class LoRARetrainSpec:
    """LoRA adapter re-training sizing & base-model compatibility specification."""

    base_model_id: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    lora_rank: int
    lora_alpha: int
    target_modules: tuple[str, ...]
    train_examples: int
    epochs: int
    mean_seq_len: int
    gpu_hourly_usd: float = 2.85  # H100 spot/reserved blended rate
    tokens_per_s_train: float = 4_200.0  # 4x H100 QLoRA/BF16 LoRA throughput
    consent_clause_verified: bool = True

    def estimate(self) -> dict[str, Any]:
        if not self.consent_clause_verified:
            raise ValueError("Cannot train LoRA without verified engagement-letter consent clause")
        d = self.hidden_size
        ff = self.intermediate_size
        kv_dim = self.num_kv_heads * self.head_dim
        r = self.lora_rank
        per_layer_params = 0
        for mod in self.target_modules:
            if mod in ("q_proj", "o_proj"):
                per_layer_params += r * (d + d)
            elif mod in ("k_proj", "v_proj"):
                per_layer_params += r * (d + kv_dim)
            elif mod in ("gate_proj", "up_proj", "down_proj"):
                per_layer_params += r * (d + ff)
            else:
                raise ValueError(f"Unknown target module: {mod}")
        total_params = per_layer_params * self.num_layers
        # BF16 adapter weights on disk (2 bytes/param)
        adapter_bytes = total_params * 2
        adapter_mib = adapter_bytes / (1024.0 * 1024.0)
        total_train_tokens = self.train_examples * self.epochs * self.mean_seq_len
        wall_seconds = total_train_tokens / self.tokens_per_s_train
        gpu_hours = (wall_seconds / 3600.0) * 4.0  # 4x H100 node
        compute_cost_usd = gpu_hours * self.gpu_hourly_usd
        digest_seed = f"{self.base_model_id}|r={r}|a={self.lora_alpha}|n={total_params}|ex={self.train_examples}"
        adapter_sha256 = hashlib.sha256(digest_seed.encode("utf-8")).hexdigest()
        return {
            "base_model_id": self.base_model_id,
            "trainable_lora_params": total_params,
            "adapter_size_mib": round(adapter_mib, 2),
            "total_train_tokens": total_train_tokens,
            "wall_minutes_4xh100": round(wall_seconds / 60.0, 2),
            "gpu_hours": round(gpu_hours, 2),
            "compute_cost_usd": round(compute_cost_usd, 2),
            "adapter_sha256": adapter_sha256,
            "consent_clause_verified": self.consent_clause_verified,
        }


def verify_adapter_compatibility(
    adapter_base_model: str,
    adapter_hidden_size: int,
    adapter_vocab_size: int,
    target_base_model: str,
    target_hidden_size: int,
    target_vocab_size: int,
) -> dict[str, Any]:
    """Verify whether an existing LoRA adapter can mount on target_base_model."""
    reasons: list[str] = []
    if adapter_base_model != target_base_model:
        reasons.append(f"base_model mismatch ({adapter_base_model} != {target_base_model})")
    if adapter_hidden_size != target_hidden_size:
        reasons.append(f"hidden_size mismatch ({adapter_hidden_size} != {target_hidden_size})")
    if adapter_vocab_size != target_vocab_size:
        reasons.append(f"vocab_size mismatch ({adapter_vocab_size} != {target_vocab_size})")
    return {
        "compatible": len(reasons) == 0,
        "reasons": reasons,
    }


@dataclass(frozen=True)
class ShadowDiffResult:
    """72-hour mirrored shadow traffic differential report."""

    workload: str
    mirrored_requests: int
    exact_decision_agreement_rate: float
    schema_valid_gen_n: float
    schema_valid_gen_n1: float
    ttft_p95_gen_n_s: float
    ttft_p95_gen_n1_s: float
    token_ratio_k_observed: float
    projected_monthly_gpu_savings_usd: float
    passed: bool


def evaluate_shadow_diff(
    *,
    workload: str,
    mirrored_requests: int,
    exact_agreements: int,
    schema_valid_n: int,
    schema_valid_n1: int,
    ttft_p95_gen_n_s: float,
    ttft_p95_gen_n1_s: float,
    token_ratio_k_observed: float,
    projected_monthly_gpu_savings_usd: float,
    min_agreement: float = 0.96,
    min_schema_valid: float = 0.995,
    max_ttft_regression_ratio: float = 1.05,
) -> ShadowDiffResult:
    """Evaluate 72-hour shadow replay against Framework 12 promotion gates."""
    if mirrored_requests <= 0:
        raise ValueError("mirrored_requests must be positive")
    agree = exact_agreements / mirrored_requests
    sv_n = schema_valid_n / mirrored_requests
    sv_n1 = schema_valid_n1 / mirrored_requests
    passed = (
        agree >= min_agreement
        and sv_n1 >= min_schema_valid
        and ttft_p95_gen_n1_s <= ttft_p95_gen_n_s * max_ttft_regression_ratio
    )
    return ShadowDiffResult(
        workload=workload,
        mirrored_requests=mirrored_requests,
        exact_decision_agreement_rate=round(agree, 5),
        schema_valid_gen_n=round(sv_n, 5),
        schema_valid_gen_n1=round(sv_n1, 5),
        ttft_p95_gen_n_s=round(ttft_p95_gen_n_s, 3),
        ttft_p95_gen_n1_s=round(ttft_p95_gen_n1_s, 3),
        token_ratio_k_observed=round(token_ratio_k_observed, 4),
        projected_monthly_gpu_savings_usd=round(projected_monthly_gpu_savings_usd, 2),
        passed=passed,
    )


def msprt_lambda(
    n: int,
    mean_diff: float,
    variance: float,
    tau_sq: float,
    null_diff: float = 0.0,
) -> float:
    """Compute exact Mixture Sequential Probability Ratio Test statistic Lambda_n.

    Johari et al. (2017/2022) normal-mixture SPRT for two-sample or paired stream:
      Lambda_n = sqrt(sigma^2 / (sigma^2 + n * tau^2))
                 * exp(n^2 * tau^2 * (mean_diff - null_diff)^2 / (2 * sigma^2 * (sigma^2 + n * tau^2)))
    """
    if n <= 0 or variance <= 0.0 or tau_sq <= 0.0:
        raise ValueError("n, variance, and tau_sq must be strictly positive")
    denom = variance + n * tau_sq
    prefactor = math.sqrt(variance / denom)
    exponent = (n * n * tau_sq * ((mean_diff - null_diff) ** 2)) / (2.0 * variance * denom)
    # Prevent overflow on extreme deviations while remaining strictly monotonic
    exponent = min(exponent, 500.0)
    return prefactor * math.exp(exponent)


def msprt_half_width(n: int, variance: float, tau_sq: float, alpha: float = 0.05) -> float:
    """Anytime-valid (1 - alpha) confidence-sequence half-width for mSPRT."""
    if n <= 0 or variance <= 0.0 or tau_sq <= 0.0 or not (0.0 < alpha < 1.0):
        raise ValueError("Invalid parameters for msprt_half_width")
    denom = variance + n * tau_sq
    factor = (variance * denom) / (n * n * tau_sq)
    log_term = math.log(denom / (alpha * alpha * variance))
    return math.sqrt(max(factor * log_term, 0.0))


@dataclass(frozen=True)
class CanaryCheckpoint:
    """One sequential peeking checkpoint during an mSPRT canary rollout."""

    step: int
    traffic_pct: int
    n_pairs: int
    observed_delta: float
    msprt_lambda: float
    msprt_p_value: float
    ci_low: float
    ci_high: float
    naive_z_p_value: float
    decision: str  # "CONTINUE", "PROMOTE", "HALT_ROLLBACK"


@dataclass(frozen=True)
class CanaryRolloutResult:
    """Full sequential canary trajectory comparing healthy vs degraded candidates."""

    scenario: str
    alpha: float
    tau_sq: float
    non_inferiority_margin: float
    checkpoints: list[CanaryCheckpoint]
    final_decision: str
    stopped_at_n: int
    stopped_at_traffic_pct: int


def simulate_msprt_canary(
    *,
    scenario: str,
    true_p_control: float,
    true_p_treatment: float,
    alpha: float = 0.05,
    tau_sq: float = 0.0025,
    non_inferiority_margin: float = -0.005,
    seed: int = 20270515,
) -> CanaryRolloutResult:
    """Simulate a 4-stage canary (5% -> 25% -> 50% -> 100%) monitored by mSPRT."""
    rng = random.Random(seed)
    # Paired checkpoints across 4-day canary stages: (traffic_pct, cumulative_n)
    schedule = [
        (5, 400),
        (5, 800),
        (5, 1_200),
        (25, 2_400),
        (25, 3_600),
        (25, 4_800),
        (50, 7_200),
        (50, 9_600),
        (100, 12_000),
    ]
    checkpoints: list[CanaryCheckpoint] = []
    cum_diff = 0.0
    cum_sq_diff = 0.0
    n_seen = 0
    final_decision = "PROMOTE"
    stopped_n = schedule[-1][1]
    stopped_pct = schedule[-1][0]
    min_p_so_far = 1.0

    for step_idx, (pct, target_n) in enumerate(schedule, start=1):
        while n_seen < target_n:
            # Independent Bernoulli draws for control vs treatment canary requests
            c_ok = 1.0 if rng.random() < true_p_control else 0.0
            t_ok = 1.0 if rng.random() < true_p_treatment else 0.0
            d = t_ok - c_ok
            cum_diff += d
            cum_sq_diff += d * d
            n_seen += 1

        mean_d = cum_diff / n_seen
        # Empirical variance of paired difference (floored for numerical stability)
        emp_var = max((cum_sq_diff / n_seen) - mean_d * mean_d, 0.04)

        lam = msprt_lambda(n_seen, mean_d, emp_var, tau_sq, null_diff=0.0)
        always_valid_p = min(min_p_so_far, min(1.0, 1.0 / max(lam, 1e-12)))
        min_p_so_far = always_valid_p

        hw = msprt_half_width(n_seen, emp_var, tau_sq, alpha=alpha)
        ci_low = mean_d - hw
        ci_high = mean_d + hw

        # Naive fixed-horizon two-sided z-test p-value (for contrast)
        z_naive = abs(mean_d) / math.sqrt(emp_var / n_seen)
        p_naive = 2.0 * (1.0 - _norm_cdf(z_naive))

        # Decision rule:
        # 1. Halt immediately if anytime-valid upper bound drops below 0 (statistically significant degradation)
        #    OR anytime-valid upper bound < non_inferiority_margin
        # 2. Promote if at final stage and ci_low >= non_inferiority_margin
        if ci_high < 0.0:
            dec = "HALT_ROLLBACK"
        elif step_idx == len(schedule) and ci_low >= non_inferiority_margin:
            dec = "PROMOTE"
        else:
            dec = "CONTINUE"

        checkpoints.append(
            CanaryCheckpoint(
                step=step_idx,
                traffic_pct=pct,
                n_pairs=n_seen,
                observed_delta=round(mean_d, 5),
                msprt_lambda=round(min(lam, 1e6), 4),
                msprt_p_value=round(always_valid_p, 6),
                ci_low=round(ci_low, 5),
                ci_high=round(ci_high, 5),
                naive_z_p_value=round(p_naive, 6),
                decision=dec,
            )
        )
        if dec == "HALT_ROLLBACK":
            final_decision = "HALT_ROLLBACK"
            stopped_n = n_seen
            stopped_pct = pct
            break

    if final_decision != "HALT_ROLLBACK":
        last = checkpoints[-1]
        if last.ci_low < non_inferiority_margin:
            final_decision = "EXTEND_CANARY"

    return CanaryRolloutResult(
        scenario=scenario,
        alpha=alpha,
        tau_sq=tau_sq,
        non_inferiority_margin=non_inferiority_margin,
        checkpoints=checkpoints,
        final_decision=final_decision,
        stopped_at_n=stopped_n,
        stopped_at_traffic_pct=stopped_pct,
    )


def benchmark_peeking_false_positive_rate(
    *,
    num_trials: int = 1_500,
    num_peeks: int = 20,
    batch_size: int = 100,
    p_null: float = 0.94,
    alpha: float = 0.05,
    tau_sq: float = 0.0025,
    seed: int = 20270516,
) -> dict[str, Any]:
    """Monte Carlo proof of naive peeking Type-I inflation vs mSPRT control."""
    rng = random.Random(seed)
    naive_false_alarms = 0
    msprt_false_alarms = 0
    z_crit = 1.959963984540054
    var_null = 2.0 * p_null * (1.0 - p_null)

    for _ in range(num_trials):
        cum_d = 0.0
        n = 0
        naive_hit = False
        msprt_hit = False
        for _peek in range(num_peeks):
            for _ in range(batch_size):
                c_ok = 1.0 if rng.random() < p_null else 0.0
                t_ok = 1.0 if rng.random() < p_null else 0.0
                cum_d += t_ok - c_ok
            n += batch_size
            mean_d = cum_d / n
            z_stat = abs(mean_d) / math.sqrt(var_null / n)
            if z_stat >= z_crit:
                naive_hit = True
            lam = msprt_lambda(n, mean_d, var_null, tau_sq, null_diff=0.0)
            if lam >= (1.0 / alpha):
                msprt_hit = True
        if naive_hit:
            naive_false_alarms += 1
        if msprt_hit:
            msprt_false_alarms += 1

    return {
        "num_trials": num_trials,
        "num_peeks": num_peeks,
        "nominal_alpha": alpha,
        "naive_peeking_fpr": round(naive_false_alarms / num_trials, 4),
        "msprt_fpr": round(msprt_false_alarms / num_trials, 4),
        "inflation_factor": round((naive_false_alarms / max(msprt_false_alarms, 1)), 2),
    }


def compute_blue_green_cutover_cost(
    *,
    num_gpus_per_fleet: int = 12,  # 3 replicas x 4 H100s
    soak_hours: float = 72.0,
    gpu_hourly_usd: float = 2.85,
    preheat_requests: int = 500,
    rollback_flip_seconds: float = 18.0,
) -> dict[str, Any]:
    """Compute dual-fleet overlap cost and rollback readiness for blue/green cutover."""
    overlap_gpu_hours = num_gpus_per_fleet * soak_hours
    overlap_cost_usd = overlap_gpu_hours * gpu_hourly_usd
    return {
        "num_gpus_per_fleet": num_gpus_per_fleet,
        "soak_hours": soak_hours,
        "overlap_gpu_hours": round(overlap_gpu_hours, 1),
        "overlap_cost_usd": round(overlap_cost_usd, 2),
        "preheat_requests": preheat_requests,
        "rollback_flip_seconds": rollback_flip_seconds,
        "instant_rollback_ready": rollback_flip_seconds <= 30.0,
    }


def build_rfc_sunset_headers(
    *,
    route: str,
    deprecation_utc: datetime,
    sunset_utc: datetime,
    migration_doc_url: str,
    successor_route: str,
) -> dict[str, Any]:
    """Construct and validate RFC 9745 Deprecation + RFC 8594 Sunset headers.

    RFC 9745 specifies Structured Field Date format: `Deprecation: @<unix_seconds>`.
    RFC 8594 specifies IMF-fixdate HTTP-date format: `Sunset: <Day, DD Mon YYYY HH:MM:SS GMT>`.
    """
    if deprecation_utc.tzinfo is None or sunset_utc.tzinfo is None:
        raise ValueError("deprecation_utc and sunset_utc must be timezone-aware UTC datetimes")
    if sunset_utc <= deprecation_utc:
        raise ValueError("sunset_utc must be strictly after deprecation_utc")

    dep_unix = int(deprecation_utc.timestamp())
    sunset_http_date = format_datetime(sunset_utc.astimezone(timezone.utc), usegmt=True)
    headers = {
        "Deprecation": f"@{dep_unix}",
        "Sunset": sunset_http_date,
        "Link": (
            f'<{migration_doc_url}>; rel="sunset", '
            f'<{successor_route}>; rel="successor-version"'
        ),
    }
    notice_days = (sunset_utc - deprecation_utc).days
    return {
        "route": route,
        "successor_route": successor_route,
        "deprecation_unix": dep_unix,
        "sunset_http_date": sunset_http_date,
        "notice_window_days": notice_days,
        "headers": headers,
        "rfc9745_compliant": headers["Deprecation"].startswith("@") and headers["Deprecation"][1:].isdigit(),
        "rfc8594_compliant": headers["Sunset"].endswith("GMT") and 'rel="sunset"' in headers["Link"],
    }


def upgrade_result_to_dict(obj: Any) -> dict[str, Any]:
    """Serialise dataclasses from upgrade_pipeline."""
    return asdict(obj)
