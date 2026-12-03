"""Google SRE multi-window, multi-burn-rate alerting and alert-fatigue simulator.

Implements Unit 96 (Consolidated Chapter 23.3-23.4) alerting engine:
- Exact sliding-window burn-rate evaluation (short + long windows, minimum-event guard)
- Closed-form detection latency and reset latency formulas
- 30-day (43,200-minute) synthetic alert-fatigue precision/recall benchmark comparing:
  1. Static cause-based / naive 1-minute threshold paging
  2. Single-window short-term burn-rate (5m only, 14.4x)
  3. Single-window long-term burn-rate (1h only, 14.4x)
  4. Multi-window, multi-burn-rate (MWMBR: 14.4x 5m/1h page, 6x 30m/6h page, 1x 6h/3d ticket)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class BurnRateRule:
    """Multi-window burn-rate alerting rule."""

    name: str
    severity: str  # "page" or "ticket"
    burn_rate_threshold: float
    long_window_minutes: int
    short_window_minutes: int
    budget_consumption_pct_30d: float

    def __post_init__(self) -> None:
        if self.severity not in ("page", "ticket"):
            raise ValueError("severity must be 'page' or 'ticket'")
        if self.burn_rate_threshold <= 0:
            raise ValueError("burn_rate_threshold must be > 0")
        if self.long_window_minutes <= 0 or self.short_window_minutes <= 0:
            raise ValueError("window lengths must be > 0")
        if self.short_window_minutes > self.long_window_minutes:
            raise ValueError("short_window_minutes must be <= long_window_minutes")


# Canonical Google SRE Workbook Ch. 5 multi-window, multi-burn-rate rules for a 30-day window.
DEFAULT_MWMBR_RULES: Tuple[BurnRateRule, ...] = (
    BurnRateRule(
        name="fast_burn_page",
        severity="page",
        burn_rate_threshold=14.4,
        long_window_minutes=60,
        short_window_minutes=5,
        budget_consumption_pct_30d=2.0,
    ),
    BurnRateRule(
        name="medium_burn_page",
        severity="page",
        burn_rate_threshold=6.0,
        long_window_minutes=360,
        short_window_minutes=30,
        budget_consumption_pct_30d=5.0,
    ),
    BurnRateRule(
        name="slow_burn_ticket",
        severity="ticket",
        burn_rate_threshold=1.0,
        long_window_minutes=4320,
        short_window_minutes=360,
        budget_consumption_pct_30d=10.0,
    ),
)


@dataclass(frozen=True)
class MinutePoint:
    """One minute of aggregated inference telemetry."""

    minute: int
    total_requests: int
    bad_requests: int
    kv_cache_util_pct: float = 55.0
    incident_id: Optional[str] = None
    incident_kind: Optional[str] = None  # "fast_burn", "medium_burn", "slow_burn", "transient_blip"


@dataclass(frozen=True)
class AlertEpisode:
    """Contiguous time interval during which an alert strategy is firing."""

    strategy: str
    severity: str
    rule_name: str
    start_minute: int
    end_minute: int  # inclusive
    peak_burn_rate: float


@dataclass(frozen=True)
class StrategyEvaluation:
    """Precision, recall, fatigue, and latency metrics for an alerting strategy."""

    strategy_name: str
    pages_fired: int
    tickets_fired: int
    true_positive_pages: int
    false_positive_pages: int
    incidents_page_worthy: int
    incidents_detected_by_page: int
    incidents_all_slo_threats: int
    incidents_detected_any: int
    page_precision: float
    page_recall: float
    page_f1: float
    overall_recall: float
    pages_per_week: float
    mean_detection_minutes: Optional[float]
    mean_reset_minutes: Optional[float]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def budget_fraction_consumed(
    burn_rate: float,
    window_minutes: float,
    slo_window_days: float = 30.0,
) -> float:
    """Fraction of the full SLO window's error budget consumed at burn_rate over window_minutes."""
    if slo_window_days <= 0 or window_minutes < 0 or burn_rate < 0:
        raise ValueError("Invalid inputs for budget_fraction_consumed")
    return burn_rate * (window_minutes / (slo_window_days * 1440.0))


def theoretical_detection_minutes(
    rule: BurnRateRule,
    slo_target: float,
    incident_error_rate: float,
) -> Optional[float]:
    """Closed-form time (minutes) for a sustained incident of error rate e to trigger rule from zero baseline.

    Returns None if incident_error_rate < burn_rate_threshold * (1 - slo_target).
    """
    if not (0.0 < slo_target < 1.0):
        raise ValueError("slo_target must be in (0, 1)")
    if not (0.0 <= incident_error_rate <= 1.0):
        raise ValueError("incident_error_rate must be in [0, 1]")
    err_threshold = rule.burn_rate_threshold * (1.0 - slo_target)
    if incident_error_rate < err_threshold:
        return None
    return rule.long_window_minutes * (err_threshold / incident_error_rate)


def theoretical_reset_minutes(
    rule: BurnRateRule,
    slo_target: float,
    incident_error_rate: float,
    use_short_window: bool = True,
) -> Optional[float]:
    """Closed-form time (minutes) after immediate recovery until the alert stops firing.

    Assumes the alert was firing at the moment of recovery. With a short window,
    clearing is governed by short_window_minutes * (1 - err_threshold / incident_error_rate).
    Without a short window, it is governed by long_window_minutes * (1 - err_threshold / incident_error_rate).
    """
    if not (0.0 < slo_target < 1.0):
        raise ValueError("slo_target must be in (0, 1)")
    if not (0.0 <= incident_error_rate <= 1.0):
        raise ValueError("incident_error_rate must be in [0, 1]")
    err_threshold = rule.burn_rate_threshold * (1.0 - slo_target)
    if incident_error_rate < err_threshold:
        return None
    w = rule.short_window_minutes if use_short_window else rule.long_window_minutes
    return w * (1.0 - err_threshold / incident_error_rate)


def rolling_burn_rates(
    bad_counts: Sequence[int],
    total_counts: Sequence[int],
    window_minutes: int,
    slo_target: float,
    min_events: int = 0,
) -> List[float]:
    """Compute exact sliding-window burn rate at each minute index using O(n) prefix sums."""
    n = len(bad_counts)
    if n != len(total_counts):
        raise ValueError("bad_counts and total_counts must have identical lengths")
    if window_minutes <= 0:
        raise ValueError("window_minutes must be > 0")
    if not (0.0 < slo_target < 1.0):
        raise ValueError("slo_target must be in (0, 1)")

    allowed_err = 1.0 - slo_target
    pref_bad = [0] * (n + 1)
    pref_tot = [0] * (n + 1)
    for i in range(n):
        pref_bad[i + 1] = pref_bad[i] + bad_counts[i]
        pref_tot[i + 1] = pref_tot[i] + total_counts[i]

    rates: List[float] = [0.0] * n
    for i in range(n):
        lo = max(0, i - window_minutes + 1)
        tot = pref_tot[i + 1] - pref_tot[lo]
        bad = pref_bad[i + 1] - pref_bad[lo]
        if tot == 0 or tot < min_events:
            rates[i] = 0.0
        else:
            rates[i] = (bad / tot) / allowed_err
    return rates


def extract_episodes(
    firing_mask: Sequence[bool],
    burn_series: Sequence[float],
    strategy: str,
    severity: str,
    rule_name: str,
) -> List[AlertEpisode]:
    """Collapse a per-minute boolean firing vector into contiguous AlertEpisode objects."""
    episodes: List[AlertEpisode] = []
    in_ep = False
    start = 0
    peak = 0.0
    for i, fired in enumerate(firing_mask):
        if fired and not in_ep:
            in_ep = True
            start = i
            peak = burn_series[i]
        elif fired and in_ep:
            if burn_series[i] > peak:
                peak = burn_series[i]
        elif not fired and in_ep:
            episodes.append(AlertEpisode(strategy, severity, rule_name, start, i - 1, peak))
            in_ep = False
            peak = 0.0
    if in_ep:
        episodes.append(AlertEpisode(strategy, severity, rule_name, start, len(firing_mask) - 1, peak))
    return episodes


def evaluate_mwmb_rules(
    series: Sequence[MinutePoint],
    slo_target: float = 0.999,
    rules: Sequence[BurnRateRule] = DEFAULT_MWMBR_RULES,
    min_short_events: int = 20,
) -> Dict[str, object]:
    """Evaluate a set of multi-window burn-rate rules across a minute-level telemetry series."""
    bad = [p.bad_requests for p in series]
    tot = [p.total_requests for p in series]
    n = len(series)

    rule_firing: Dict[str, List[bool]] = {}
    rule_episodes: Dict[str, List[AlertEpisode]] = {}
    rule_short_rates: Dict[str, List[float]] = {}
    rule_long_rates: Dict[str, List[float]] = {}

    any_page = [False] * n
    any_ticket = [False] * n
    max_page_burn = [0.0] * n
    max_ticket_burn = [0.0] * n

    for rule in rules:
        short_r = rolling_burn_rates(bad, tot, rule.short_window_minutes, slo_target, min_events=min_short_events)
        long_min = max(min_short_events, min(1000, rule.long_window_minutes * 5))
        long_r = rolling_burn_rates(bad, tot, rule.long_window_minutes, slo_target, min_events=long_min)
        fired = [
            (short_r[i] >= rule.burn_rate_threshold and long_r[i] >= rule.burn_rate_threshold)
            for i in range(n)
        ]
        rule_firing[rule.name] = fired
        rule_short_rates[rule.name] = short_r
        rule_long_rates[rule.name] = long_r
        rule_episodes[rule.name] = extract_episodes(fired, long_r, "mwmb", rule.severity, rule.name)
        for i in range(n):
            if fired[i]:
                if rule.severity == "page":
                    any_page[i] = True
                    max_page_burn[i] = max(max_page_burn[i], long_r[i])
                else:
                    any_ticket[i] = True
                    max_ticket_burn[i] = max(max_ticket_burn[i], long_r[i])

    page_episodes = extract_episodes(any_page, max_page_burn, "mwmb", "page", "any_page_rule")
    ticket_episodes = extract_episodes(any_ticket, max_ticket_burn, "mwmb", "ticket", "any_ticket_rule")

    return {
        "rule_firing": rule_firing,
        "rule_episodes": rule_episodes,
        "rule_short_rates": rule_short_rates,
        "rule_long_rates": rule_long_rates,
        "any_page_mask": any_page,
        "any_ticket_mask": any_ticket,
        "page_episodes": page_episodes,
        "ticket_episodes": ticket_episodes,
    }


def _score_strategy(
    name: str,
    page_episodes: Sequence[AlertEpisode],
    ticket_episodes: Sequence[AlertEpisode],
    incidents: Sequence[Dict[str, object]],
    total_minutes: int,
) -> StrategyEvaluation:
    """Compute episode-level precision, recall, F1, detection latency, and reset latency."""
    page_worthy = [inc for inc in incidents if inc["kind"] in ("fast_burn", "medium_burn")]
    all_threats = [inc for inc in incidents if inc["kind"] in ("fast_burn", "medium_burn", "slow_burn")]

    tp_pages = 0
    fp_pages = 0
    for ep in page_episodes:
        matched = False
        for inc in page_worthy:
            # Allow a small post-incident tail overlap so reset tail doesn't double-count as FP
            if ep.start_minute <= int(inc["end"]) + 5 and ep.end_minute >= int(inc["start"]):
                matched = True
                break
        if matched:
            tp_pages += 1
        else:
            fp_pages += 1

    detected_page = 0
    detect_latencies: List[float] = []
    reset_latencies: List[float] = []

    for inc in page_worthy:
        istart = int(inc["start"])
        iend = int(inc["end"])
        overlapping = [
            ep for ep in page_episodes if ep.start_minute <= iend + 5 and ep.end_minute >= istart
        ]
        if overlapping:
            detected_page += 1
            first_start = min(ep.start_minute for ep in overlapping)
            last_end = max(ep.end_minute for ep in overlapping)
            detect_latencies.append(float(max(0, first_start - istart)))
            reset_latencies.append(float(max(0, last_end - iend)))

    detected_any = 0
    all_eps = list(page_episodes) + list(ticket_episodes)
    for inc in all_threats:
        istart = int(inc["start"])
        iend = int(inc["end"])
        if any(ep.start_minute <= iend + 10 and ep.end_minute >= istart for ep in all_eps):
            detected_any += 1

    n_pages = len(page_episodes)
    precision = (tp_pages / n_pages) if n_pages > 0 else 1.0
    recall = (detected_page / len(page_worthy)) if page_worthy else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    overall_rec = (detected_any / len(all_threats)) if all_threats else 1.0
    weeks = total_minutes / (7.0 * 1440.0)
    pages_per_week = n_pages / weeks if weeks > 0 else 0.0

    mean_det = (sum(detect_latencies) / len(detect_latencies)) if detect_latencies else None
    mean_rst = (sum(reset_latencies) / len(reset_latencies)) if reset_latencies else None

    return StrategyEvaluation(
        strategy_name=name,
        pages_fired=n_pages,
        tickets_fired=len(ticket_episodes),
        true_positive_pages=tp_pages,
        false_positive_pages=fp_pages,
        incidents_page_worthy=len(page_worthy),
        incidents_detected_by_page=detected_page,
        incidents_all_slo_threats=len(all_threats),
        incidents_detected_any=detected_any,
        page_precision=round(precision, 4),
        page_recall=round(recall, 4),
        page_f1=round(f1, 4),
        overall_recall=round(overall_rec, 4),
        pages_per_week=round(pages_per_week, 2),
        mean_detection_minutes=round(mean_det, 2) if mean_det is not None else None,
        mean_reset_minutes=round(mean_rst, 2) if mean_rst is not None else None,
    )


def simulate_alert_fatigue_precision_recall(
    days: int = 30,
    slo_target: float = 0.999,
    seed: int = 20261203,
) -> Dict[str, object]:
    """Run a deterministic 30-day Tier T0 simulation comparing 4 alerting strategies.

    Models Saffron Ledger's shared inference cluster (~44 req/min average, ~1.90M req/month)
    experiencing realistic benign transient blips, KV-cache high-water marks without SLO breach,
    fast-burn incidents, medium-burn brownouts, and slow-burn degradations.
    """
    rng = random.Random(seed)
    total_minutes = days * 1440

    # Deterministic schedule of ground-truth events over 30 days (43,200 minutes)
    incidents: List[Dict[str, object]] = [
        # 4 fast-burn page-worthy incidents (each would burn >= 2% monthly budget quickly)
        {"id": "INC-F1", "kind": "fast_burn", "start": 2900, "end": 2925, "err_rate": 0.16, "kv": 96.5, "label": "KV-cache preemption storm"},
        {"id": "INC-F2", "kind": "fast_burn", "start": 11800, "end": 11818, "err_rate": 0.28, "kv": 62.0, "label": "NVIDIA Xid 79 GPU fault"},
        {"id": "INC-F3", "kind": "fast_burn", "start": 24100, "end": 24130, "err_rate": 0.12, "kv": 89.0, "label": "Gateway 429 retry cascade"},
        {"id": "INC-F4", "kind": "fast_burn", "start": 35600, "end": 35622, "err_rate": 0.22, "kv": 54.0, "label": "CUDA graph OOM crash loop"},
        # 2 medium-burn page-worthy brownouts (burn ~8x over 6 hours: missed by 14.4x-only, caught by 6x 30m/6h)
        {"id": "INC-M1", "kind": "medium_burn", "start": 17200, "end": 17560, "err_rate": 0.0085, "kv": 81.0, "label": "Prefix-cache hit-rate collapse"},
        {"id": "INC-M2", "kind": "medium_burn", "start": 30200, "end": 30580, "err_rate": 0.0082, "kv": 83.5, "label": "Cold-start weight-pull stall during scale-out"},
        # 2 slow-burn ticket-worthy degradations (burn ~1.6x-2.0x over 3 days -> ticket, not page)
        {"id": "INC-S1", "kind": "slow_burn", "start": 5000, "end": 8600, "err_rate": 0.0018, "kv": 74.0, "label": "Schema drift on Hindi tax notices"},
        {"id": "INC-S2", "kind": "slow_burn", "start": 37000, "end": 40800, "err_rate": 0.0017, "kv": 72.0, "label": "Gradual KV fragmentation leak"},
    ]

    # 18 benign transient blips (1-2 min micro-spikes or harmless high KV utilisation, no SLO threat)
    blip_starts = [
        700, 1950, 4200, 9100, 10400, 13200, 15100, 19300, 20800,
        22400, 25900, 27400, 28800, 32100, 33800, 34900, 41500, 42400,
    ]
    blips: List[Dict[str, object]] = []
    for idx, st in enumerate(blip_starts):
        if idx % 2 == 0:
            # 2-minute brief error micro-spike (3.5% error for 2 min -> consumes < 0.01% of 30d budget)
            blips.append({"id": f"BLIP-{idx+1}", "kind": "transient_blip", "start": st, "end": st + 1, "err_rate": 0.045, "kv": 76.0})
        else:
            # 12-minute harmless high-KV utilisation burst (88-92% KV full, zero errors -> classic cause-based false page!)
            blips.append({"id": f"BLIP-{idx+1}", "kind": "transient_blip", "start": st, "end": st + 11, "err_rate": 0.0002, "kv": 90.5})

    # Map each minute to active event
    minute_event: Dict[int, Dict[str, object]] = {}
    for ev in incidents + blips:
        for m in range(int(ev["start"]), min(total_minutes, int(ev["end"]) + 1)):
            # Prefer higher-severity incident if overlapping
            if m not in minute_event or float(ev["err_rate"]) > float(minute_event[m]["err_rate"]):
                minute_event[m] = ev

    series: List[MinutePoint] = []
    for m in range(total_minutes):
        # Smooth diurnal load wave centred at 44 req/min (~1.90M/month)
        tod_rad = 2.0 * math.pi * ((m % 1440) / 1440.0)
        mean_rpm = 44.0 + 18.0 * math.sin(tod_rad - 1.2)
        req_count = max(18, int(round(mean_rpm + rng.gauss(0.0, 3.0))))

        ev = minute_event.get(m)
        if ev is not None:
            p_err = float(ev["err_rate"])
            kv = float(ev["kv"]) + rng.gauss(0.0, 1.2)
            inc_id = str(ev["id"])
            inc_kind = str(ev["kind"])
        else:
            p_err = 0.00018
            kv = 58.0 + 12.0 * max(0.0, math.sin(tod_rad - 1.2)) + rng.gauss(0.0, 3.0)
            inc_id = None
            inc_kind = None

        # Binomial draw for bad_requests
        bad_count = sum(1 for _ in range(req_count) if rng.random() < p_err)
        series.append(
            MinutePoint(
                minute=m,
                total_requests=req_count,
                bad_requests=bad_count,
                kv_cache_util_pct=round(max(10.0, min(99.9, kv)), 1),
                incident_id=inc_id,
                incident_kind=inc_kind,
            )
        )

    bad = [p.bad_requests for p in series]
    tot = [p.total_requests for p in series]
    kv_series = [p.kv_cache_util_pct for p in series]

    # Strategy 1: Static cause-based + 1m error threshold
    # Page if (1m error >= 2.5% with >= 2 bad requests) OR (KV util >= 87% for 3 consecutive min)
    r_1m = rolling_burn_rates(bad, tot, 1, slo_target, min_events=10)
    static_mask = [False] * total_minutes
    kv_consec = 0
    for i in range(total_minutes):
        if kv_series[i] >= 87.0:
            kv_consec += 1
        else:
            kv_consec = 0
        if (r_1m[i] >= 25.0 and bad[i] >= 2) or kv_consec >= 3:
            static_mask[i] = True
    static_eps = extract_episodes(static_mask, r_1m, "static_cause_based", "page", "kv_or_1m_err")
    eval_static = _score_strategy("static_cause_based", static_eps, [], incidents, total_minutes)

    # Strategy 2: Single-window short-term burn rate (5m only, 14.4x)
    r_5m = rolling_burn_rates(bad, tot, 5, slo_target, min_events=20)
    sw5_mask = [v >= 14.4 for v in r_5m]
    sw5_eps = extract_episodes(sw5_mask, r_5m, "single_window_5m", "page", "5m_14.4x")
    eval_sw5 = _score_strategy("single_window_5m_14.4x", sw5_eps, [], incidents, total_minutes)

    # Strategy 3: Single-window long-term burn rate (1h only, 14.4x)
    r_1h = rolling_burn_rates(bad, tot, 60, slo_target, min_events=300)
    sw1h_mask = [v >= 14.4 for v in r_1h]
    sw1h_eps = extract_episodes(sw1h_mask, r_1h, "single_window_1h", "page", "1h_14.4x")
    eval_sw1h = _score_strategy("single_window_1h_14.4x", sw1h_eps, [], incidents, total_minutes)

    # Strategy 4: Full MWMBR (14.4x 5m/1h page + 6x 30m/6h page + 1x 6h/3d ticket)
    mwmb = evaluate_mwmb_rules(series, slo_target=slo_target, rules=DEFAULT_MWMBR_RULES, min_short_events=20)
    eval_mwmb = _score_strategy(
        "mwmb_multi_window",
        mwmb["page_episodes"],  # type: ignore[arg-type]
        mwmb["ticket_episodes"],  # type: ignore[arg-type]
        incidents,
        total_minutes,
    )
    fast_only_eval = _score_strategy(
        "mwmb_fast_rule_only",
        mwmb["rule_episodes"]["fast_burn_page"],  # type: ignore[index]
        [],
        [inc for inc in incidents if inc["kind"] == "fast_burn"],
        total_minutes,
    )

    # Extract a crisp 360-minute illustrative slice around BLIP-1 (700) and INC-F1 (2900) for Figure 96.2
    # Actually let's extract two compact slices: (a) fast-burn + blip demo slice around INC-F1,
    # and (b) medium-burn brownout around INC-M1.
    # Better yet, build a clean dedicated 360-minute deterministic trajectory excerpt for Figure 96.2
    # containing a 2-min transient spike at t=40, a 25-min 16% fast-burn outage at t=110..135,
    # and clean recovery through t=240, showing 5m vs 1h burn rates side-by-side!
    demo_n = 240
    demo_bad = [0] * demo_n
    demo_tot = [50] * demo_n
    for t in range(demo_n):
        if 40 <= t <= 41:
            demo_bad[t] = 3  # 6% error for 2 min (transient blip -> 60x on 1m, 24x on 5m, 2.0x on 1h!)
        elif 110 <= t <= 134:
            demo_bad[t] = 8  # 16% error for 25 min (fast-burn incident -> both 5m & 1h cross 14.4x!)
        else:
            demo_bad[t] = 0
    demo_5m = rolling_burn_rates(demo_bad, demo_tot, 5, slo_target, min_events=10)
    demo_1h = rolling_burn_rates(demo_bad, demo_tot, 60, slo_target, min_events=10)
    demo_mwmb_fire = [demo_5m[t] >= 14.4 and demo_1h[t] >= 14.4 for t in range(demo_n)]
    demo_1h_only_fire = [demo_1h[t] >= 14.4 for t in range(demo_n)]

    total_req_30d = sum(tot)
    total_bad_30d = sum(bad)

    return {
        "days": days,
        "total_minutes": total_minutes,
        "slo_target": slo_target,
        "total_requests_30d": total_req_30d,
        "total_bad_requests_30d": total_bad_30d,
        "observed_30d_availability": round(1.0 - total_bad_30d / total_req_30d, 6),
        "strategies": [
            eval_static.to_dict(),
            eval_sw5.to_dict(),
            eval_sw1h.to_dict(),
            eval_mwmb.to_dict(),
        ],
        "fast_rule_only_metrics": fast_only_eval.to_dict(),
        "mwmb_page_episodes": [asdict(ep) for ep in mwmb["page_episodes"]],  # type: ignore[union-attr]
        "mwmb_ticket_episodes": [asdict(ep) for ep in mwmb["ticket_episodes"]],  # type: ignore[union-attr]
        "figure_trajectory_demo": {
            "minutes": list(range(demo_n)),
            "burn_5m": [round(x, 2) for x in demo_5m],
            "burn_1h": [round(x, 2) for x in demo_1h],
            "mwmb_firing": demo_mwmb_fire,
            "single_1h_firing": demo_1h_only_fire,
            "blip_window": [40, 41],
            "incident_window": [110, 134],
            "threshold": 14.4,
        },
    }
