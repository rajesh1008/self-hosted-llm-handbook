"""Framework 2: the self-host decision ledger (Chapter 3).

The ledger has three layers, applied in order.

1. Hard gates. Residency, licence and modality, safety and review duties. A gate returns
   "pass", "fail" or "unknown". A failed gate removes the option whatever it costs; an
   unknown gate makes any decision for that option conditional on a named test.
   Gates are non-compensatory: no saving elsewhere can buy back a failed gate.
2. Money at volume. Running cost (per token or per GPU-hour), people (FTE x loaded cost),
   a vendor-change reserve (expected forced migrations x migration cost), and the cost of
   errors where a capability gap is assumed. Every term is in USD per month.
3. Weighted residual considerations that resist conversion to money: latency fit, control
   and ease of exit, each scored 1 to 5. They decide only between options whose monthly
   totals fall inside a tie band.

All prices and assumptions are inputs. Nothing here knows any vendor.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import random

HOURS_PER_MONTH = 730
GATE_VALUES = ("pass", "fail", "unknown")


@dataclass
class Option:
    """One way to run one workload."""
    key: str
    label: str
    mode: str                       # deployment mode code from Chapter 2 (1, 2, 3, 4, 5a, 5b, 6)
    pricing: str                    # "per_token" or "per_gpu_hour"
    gates: dict                     # gate name -> (value, evidence)
    # per-token pricing: USD per million tokens
    p_in: float = 0.0
    p_cached: float | None = None
    p_out: float = 0.0
    api_monthly_usd: float | None = None   # when the current bill is known exactly, use it at 1x
    # per-GPU-hour pricing
    gpu_hour_usd: float = 0.0
    capacity_tps: float = 0.0       # tokens per second one GPU sustains for this workload's mix
    target_util: float = 0.7
    min_gpus: int = 1
    # people and vendor change
    fte: float = 0.0
    forced_changes_per_year: float = 0.0
    migration_days: float = 0.0
    # assumed capability gap against the incumbent, as extra errors per call (0.01 = 1 point)
    error_gap: float = 0.0
    # residual considerations, 1 (poor) to 5 (good)
    latency_fit: int = 3
    control: int = 3
    exit_ease: int = 3

    def gate_state(self) -> str:
        vals = [v for v, _ in self.gates.values()]
        if "fail" in vals:
            return "fail"
        if "unknown" in vals:
            return "unknown"
        return "pass"


@dataclass
class Workload:
    key: str
    label: str
    calls: float                     # calls per month at 1x volume
    input_mtok: float
    cached_mtok: float
    output_mtok: float               # visible output plus reasoning
    sizing_tps: float                # load one must provision for at 1x (tokens per second)
    sizing_basis: str
    cost_per_error_usd: float
    cost_per_error_basis: str
    golden_feasible: int = 1000      # labelled examples the team can afford to judge for one comparison
    options: list = field(default_factory=list)


@dataclass
class Money:
    run: float
    people: float
    vendor_reserve: float
    errors: float
    gpus: int = 0

    @property
    def total(self) -> float:
        return self.run + self.people + self.vendor_reserve + self.errors


def gpus_needed(sizing_tps: float, capacity_tps: float, target_util: float, min_gpus: int = 1) -> int:
    return max(min_gpus, math.ceil(sizing_tps / (capacity_tps * target_util)))


def monthly_money(w: Workload, o: Option, volume: float, fte_month_usd: float,
                  include_errors: bool = True) -> Money:
    """USD per month for option o running workload w at `volume` times October's volume."""
    gpus = 0
    if o.pricing == "per_token":
        if o.api_monthly_usd is not None:
            run = o.api_monthly_usd * volume
        else:
            pc = o.p_in if o.p_cached is None else o.p_cached
            run = volume * ((w.input_mtok - w.cached_mtok) * o.p_in + w.cached_mtok * pc + w.output_mtok * o.p_out)
    elif o.pricing == "per_gpu_hour":
        gpus = gpus_needed(w.sizing_tps * volume, o.capacity_tps, o.target_util, o.min_gpus)
        run = gpus * o.gpu_hour_usd * HOURS_PER_MONTH
    else:
        raise ValueError(o.pricing)
    people = o.fte * fte_month_usd
    vendor = o.forced_changes_per_year * o.migration_days * (fte_month_usd / 21) / 12
    errors = (o.error_gap * w.calls * volume * w.cost_per_error_usd) if include_errors else 0.0
    return Money(run, people, vendor, errors, gpus)


def tolerable_gap(w: Workload, incumbent: Option, challenger: Option, volume: float, fte_month_usd: float) -> float:
    """Largest extra error rate per call at which the challenger still costs no more than the incumbent.

    g* = (incumbent total - challenger total, both without error cost) / (calls x volume x cost per error).
    For two per-token options both totals scale with volume, so g* does not depend on volume.
    For a per-GPU-hour challenger the fixed part is spread over more calls as volume grows, so g* rises.
    """
    a = monthly_money(w, incumbent, volume, fte_month_usd, include_errors=False).total
    b = monthly_money(w, challenger, volume, fte_month_usd, include_errors=False).total
    return (a - b) / (w.calls * volume * w.cost_per_error_usd)


def residual_score(o: Option, weights=(0.4, 0.4, 0.2)) -> float:
    wl, wc, we = weights
    return wl * o.latency_fit + wc * o.control + we * o.exit_ease


def examples_to_verify(gstar: float) -> float:
    """Fewest paired examples that could show an excess error rate below g* at about 95% confidence.

    Rule of three: if a challenger makes no extra error in n paired examples, the 95% upper bound on its
    excess error rate is about 3/n. So n must be at least 3/g*, and more if any extra error is seen.
    """
    return math.inf if gstar <= 0 else 3.0 / gstar


def decide(w: Workload, volume: float, fte_month_usd: float, weights=(0.4, 0.4, 0.2),
           tie_band_share: float = 0.10, tie_band_floor_usd: float = 300.0, incumbent_key: str = "api"):
    """Apply the three layers. Returns a dict with the ranked candidates and the decision.

    Rules, in order:
      1. drop options that fail a gate;
      2. drop options whose capability is unknown and whose tolerable gap g* against the incumbent
         would need more paired examples than the team can judge (w.golden_feasible): such a saving
         cannot be confirmed, so it cannot be banked;
      3. among the rest, every option within the tie band of the cheapest is a candidate;
      4. inside the band an option whose gates all pass beats one with unknown gates; then the higher
         residual score wins; then the lower cost.
    """
    inc = next((o for o in w.options if o.key == incumbent_key), None)
    rows = []
    for o in w.options:
        m = monthly_money(w, o, volume, fte_month_usd)
        r = {"option": o, "money": m, "gate": o.gate_state(), "score": residual_score(o, weights),
             "gstar": None, "verify_n": None, "verifiable": True}
        cap = o.gates.get("capability", ("pass", ""))[0]
        if inc is not None and o is not inc and cap == "unknown":
            gs = tolerable_gap(w, inc, o, volume, fte_month_usd)
            r["gstar"] = gs
            r["verify_n"] = examples_to_verify(gs)
            r["verifiable"] = r["verify_n"] <= w.golden_feasible
        rows.append(r)
    eligible = [r for r in rows if r["gate"] != "fail" and r["verifiable"]]
    eligible.sort(key=lambda r: r["money"].total)
    if not eligible:
        return {"rows": rows, "winner": None, "status": "no option passes the gates", "tie": [], "band": 0}
    cheapest = eligible[0]
    band = max(tie_band_floor_usd, tie_band_share * cheapest["money"].total)
    tie = [r for r in eligible if r["money"].total - cheapest["money"].total <= band]
    winner = max(tie, key=lambda r: (r["gate"] == "pass", r["score"], -r["money"].total))
    status = "decide" if winner["gate"] == "pass" else "conditional: test the unknown gates first"
    return {"rows": rows, "winner": winner, "status": status, "tie": tie, "band": band}


def weight_stability(w: Workload, volume: float, fte_month_usd: float, draws: int = 10_000, seed: int = 3):
    """Share of random weight vectors (uniform on the simplex) that leave the decision unchanged."""
    base = decide(w, volume, fte_month_usd)["winner"]
    if base is None:
        return 0.0
    rng = random.Random(seed)
    same = 0
    for _ in range(draws):
        e = [rng.expovariate(1.0) for _ in range(3)]
        s = sum(e)
        wts = tuple(x / s for x in e)
        r = decide(w, volume, fte_month_usd, weights=wts)["winner"]
        same += r["option"].key == base["option"].key
    return same / draws


def naive_scorecard(options, criteria_weights: dict, scores: dict) -> dict:
    """A compensatory weighted sum over all criteria, gates included as criteria (the method this chapter rejects)."""
    out = {}
    for o in options:
        out[o] = sum(criteria_weights[c] * scores[o][c] for c in criteria_weights)
    return out
