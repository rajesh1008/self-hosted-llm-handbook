"""Framework 3: the sovereignty control map (Chapter 4).

The map answers one question per workload: what must "sovereign" mean here, and what evidence proves it.
It separates three properties that are often treated as one:

  residency               where the data is stored and processed (a location fact)
  data sovereignty        which legal systems can compel a party that holds or can read the data
                          to produce it (the "compulsion set")
  operational sovereignty who other than the firm can change the model, the runtime or the control plane,
                          or stop the service, and how long it takes the firm to restore the service elsewhere
                          (the "exit time")

For each deployment, every one of Chapter 2's seven layers gets an owner (the holder code from
shlh.deploy.modes.MATRIX), a control and the evidence for it, graded on a five-step ladder. A claim
is only as strong as the weakest evidence among the layers it rests on.

This is the book's proposal, not a legal test. Jurisdictions are coded at the level the case needs
("EU", "DE", "IN", "US"); a real assessment is made by counsel for the firm's own contracts.
"""
from __future__ import annotations
from dataclasses import dataclass, field

from shlh.deploy.modes import LAYERS, MATRIX

# Evidence ladder, weakest to strongest
EVIDENCE = ["missing", "claimed", "contractual", "attested", "verified"]
EVIDENCE_MEANING = {
    "missing": "nothing on file",
    "claimed": "provider documentation, marketing or a sales answer",
    "contractual": "a signed clause the firm can enforce",
    "attested": "an independent audit report whose scope covers the property",
    "verified": "the firm tested it itself (configuration read, packet capture, key ownership)",
}
# Which layers each property rests on
PROPERTY_LAYERS = {
    "residency": ("data", "compute", "jurisdiction"),
    "data_sovereignty": ("data", "jurisdiction", "control_plane"),
    "operational": ("weights", "runtime", "control_plane", "supply_chain"),
}


def rank(level: str) -> int:
    return EVIDENCE.index(level)


@dataclass(frozen=True)
class Party:
    """Anyone in the request path or behind it.

    jurisdictions: where the party is established or has staff with technical access to the data.
    parent: jurisdictions of an ultimate parent that could be ordered to make the party produce data.
    parent_reach: "direct" (the parent controls the data or the systems), "contested" (a ring-fenced
                  subsidiary; whether the parent's law reaches through it is disputed), or "none".
    can_change: layers the party can change without the firm's consent (for example an unpinned model).
    """
    name: str
    jurisdictions: tuple
    reads_plaintext: bool = False
    holds_data: bool = False
    parent: tuple = ()
    parent_reach: str = "none"
    can_change: tuple = ()
    can_stop: bool = False
    is_firm: bool = False


@dataclass
class Requirement:
    """What the workload's owner says sovereignty must mean (written and signed, not inferred)."""
    residency: set
    compulsion_allowed: set | None = None   # None: data sovereignty not required for this workload
    contested_ok: bool = True
    max_external_changers: int | None = None
    max_exit_days: float | None = None
    min_evidence: str = "contractual"
    basis: str = ""


@dataclass
class Deployment:
    key: str
    workload: str
    mode: str                      # a key of shlh.deploy.modes.MATRIX
    label: str
    processing: tuple              # locations where plaintext is processed
    storage: tuple                 # locations where data rests beyond the request
    parties: list
    cells: dict                    # layer -> (control, evidence text, evidence level)
    exit_steps: list = field(default_factory=list)   # (step, working days)


def compulsion_set(parties: list) -> dict:
    """Jurisdiction -> 'direct' or 'contested' for every legal system that can compel someone who holds
    or can read the data. The firm's own jurisdictions are included: a firm cannot remove its own law."""
    out: dict = {}
    for p in parties:
        if not (p.reads_plaintext or p.holds_data or p.is_firm):
            continue
        for j in p.jurisdictions:
            out[j] = "direct"
        if p.parent_reach in ("direct", "contested"):
            for j in p.parent:
                if out.get(j) != "direct":
                    out[j] = p.parent_reach
    return dict(sorted(out.items()))


def external_changers(parties: list) -> list:
    return [p.name for p in parties if p.can_change and not p.is_firm]


def external_stoppers(parties: list) -> list:
    return [p.name for p in parties if p.can_stop and not p.is_firm]


def exit_days(dep: Deployment) -> float:
    return float(sum(d for _, d in dep.exit_steps))


def weakest(dep: Deployment, prop: str) -> str:
    """Weakest-link rule: a property's evidence is the minimum over the layers it rests on."""
    levels = [dep.cells[layer][2] for layer in PROPERTY_LAYERS[prop]]
    return min(levels, key=rank)


def evaluate(dep: Deployment, req: Requirement) -> dict:
    """Verdict per property: pass, fail, unknown (with the reason), or not required."""
    v = {}
    need = rank(req.min_evidence)
    # residency
    places = set(dep.processing) | set(dep.storage)
    if not places <= req.residency:
        v["residency"] = ("fail", "data outside " + "/".join(sorted(req.residency)) + ": " + "/".join(sorted(places - req.residency)))
    elif not places:
        v["residency"] = ("unknown", "no processing or storage location declared")
    elif rank(weakest(dep, "residency")) < need:
        v["residency"] = ("unknown", f"location stated but evidence only '{weakest(dep, 'residency')}'")
    else:
        v["residency"] = ("pass", "/".join(sorted(places)))
    # data sovereignty
    cs = compulsion_set(dep.parties)
    if req.compulsion_allowed is None:
        v["data_sovereignty"] = ("not required", ", ".join(f"{j} ({r})" for j, r in cs.items()))
    else:
        direct_out = sorted(j for j, r in cs.items() if r == "direct" and j not in req.compulsion_allowed)
        contested_out = sorted(j for j, r in cs.items() if r == "contested" and j not in req.compulsion_allowed)
        if direct_out:
            v["data_sovereignty"] = ("fail", "compellable under " + ", ".join(direct_out))
        elif contested_out and not req.contested_ok:
            v["data_sovereignty"] = ("unknown", "reach of " + ", ".join(contested_out) + " law through the parent is contested")
        elif not cs:
            v["data_sovereignty"] = ("unknown", "no relevant party jurisdictions declared")
        elif rank(weakest(dep, "data_sovereignty")) < need:
            v["data_sovereignty"] = ("unknown", f"evidence only '{weakest(dep, 'data_sovereignty')}'")
        else:
            v["data_sovereignty"] = ("pass", ", ".join(f"{j} ({r})" for j, r in cs.items()))
    # operational sovereignty
    ch = external_changers(dep.parties)
    ex = exit_days(dep)
    problems = []
    if req.max_external_changers is not None and len(ch) > req.max_external_changers:
        problems.append("can be changed by " + ", ".join(ch))
    if req.max_exit_days is not None and ex > req.max_exit_days:
        problems.append(f"exit {ex:.0f} working days > {req.max_exit_days:.0f}")
    if req.max_external_changers is None and req.max_exit_days is None:
        v["operational"] = ("not required", f"exit {ex:.0f} days; changers: {', '.join(ch) or 'none'}")
    elif problems:
        v["operational"] = ("fail", "; ".join(problems))
    elif req.max_exit_days is not None and not dep.exit_steps:
        v["operational"] = ("unknown", "exit procedure not supplied")
    elif rank(weakest(dep, "operational")) < need:
        v["operational"] = ("unknown", f"evidence only '{weakest(dep, 'operational')}'")
    else:
        v["operational"] = ("pass", f"exit {ex:.0f} days; changers: {', '.join(ch) or 'none'}")
    return v


def map_rows(dep: Deployment) -> list:
    """One row per layer: holder code (Chapter 2), control, evidence, level."""
    rows = []
    for layer in LAYERS:
        holder, reason = MATRIX[dep.mode][layer]
        control, evidence, level = dep.cells[layer]
        rows.append({"deployment": dep.key, "mode": dep.mode, "layer": layer, "holder": holder,
                     "control": control, "evidence": evidence, "level": level})
    return rows


# ---------------------------------------------------------------------------
# Pricing operational sovereignty: exit time as insurance
# ---------------------------------------------------------------------------
def expected_exit_cost(lam_per_year: float, exit_working_days: float, cost_per_day: float) -> float:
    """Expected yearly cost of forced exits: rate x duration x cost of each day spent on the fallback."""
    return lam_per_year * exit_working_days * cost_per_day


def breakeven_rate(extra_usd_per_month: float, days_saved: float, cost_per_day: float) -> float:
    """Forced exits per year at which paying extra_usd_per_month to shorten the exit by days_saved breaks even:
    lambda* = 12 x premium / (days saved x cost per day)."""
    if days_saved <= 0 or cost_per_day <= 0:
        return float("inf")
    return 12.0 * extra_usd_per_month / (days_saved * cost_per_day)


# ---------------------------------------------------------------------------
# Export-control arithmetic (US EAR, ECCN 3A090 definition of TPP)
# ---------------------------------------------------------------------------
def tpp(dense_tflops: float, bit_length: int) -> float:
    """Total processing performance = 2 x MacTOPS x bit length. One multiply-accumulate is two floating-point
    operations, so 2 x MacTOPS equals the dense TFLOPS rating and TPP = dense TFLOPS x bit length."""
    return dense_tflops * bit_length


def gpus_at_threshold(threshold_tpp: float, per_gpu_tpp: float) -> float:
    return threshold_tpp / per_gpu_tpp
