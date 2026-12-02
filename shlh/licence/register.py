"""The licence register and clause checker (Chapter 6).

A licence is read once, clause by clause, into a `LicenceTerms` record. A planned use is described once
as a `UseProfile`. `check()` walks every clause against the use and returns one verdict per clause:

    ok          the clause does not bite on this use
    obligation  the use is allowed and the clause asks for something (a notice, a display, a threshold to watch)
    review      the text leaves the answer open for this use; a qualified person must decide and record it
    blocked     the use is not allowed under this licence as it stands (a separate agreement or another model)

The overall verdict is the worst clause verdict. Nothing here is legal advice: the checker makes the
reading explicit and repeatable, so counsel reviews a short list of open questions instead of a whole file.

The clause logic follows the texts opened for this book (source register S-0043 and S-0055 to S-0075). Where two
licences share a definition but differ in one word (Kimi K3 and Mistral Large 4 define "internal use"
differently), the difference is a field, so the checker cannot blur it.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
from math import isfinite

ORDER = {"ok": 0, "obligation": 1, "review": 2, "blocked": 3}

# Ways a third party can reach a model. The MaaS clauses in Kimi K3 and Mistral Large 4 turn on whether a
# third party gets access to inference with "meaningful control over the inputs, parameters, or training data",
# and both exclude "end-user products" with capabilities embedded in "specific features or harnesses".
ACCESS = {
    "none":          "only the organisation's own staff and systems use the model",
    "outputs":       "third parties receive outputs produced by the organisation's own pipelines",
    "feature":       "third parties supply documents to a fixed feature (upload an invoice, get fields back)",
    "freeform":      "third parties type free prompts into a product the organisation runs (a chat box)",
    "api":           "third parties call the model with their own prompts and parameters (an inference API)",
}


@dataclass
class LicenceTerms:
    key: str
    name: str
    spdx: str | None                 # SPDX identifier where one exists
    osi_approved: bool               # the licence (not the model) is on the OSI-approved list
    covers: str                      # what the text says it covers: "weights+code", "weights", ...
    commercial: str                  # yes | conditional | no
    use_policy: str                  # none | law-only | incorporated (an AUP binds as licence terms) | linked
    notice_on_redistribution: bool   # copy of licence and notices must travel with copies
    change_notice: bool              # modified files must say they were changed (Apache-2.0 s4(b))
    display: dict | None = None      # {"trigger": "distribute-or-service"} or {"mau": .., "monthly_revenue": ..}
    name_prefix: bool = False        # derivative model names must start with the base name (Llama 3.1 s1.b.i)
    maas_revenue_12m: float | None = None   # MaaS needs a separate agreement above this combined revenue; 0 = always
    internal_excludes_outputs: bool = False  # "internal use" also requires that OUTPUTS stay inside (Kimi K3)
    scale_threshold_mau_at_release: float | None = None   # Llama 3.1 s2: measured once, on the release date
    patent_termination: str = "none"  # none | patent (Apache s3) | patent-or-copyright-incl-output (NVIDIA s2)
    indemnity: bool = False          # licensee indemnifies the licensor against third-party claims
    governing_law: str | None = None
    export_clause: bool = False
    output_claim: str = "silent"     # silent | disclaimed (licensor claims no ownership of outputs)
    sources: str = ""
    notes: str = ""

    def eu_foss_reading(self) -> tuple[str, str]:
        """Read the licence against the Commission's guideline tests for Art. 53(2) AI Act (S-0068, S-0069).

        The guidelines (as reported) reject licences that restrict use to non-commercial or research purposes
        or add scale thresholds requiring additional licensing. This reading concerns the PROVIDER's exemption;
        a deployer like Saffron Ledger is affected only if it becomes a provider (Chapter 101).
        """
        if self.commercial == "no":
            return "fails", "non-commercial or research-only restriction"
        if self.scale_threshold_mau_at_release is not None:
            return "fails", "user-scale threshold requiring an additional licence"
        if self.maas_revenue_12m is not None:
            return "doubtful", "a class of commercial use (MaaS) needs a separate licence"
        if self.use_policy == "incorporated":
            return "doubtful", "an incorporated use policy restricts permitted purposes"
        return "meets on its face", "access, use, modification and distribution granted without stated limits"


@dataclass
class UseProfile:
    key: str
    org: str
    description: str
    access: str                      # one of ACCESS
    revenue_12m: float | None        # combined revenue of the licensee and affiliates, trailing 12 months, USD
    product_mau: float | None = 0.0
    product_monthly_revenue: float | None = 0.0
    mau_at_release: float | None = None      # for snapshot thresholds measured on a version's release date
    distributes_weights: bool = False   # ships the weights or a derivative to anyone outside
    trains_on_outputs: bool = False     # uses this model's outputs to train another model
    trained_model_shared: bool = False  # that trained model is distributed or made available
    modifies_files: bool = False        # fine-tunes or edits files it then distributes
    osi_only: bool = False              # an organisational rule: OSI-approved licences only
    accepts_indemnity: bool = False     # counsel has approved indemnities of this kind


def check(lic: LicenceTerms, use: UseProfile) -> list[tuple[str, str, str]]:
    """Return [(clause, verdict, reason)] for one licence and one use."""
    if use.access not in ACCESS:
        raise ValueError('unknown access class')
    for value in (use.revenue_12m, use.product_mau, use.product_monthly_revenue, use.mau_at_release):
        if value is not None and (not isinstance(value,(int,float)) or isinstance(value,bool) or not isfinite(value) or value<0):
            raise ValueError('invalid usage measure')
    out = []
    add = lambda c, v, r: out.append((c, v, r))

    # Organisational rule first: a gate, decided by the rule's text.
    if use.osi_only:
        add("org rule: OSI only", "ok" if lic.osi_approved else "blocked",
            "licence is OSI-approved" if lic.osi_approved else f"{lic.name} is not an OSI-approved licence")

    # Commercial grant
    add("commercial use", {"yes": "ok", "conditional": "ok", "no": "blocked"}[lic.commercial],
        {"yes": "granted", "conditional": "granted subject to the clauses below", "no": "not granted"}[lic.commercial])

    # Use policy
    if lic.use_policy == "incorporated":
        add("use policy", "review", "an acceptable-use policy is part of the licence; check the use against each item")
    elif lic.use_policy == "linked":
        add("use policy", "review", "a prohibited-use policy is linked; confirm the use and record the version read")
    elif lic.use_policy == "law-only":
        add("use policy", "ok", "restates the duty to obey applicable law")
    else:
        add("use policy", "ok", "none")

    # Redistribution duties: these attach to copies, not to serving
    if use.distributes_weights:
        if lic.notice_on_redistribution:
            add("notices on copies", "obligation", "ship the licence text and notices with every copy")
        if lic.change_notice and use.modifies_files:
            add("change notices", "obligation", "mark modified files as changed")
    else:
        add("notices on copies", "ok", "no copies leave the organisation; serving is not distribution under this text")

    # Display attribution
    if lic.display:
        if lic.display.get("trigger") == "distribute-or-service":
            if use.distributes_weights or use.access != "none":
                add("display attribution", "obligation", "display the required wording where the product is described")
            else:
                add("display attribution", "ok", "nothing is distributed or made available")
        else:
            internal = use.access == "none" or (use.access == "outputs" and not lic.internal_excludes_outputs)
            big = ((use.product_mau is not None and use.product_mau > lic.display["mau"])
                   or (use.product_monthly_revenue is not None and use.product_monthly_revenue > lic.display["monthly_revenue"]))
            if internal:
                add("display attribution", "ok", "internal use is exempt")
            elif big:
                add("display attribution", "obligation", "product above the display threshold: show the model name")
            elif use.product_mau is None or use.product_monthly_revenue is None:
                add("display attribution", "review", "product scale evidence incomplete; verify threshold")
            else:
                add("display attribution", "ok", "product at or below the display threshold (watch it)")

    # Name prefix for models trained on this model or its outputs
    if lic.name_prefix and use.trains_on_outputs:
        add("derivative name", "obligation" if use.trained_model_shared else "ok",
            "a model trained on it or its outputs and made available must carry the prefix"
            if use.trained_model_shared else "trained model stays inside")

    # Model-as-a-service
    if lic.maas_revenue_12m is not None:
        internal = use.access == "none" or (use.access == "outputs" and not lic.internal_excludes_outputs)
        if internal:
            add("model as a service", "ok", "internal use is exempt")
        elif use.access in ("outputs", "feature"):
            add("model as a service", "ok",
                "not MaaS: third parties do not control inference" if use.access == "outputs"
                else "excluded: capability embedded in a specific feature")
        elif use.access == "freeform":
            add("model as a service", "review", "free prompts give some control over inputs; does the 'harness' exclusion apply?")
        else:
            if lic.maas_revenue_12m == 0:
                add("model as a service", "blocked", "separate agreement required for MaaS regardless of revenue")
            elif use.revenue_12m is None:
                add("model as a service", "review", "combined trailing revenue unknown; obtain evidence")
            elif use.revenue_12m > lic.maas_revenue_12m:
                add("model as a service", "blocked",
                    f"MaaS with revenue USD {use.revenue_12m/1e6:.1f}M > USD {lic.maas_revenue_12m/1e6:.0f}M: separate agreement first")
            else:
                add("model as a service", "obligation",
                    f"MaaS at or below USD {lic.maas_revenue_12m/1e6:.0f}M trailing 12-month revenue: monitor monthly")

    # Snapshot scale threshold
    if lic.scale_threshold_mau_at_release is not None:
        add("scale threshold", "review" if use.mau_at_release is None else ("blocked" if use.mau_at_release > lic.scale_threshold_mau_at_release else "ok"),
            "measured once, on the version's release date; unknown must be verified")

    # Patent and litigation termination
    if lic.patent_termination == "patent":
        add("litigation termination", "ok", "condition only: suing over patents in the work ends the patent licence")
    elif lic.patent_termination.startswith("patent-or-copyright"):
        add("litigation termination", "review", "suing over patents or copyright in the work or its output ends the licence")

    if lic.indemnity:
        add("indemnity", "ok" if use.accepts_indemnity else "review",
            "licensee indemnifies the licensor against third-party claims; counsel "
            + ("has approved" if use.accepts_indemnity else "must approve"))
    if lic.governing_law:
        add("governing law", "ok", lic.governing_law)
    if lic.export_clause:
        add("export and sanctions", "obligation", "comply with the named export and sanctions regimes")
    return out


def overall(results) -> str:
    return max((v for _, v, _ in results), key=ORDER.get, default="review")


def counts(results) -> dict:
    c = {k: 0 for k in ORDER}
    for _, v, _ in results:
        c[v] += 1
    return c


# --- Dataset licences for fine-tuning -------------------------------------------------------------------
@dataclass
class DatasetTerms:
    key: str
    terms: str
    commercial_training: str         # ok | obligation | review | blocked
    reason: str
    obligations: list = field(default_factory=list)


def dataset_verdict(d: DatasetTerms, commercial: bool = True) -> tuple[str, str]:
    if not commercial and d.commercial_training == "blocked":
        return "review", "commercial restriction does not establish permission for this non-commercial use"
    return d.commercial_training, d.reason


# --- Thresholds measured over a rolling window -----------------------------------------------------------
def trailing_sums(monthly: list[float], window: int = 12) -> list[float]:
    """Trailing sums: element i is the sum of months i-window+1 .. i (None until a full window exists)."""
    if type(window) is not int or window <= 0 or any(isinstance(m,bool) or not isfinite(m) or m<0 for m in monthly):
        raise ValueError("invalid revenue series or window")
    out, s = [], 0.0
    for i, m in enumerate(monthly):
        s += m
        if i >= window:
            s -= monthly[i - window]
        out.append(s if i >= window - 1 else None)
    return out


def first_crossing(values, limit):
    for i, v in enumerate(values):
        if v is not None and v > limit:
            return i
    return None


def geometric_months(r0: float, g: float, months: int) -> list[float]:
    return [r0 * (1 + g) ** i for i in range(months)]


# --- Licence text fingerprints -------------------------------------------------------------------------
def fingerprint(text: str) -> str:
    """sha256 of a licence file after normalising line endings and trailing spaces.

    The register stores the fingerprint of the LICENSE file at the pinned revision, next to the weight
    manifest from Chapter 4. A refresh recomputes it; any change sends the entry back to review.
    """
    norm = "\n".join(line.rstrip(" \t") for line in text.replace("\r\n", "\n").split("\n")).rstrip("\n") + "\n"
    return hashlib.sha256(norm.encode()).hexdigest()


def raw_fingerprint(data: bytes) -> str:
    """Byte identity for the immutable reviewed licence artifact."""
    return hashlib.sha256(data).hexdigest()


def review_breakeven_months(review_cost: float, monthly_advantage: float, rereview_cost_per_year: float = 0.0) -> float | None:
    """Months of a custom-licensed model's advantage needed to repay its licence review.

    Advantage per month a net of the amortised re-review cost (re-review per year / 12) must be positive.
    """
    net = monthly_advantage - rereview_cost_per_year / 12
    return None if net <= 0 else review_cost / net
