"""Saffron Ledger and Aldermoor (fictional): inputs to the Chapter 4 sovereignty control map.

Every party, clause and evidence level below is a case fact or a case assumption (recorded in
00-plan/case-ledger.md). Provider categories are generic. Where a real offering is used as an example of a
category (a sovereign cloud partition, S-0017 and S-0035), its properties enter only at the level the source
supports: "claimed" for documentation until a contract or audit report is on file.
Jurisdiction codes: IN India, EU European Union (any member state), DE Germany, US United States.
"""
from __future__ import annotations
from shlh.sovereignty.control_map import Deployment, Party, Requirement

FIRM_IN = Party("Saffron Ledger (Pune, Bengaluru)", ("IN",), reads_plaintext=True, holds_data=True, is_firm=True)
FIRM_DE = Party("Aldermoor (Leipzig)", ("DE",), reads_plaintext=True, holds_data=True, is_firm=True)

# ---------------------------------------------------------------------------
# Requirements, as the data owners wrote them (case facts set in Chapters 3 and 4)
# ---------------------------------------------------------------------------
REQ = {
    "contract_review_eu": Requirement(
        residency={"EU"}, compulsion_allowed={"EU", "IN"}, contested_ok=False,
        max_exit_days=30, min_evidence="contractual",
        basis=("Leena Kapoor's policy: EU clients' contracts processed in the EU. Tomás Ferreira's questionnaire "
               "(November 2026): name every legal system that could compel disclosure; Saffron's own access from India "
               "is already covered by the client's agreement with Saffron. Client continuity clause: service restored "
               "within 30 working days of a supplier failure.")),
    "tax_notice_triage": Requirement(
        residency={"IN", "EU", "US"}, compulsion_allowed=None, min_evidence="contractual",
        basis=("Leena Kapoor's policy: contracted processor, DPO-approved region, zero retention. No data-sovereignty "
               "requirement today; DPDP Rule 15 lets the Central Government set requirements on making data available "
               "to a foreign State, so the compulsion set is recorded for the day such an order is made.")),
    "records_airgap": Requirement(
        residency={"DE"}, compulsion_allowed={"DE", "EU"}, contested_ok=False, max_external_changers=0,
        min_evidence="verified",
        basis="Aldermoor's segment rule: no external network path, no party outside the firm can change what runs, proven by test."),
    "coding_hints_partition": Requirement(
        residency={"DE", "EU"}, compulsion_allowed={"DE", "EU"}, contested_ok=True, max_exit_days=60,
        min_evidence="contractual",
        basis=("Aldermoor DPO: pseudonymised clinical-coding prompts may run in a sovereign cloud partition; contested "
               "parent reach accepted with a recorded transfer-impact note; exit within 60 working days.")),
}

CLOSED_API_EXIT = [("choose a replacement model and vendor", 5), ("contract with EU processing addendum", 20),
                   ("port prompts and output templates", 5), ("re-run 300-contract golden set and review", 10),
                   ("shadow week", 5)]
OPEN_EXIT_NO_STANDBY = [("contract a second EU host", 20), ("deploy the same pinned weights and engine", 2),
                        ("smoke test on 50 contracts", 2)]
OPEN_EXIT_STANDBY = [("deploy the same pinned weights and engine", 2), ("smoke test on 50 contracts", 2)]
API_EXIT_PREQUALIFIED = [("switch the gateway route to the second vendor", 1), ("smoke test on 50 contracts", 2)]


def saffron_contract_review():
    vendor = Party("frontier vendor (EU processing tier)", ("EU",), reads_plaintext=True, holds_data=False,
                   parent=("US",), parent_reach="direct", can_change=("weights", "runtime"), can_stop=True)
    api = Deployment(
        "cr_api_eu", "contract_review_eu", "frontier_api", "Frontier API, EU processing",
        processing=("EU",), storage=(), parties=[FIRM_IN, vendor],
        cells={
            "data": ("EU processing addendum; zero retention for this tier", "signed addendum (case)", "contractual"),
            "weights": ("none: closed model, vendor retires versions on notice", "deprecation policy page (S-0024)", "claimed"),
            "compute": ("vendor's EU data centres", "addendum names EU processing locations", "contractual"),
            "runtime": ("vendor's stack", "none", "missing"),
            "control_plane": ("Saffron gateway in front; vendor console and support access behind", "support-access location not stated", "missing"),
            "supply_chain": ("vendor statement of model provenance", "model card", "claimed"),
            "jurisdiction": ("EU entity; US parent operates the service", "addendum; parent is the contracting party's owner", "contractual"),
        },
        exit_steps=CLOSED_API_EXIT)
    us_host = Party("managed endpoint provider (US-headquartered, EU region)", ("EU",), reads_plaintext=True,
                    parent=("US",), parent_reach="direct", can_change=("runtime",), can_stop=True)
    dedicated = Deployment(
        "cr_dedicated_eu", "contract_review_eu", "managed_dedicated", "Managed dedicated endpoint, EU region, US provider",
        processing=("EU",), storage=("EU",), parties=[FIRM_IN, us_host],
        cells={
            "data": ("zero retention; logs off at provider", "provider data-handling page", "claimed"),
            "weights": ("Saffron pins the revision and hash", "deployment manifest read back", "verified"),
            "compute": ("reserved GPUs in an EU region", "order form names the region", "contractual"),
            "runtime": ("provider engine, options chosen by Saffron", "provider release notes", "claimed"),
            "control_plane": ("Saffron gateway; provider autoscaler", "gateway config", "verified"),
            "supply_chain": ("Saffron's weights on provider's image", "image digest not exposed", "missing"),
            "jurisdiction": ("EU region of a US-headquartered provider", "order form", "contractual"),
        },
        exit_steps=OPEN_EXIT_NO_STANDBY)
    partition = Party("sovereign cloud partition (EU subsidiary, EU-resident operators)", ("EU",), reads_plaintext=True,
                      parent=("US",), parent_reach="contested", can_change=("weights", "runtime"), can_stop=True)
    sov = Deployment(
        "cr_partition_serverless", "contract_review_eu", "managed_serverless",
        "Open-weight model, serverless, in a sovereign cloud partition",
        processing=("EU",), storage=(), parties=[FIRM_IN, partition],
        cells={
            "data": ("no storage of inputs or outputs by default; not shared with the model provider", "provider blog (S-0035)", "claimed"),
            "weights": ("provider's copy of an Apache-2.0 model; version is the provider's choice", "model catalogue", "claimed"),
            "compute": ("partition's EU region only; no cross-region inference", "provider blog (S-0035)", "claimed"),
            "runtime": ("provider's stack", "none", "missing"),
            "control_plane": ("Saffron gateway; partition console operated in the EU", "provider launch post (S-0017)", "claimed"),
            "supply_chain": ("provider's build of the open model", "none", "missing"),
            "jurisdiction": ("EU legal entities; US ultimate parent", "provider launch post (S-0017)", "claimed"),
        },
        exit_steps=OPEN_EXIT_NO_STANDBY)
    eu_neo = Party("EU-headquartered GPU rental provider", ("EU",), reads_plaintext=True, can_stop=True)
    selfhost = Deployment(
        "cr_selfhost_eu", "contract_review_eu", "rented_gpu", "Saffron's engine on a rented GPU from an EU-headquartered provider",
        processing=("EU",), storage=("EU",), parties=[FIRM_IN, eu_neo],
        cells={
            "data": ("encrypted volumes, keys held by Saffron; no prompt logging at the host", "key-ownership test and host config read", "verified"),
            "weights": ("pinned revision, hash checked at load", "load log with sha256", "verified"),
            "compute": ("rented GPU in an EU data centre", "rental contract names the site", "contractual"),
            "runtime": ("Saffron's engine build, version pinned", "image digest in registry", "verified"),
            "control_plane": ("Saffron gateway and telemetry", "gateway config", "verified"),
            "supply_chain": ("Saffron's images on provider base image and driver", "driver version from provider", "contractual"),
            "jurisdiction": ("EU provider, no non-EU parent", "rental contract and company register", "contractual"),
        },
        exit_steps=OPEN_EXIT_NO_STANDBY)
    return [api, dedicated, sov, selfhost]


def saffron_triage():
    prov = Party("serverless open-weight provider (US-headquartered)", ("US",), reads_plaintext=True,
                 parent=("US",), parent_reach="direct", can_change=("weights", "runtime"), can_stop=True)
    dep = Deployment(
        "tn_serverless", "tax_notice_triage", "managed_serverless", "Serverless open-weight endpoint (ADR-0001)",
        processing=("US",), storage=(), parties=[FIRM_IN, prov],
        cells={
            "data": ("zero-retention clause (precondition in ADR-0001)", "clause to be signed", "missing"),
            "weights": ("provider's copy of gpt-oss-120B", "model catalogue", "claimed"),
            "compute": ("shared pool, approved region", "order form", "contractual"),
            "runtime": ("provider's stack", "none", "missing"),
            "control_plane": ("Saffron gateway, request records", "gateway config", "verified"),
            "supply_chain": ("provider's build of the open model", "none", "missing"),
            "jurisdiction": ("US provider", "order form", "contractual"),
        },
        exit_steps=[("point the gateway at another serverless host", 1), ("contract with zero retention", 15),
                    ("re-run 2,000-notice golden set", 3)])
    return [dep]


def aldermoor():
    cluster = Deployment(
        "al_airgap_cluster", "records_airgap", "own_cluster", "Self-operated node in the air-gapped segment (Leipzig)",
        processing=("DE",), storage=("DE",), parties=[FIRM_DE],
        cells={
            "data": ("no network path out of the segment", "egress proof (Lab 4.2) not yet run", "claimed"),
            "weights": ("imported through the one-way transfer station; sha256 checked against the signed manifest", "import log", "verified"),
            "compute": ("one node of eight H100-class GPUs in Aldermoor's Leipzig room", "asset register", "verified"),
            "runtime": ("engine image built outside, scanned, imported; offline flags set", "egress proof (Lab 4.2) not yet run", "claimed"),
            "control_plane": ("Aldermoor's own gateway inside the segment", "configuration read", "verified"),
            "supply_chain": ("mirrored images and weights with signed manifests", "manifest signatures checked", "verified"),
            "jurisdiction": ("German entity, German site", "company register, lease", "verified"),
        },
        exit_steps=[])
    hub = Party("public model hub (unpinned download at start-up)", ("US",), reads_plaintext=False,
                can_change=("weights",), can_stop=True)
    first_try = Deployment(
        "al_airgap_first_try", "records_airgap", "own_cluster", "First start-up attempt: engine fetches the model from a hub",
        processing=("DE",), storage=("DE",), parties=[FIRM_DE, hub],
        cells=dict(cluster.cells, runtime=("engine default: resolve model name on a public hub", "start-up log shows a hub lookup", "verified"),
                   supply_chain=("whatever revision the hub serves today", "none", "missing")),
        exit_steps=[])
    part = Party("sovereign cloud partition (EU subsidiary, EU-resident operators)", ("DE",), reads_plaintext=True,
                 parent=("US",), parent_reach="contested", can_change=("weights", "runtime"), can_stop=True)
    hints = Deployment(
        "al_partition_hints", "coding_hints_partition", "managed_serverless",
        "Clinical-coding hints, open-weight model in a sovereign cloud partition",
        processing=("DE",), storage=(), parties=[FIRM_DE, part],
        cells={
            "data": ("pseudonymised prompts; no storage by default", "provider blog (S-0035); contract in negotiation", "claimed"),
            "weights": ("provider's copy of an Apache-2.0 model", "model catalogue", "claimed"),
            "compute": ("partition region in Germany", "provider launch post (S-0017)", "claimed"),
            "runtime": ("provider's stack", "none", "missing"),
            "control_plane": ("Aldermoor gateway in front", "configuration read", "verified"),
            "supply_chain": ("provider's build", "none", "missing"),
            "jurisdiction": ("German entities; US ultimate parent (contested reach)", "provider launch post (S-0017)", "claimed"),
        },
        exit_steps=[("contract another EU host for the same open model", 30), ("deploy and smoke test", 5),
                    ("coder acceptance check", 5)])
    return [cluster, first_try, hints]


# ---------------------------------------------------------------------------
# Exit-time pricing for EU contract review (case assumptions)
# ---------------------------------------------------------------------------
EU_SHARE = 0.40                    # case fact (Chapter 3)
PRIMARY_CONTRACTS_PER_MONTH = 6000 # case ledger: monthly primary calls
WORKDAYS = 21
MANUAL_USD_PER_CONTRACT = 25.0     # ASSUMPTION: about 75 minutes of an associate at USD 20 an hour, loaded
# Monthly cost of keeping a second vendor qualified (ASSUMPTION): a quarterly 300-contract golden-set run on
# the second vendor at the incumbent's per-call cost, plus two engineer-days a quarter.
STANDBY_GPU_HOURS_PER_QUARTER = 8  # ASSUMPTION: minimum rental block for a quarterly evaluation run
ENGINEER_DAYS_PER_QUARTER = 2      # ASSUMPTION: keeping a fallback path deployable and tested
QUARTERLY_EVAL_CONTRACTS = 300     # the golden set the team can judge (Chapter 3)


def eu_vendor_api():
    """A closed-weight API from an EU-headquartered vendor with EU processing (generic case option)."""
    v = Party("EU-headquartered model vendor (closed weights)", ("EU",), reads_plaintext=True,
              can_change=("weights", "runtime"), can_stop=True)
    return Deployment(
        "cr_eu_vendor_api", "contract_review_eu", "frontier_api", "Closed-weight API from an EU-headquartered vendor",
        processing=("EU",), storage=(), parties=[FIRM_IN, v],
        cells={
            "data": ("zero retention, EU processing", "signed DPA (assumed obtainable)", "contractual"),
            "weights": ("closed; vendor retires versions", "deprecation policy", "claimed"),
            "compute": ("vendor's EU data centres", "DPA annex", "contractual"),
            "runtime": ("vendor's stack", "none", "missing"),
            "control_plane": ("Saffron gateway; vendor console", "DPA names EU support locations", "contractual"),
            "supply_chain": ("vendor statement", "model card", "claimed"),
            "jurisdiction": ("EU vendor, no non-EU parent", "company register", "contractual"),
        },
        exit_steps=CLOSED_API_EXIT)
