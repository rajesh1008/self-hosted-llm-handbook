"""Deployment modes, the control matrix and the responsibility inventory (Chapter 2).

The book defines self-hosting by who controls what. This module encodes:
  * seven deployment columns (the six modes of the commission, with mode 5 split into
    serverless and dedicated managed endpoints),
  * seven control layers,
  * who holds each layer in each mode, with a one-line reason,
  * an inventory of operating duties and who carries each one in each mode,
  * a small data-flow model that lists every operator who can read a prompt in plaintext.

Holder codes
  O  the organisation operates the layer and decides how it behaves
  S  shared: the organisation decides configuration; a provider operates what lies beneath under contract
  V  the vendor decides and operates; the organisation chooses among the vendor's options
  D  dispersed: the organisation nominally holds it, but on many devices, so control depends on device management
  X  not available to the organisation at any price (for example, the weights of a closed model)

These assignments describe typical arrangements, not any particular provider's contract.
Chapter 4 turns them into a sovereignty control map with evidence for each cell.
"""
from __future__ import annotations
from dataclasses import dataclass

MODES = [
    ("on_device", "1 On-device"),
    ("desk_side", "2 Desk-side"),
    ("rented_gpu", "3 Rented GPU, self-operated"),
    ("own_cluster", "4 Self-operated cluster"),
    ("managed_serverless", "5a Managed open-weight, serverless"),
    ("managed_dedicated", "5b Managed open-weight, dedicated"),
    ("frontier_api", "6 Commercial frontier API"),
]
MODE_IDS = [m for m, _ in MODES]
LAYERS = ["data", "weights", "compute", "runtime", "control_plane", "supply_chain", "jurisdiction"]

# (holder, reason) for every mode x layer
MATRIX = {
    "on_device": {
        "data": ("D", "prompts stay on each laptop; enforcement depends on device management"),
        "weights": ("D", "a copy of the open weights on every machine"),
        "compute": ("O", "company laptops, already paid for"),
        "runtime": ("D", "one engine install per laptop; versions drift unless managed"),
        "control_plane": ("D", "no central routing, quota or log unless the firm builds one"),
        "supply_chain": ("O", "the firm chooses the engine build and the weight source"),
        "jurisdiction": ("D", "follows the device, including when its owner travels"),
    },
    "desk_side": {
        "data": ("O", "prompts and logs stay on a machine in the office"),
        "weights": ("O", "one copy on a machine the firm owns"),
        "compute": ("O", "owned hardware"),
        "runtime": ("O", "the firm installs and configures the engine"),
        "control_plane": ("O", "the firm's own gateway and logs"),
        "supply_chain": ("O", "the firm chooses every component"),
        "jurisdiction": ("O", "the office's country"),
    },
    "rented_gpu": {
        "data": ("S", "the firm's software handles it, on disks and memory the provider operates"),
        "weights": ("S", "the firm's chosen weights, stored on the provider's volumes"),
        "compute": ("V", "the provider owns the machine and its maintenance; the firm picks a size"),
        "runtime": ("O", "the firm's engine, version and flags"),
        "control_plane": ("O", "the firm's gateway, quotas and telemetry"),
        "supply_chain": ("S", "the firm's images, often on the provider's base image and drivers"),
        "jurisdiction": ("S", "the region is chosen; the provider's home law also applies"),
    },
    "own_cluster": {
        "data": ("O", "on hardware the firm owns, in colocation or on premises"),
        "weights": ("O", "in the firm's registry"),
        "compute": ("O", "owned or leased hardware the firm operates"),
        "runtime": ("O", "the firm's engines"),
        "control_plane": ("O", "the firm's Kubernetes, gateway and routing"),
        "supply_chain": ("O", "the firm's mirrors and build pipeline"),
        "jurisdiction": ("O", "the data centre's country (S if the cluster runs on a cloud)"),
    },
    "managed_serverless": {
        "data": ("S", "processed by the provider under its retention settings and contract"),
        "weights": ("V", "the provider's copy; precision and revision are its choice"),
        "compute": ("V", "a shared pool"),
        "runtime": ("V", "the provider's engine and configuration"),
        "control_plane": ("S", "the firm's gateway in front; the provider's rate limits behind"),
        "supply_chain": ("V", "the provider's build of the open model"),
        "jurisdiction": ("S", "region or geography chosen where offered"),
    },
    "managed_dedicated": {
        "data": ("S", "processed by the provider under its retention settings and contract"),
        "weights": ("S", "the firm picks and pins the revision and can upload fine-tuned weights"),
        "compute": ("S", "reserved accelerators of a type and count the firm chooses"),
        "runtime": ("S", "the provider's engine with options the firm selects"),
        "control_plane": ("S", "the firm's gateway in front; the provider's autoscaler behind"),
        "supply_chain": ("S", "the firm's weights on the provider's serving stack"),
        "jurisdiction": ("S", "region chosen where offered"),
    },
    "frontier_api": {
        "data": ("S", "processed under the vendor's terms and retention settings"),
        "weights": ("X", "closed weights are not available"),
        "compute": ("V", "the vendor's fleet"),
        "runtime": ("V", "the vendor's stack"),
        "control_plane": ("S", "the firm's gateway in front; the vendor's quotas behind"),
        "supply_chain": ("X", "the model's provenance is the vendor's statement"),
        "jurisdiction": ("S", "region or data zone chosen where offered"),
    },
}

# Operating duties: who carries each one in each mode (O org, S shared, V vendor, - not applicable)
DUTIES = [
    # duty,                                   dev, desk, rent, clus, msls, mded, fapi
    ("hardware purchase, failure and replacement", "O", "O", "V", "O", "V", "V", "V"),
    ("power, cooling and physical security",      "O", "O", "V", "O", "V", "V", "V"),
    ("drivers, firmware and operating system",     "O", "O", "S", "O", "V", "V", "V"),
    ("capacity planning and scaling",             "-", "O", "O", "O", "V", "S", "V"),
    ("engine install, upgrade and tuning",          "O", "O", "O", "O", "V", "S", "V"),
    ("model choice and version pinning",           "O", "O", "O", "O", "S", "O", "S"),
    ("evaluation when a model or engine changes",   "O", "O", "O", "O", "O", "O", "O"),
    ("weights storage, integrity and access",      "O", "O", "O", "O", "V", "S", "-"),
    ("prompt and output logging and retention",    "O", "O", "O", "O", "S", "S", "S"),
    ("tenant isolation (caches, adapters, logs)",   "-", "O", "O", "O", "V", "S", "V"),
    ("misuse and abuse monitoring",                "O", "O", "O", "O", "S", "S", "S"),
    ("availability and on-call",                   "-", "O", "O", "O", "V", "S", "V"),
    ("security monitoring and incident response",   "O", "O", "O", "O", "S", "S", "S"),
    ("licence compliance for the weights",          "O", "O", "O", "O", "S", "O", "-"),
    ("quotas, metering and chargeback",             "-", "O", "O", "O", "S", "S", "S"),
    ("network perimeter and egress control",       "O", "O", "O", "O", "S", "S", "S"),
    ("evidence of where data was processed",       "O", "O", "S", "O", "S", "S", "S"),
]


def holders(mode: str) -> dict:
    return {layer: MATRIX[mode][layer][0] for layer in LAYERS}


def layer_counts(mode: str) -> dict:
    """How many of the seven layers each holder code has in this mode."""
    out = {k: 0 for k in "OSVDX"}
    for layer in LAYERS:
        out[MATRIX[mode][layer][0]] += 1
    return out


def duty_counts(mode: str) -> dict:
    i = MODE_IDS.index(mode) + 1
    out = {k: 0 for k in "OSV-"}
    for row in DUTIES:
        out[row[i]] += 1
    return out


# ---------------------------------------------------------------------------
# Plaintext exposure: a declarative model of one knowledge-assistant request
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Hop:
    component: str
    operator: str          # who runs the component
    reads_plaintext: bool  # can the operator read the prompt or answer in the clear
    retains: str           # "request" (memory only), "minutes" (cache), "days" (stored)


FIRM = "Saffron Ledger"


def request_path(mode: str, saas_tracing_with_prompts: bool = False,
                 provider_retention_days: int = 0, abuse_monitoring_days: int = 0) -> list[Hop]:
    """The hops a knowledge-assistant prompt passes through in a given mode.

    The options switch on configurations the chapter discusses: a hosted tracing service that
    captures prompts, a provider that stores requests, and a vendor that keeps requests for
    abuse review. They are configuration choices, not facts about any named provider.
    """
    hops = [Hop("browser and application", FIRM, True, "request"),
            Hop("gateway", FIRM, True, "days")]  # the firm's own request record
    if mode in ("on_device",):
        hops = [Hop("laptop application and local engine", "the laptop's user", True, "days")]
    elif mode in ("desk_side", "own_cluster"):
        hops.append(Hop("inference engine on owned hardware", FIRM, True, "minutes"))
    elif mode == "rented_gpu":
        hops.append(Hop("inference engine on rented GPU", FIRM, True, "minutes"))
        hops.append(Hop("host, hypervisor and volumes", "GPU provider", True, "request"))
    elif mode in ("managed_serverless", "managed_dedicated"):
        ret = "days" if provider_retention_days else "minutes"
        hops.append(Hop("provider's inference service", "endpoint provider", True, ret))
    elif mode == "frontier_api":
        ret = "days" if (provider_retention_days or abuse_monitoring_days) else "minutes"
        hops.append(Hop("vendor's model service", "frontier vendor", True, ret))
    if saas_tracing_with_prompts and mode != "on_device":
        hops.append(Hop("hosted tracing service", "observability vendor", True, "days"))
    return hops


def exposure_summary(hops: list[Hop]) -> dict:
    outside = sorted({h.operator for h in hops if h.reads_plaintext and h.operator not in (FIRM, "the laptop's user")})
    stored_outside = sorted({h.operator for h in hops if h.reads_plaintext and h.retains == "days"
                             and h.operator not in (FIRM, "the laptop's user")})
    return {"outside_readers": outside, "outside_storers": stored_outside,
            "n_outside_readers": len(outside), "n_outside_storers": len(stored_outside)}
