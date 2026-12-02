# Sovereignty control map (Framework 3): Saffron Ledger and Aldermoor (synthetic cases)

Educational model, dated 28 November 2026; not legal advice. Evidence ladder: missing < claimed < contractual < attested < verified.

## Workload: contract_review_eu

Requirement basis: Leena Kapoor's policy: EU clients' contracts processed in the EU. Tomás Ferreira's questionnaire (November 2026): name every legal system that could compel disclosure; Saffron's own access from India is already covered by the client's agreement with Saffron. Client continuity clause: service restored within 30 working days of a supplier failure.

Residency allowed: EU. Compulsion allowed: EU, IN (contested reach not accepted). Max exit: 30 working days. Minimum evidence: contractual.

### Frontier API, EU processing (`cr_api_eu`, mode frontier_api)

| Layer | Holder | Control | Evidence | Level |
|---|---|---|---|---|
| data | S | EU processing addendum; zero retention for this tier | signed addendum (case) | contractual |
| weights | X | none: closed model, vendor retires versions on notice | deprecation policy page (S-0024) | claimed |
| compute | V | vendor's EU data centres | addendum names EU processing locations | contractual |
| runtime | V | vendor's stack | none | missing |
| control_plane | S | Saffron gateway in front; vendor console and support access behind | support-access location not stated | missing |
| supply_chain | X | vendor statement of model provenance | model card | claimed |
| jurisdiction | S | EU entity; US parent operates the service | addendum; parent is the contracting party's owner | contractual |

- Residency: **pass** (EU)
- Data sovereignty: **fail** (compellable under US)
- Operational sovereignty: **fail** (exit 45 working days > 30)

### Managed dedicated endpoint, EU region, US provider (`cr_dedicated_eu`, mode managed_dedicated)

| Layer | Holder | Control | Evidence | Level |
|---|---|---|---|---|
| data | S | zero retention; logs off at provider | provider data-handling page | claimed |
| weights | S | Saffron pins the revision and hash | deployment manifest read back | verified |
| compute | S | reserved GPUs in an EU region | order form names the region | contractual |
| runtime | S | provider engine, options chosen by Saffron | provider release notes | claimed |
| control_plane | S | Saffron gateway; provider autoscaler | gateway config | verified |
| supply_chain | S | Saffron's weights on provider's image | image digest not exposed | missing |
| jurisdiction | S | EU region of a US-headquartered provider | order form | contractual |

- Residency: **unknown** (location stated but evidence only 'claimed')
- Data sovereignty: **fail** (compellable under US)
- Operational sovereignty: **unknown** (evidence only 'missing')

### Open-weight model, serverless, in a sovereign cloud partition (`cr_partition_serverless`, mode managed_serverless)

| Layer | Holder | Control | Evidence | Level |
|---|---|---|---|---|
| data | S | no storage of inputs or outputs by default; not shared with the model provider | provider blog (S-0035) | claimed |
| weights | V | provider's copy of an Apache-2.0 model; version is the provider's choice | model catalogue | claimed |
| compute | V | partition's EU region only; no cross-region inference | provider blog (S-0035) | claimed |
| runtime | V | provider's stack | none | missing |
| control_plane | S | Saffron gateway; partition console operated in the EU | provider launch post (S-0017) | claimed |
| supply_chain | V | provider's build of the open model | none | missing |
| jurisdiction | S | EU legal entities; US ultimate parent | provider launch post (S-0017) | claimed |

- Residency: **unknown** (location stated but evidence only 'claimed')
- Data sovereignty: **unknown** (reach of US law through the parent is contested)
- Operational sovereignty: **unknown** (evidence only 'missing')

### Saffron's engine on a rented GPU from an EU-headquartered provider (`cr_selfhost_eu`, mode rented_gpu)

| Layer | Holder | Control | Evidence | Level |
|---|---|---|---|---|
| data | S | encrypted volumes, keys held by Saffron; no prompt logging at the host | key-ownership test and host config read | verified |
| weights | S | pinned revision, hash checked at load | load log with sha256 | verified |
| compute | V | rented GPU in an EU data centre | rental contract names the site | contractual |
| runtime | O | Saffron's engine build, version pinned | image digest in registry | verified |
| control_plane | O | Saffron gateway and telemetry | gateway config | verified |
| supply_chain | S | Saffron's images on provider base image and driver | driver version from provider | contractual |
| jurisdiction | S | EU provider, no non-EU parent | rental contract and company register | contractual |

- Residency: **pass** (EU)
- Data sovereignty: **pass** (EU (direct), IN (direct))
- Operational sovereignty: **pass** (exit 24 days; changers: none)

### Closed-weight API from an EU-headquartered vendor (`cr_eu_vendor_api`, mode frontier_api)

| Layer | Holder | Control | Evidence | Level |
|---|---|---|---|---|
| data | S | zero retention, EU processing | signed DPA (assumed obtainable) | contractual |
| weights | X | closed; vendor retires versions | deprecation policy | claimed |
| compute | V | vendor's EU data centres | DPA annex | contractual |
| runtime | V | vendor's stack | none | missing |
| control_plane | S | Saffron gateway; vendor console | DPA names EU support locations | contractual |
| supply_chain | X | vendor statement | model card | claimed |
| jurisdiction | S | EU vendor, no non-EU parent | company register | contractual |

- Residency: **pass** (EU)
- Data sovereignty: **pass** (EU (direct), IN (direct))
- Operational sovereignty: **fail** (exit 45 working days > 30)

## Workload: tax_notice_triage

Requirement basis: Leena Kapoor's policy: contracted processor, DPO-approved region, zero retention. No data-sovereignty requirement today; DPDP Rule 15 lets the Central Government set requirements on making data available to a foreign State, so the compulsion set is recorded for the day such an order is made.

Residency allowed: EU, IN, US. Compulsion allowed: not required. Max exit: not set working days. Minimum evidence: contractual.

### Serverless open-weight endpoint (ADR-0001) (`tn_serverless`, mode managed_serverless)

| Layer | Holder | Control | Evidence | Level |
|---|---|---|---|---|
| data | S | zero-retention clause (precondition in ADR-0001) | clause to be signed | missing |
| weights | V | provider's copy of gpt-oss-120B | model catalogue | claimed |
| compute | V | shared pool, approved region | order form | contractual |
| runtime | V | provider's stack | none | missing |
| control_plane | S | Saffron gateway, request records | gateway config | verified |
| supply_chain | V | provider's build of the open model | none | missing |
| jurisdiction | S | US provider | order form | contractual |

- Residency: **unknown** (location stated but evidence only 'missing')
- Data sovereignty: **not required** (IN (direct), US (direct))
- Operational sovereignty: **not required** (exit 19 days; changers: serverless open-weight provider (US-headquartered))

## Workload: records_airgap

Requirement basis: Aldermoor's segment rule: no external network path, no party outside the firm can change what runs, proven by test.

Residency allowed: DE. Compulsion allowed: DE, EU (contested reach not accepted). Max exit: not set working days. Minimum evidence: verified.

### Self-operated node in the air-gapped segment (Leipzig) (`al_airgap_cluster`, mode own_cluster)

| Layer | Holder | Control | Evidence | Level |
|---|---|---|---|---|
| data | O | no network path out of the segment | egress proof (Lab 4.2) not yet run | claimed |
| weights | O | imported through the one-way transfer station; sha256 checked against the signed manifest | import log | verified |
| compute | O | one node of eight H100-class GPUs in Aldermoor's Leipzig room | asset register | verified |
| runtime | O | engine image built outside, scanned, imported; offline flags set | egress proof (Lab 4.2) not yet run | claimed |
| control_plane | O | Aldermoor's own gateway inside the segment | configuration read | verified |
| supply_chain | O | mirrored images and weights with signed manifests | manifest signatures checked | verified |
| jurisdiction | O | German entity, German site | company register, lease | verified |

- Residency: **unknown** (location stated but evidence only 'claimed')
- Data sovereignty: **unknown** (evidence only 'claimed')
- Operational sovereignty: **unknown** (evidence only 'claimed')

### First start-up attempt: engine fetches the model from a hub (`al_airgap_first_try`, mode own_cluster)

| Layer | Holder | Control | Evidence | Level |
|---|---|---|---|---|
| data | O | no network path out of the segment | egress proof (Lab 4.2) not yet run | claimed |
| weights | O | imported through the one-way transfer station; sha256 checked against the signed manifest | import log | verified |
| compute | O | one node of eight H100-class GPUs in Aldermoor's Leipzig room | asset register | verified |
| runtime | O | engine default: resolve model name on a public hub | start-up log shows a hub lookup | verified |
| control_plane | O | Aldermoor's own gateway inside the segment | configuration read | verified |
| supply_chain | O | whatever revision the hub serves today | none | missing |
| jurisdiction | O | German entity, German site | company register, lease | verified |

- Residency: **unknown** (location stated but evidence only 'claimed')
- Data sovereignty: **unknown** (evidence only 'claimed')
- Operational sovereignty: **fail** (can be changed by public model hub (unpinned download at start-up))

## Workload: coding_hints_partition

Requirement basis: Aldermoor DPO: pseudonymised clinical-coding prompts may run in a sovereign cloud partition; contested parent reach accepted with a recorded transfer-impact note; exit within 60 working days.

Residency allowed: DE, EU. Compulsion allowed: DE, EU. Max exit: 60 working days. Minimum evidence: contractual.

### Clinical-coding hints, open-weight model in a sovereign cloud partition (`al_partition_hints`, mode managed_serverless)

| Layer | Holder | Control | Evidence | Level |
|---|---|---|---|---|
| data | S | pseudonymised prompts; no storage by default | provider blog (S-0035); contract in negotiation | claimed |
| weights | V | provider's copy of an Apache-2.0 model | model catalogue | claimed |
| compute | V | partition region in Germany | provider launch post (S-0017) | claimed |
| runtime | V | provider's stack | none | missing |
| control_plane | S | Aldermoor gateway in front | configuration read | verified |
| supply_chain | V | provider's build | none | missing |
| jurisdiction | S | German entities; US ultimate parent (contested reach) | provider launch post (S-0017) | claimed |

- Residency: **unknown** (location stated but evidence only 'claimed')
- Data sovereignty: **unknown** (evidence only 'claimed')
- Operational sovereignty: **unknown** (evidence only 'missing')

