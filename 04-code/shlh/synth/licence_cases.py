"""Licence register entries (real licences, as read on 28 November 2026) and the cases' planned uses (synthetic).

Licence fields record what the opened texts say, at the inspection level in the source register; where a
field rests on a hub metadata tag rather than the LICENSE file, `sources` says so. Use profiles, revenues,
user counts and counsel costs are case assumptions for the fictional organisations.
"""
from shlh.licence.register import LicenceTerms, UseProfile, DatasetTerms

LICENCES = {
    "apache-2.0": LicenceTerms(
        "apache-2.0", "Apache License 2.0", "Apache-2.0", True, "as applied by the publisher", "yes", "none",
        notice_on_redistribution=True, change_notice=True, patent_termination="patent",
        sources="S-0066", notes="s4 duties attach to redistribution; s6 grants no trademark rights"),
    "apache-2.0+usage-policy": LicenceTerms(
        "apache-2.0+usage-policy", "Apache License 2.0 with gpt-oss usage policy", "Apache-2.0", True, "weights",
        "yes", "law-only", notice_on_redistribution=True, change_notice=True, patent_termination="patent",
        sources="S-0026, S-0064, S-0066",
        notes="usage policy is two sentences: an aim, and agreement to comply with applicable law"),
    "mit": LicenceTerms(
        "mit", "MIT License", "MIT", True, "weights+code", "yes", "none", notice_on_redistribution=True,
        change_notice=False, sources="S-0055", notes="DeepSeek V4: 'This repository and the model weights are licensed under the MIT License'"),
    "kimi-k3": LicenceTerms(
        "kimi-k3", "Kimi K3 License", None, False, "weights+code+documentation", "conditional", "law-only",
        notice_on_redistribution=True, change_notice=False,
        display={"mau": 100e6, "monthly_revenue": 20e6}, maas_revenue_12m=20e6, internal_excludes_outputs=True,
        sources="S-0043 (re-read 28 Nov 2026)",
        notes="MaaS: third party with meaningful control over inputs, parameters or training data; excludes embedded "
              "features and relaying; internal use = nothing, including outputs, made available to third parties"),
    "mistral-ecosystem": LicenceTerms(
        "mistral-ecosystem", "Mistral Ecosystem Open-Weight License", None, False, "model and derivatives",
        "conditional", "none", notice_on_redistribution=True, change_notice=False,
        maas_revenue_12m=0.0, internal_excludes_outputs=False, sources="S-0062, S-0045, S-0063",
        notes="modified MIT; MaaS needs a separate commercial licence before commercial use, no threshold; "
              "internal use = model or derivatives not made available to third parties"),
    "nvidia-nemotron": LicenceTerms(
        "nvidia-nemotron", "NVIDIA Nemotron Open Model License (v. 15 Dec 2025)", None, False,
        "models, weights, code, documentation", "yes", "none", notice_on_redistribution=True, change_notice=False,
        patent_termination="patent-or-copyright-incl-output", indemnity=True,
        governing_law="US federal and Delaware law; Santa Clara County courts", export_clause=True,
        output_claim="disclaimed", sources="S-0060, S-0061",
        notes="NOTICE wording 'Licensed by NVIDIA Corporation under the NVIDIA Nemotron Model License'"),
    "llama-3.1": LicenceTerms(
        "llama-3.1", "Llama 3.1 Community License Agreement", None, False, "Llama Materials", "conditional",
        "incorporated", notice_on_redistribution=True, change_notice=False,
        display={"trigger": "distribute-or-service"}, name_prefix=True, scale_threshold_mau_at_release=700e6,
        sources="S-0067", notes="comparison only: not in the snapshot; release date 23 July 2024"),
}

# Tracker key -> licence key after the 28 November 2026 licence refresh (Chapter 6). Chapter 5's snapshot,
# dated the same day but before these files were opened, is left as it was printed.
TRACKER_LICENCE = {
    "gpt-oss-120b": ("apache-2.0+usage-policy", "S-0026, S-0064", "P: release post and USAGE_POLICY file"),
    "gpt-oss-20b": ("apache-2.0+usage-policy", "S-0026, S-0064", "P: release post and USAGE_POLICY file"),
    "gemma-4-31b": ("apache-2.0", "S-0041, S-0065", "P: model card, repository tag and licence page"),
    "gemma-4-26b-a4b": ("apache-2.0", "S-0041, S-0065", "P: model card and licence page"),
    "gemma-4-e4b": ("apache-2.0", "S-0041, S-0065", "P: model card and licence page"),
    "qwen3.5-397b-a17b": ("apache-2.0", "S-0056", "P: hub metadata tag; LICENSE file not opened"),
    "qwen3.6-35b-a3b": ("apache-2.0", "S-0057", "P: hub metadata tag; LICENSE file not opened"),
    "qwen3.8-27b": ("apache-2.0", "S-0058", "P: hub metadata tag; LICENSE file not opened"),
    "deepseek-v4-pro": ("mit", "S-0055", "P: model page licence section"),
    "deepseek-v4-flash": ("mit", "S-0055", "P: Pro page states the licence for the V4 repository and weights; Flash page not opened"),
    "kimi-k3": ("kimi-k3", "S-0043", "P: LICENSE file"),
    "mistral-large-4": ("mistral-ecosystem", "S-0062", "P: LICENSE file"),
    "nemotron-3-super": ("nvidia-nemotron", "S-0060, S-0061", "P: licence page and model page"),
    "sarvam-105b": ("apache-2.0", "S-0059", "P: hub metadata tag and model page statement"),
}

# Other tracker fields corrected by the same refresh (each from the page opened for the licence)
FIELD_UPDATES = {
    "qwen3.5-397b-a17b": {"routed_per_token": 10, "context": 262144, "sources": "S-0046, S-0047, S-0056",
                          "notes": "10 routed + 1 shared of 512 experts; 262,144 native, YaRN to 1,010,000 (model page)"},
    "qwen3.6-35b-a3b": {"context": 262144, "sources": "S-0048, S-0057"},
    "qwen3.8-27b": {"arch": "dense", "active_b": 27, "context": 262144, "modalities": "text+image",
                    "sources": "S-0048, S-0058", "notes": "dense with a vision encoder; 28B with the encoder per metadata"},
    "nemotron-3-super": {"released": "2026-03-04", "context": 1000000, "sources": "S-0049, S-0060, S-0061",
                         "notes": "Mamba2-Transformer hybrid LatentMoE with MTP; 'up to 1M' context"},
    "sarvam-105b": {"context": 128000, "sources": "S-0050, S-0059",
                    "notes": "context stated as '128K' via YaRN; exact token count not given (128,000 used)"},
}

# Case facts and assumptions (synthetic)
SAFFRON_REVENUE_12M = 41e6          # USD, trailing 12 months to October 2026 (case assumption)
NILGIRI_MRR_OCT26 = 55_000.0        # USD monthly revenue, October 2026 (case assumption)
NILGIRI_GROWTH = 0.12               # per month, Nilgiri's own plan (case assumption)
NILGIRI_TRAILING_12M = sum(NILGIRI_MRR_OCT26 / (1 + NILGIRI_GROWTH) ** k for k in range(12))  # back-cast on the plan
REQUALIFY_WEEKS = 10                # Nilgiri: weeks to qualify and switch to another model (case assumption)
COUNSEL_USD_H = 300.0               # external counsel rate (case assumption)
CUSTOM_REVIEW_H = 8                 # hours to review one custom licence for one use set (case assumption)
OSI_CONFIRM_H = 1                   # hours to confirm an OSI licence and record its notices (case assumption)

USES = [
    UseProfile("saffron-internal", "Saffron Ledger", "staff knowledge assistant (internal)", "none", SAFFRON_REVENUE_12M),
    UseProfile("saffron-pipelines", "Saffron Ledger", "invoice extraction and notice triage; results reach clients",
               "outputs", SAFFRON_REVENUE_12M),
    UseProfile("saffron-portal-upload", "Saffron Ledger", "client uploads an invoice in the portal and sees the fields",
               "feature", SAFFRON_REVENUE_12M),
    UseProfile("saffron-ask", "Saffron Ledger", "'Saffron Ask': clients type free questions in the portal (proposal)",
               "freeform", SAFFRON_REVENUE_12M, product_mau=3_800),
    UseProfile("saffron-erp-api", "Saffron Ledger", "extraction API for clients' ERP systems with their own prompts (proposal)",
               "api", SAFFRON_REVENUE_12M),
    UseProfile("nilgiri-hosted-api", "Nilgiri Labs", "hosted agent API for customers' own prompts",
               "api", NILGIRI_TRAILING_12M),
    UseProfile("nilgiri-desktop", "Nilgiri Labs", "desktop tool shipping a fine-tuned small model to customers",
               "outputs", NILGIRI_TRAILING_12M, distributes_weights=True, modifies_files=True),
    UseProfile("aldermoor-airgap", "Aldermoor", "records summarisation inside the air gap (internal)",
               "none", 0.0, osi_only=True),
]

DATASETS = [
    DatasetTerms("client-documents", "Saffron engagement letter (case)", "review",
                 "letter permits processing to deliver services; silent on training (Leena Kapoor, 28 Nov 2026)",
                 ["evaluation and golden sets allowed as quality assurance", "training waits for the 2027 letter clause"]),
    DatasetTerms("cc-by-4.0", "CC BY 4.0", "obligation", "attribution to the dataset's creators", ["credit, licence link, changes indicated"]),
    DatasetTerms("cc-by-sa-4.0", "CC BY-SA 4.0", "review",
                 "share-alike binds adapted material; whether trained weights are adapted material is contested",
                 ["attribution", "share-alike if the weights are adapted material"]),
    DatasetTerms("cc-by-nc-4.0", "CC BY-NC 4.0", "blocked", "non-commercial only", []),
    DatasetTerms("frontier-api-outputs", "frontier API vendor terms", "review",
                 "at least one vendor's terms forbid using output to develop competing models (S-0071)", []),
    DatasetTerms("open-weight-outputs", "outputs of an Apache-2.0 or MIT model", "ok",
                 "these licences make no claim over outputs", []),
    DatasetTerms("llama-outputs", "outputs of a Llama 3.1 model", "obligation",
                 "a model trained on them and made available must start its name with 'Llama'", ["name prefix", "licence copy"]),
]
