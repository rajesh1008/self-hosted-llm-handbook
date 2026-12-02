"""The book's dated tracker snapshot (28 November 2026) and the case policies that read it.

Every field below comes from a source in 06-research/source-register.md at the inspection level stated
there; unknown fields are None or "unknown" and stay so until a source is opened. This is a snapshot of
public facts about real models plus the fictional cases' policies. It is not a ranking and recommends
nothing on its own: Chapter 31's funnel and the golden sets (Chapter 29) decide.
"""
from shlh.field.tracker import Entry, OriginPolicy

SNAPSHOT_DATE = "2026-11-28"

ENTRIES = [
    Entry("gpt-oss-120b", "gpt-oss", "OpenAI", "US", "Apache-2.0 + usage policy", "osi", "moe", 117, 5.1,
          context=131072, modalities="text", reasoning="effort: low/medium/high", released="2025-08-05",
          native_format="MXFP4 (MoE weights only)", serving="vLLM, Transformers, others named in post",
          sources="S-0026", notes="fits one 80 GB GPU per the release post; context stated as 128K"),
    Entry("gpt-oss-20b", "gpt-oss", "OpenAI", "US", "Apache-2.0 + usage policy", "osi", "moe", 21, 3.6,
          context=131072, modalities="text", reasoning="effort: low/medium/high", released="2025-08-05",
          native_format="MXFP4 (MoE weights only)", sources="S-0026", notes="fits a 16 GB GPU per the post"),
    Entry("gemma-4-31b", "Gemma 4", "Google", "US", "Apache-2.0", "osi", "dense", 30.7, 30.7,
          context=262144, modalities="text+image", reasoning="toggle", released="by 2026-09-17",
          native_format="BF16", sources="S-0041, S-0029",
          notes="release date not on the model card; on Bedrock in the EU sovereign region by 17 Sep 2026"),
    Entry("gemma-4-26b-a4b", "Gemma 4", "Google", "US", "Apache-2.0", "osi", "moe", 25.2, 3.8,
          experts=128, routed_per_token=8, context=262144, modalities="text+image", reasoning="toggle",
          released="by 2026-09-17", native_format="BF16", sources="S-0041, S-0029",
          notes="8 routed of 128 experts plus 1 shared"),
    Entry("gemma-4-e4b", "Gemma 4", "Google", "US", "Apache-2.0", "osi", "dense", 8.0, 4.5,
          context=131072, modalities="text+image+audio", reasoning="toggle", released="by 2026-09-17",
          native_format="BF16", sources="S-0041",
          notes="8B with embeddings, 4.5B 'effective'; effective is not MoE-active"),
    Entry("qwen3.5-397b-a17b", "Qwen3.5", "Alibaba (Qwen)", "CN", "not stated", "unknown", "hybrid-moe", 397, 17,
          experts=512, context=262144, modalities="text+image+video", reasoning="toggle", released="2026-02-17",
          kv_bytes_token=30 * 1024, sources="S-0046, S-0047",
          notes="Gated DeltaNet:gated attention 3:1 (45+15 layers); KV 30 KiB/token bf16 (secondary)"),
    Entry("qwen3.6-35b-a3b", "Qwen3.6", "Alibaba (Qwen)", "CN", "Apache-2.0 (secondary)", "osi", "moe", 35, 3,
          released="2026-04", sources="S-0048", notes="sizes from repository name per secondary source"),
    Entry("qwen3.8-27b", "Qwen3.8", "Alibaba (Qwen)", "CN", "Apache-2.0 (secondary)", "osi", "unknown", 27, None,
          released="2026-08-14", sources="S-0048"),
    Entry("deepseek-v4-pro", "DeepSeek V4", "DeepSeek", "CN", "not stated", "unknown", "moe", 1600, 49,
          context=1048576, modalities="text", reasoning="toggle", released="2026-04-24", sources="S-0042",
          notes="1M context default; licence not named in the release note"),
    Entry("deepseek-v4-flash", "DeepSeek V4", "DeepSeek", "CN", "not stated", "unknown", "moe", 284, 13,
          context=1048576, modalities="text", reasoning="toggle", released="2026-04-24", sources="S-0042"),
    Entry("kimi-k3", "Kimi K3", "Moonshot AI", "CN", "Kimi K3 License (custom)", "open-weight-custom", "moe",
          2800, 104, experts=896, routed_per_token=16, context=1048576, modalities="text+image+video",
          reasoning="unknown", released="by 2026-09-11", native_format="MXFP4 weights, QAT",
          sources="S-0043, S-0044",
          notes="separate agreement for MaaS above USD 20M revenue; branding above 100M MAU or USD 20M/month"),
    Entry("mistral-large-4", "Mistral Large 4", "Mistral AI", "FR", "Mistral Ecosystem Open-Weight licence (modified MIT)",
          "open-weight-custom", "unknown", 1000, None, modalities="multimodal (not itemised)",
          released="2026-11 (post undated)", serving="vLLM, SGLang, NIM, TensorRT-LLM named", sources="S-0045, S-0009",
          notes="MaaS needs a separate licence; ~52B active only inferred from repository name, not used"),
    Entry("nemotron-3-super", "Nemotron 3", "NVIDIA", "US", "NVIDIA Open Model License (secondary)", "open-weight-custom",
          "hybrid-moe", 120, 12, released="2026", sources="S-0049", notes="Mamba-Transformer-MoE hybrid"),
    Entry("sarvam-105b", "Sarvam", "Sarvam AI", "IN", "Apache-2.0 (secondary)", "osi", "moe", 105, 10.3,
          context=160000, released="2026-11-22", sources="S-0050", notes="compilation entry; model card not opened"),
]

# Device memory (GB, decimal) used in the fit tables.
DEVICES = [
    ("one 80 GB GPU (H100-class)", 80, 0.9),
    ("Nilgiri desk-side box, 128 GB unified", 128, 0.75),
    ("Aldermoor node, 8 x 80 GB", 640, 0.9),
]

POLICIES = [
    OriginPolicy("Saffron Ledger (no origin rule; client questionnaires may ask)", basis="Leena Kapoor's policy, Chapter 3"),
    OriginPolicy("US federal civilian agency (illustration)", banned_publishers={"DeepSeek"},
                 basis="DHS order reported 20 Oct 2026 (S-0053); scope for local weights not stated"),
    OriginPolicy("Aldermoor (no origin rule; OSI licences only for the air gap)", licence_classes_ok={"osi"},
                 basis="case policy, Chapter 5"),
]

# Open-closed gap observations (Epoch AI, ECI)
GAP = [("2025-10-30", 3, 7, "S-0051"), ("2026-05-29", 4, 8, "S-0025")]

# Candidate slots from Chapters 3 and 4 (case decisions; the tracker only fills facts)
CANDIDATES = {
    "tax_notice_triage": ["gpt-oss-120b", "gpt-oss-20b"],
    "invoice_extraction": ["gemma-4-31b", "gemma-4-26b-a4b", "qwen3.5-397b-a17b"],
    "contract_review_eu_fallback": ["gemma-4-31b", "mistral-large-4"],
}
