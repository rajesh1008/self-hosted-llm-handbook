"""Attention configurations read from published config.json files (28 November 2026), plus two illustrative
shapes. Source ids refer to 06-research/source-register.md. Fields are copied as read; how each field maps to
cached elements is stated per entry, and any reading that is an interpretation is marked as such."""
from shlh.attn.kv import AttnConfig, LayerGroup

# Illustrative dense shapes (not a specific checkpoint): the 8B-class and 70B-class GQA shapes used since Chapter 1.
DENSE_8B = AttnConfig("8B-class dense, GQA (illustrative)", [LayerGroup("full", 32, n_kv=8, head_dim=128)],
                      source="illustrative shape: 32 layers, 32 query heads, 8 KV heads, head_dim 128, 8.0B parameters",
                      note="MHA equivalent would store 32 KV heads")
DENSE_70B = AttnConfig("70B-class dense, GQA (illustrative)", [LayerGroup("full", 80, n_kv=8, head_dim=128)],
                       source="illustrative shape used in Chapter 1: 80 layers, 64 query heads, 8 KV heads, head_dim 128")

# openai/gpt-oss-120b config.json (S-0080, re-read for attention fields: S-0096)
GPT_OSS_120B = AttnConfig("gpt-oss-120b", [
    LayerGroup("sliding", 18, n_kv=8, head_dim=64, window=128),
    LayerGroup("full", 18, n_kv=8, head_dim=64)],
    source="S-0096: 36 layers alternating sliding_attention / full_attention, sliding_window 128, 64 query heads, "
           "8 KV heads, head_dim 64; self_attn excluded from MXFP4 quantisation",
    note="")

# google/gemma-4-31B-it config.json text_config (S-0097) and the Gemma 4 technical report (S-0098)
GEMMA4_31B = AttnConfig("Gemma 4 31B", [
    LayerGroup("sliding", 50, n_kv=16, head_dim=256, window=1024),
    LayerGroup("full", 10, n_kv=4, head_dim=512, k_eq_v=True)],
    source="S-0097: 50 sliding_attention + 10 full_attention layers, sliding_window 1024, 32 query heads, 16 KV heads "
           "x head_dim 256 on sliding layers, num_global_key_value_heads 4 x global_head_dim 512, attention_k_eq_v true; "
           "S-0098: keys re-used as values in global layers for sizes other than E2B/E4B",
    note="reading: k_eq_v applies to the 10 global layers only (as the report states); sliding layers store K and V")

# Qwen/Qwen3.5-397B-A17B config.json text_config (S-0099)
QWEN35_397B = AttnConfig("Qwen3.5-397B-A17B", [
    LayerGroup("full", 15, n_kv=2, head_dim=256),
    LayerGroup("state", 45, state_elements=64 * 128 * 128)],
    source="S-0099: 15 full_attention + 45 linear_attention layers (full_attention_interval 4), 32 query heads, "
           "2 KV heads x head_dim 256; linear layers 16 key heads, 64 value heads, key and value head dims 128, conv kernel 4",
    note="reading: each Gated DeltaNet layer keeps a 128 x 128 state per value head (64 heads); the short convolution "
         "state (kernel 4) is ignored; state stored at the same precision as the cache (engines may keep it in FP32)")

# deepseek-ai/DeepSeek-V3 config.json (S-0100): MLA
DEEPSEEK_V3 = AttnConfig("DeepSeek-V3 (MLA)", [
    LayerGroup("latent", 61, latent_dim=512, rope_dim=64)],
    source="S-0100: 61 layers, 128 heads, kv_lora_rank 512, qk_rope_head_dim 64, qk_nope_head_dim 128, v_head_dim 128",
    note="MLA caches the 512-element latent and the 64-element decoupled RoPE key per token per layer")

# V3.2-style stack: MLA plus a sparse-attention indexer key of 128 elements per token per layer (vLLM's comparison, S-0101)
DEEPSEEK_V32_STYLE = AttnConfig("DeepSeek-V3.2-style (MLA + indexer)", [
    LayerGroup("latent", 61, latent_dim=512, rope_dim=64, extra_per_token=128)],
    source="S-0101 compares V4 with 'a 61-layer DeepSeek V3.2-style stack' at 83.9 GiB per 1M-token sequence (BF16)",
    note="reading: indexer key of 128 elements (index_head_dim 128, S-0102) stored at BF16; reproduces 83.9 GiB")

ALL = [DENSE_8B, DENSE_70B, GPT_OSS_120B, GEMMA4_31B, QWEN35_397B, DEEPSEEK_V3, DEEPSEEK_V32_STYLE]

# Published figures used as checks (not computed here)
GEMMA4_31B_REPORT_KV_32K_INT8_GB = 1.10      # S-0098 Table 3, int8 KV at 32k context, text only
DEEPSEEK_V4_PER_SEQ_1M_BF16_GIB = 9.62       # S-0101
V32_STYLE_PER_SEQ_1M_BF16_GIB = 83.9         # S-0101
DEEPSEEK_V4_FLASH_FIELDS = {"num_hidden_layers": 43, "num_key_value_heads": 1, "head_dim": 512, "sliding_window": 128,
                            "index_head_dim": 128, "index_n_heads": 64, "index_topk": 512,
                            "compress_ratios": "43 entries: 0, 0, then alternating 4 and 128, 0 at the end"}  # S-0102

# Hardware (data-sheet peaks)
H100_BF16_DENSE = 989e12      # FLOP/s, Chapter 1 (S-0039)
H100_FP8_DENSE = 1978.9e12    # S-0039
H100_BW = 3.35e12             # B/s, Chapter 1
MAC_BW = {"M5": 153e9, "M5 Pro": 307e9, "M5 Max 32-core GPU": 460e9, "M5 Max 40-core GPU": 614e9}  # S-0103
