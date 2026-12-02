"""Apple silicon facts and published measurements used in Chapter 9 (read 28 November 2026).

Hardware rows are copied from Apple's specification pages (source ids in 06-research/source-register.md).
Measurements are other people's runs, copied as published, with their evidence level; none was run here.
Model rows reuse configurations opened for Chapters 5 and 8 plus four opened for this chapter.
"""
from shlh.attn.kv import AttnConfig, LayerGroup
from shlh.mac.capacity import Mac, MacModel
from shlh.synth import attn_configs as C

MACS = [
    Mac("MacBook Air 13-inch (2026)", "M5", 10, (16, 24, 32), 153, "S-0111"),
    Mac("MacBook Pro 14-inch", "M5", 10, (16, 24, 32), 153, "S-0103"),
    Mac("MacBook Pro 14-inch (2026)", "M5 Pro 20-core GPU", 20, (24, 48, 64), 307, "S-0112"),
    Mac("MacBook Pro 14-inch (2026)", "M5 Max 32-core GPU", 32, (36,), 460, "S-0112"),
    Mac("MacBook Pro 14-inch (2026)", "M5 Max 40-core GPU", 40, (48, 64, 128), 614, "S-0112"),
    Mac("Mac mini (2026)", "M5 Pro", 20, (24, 48, 64), 307, "S-0113"),
    Mac("Mac Studio (2026)", "M5 Max", 40, (36, 48, 64, 128), 614, "S-0114"),
    Mac("Mac Studio (2026)", "M5 Ultra", 80, (96, 256, 512), 1200, "S-0114"),
]
# Mac Studio M5 Max: 36 GB comes with the 32-core GPU at 460 GB/s (S-0114); the row above lists the 40-core
# configuration's bandwidth for 48 GB and up, and the calculator uses 460 GB/s at 36 GB (bandwidth_for()).


def bandwidth_for(mac: Mac, memory_gb: int) -> float:
    if mac.chip.startswith("M5 Max") and memory_gb == 36:
        return 460
    return mac.bandwidth_gbs


# The memory sizes the commission asks about, each with the cheapest-bandwidth chip that offers it in the
# 2026 line-up (a planning view; Chapter 20 adds prices).
SIZES = [(16, "M5", 153), (24, "M5", 153), (32, "M5", 153), (36, "M5 Max 32-core GPU", 460),
         (48, "M5 Pro", 307), (64, "M5 Pro", 307), (128, "M5 Max 40-core GPU", 614),
         (256, "M5 Ultra", 1200), (512, "M5 Ultra", 1200)]

# ---- configurations opened for this chapter ---------------------------------------------------------------
QWEN3_8B_ATTN = AttnConfig("Qwen3-8B", [LayerGroup("full", 36, n_kv=8, head_dim=128)], source="S-0116")
QWEN3_14B_ATTN = AttnConfig("Qwen3-14B", [LayerGroup("full", 40, n_kv=8, head_dim=128)], source="S-0116")
QWEN3_30B_ATTN = AttnConfig("Qwen3-30B-A3B", [LayerGroup("full", 48, n_kv=4, head_dim=128)], source="S-0116")
GPT_OSS_20B_ATTN = AttnConfig("gpt-oss-20b", [LayerGroup("sliding", 12, n_kv=8, head_dim=64, window=128),
                                              LayerGroup("full", 12, n_kv=8, head_dim=64)], source="S-0115")
GEMMA4_26B_ATTN = AttnConfig("Gemma 4 26B-A4B", [LayerGroup("sliding", 25, n_kv=8, head_dim=256, window=1024),
                                                 LayerGroup("full", 5, n_kv=2, head_dim=512, k_eq_v=True)],
                             source="S-0115", note="k_eq_v read as global layers only, as for Gemma 4 31B (Chapter 8)")
QWEN36_35B_ATTN = AttnConfig("Qwen3.6-35B-A3B", [LayerGroup("full", 10, n_kv=2, head_dim=256),
                                                 LayerGroup("state", 30, state_elements=32 * 128 * 128)],
                             source="S-0115", note="30 Gated DeltaNet layers, 32 value heads x 128 x 128 state (reading)")
LLAMA2_7B_ATTN = AttnConfig("Llama-2-7B (MHA)", [LayerGroup("full", 32, n_kv=32, head_dim=128)],
                            source="standard Llama-2-7B shape: 32 layers, 32 heads, head_dim 128, no GQA")

# ---- models for the fit tables ------------------------------------------------------------------------------
MODELS = [
    MacModel("8B-class dense", 8.0, 8.0, C.DENSE_8B, note="illustrative shape (Chapter 8)"),
    MacModel("gpt-oss-20b", 20.91, 3.61, GPT_OSS_20B_ATTN, experts=32, routed_per_token=4, bf16_b=1.80,
             note="MXFP4 on MLP weights; attention 0.64B and embed+unembed 1.16B kept in BF16 (S-0121 Table 1)"),
    MacModel("Gemma 4 26B-A4B", 25.2, 3.8, GEMMA4_26B_ATTN, experts=128, routed_per_token=8),
    MacModel("Gemma 4 31B", 30.7, 30.7, C.GEMMA4_31B),
    MacModel("Qwen3.6-35B-A3B", 35, 3, QWEN36_35B_ATTN, experts=256, routed_per_token=8),
    MacModel("70B-class dense", 70.0, 70.0, C.DENSE_70B, note="illustrative shape (Chapter 1)"),
    MacModel("gpt-oss-120b", 116.83, 5.13, C.GPT_OSS_120B, experts=128, routed_per_token=4, bf16_b=2.12,
             note="MXFP4 on MLP weights; attention 0.96B and embed+unembed 1.16B in BF16 (S-0121 Table 1)"),
    MacModel("Qwen3.5-397B-A17B", 397, 17, C.QWEN35_397B, experts=512, routed_per_token=10,
             note="routed_per_token 10 is an assumption for batch reads only"),
]
# gpt-oss experts and top-k: 128/32 experts, top 4 (S-0121); checkpoint sizes 60.8 GiB and 12.8 GiB (S-0121).
GPT_OSS_CHECKPOINT_GIB = {"gpt-oss-120b": 60.8, "gpt-oss-20b": 12.8}
# Qwen3.5 top-k not opened.

# ---- validation models: Apple's own MLX measurements (S-0117) ----------------------------------------------
APPLE_TABLE = [  # model, precision, TTFT speed-up M5/M4, generation speed-up, peak memory GB (M5, 24 GB)
    ("Qwen3-1.7B", "BF16", 3.57, 1.27, 4.40),
    ("Qwen3-8B", "BF16", 3.62, 1.24, 17.46),
    ("Qwen3-8B", "4-bit", 3.97, 1.24, 5.61),
    ("Qwen3-14B", "4-bit", 4.06, 1.19, 9.16),
    ("gpt-oss-20b", "MXFP4", 3.33, 1.24, 12.08),
    ("Qwen3-30B-A3B", "4-bit", 3.52, 1.25, 17.31),
]
APPLE_PROMPT, APPLE_GEN = 4096, 128
APPLE_BW = {"M4": 120, "M5": 153}
VALIDATION_MODELS = {
    ("Qwen3-8B", "BF16"): (MacModel("Qwen3-8B", 8.2, 8.2, QWEN3_8B_ATTN), "BF16"),
    ("Qwen3-8B", "4-bit"): (MacModel("Qwen3-8B", 8.2, 8.2, QWEN3_8B_ATTN), "MLX 4-bit (g64)"),
    ("Qwen3-14B", "4-bit"): (MacModel("Qwen3-14B", 14.8, 14.8, QWEN3_14B_ATTN), "MLX 4-bit (g64)"),
    ("gpt-oss-20b", "MXFP4"): (MODELS[1], "MXFP4 (g32)"),
    ("Qwen3-30B-A3B", "4-bit"): (MacModel("Qwen3-30B-A3B", 30.5, 3.3, QWEN3_30B_ATTN, experts=128, routed_per_token=8),
                                 "MLX 4-bit (g64)"),
}

# ---- llama.cpp community table (S-0118): Llama-2-7B, tokens/s, pp512 and tg128 ---------------------------
LLAMA7B_PARAMS = 6.74e9
LLAMA7B_GIB = {"F16": 12.55, "Q8_0": 6.67, "Q4_0": 3.56}
LLAMACPP = [  # chip, bandwidth GB/s as listed, GPU cores, {fmt: (pp512, tg128)}, build
    ("M4", 120, 10, {"F16": (230.18, 7.43), "Q8_0": (223.64, 13.54), "Q4_0": (221.29, 24.11)}, "8e672ef"),
    ("M4 Pro", 273, 20, {"F16": (464.48, 17.18), "Q8_0": (449.62, 30.69), "Q4_0": (439.78, 50.74)}, "8e672ef"),
    ("M4 Max", 546, 40, {"F16": (922.83, 31.64), "Q8_0": (891.94, 54.05), "Q4_0": (885.68, 83.06)}, "8e672ef"),
    ("M5", 154, 10, {"Q8_0": (715.42, 18.42), "Q4_0": (722.79, 31.88)}, "c1d0e7a"),
    ("M5 Pro", 307, 20, {"F16": (1588.78, 21.55), "Q8_0": (1553.86, 38.92), "Q4_0": (1620.64, 66.33)}, "c1d0e7a"),
    ("M5 Max", 614, 40, {"F16": (3158.49, 37.11), "Q8_0": (3143.81, 72.42), "Q4_0": (3219.99, 119.92)}, "c1d0e7a"),
    ("M5 Ultra", 1228, 80, {"F16": (5207.14, 73.60), "Q8_0": (4910.55, 119.01), "Q4_0": (4944.66, 179.10)}, "c1d0e7a"),
    ("M2 Ultra", 800, 76, {"F16": (1401.85, 41.02), "Q8_0": (1248.59, 66.64), "Q4_0": (1238.48, 94.27)}, "8e672ef"),
]

# ---- Weinbach (S-0119): Qwen3 8B on M5, MLX with and without Neural Accelerator support (precision not stated)
WEINBACH = [(19121, 158.2, 8.2, 578.7, 8.65), (32008, 153.5, 5.7, 453.3, 5.8)]

# ---- Notebookcheck (S-0120): 14-inch MacBook Pro M5 Max GPU power under a graphics stress test ------------
GPU_POWER_W = {"peak 1-2 s": 72, "High Power sustained": 44, "Automatic sustained": 32}
GPU_STABILITY = {"High Power": 0.926, "Automatic": 0.7499}
