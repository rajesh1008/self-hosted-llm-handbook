"""Lab 5.2, part A (tier T0): fill tracker fields from a model's config.json instead of from a blog post.

Run from 04-code/:  python3 labs/ch05/inspect_config.py [path/to/config.json ...]
With no argument it reads two synthetic configs written below (shapes of a 70B-class dense model and a
small MoE), so the lab runs without a download. With a real config, pass its path: the parser reads the
common Hugging Face keys and reports anything it cannot find as unknown. Output: runs/ch05/config_check.txt.
"""
import json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.field.tracker import kv_bytes_per_token

KEYS = {"layers": ["num_hidden_layers", "n_layer", "num_layers"],
        "hidden": ["hidden_size", "d_model", "n_embd"],
        "heads": ["num_attention_heads", "n_head"],
        "kv_heads": ["num_key_value_heads", "num_kv_heads"],
        "head_dim": ["head_dim"],
        "experts": ["num_local_experts", "num_experts", "n_routed_experts"],
        "k": ["num_experts_per_tok", "experts_per_token", "moe_top_k"],
        "context": ["max_position_embeddings", "max_seq_len", "seq_length"],
        "vocab": ["vocab_size"],
        "dtype": ["torch_dtype", "dtype"]}


def pick(cfg, names):
    # In multimodal configs the text model's namespace takes precedence.
    # A missing text field is not silently sourced from the vision configuration.
    source = cfg.get("text_config", cfg)
    if not isinstance(source, dict):
        raise ValueError("text_config must be an object")
    for n in names:
        if n in source:
            return source[n]
    return None


def inspect(cfg, *, verified_full_attention=False):
    f = {k: pick(cfg, v) for k, v in KEYS.items()}
    positive = lambda x: type(x) is int and x > 0
    if f["head_dim"] is None and positive(f["hidden"]) and positive(f["heads"]) and f["hidden"] % f["heads"] == 0:
        f["head_dim"] = f["hidden"] // f["heads"]
    # Do not infer missing KV heads: defaults are model-specific.
    dims = (f["layers"], f["kv_heads"], f["head_dim"])
    kv = kv_bytes_per_token(*dims, 2) if verified_full_attention and all(positive(x) for x in dims) else None
    return f, kv


SYNTH = {
    "synthetic 70B-class dense": {"num_hidden_layers": 80, "hidden_size": 8192, "num_attention_heads": 64,
                                  "num_key_value_heads": 8, "max_position_embeddings": 131072, "vocab_size": 128256, "torch_dtype": "bfloat16"},
    "synthetic small MoE": {"num_hidden_layers": 24, "hidden_size": 2880, "num_attention_heads": 64, "head_dim": 64,
                            "num_key_value_heads": 8, "num_local_experts": 32, "num_experts_per_tok": 4,
                            "max_position_embeddings": 131072, "vocab_size": 201088, "torch_dtype": "bfloat16"},
}
def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified-full-attention", action="store_true", help="assert architecture was verified as conventional full attention")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()
    lines = []
    items = []
    for path in args.paths:
        with open(path) as handle:
            items.append((path, json.load(handle)))
    if not items:
        items = list(SYNTH.items())
    for name, cfg in items:
        f, kv = inspect(cfg, verified_full_attention=(not args.paths or args.verified_full_attention))
        lines.append(f"{name}")
        for k in KEYS:
            lines.append(f"  {k:9s} {f[k] if f[k] is not None else 'unknown'}")
        if kv is not None:
            lines.append(f"  KV bytes per token at BF16 = 2 x {f['layers']} x {f['kv_heads']} x {f['head_dim']} x 2 = {kv:,.0f} ({kv/1024:.0f} KiB)")
            if type(f["context"]) is int and f["context"] > 0:
                lines.append(f"  one sequence at the full {f['context']:,} tokens: {kv*f['context']/2**30:,.1f} GiB")
        else:
            lines.append("  KV bytes per token: unknown; verify architecture and dimensions")
        if type(f["experts"]) is int and type(f["k"]) is int and 0 < f["k"] <= f["experts"]:
            lines.append(f"  MoE: {f['k']} of {f['experts']} experts per token per layer (k/E = {f['k']/f['experts']:.4f})")
        lines.append("  check: compare each field with the tracker entry; a mismatch means the entry's source was wrong or the revision differs")
        lines.append("")
    out = os.path.join(CODE, "runs", "ch05"); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config_check.txt"), "w") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))

if __name__ == "__main__":
    main()
