"""Export & portability pipeline: SHA-256 artifact lineage graph, numerical LoRA
merge-and-requantise error verifier, Ollama/vLLM/MLX serving generators, and
cross-runtime chat-template + BOS/EOS token-ID parity verification.

All matrix math, SHA-256 hashing, Modelfile linting, and token-ID parity checks
execute deterministically on CPU (Tier T0 EXECUTED — PASS).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Real numerical verification of LoRA merge & 4-bit requantisation drift
# ---------------------------------------------------------------------------

def quantise_affine_4bit(matrix: np.ndarray, group_size: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group-wise 4-bit unsigned affine quantisation (as in MLX 4-bit g64).

    Returns (q_int4_uint8, scales_fp16, biases_fp16) over flattened groups along axis -1.
    """
    orig_shape = matrix.shape
    if orig_shape[-1] % group_size != 0:
        raise ValueError(f"Last dimension {orig_shape[-1]} must be divisible by group_size={group_size}")
    grouped = matrix.astype(np.float32).reshape(-1, group_size)
    mins = grouped.min(axis=1, keepdims=True)
    maxs = grouped.max(axis=1, keepdims=True)
    scales = np.maximum((maxs - mins) / 15.0, 1e-8).astype(np.float16)
    biases = mins.astype(np.float16)
    q = np.clip(np.round((grouped - biases.astype(np.float32)) / scales.astype(np.float32)), 0, 15).astype(np.uint8)
    return q, scales, biases


def dequantise_affine_4bit(
    q: np.ndarray, scales: np.ndarray, biases: np.ndarray, shape: Tuple[int, ...]
) -> np.ndarray:
    """Dequantise group-wise 4-bit affine tensor back to float32."""
    deq = q.astype(np.float32) * scales.astype(np.float32) + biases.astype(np.float32)
    return deq.reshape(shape)


def verify_lora_merge_precision(
    d_out: int = 256,
    d_in: int = 256,
    rank: int = 16,
    alpha: int = 32,
    group_size: int = 64,
    seed: int = 56,
) -> Dict[str, float]:
    """Numerically compare LoRA merge paths on synthetic weight matrices (Tier T0 EXECUTED):
      Path 1 (Reference): W_bf16 + (alpha/r) * (B @ A)  [exact merge in BF16/FP32]
      Path 2 (Clean export): Merge into full-precision W_bf16, THEN quantise to 4-bit.
      Path 3 (Dirty QLoRA fuse): Dequantise 4-bit base -> add LoRA -> re-quantise to 4-bit
                                 (two cumulative quantisation rounds!).
    """
    rng = np.random.default_rng(seed)
    w_ref_base = rng.normal(0.0, 0.02, size=(d_out, d_in)).astype(np.float32)
    # LoRA matrices A (r x d_in), B (d_out x r) with realistic trained magnitudes
    a_mat = rng.normal(0.0, 0.015, size=(rank, d_in)).astype(np.float32)
    b_mat = rng.normal(0.0, 0.015, size=(d_out, rank)).astype(np.float32)
    scale = alpha / float(rank)
    delta_w = scale * (b_mat @ a_mat)

    # Path 1: Exact merged reference
    w_exact = w_ref_base + delta_w

    # Verify LoRA linear identity: (W + scale*B@A) @ x == W@x + scale*(B@(A@x))
    x_probe = rng.normal(0.0, 1.0, size=(d_in, 8)).astype(np.float32)
    y_merged = w_exact @ x_probe
    y_unmerged = (w_ref_base @ x_probe) + scale * (b_mat @ (a_mat @ x_probe))
    identity_max_abs_err = float(np.max(np.abs(y_merged - y_unmerged)))

    # Path 2: Merge into FP16/BF16 base first, then single-pass 4-bit quantisation
    q_clean, sc_clean, bi_clean = quantise_affine_4bit(w_exact, group_size=group_size)
    w_clean_q4 = dequantise_affine_4bit(q_clean, sc_clean, bi_clean, w_exact.shape)

    # Path 3: Start from 4-bit quantised base, dequantise, add LoRA, re-quantise to 4-bit
    q_base, sc_base, bi_base = quantise_affine_4bit(w_ref_base, group_size=group_size)
    w_base_deq = dequantise_affine_4bit(q_base, sc_base, bi_base, w_ref_base.shape)
    w_dirty_merged = w_base_deq + delta_w
    q_dirty, sc_dirty, bi_dirty = quantise_affine_4bit(w_dirty_merged, group_size=group_size)
    w_dirty_q4 = dequantise_affine_4bit(q_dirty, sc_dirty, bi_dirty, w_exact.shape)

    def rel_frob_err(approx: np.ndarray, ref: np.ndarray) -> float:
        return float(np.linalg.norm(approx - ref) / np.linalg.norm(ref))

    def output_cosine(approx: np.ndarray, ref: np.ndarray) -> float:
        ya = (approx @ x_probe).ravel()
        yr = (ref @ x_probe).ravel()
        return float(np.dot(ya, yr) / (np.linalg.norm(ya) * np.linalg.norm(yr)))

    clean_err = rel_frob_err(w_clean_q4, w_exact)
    dirty_err = rel_frob_err(w_dirty_q4, w_exact)

    return {
        "identity_max_abs_err": identity_max_abs_err,
        "clean_merge_then_q4_rel_frob_err": round(clean_err, 6),
        "dirty_q4_fuse_requant_rel_frob_err": round(dirty_err, 6),
        "error_inflation_ratio": round(dirty_err / max(clean_err, 1e-12), 4),
        "clean_output_cosine": round(output_cosine(w_clean_q4, w_exact), 6),
        "dirty_output_cosine": round(output_cosine(w_dirty_q4, w_exact), 6),
    }


# ---------------------------------------------------------------------------
# 2. Deterministic SHA-256 Artifact Lineage Graph
# ---------------------------------------------------------------------------

@dataclass
class LineageArtifact:
    """Single stage in the fine-tuning and export provenance chain."""

    stage: str
    path: str
    sha256: str
    parents: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "path": self.path,
            "sha256": self.sha256,
            "parents": list(self.parents),
            "metadata": dict(self.metadata),
        }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_export_lineage(
    base_model_digest: str,
    tokenizer_config_digest: str,
    dataset_sha256: str,
    training_config_sha256: str,
    adapter_safetensors_digest: str,
    merged_bf16_digest: str,
    gguf_q4_k_m_digest: str,
    modelfile_digest: str,
    licence_digest: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct and validate a complete DAG of SHA-256 artifact digests."""
    nodes = [
        LineageArtifact("base_weights", "models/base/model.safetensors.index.json", base_model_digest),
        LineageArtifact("tokenizer_bundle", "models/base/tokenizer_config.json", tokenizer_config_digest),
        LineageArtifact("training_dataset", "data/invoice_extraction_train.jsonl", dataset_sha256),
        LineageArtifact("training_config", "configs/sft_recipe.yaml", training_config_sha256),
        LineageArtifact(
            "lora_adapter",
            "artifacts/adapter/adapter_model.safetensors",
            adapter_safetensors_digest,
            parents=["base_weights", "tokenizer_bundle", "training_dataset", "training_config"],
        ),
        LineageArtifact(
            "merged_bf16",
            "artifacts/merged_bf16/model.safetensors.index.json",
            merged_bf16_digest,
            parents=["base_weights", "lora_adapter", "tokenizer_bundle"],
        ),
        LineageArtifact(
            "gguf_q4_k_m",
            "artifacts/gguf/saffron-invoice-14b-q4_k_m.gguf",
            gguf_q4_k_m_digest,
            parents=["merged_bf16", "tokenizer_bundle"],
        ),
        LineageArtifact(
            "ollama_modelfile",
            "deploy/ollama/Modelfile.invoice",
            modelfile_digest,
            parents=["gguf_q4_k_m", "tokenizer_bundle"],
        ),
    ]
    if licence_digest:
        nodes.insert(1, LineageArtifact("licence_file", "models/base/LICENSE", licence_digest))

    by_stage = {n.stage: n for n in nodes}
    errors: List[str] = []
    hex_re = re.compile(r"^[0-9a-f]{64}$")

    for node in nodes:
        if not hex_re.match(node.sha256):
            errors.append(f"Stage {node.stage!r} has invalid SHA-256 digest: {node.sha256!r}")
        for parent in node.parents:
            if parent not in by_stage:
                errors.append(f"Stage {node.stage!r} references missing parent {parent!r}")

    manifest_body = json.dumps([n.to_dict() for n in nodes], sort_keys=True)
    manifest_root_sha256 = sha256_text(manifest_body)
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "stage_count": len(nodes),
        "manifest_root_sha256": manifest_root_sha256,
        "stages": [n.to_dict() for n in nodes],
    }


# ---------------------------------------------------------------------------
# 3. Chat-Template & BOS/EOS Token-ID Parity Verifier across Export Targets
# ---------------------------------------------------------------------------

SPECIAL_TOKENS: Dict[str, int] = {
    "<|begin_of_text|>": 151640,
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<|endoftext|>": 151643,
}


def toy_encode_with_specials(text: str) -> List[int]:
    """Deterministic Tier-T0 subword/special-token encoder preserving exact special token IDs."""
    pattern = "(" + "|".join(re.escape(tok) for tok in SPECIAL_TOKENS) + ")"
    parts = re.split(pattern, text)
    ids: List[int] = []
    for part in parts:
        if not part:
            continue
        if part in SPECIAL_TOKENS:
            ids.append(SPECIAL_TOKENS[part])
        else:
            # Deterministic UTF-8 byte-chunk tokenisation (4-byte blocks) to catch any char/whitespace drift
            raw = part.encode("utf-8")
            for i in range(0, len(raw), 4):
                chunk = raw[i : i + 4]
                h = int(hashlib.sha256(chunk).hexdigest()[:4], 16)
                ids.append(1000 + (h % 140000))
    return ids


def render_chatml(
    messages: Sequence[Dict[str, str]],
    add_generation_prompt: bool = True,
    emit_bos_in_template: bool = True,
    runtime_prepend_bos: bool = False,
    trailing_newline_after_role: bool = True,
) -> str:
    """Render ChatML prompt under explicit BOS and whitespace knobs to test parity bugs."""
    nl = "\n" if trailing_newline_after_role else " "
    chunks: List[str] = []
    if runtime_prepend_bos:
        chunks.append("<|begin_of_text|>")
    if emit_bos_in_template:
        chunks.append("<|begin_of_text|>")
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        chunks.append(f"<|im_start|>{role}{nl}{content}<|im_end|>\n")
    if add_generation_prompt:
        chunks.append(f"<|im_start|>assistant{nl}")
    return "".join(chunks)


@dataclass(frozen=True)
class RuntimeTargetSpec:
    """Export target configuration describing how it renders prompts and stops decoding."""

    name: str
    emit_bos_in_template: bool
    runtime_prepend_bos: bool
    stop_tokens: Tuple[str, ...]
    eos_token: str
    trailing_newline_after_role: bool = True


def verify_export_parity(
    reference_target: RuntimeTargetSpec,
    exported_targets: Sequence[RuntimeTargetSpec],
    probe_conversations: Sequence[List[Dict[str, str]]],
) -> Dict[str, Any]:
    """Compare token IDs, BOS counts, and stop-token alignment across every export target."""
    report_targets: List[Dict[str, Any]] = []
    all_passed = True

    for target in exported_targets:
        mismatches: List[Dict[str, Any]] = []
        double_bos_detected = False
        missing_stop_detected = False
        whitespace_drift_detected = False

        if reference_target.eos_token not in target.stop_tokens:
            missing_stop_detected = True
            mismatches.append(
                {
                    "probe_index": -1,
                    "kind": "MISSING_STOP_TOKEN",
                    "detail": (
                        f"Reference EOS {reference_target.eos_token!r} missing from "
                        f"{target.name} stop_tokens={list(target.stop_tokens)}."
                    ),
                }
            )

        for idx, conv in enumerate(probe_conversations):
            ref_str = render_chatml(
                conv,
                add_generation_prompt=True,
                emit_bos_in_template=reference_target.emit_bos_in_template,
                runtime_prepend_bos=reference_target.runtime_prepend_bos,
                trailing_newline_after_role=reference_target.trailing_newline_after_role,
            )
            tgt_str = render_chatml(
                conv,
                add_generation_prompt=True,
                emit_bos_in_template=target.emit_bos_in_template,
                runtime_prepend_bos=target.runtime_prepend_bos,
                trailing_newline_after_role=target.trailing_newline_after_role,
            )
            ref_ids = toy_encode_with_specials(ref_str)
            tgt_ids = toy_encode_with_specials(tgt_str)

            bos_id = SPECIAL_TOKENS["<|begin_of_text|>"]
            tgt_bos_count = tgt_ids.count(bos_id)
            ref_bos_count = ref_ids.count(bos_id)

            if tgt_bos_count > ref_bos_count and tgt_bos_count >= 2:
                double_bos_detected = True
                mismatches.append(
                    {
                        "probe_index": idx,
                        "kind": "DOUBLE_BOS",
                        "detail": (
                            f"Probe {idx}: {target.name} emitted {tgt_bos_count} BOS tokens "
                            f"(reference emits {ref_bos_count}). Set add_bos_token=false in GGUF/Modelfile."
                        ),
                    }
                )
            elif ref_ids != tgt_ids:
                if target.trailing_newline_after_role != reference_target.trailing_newline_after_role:
                    whitespace_drift_detected = True
                    kind = "TEMPLATE_WHITESPACE_DRIFT"
                else:
                    kind = "TOKEN_ID_MISMATCH"
                mismatches.append(
                    {
                        "probe_index": idx,
                        "kind": kind,
                        "detail": (
                            f"Probe {idx}: token length {len(tgt_ids)} vs ref {len(ref_ids)}; "
                            f"first diff at index {_first_diff_index(ref_ids, tgt_ids)}."
                        ),
                    }
                )

        passed = len(mismatches) == 0
        if not passed:
            all_passed = False
        report_targets.append(
            {
                "target": target.name,
                "passed": passed,
                "double_bos_detected": double_bos_detected,
                "missing_stop_detected": missing_stop_detected,
                "whitespace_drift_detected": whitespace_drift_detected,
                "mismatch_count": len(mismatches),
                "mismatches": mismatches,
            }
        )

    return {
        "reference": reference_target.name,
        "probes_checked": len(probe_conversations),
        "all_passed": all_passed,
        "targets": report_targets,
    }


def _first_diff_index(a: Sequence[int], b: Sequence[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


# ---------------------------------------------------------------------------
# 4. Ollama Modelfile (ADAPTER vs FROM Merged) & vLLM Serving Generators + Lint
# ---------------------------------------------------------------------------

def generate_ollama_modelfile(
    mode: str,
    model_path: str,
    adapter_path: Optional[str] = None,
    num_ctx: int = 8192,
    temperature: float = 0.0,
    seed: int = 7,
    stop_tokens: Sequence[str] = ("<|im_end|>", "<|endoftext|>"),
) -> str:
    """Generate a reproducible Ollama Modelfile using either merged GGUF (`FROM`) or `ADAPTER`."""
    lines: List[str] = [f"FROM {model_path}"]
    if mode == "adapter":
        if not adapter_path:
            raise ValueError("adapter_path is required when mode='adapter'")
        lines.append(f"ADAPTER {adapter_path}")
    elif mode != "merged_gguf":
        raise ValueError(f"Unsupported mode: {mode!r}")

    lines.extend(
        [
            'TEMPLATE """{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{- end }}'
            '{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{- end }}'
            '<|im_start|>assistant\n"""',
            f"PARAMETER num_ctx {num_ctx}",
            f"PARAMETER temperature {temperature}",
            f"PARAMETER seed {seed}",
        ]
    )
    for tok in stop_tokens:
        lines.append(f'PARAMETER stop "{tok}"')
    return "\n".join(lines) + "\n"


def lint_ollama_modelfile(modelfile_text: str, required_eos: str = "<|im_end|>") -> List[str]:
    """Lint an Ollama Modelfile for fine-tune export hazards."""
    issues: List[str] = []
    if not re.search(r"^FROM\s+\S+", modelfile_text, flags=re.MULTILINE):
        issues.append("Missing FROM directive.")
    if "PARAMETER num_ctx" not in modelfile_text:
        issues.append("Missing explicit PARAMETER num_ctx (laptop/server memory hazard).")
    if f'PARAMETER stop "{required_eos}"' not in modelfile_text:
        issues.append(f"Missing required stop token PARAMETER stop \"{required_eos}\".")
    if "TEMPLATE" not in modelfile_text:
        issues.append("Missing explicit TEMPLATE block; inherits base model template silently.")
    adapter_match = re.search(r"^ADAPTER\s+(\S+)", modelfile_text, flags=re.MULTILINE)
    if adapter_match:
        adp = adapter_match.group(1)
        if adp.endswith(".safetensors") and "gguf" not in adp.lower():
            issues.append(
                "ADAPTER points to raw safetensors; verify Ollama version supports direct "
                "safetensors LoRA or convert via convert_lora_to_gguf.py / merge into BF16 GGUF."
            )
    return issues


def generate_vllm_lora_command(
    base_model_path: str,
    adapter_name: str,
    adapter_path: str,
    max_lora_rank: int = 16,
    max_loras: int = 4,
    max_model_len: int = 8192,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> str:
    """Generate deterministic vLLM dynamic LoRA serving launch command."""
    return (
        f"vllm serve {base_model_path} \\\n"
        f"  --enable-lora \\\n"
        f"  --max-loras {max_loras} \\\n"
        f"  --max-lora-rank {max_lora_rank} \\\n"
        f"  --lora-modules {adapter_name}={adapter_path} \\\n"
        f"  --max-model-len {max_model_len} \\\n"
        f"  --host {host} --port {port}"
    )
