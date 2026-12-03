"""CPU NumPy reference verification of batched Multi-LoRA (SGMV) vs merged weights.

Implements:
1. Exact reference forward pass using per-adapter statically merged matrices
   W_i = W_0 + (alpha_i / r_i) * B_i @ A_i.
2. Segmented Gather Matrix-Vector/Matrix (SGMV) continuous-batch forward pass:
   shared base GEMM Y_base = X @ W_0^T, followed by adapter-segmented shrink
   U_s = X_s @ A_i^T and expand Y_delta = (alpha_i / r_i) * U_s @ B_i^T,
   supporting heterogeneous ranks r_i <= max_rank and mixed base-only requests.
3. Zero-cross-talk tenant isolation test across adapters inside one batch.
4. Cryptographic SHA-256 adapter manifest verification (Aldermoor air-gap pattern).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class LoRAAdapterWeights:
    """Single linear layer's low-rank adapter matrices (A, B) and scaling metadata."""

    adapter_id: str
    base_model_digest: str
    rank: int
    alpha: float
    a_matrix: np.ndarray  # shape: (rank, d_in)
    b_matrix: np.ndarray  # shape: (d_out, rank)

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError("rank must be strictly positive")
        if self.a_matrix.ndim != 2 or self.b_matrix.ndim != 2:
            raise ValueError("A and B matrices must be 2-D arrays")
        if self.a_matrix.shape[0] != self.rank:
            raise ValueError(
                f"A matrix rows ({self.a_matrix.shape[0]}) != rank ({self.rank})"
            )
        if self.b_matrix.shape[1] != self.rank:
            raise ValueError(
                f"B matrix cols ({self.b_matrix.shape[1]}) != rank ({self.rank})"
            )

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    @property
    def d_in(self) -> int:
        return int(self.a_matrix.shape[1])

    @property
    def d_out(self) -> int:
        return int(self.b_matrix.shape[0])

    def sha256_digest(self) -> str:
        """Deterministic SHA-256 digest over canonical metadata + raw float64 bytes."""
        h = hashlib.sha256()
        meta = {
            "adapter_id": self.adapter_id,
            "base_model_digest": self.base_model_digest,
            "rank": self.rank,
            "alpha": float(self.alpha),
            "a_shape": list(self.a_matrix.shape),
            "b_shape": list(self.b_matrix.shape),
        }
        h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        h.update(np.ascontiguousarray(self.a_matrix, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(self.b_matrix, dtype=np.float64).tobytes())
        return h.hexdigest()


@dataclass(frozen=True)
class EquivalenceReport:
    """Numerical equivalence and tenant-isolation verification results."""

    batch_size: int
    d_in: int
    d_out: int
    max_rank: int
    num_distinct_adapters: int
    num_base_only_requests: int
    fp64_max_abs_diff: float
    fp64_max_rel_diff: float
    fp32_max_abs_diff: float
    bf16_sim_max_abs_diff: float
    padded_slot_max_abs_diff: float
    cross_talk_max_abs_diff: float
    passed: bool


def make_synthetic_adapter(
    adapter_id: str,
    d_in: int,
    d_out: int,
    rank: int,
    alpha: float,
    base_model_digest: str,
    seed: int,
) -> LoRAAdapterWeights:
    """Create a deterministic seeded LoRA adapter with Kaiming-like A and non-zero B."""
    rng = np.random.default_rng(seed)
    a_mat = rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(rank, d_in)).astype(np.float64)
    b_mat = rng.normal(0.0, 0.05 / np.sqrt(rank), size=(d_out, rank)).astype(np.float64)
    return LoRAAdapterWeights(
        adapter_id=adapter_id,
        base_model_digest=base_model_digest,
        rank=rank,
        alpha=alpha,
        a_matrix=a_mat,
        b_matrix=b_mat,
    )


def _round_to_bf16(arr: np.ndarray) -> np.ndarray:
    """Deterministic round-to-nearest-even simulation of IEEE-like BF16 truncation."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even into upper 16 bits
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u32_rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return u32_rounded.view(np.float32).astype(np.float64)


def forward_merged_per_adapter(
    x: np.ndarray,
    w0: np.ndarray,
    adapters: Mapping[str, LoRAAdapterWeights],
    request_adapter_ids: Sequence[Optional[str]],
    simulate_dtype: str = "float64",
) -> np.ndarray:
    """Reference forward pass: explicitly forms W_i = W_0 + (alpha_i/r_i) B_i A_i per request."""
    if x.ndim != 2:
        raise ValueError("x must have shape (batch_size, d_in)")
    batch_size, d_in = x.shape
    d_out, w_in = w0.shape
    if d_in != w_in:
        raise ValueError(f"Dimension mismatch: x has d_in={d_in}, W0 has {w_in}")
    if len(request_adapter_ids) != batch_size:
        raise ValueError("request_adapter_ids length must match batch_size")

    merged_cache: Dict[Optional[str], np.ndarray] = {}
    out = np.zeros((batch_size, d_out), dtype=np.float64)

    for b, aid in enumerate(request_adapter_ids):
        if aid not in merged_cache:
            if aid is None:
                w_eff = w0.astype(np.float64, copy=True)
            else:
                if aid not in adapters:
                    raise KeyError(f"Unknown adapter_id '{aid}'")
                ad = adapters[aid]
                delta_w = ad.scale * (ad.b_matrix @ ad.a_matrix)
                w_eff = w0 + delta_w
            if simulate_dtype == "float32":
                w_eff = w_eff.astype(np.float32).astype(np.float64)
            elif simulate_dtype == "bf16":
                w_eff = _round_to_bf16(w_eff)
            merged_cache[aid] = w_eff

        xb = x[b]
        if simulate_dtype == "float32":
            xb = xb.astype(np.float32)
            out[b] = (xb @ merged_cache[aid].astype(np.float32).T).astype(np.float64)
        elif simulate_dtype == "bf16":
            xb_q = _round_to_bf16(xb)
            out[b] = _round_to_bf16(xb_q @ merged_cache[aid].T)
        else:
            out[b] = xb @ merged_cache[aid].T
    return out


def build_sgmv_segments(
    request_adapter_ids: Sequence[Optional[str]],
) -> Tuple[np.ndarray, List[Tuple[Optional[str], int, int]]]:
    """Group heterogeneous request indices by adapter_id into contiguous SGMV segments.

    Returns:
        perm: Permutation indices sorting batch tokens by adapter_id (None placed last).
        segments: List of (adapter_id, start, end) slices over the permuted batch.
    """
    buckets: Dict[Optional[str], List[int]] = {}
    for idx, aid in enumerate(request_adapter_ids):
        buckets.setdefault(aid, []).append(idx)

    # Deterministic order: named adapters sorted lexicographically, base-only (None) last
    ordered_keys: List[Optional[str]] = sorted(k for k in buckets if k is not None)
    if None in buckets:
        ordered_keys.append(None)

    perm_list: List[int] = []
    segments: List[Tuple[Optional[str], int, int]] = []
    cursor = 0
    for key in ordered_keys:
        idxs = buckets[key]
        perm_list.extend(idxs)
        segments.append((key, cursor, cursor + len(idxs)))
        cursor += len(idxs)
    return np.asarray(perm_list, dtype=np.int64), segments


def forward_sgmv_batched(
    x: np.ndarray,
    w0: np.ndarray,
    adapters: Mapping[str, LoRAAdapterWeights],
    request_adapter_ids: Sequence[Optional[str]],
    max_rank: Optional[int] = None,
    use_padded_slots: bool = False,
    simulate_dtype: str = "float64",
) -> np.ndarray:
    """Batched Multi-LoRA forward pass via shared base GEMM + SGMV shrink/expand.

    Computes Y = X W_0^T + scatter( (alpha_i / r_i) * (X_s A_i^T) B_i^T )
    for heterogeneous adapter IDs in one continuous batch.

    When ``use_padded_slots=True``, every adapter is zero-padded along the rank axis
    to ``max_rank`` inside a uniform slot pool tensor, verifying that zero-padding
    preserves exact mathematical equivalence for mixed-rank batches.
    """
    if x.ndim != 2:
        raise ValueError("x must have shape (batch_size, d_in)")
    batch_size, d_in = x.shape
    d_out, w_in = w0.shape
    if d_in != w_in:
        raise ValueError(f"Dimension mismatch: x has d_in={d_in}, W0 has {w_in}")
    if len(request_adapter_ids) != batch_size:
        raise ValueError("request_adapter_ids length must match batch_size")

    # 1. Shared base GEMM across the entire heterogeneous batch
    if simulate_dtype == "float32":
        x_use = x.astype(np.float32)
        w0_use = w0.astype(np.float32)
        y = (x_use @ w0_use.T).astype(np.float64)
    elif simulate_dtype == "bf16":
        x_use = _round_to_bf16(x)
        w0_use = _round_to_bf16(w0)
        y = _round_to_bf16(x_use @ w0_use.T)
    else:
        x_use = x.astype(np.float64, copy=False)
        y = x_use @ w0.T

    # 2. Segment tokens by adapter_id (Punica / Triton SGMV gather)
    perm, segments = build_sgmv_segments(request_adapter_ids)
    x_perm = x_use[perm]
    delta_perm = np.zeros((batch_size, d_out), dtype=np.float64)

    for aid, start, end in segments:
        if aid is None:
            continue
        if aid not in adapters:
            raise KeyError(f"Unknown adapter_id '{aid}'")
        ad = adapters[aid]
        if max_rank is not None and ad.rank > max_rank:
            raise ValueError(
                f"Adapter '{aid}' rank {ad.rank} exceeds slot pool max_rank {max_rank}"
            )

        a_mat = ad.a_matrix
        b_mat = ad.b_matrix
        if use_padded_slots:
            if max_rank is None:
                raise ValueError("max_rank must be set when use_padded_slots=True")
            a_pad = np.zeros((max_rank, d_in), dtype=np.float64)
            b_pad = np.zeros((d_out, max_rank), dtype=np.float64)
            a_pad[: ad.rank, :] = a_mat
            b_pad[:, : ad.rank] = b_mat
            a_mat, b_mat = a_pad, b_pad

        x_seg = x_perm[start:end]
        if simulate_dtype == "float32":
            u_seg = x_seg.astype(np.float32) @ a_mat.astype(np.float32).T
            d_seg = np.float32(ad.scale) * (u_seg @ b_mat.astype(np.float32).T)
            delta_perm[start:end] = d_seg.astype(np.float64)
        elif simulate_dtype == "bf16":
            u_seg = _round_to_bf16(x_seg @ _round_to_bf16(a_mat).T)
            d_seg = _round_to_bf16(ad.scale * (u_seg @ _round_to_bf16(b_mat).T))
            delta_perm[start:end] = d_seg
        else:
            # SGMV shrink -> scale -> expand
            u_seg = x_seg @ a_mat.T
            delta_perm[start:end] = ad.scale * (u_seg @ b_mat.T)

    # 3. Scatter-add delta back to original batch order
    y_out = y.copy()
    if simulate_dtype == "bf16":
        y_out[perm] = _round_to_bf16(y_out[perm] + delta_perm)
    elif simulate_dtype == "float32":
        y_out[perm] = (y_out[perm].astype(np.float32) + delta_perm.astype(np.float32)).astype(
            np.float64
        )
    else:
        y_out[perm] += delta_perm
    return y_out


def verify_batched_equivalence(
    d_in: int = 128,
    d_out: int = 128,
    batch_size: int = 32,
    max_rank: int = 32,
    seed: int = 20261203,
) -> EquivalenceReport:
    """Execute end-to-end equivalence and tenant-isolation verification on CPU."""
    rng = np.random.default_rng(seed)
    base_digest = "sha256:saffron-base-31b-fp8-v1"
    w0 = rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(d_out, d_in)).astype(np.float64)
    x = rng.normal(0.0, 1.0, size=(batch_size, d_in)).astype(np.float64)

    # Five Saffron-named adapters with heterogeneous ranks (8, 16, 16, 8, 32)
    adapter_specs = [
        ("invoice_extraction", 16, 32.0),
        ("tax_notice_triage", 16, 32.0),
        ("email_drafting", 8, 16.0),
        ("clause_tagger", 8, 16.0),
        ("policy_qa", 32, 64.0),
    ]
    adapters: Dict[str, LoRAAdapterWeights] = {}
    for idx, (aid, r, alpha) in enumerate(adapter_specs):
        adapters[aid] = make_synthetic_adapter(
            adapter_id=aid,
            d_in=d_in,
            d_out=d_out,
            rank=r,
            alpha=alpha,
            base_model_digest=base_digest,
            seed=seed + 100 + idx,
        )

    # Mixed continuous batch including all 5 adapters plus base-only (None) requests
    pool_choices: List[Optional[str]] = [s[0] for s in adapter_specs] + [None]
    request_ids: List[Optional[str]] = [
        pool_choices[i % len(pool_choices)] for i in range(batch_size)
    ]

    # 1. FP64 exactness check
    y_merged_64 = forward_merged_per_adapter(x, w0, adapters, request_ids, "float64")
    y_sgmv_64 = forward_sgmv_batched(x, w0, adapters, request_ids, max_rank, False, "float64")
    abs_diff_64 = float(np.max(np.abs(y_merged_64 - y_sgmv_64)))
    rel_diff_64 = float(abs_diff_64 / max(1e-12, float(np.max(np.abs(y_merged_64)))))

    # 2. Zero-padded uniform rank slot check
    y_padded_64 = forward_sgmv_batched(x, w0, adapters, request_ids, max_rank, True, "float64")
    padded_diff = float(np.max(np.abs(y_sgmv_64 - y_padded_64)))

    # 3. FP32 & simulated BF16 non-associativity drift measurement
    y_merged_32 = forward_merged_per_adapter(x, w0, adapters, request_ids, "float32")
    y_sgmv_32 = forward_sgmv_batched(x, w0, adapters, request_ids, max_rank, False, "float32")
    abs_diff_32 = float(np.max(np.abs(y_merged_32 - y_sgmv_32)))

    y_merged_bf16 = forward_merged_per_adapter(x, w0, adapters, request_ids, "bf16")
    y_sgmv_bf16 = forward_sgmv_batched(x, w0, adapters, request_ids, max_rank, False, "bf16")
    abs_diff_bf16 = float(np.max(np.abs(y_merged_bf16 - y_sgmv_bf16)))

    # 4. Zero-cross-talk isolation check: radically perturb adapter 0 and verify others unchanged
    perturbed = dict(adapters)
    ad0 = adapters["invoice_extraction"]
    perturbed["invoice_extraction"] = LoRAAdapterWeights(
        adapter_id=ad0.adapter_id,
        base_model_digest=ad0.base_model_digest,
        rank=ad0.rank,
        alpha=ad0.alpha,
        a_matrix=ad0.a_matrix * 100.0,
        b_matrix=ad0.b_matrix + 5.0,
    )
    y_pert = forward_sgmv_batched(x, w0, perturbed, request_ids, max_rank, True, "float64")
    other_mask = np.asarray([aid != "invoice_extraction" for aid in request_ids], dtype=bool)
    cross_talk = float(np.max(np.abs(y_padded_64[other_mask] - y_pert[other_mask])))

    passed = (abs_diff_64 < 1e-12) and (padded_diff < 1e-12) and (cross_talk == 0.0)

    return EquivalenceReport(
        batch_size=batch_size,
        d_in=d_in,
        d_out=d_out,
        max_rank=max_rank,
        num_distinct_adapters=len({a for a in request_ids if a is not None}),
        num_base_only_requests=sum(1 for a in request_ids if a is None),
        fp64_max_abs_diff=abs_diff_64,
        fp64_max_rel_diff=rel_diff_64,
        fp32_max_abs_diff=abs_diff_32,
        bf16_sim_max_abs_diff=abs_diff_bf16,
        padded_slot_max_abs_diff=padded_diff,
        cross_talk_max_abs_diff=cross_talk,
        passed=passed,
    )


@dataclass(frozen=True)
class ManifestVerificationResult:
    """Result of Aldermoor-style cryptographic adapter admission control."""

    adapter_id: str
    admitted: bool
    reason: str
    expected_digest: Optional[str]
    observed_digest: str


class AdapterManifestVerifier:
    """Air-gap adapter admission verifier pinning SHA-256 digests, base model, and rank.

    Models Aldermoor Health Data GmbH's strict change-board admission rule:
    an adapter enters the active GPU slot pool only if:
      1. Its adapter_id is registered in the signed manifest;
      2. Its base_model_digest matches the currently loaded base model digest;
      3. Its rank <= max_lora_rank;
      4. Its computed SHA-256 digest matches the signed manifest entry byte-for-byte;
      5. Its tenant_scope (if bound) matches the requesting tenant context.
    """

    def __init__(
        self,
        pinned_base_digest: str,
        max_lora_rank: int,
        manifest: Mapping[str, Tuple[str, str]],
    ) -> None:
        """Args:
            pinned_base_digest: Expected SHA-256 digest of the loaded base model.
            max_lora_rank: Maximum rank supported by the pre-allocated slot pool.
            manifest: Mapping adapter_id -> (expected_sha256_digest, allowed_tenant_id).
        """
        self.pinned_base_digest = pinned_base_digest
        self.max_lora_rank = max_lora_rank
        self.manifest = dict(manifest)

    def verify_admission(
        self,
        adapter: LoRAAdapterWeights,
        requesting_tenant: str,
    ) -> ManifestVerificationResult:
        observed = adapter.sha256_digest()
        if adapter.adapter_id not in self.manifest:
            return ManifestVerificationResult(
                adapter_id=adapter.adapter_id,
                admitted=False,
                reason="REJECTED_UNREGISTERED_ADAPTER",
                expected_digest=None,
                observed_digest=observed,
            )
        expected_digest, allowed_tenant = self.manifest[adapter.adapter_id]
        if adapter.base_model_digest != self.pinned_base_digest:
            return ManifestVerificationResult(
                adapter_id=adapter.adapter_id,
                admitted=False,
                reason="REJECTED_BASE_MODEL_MISMATCH",
                expected_digest=expected_digest,
                observed_digest=observed,
            )
        if adapter.rank > self.max_lora_rank:
            return ManifestVerificationResult(
                adapter_id=adapter.adapter_id,
                admitted=False,
                reason="REJECTED_RANK_EXCEEDS_POOL",
                expected_digest=expected_digest,
                observed_digest=observed,
            )
        if observed != expected_digest:
            return ManifestVerificationResult(
                adapter_id=adapter.adapter_id,
                admitted=False,
                reason="REJECTED_DIGEST_MISMATCH",
                expected_digest=expected_digest,
                observed_digest=observed,
            )
        if requesting_tenant != allowed_tenant:
            return ManifestVerificationResult(
                adapter_id=adapter.adapter_id,
                admitted=False,
                reason="REJECTED_TENANT_SCOPE_VIOLATION",
                expected_digest=expected_digest,
                observed_digest=observed,
            )
        return ManifestVerificationResult(
            adapter_id=adapter.adapter_id,
            admitted=True,
            reason="ADMITTED",
            expected_digest=expected_digest,
            observed_digest=observed,
        )
