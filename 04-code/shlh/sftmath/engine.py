"""Pure-NumPy SFT training engine: assistant masking, sequence packing, LoRA, rsLoRA, DoRA.

Implements exact analytical forward and backward passes (float64 for numerical
verification) proving:
  1. Assistant-only response masking (-100) vs unmasked prompt loss dilution.
  2. Sequence packing with position-ID resets and block-diagonal causal masks.
  3. Gradient accumulation token-count weighting bug vs exact token-weighted mean.
  4. LoRA (alpha/r) and rsLoRA (alpha/sqrt(r)) step-0 identity, gradient rank
     scaling, monotonic SFT loss reduction, and exact weight-merge equivalence.
  5. DoRA magnitude-direction decomposition W' = m * (W_0 + s B A) / ||W_0 + s B A||_c
     with exact analytical gradients and merge equivalence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

IGNORE_INDEX: int = -100


@dataclass(frozen=True)
class SFTExample:
    """Single supervised fine-tuning example with next-token shifted labels."""

    input_ids: np.ndarray  # shape (T,), tokens fed at positions 0..T-1
    labels: np.ndarray  # shape (T,), target tokens for positions 1..T (prompt masked to -100)
    prompt_len: int
    response_len: int
    has_eos: bool
    eos_unmasked: bool


def build_sft_example(
    prompt_ids: list[int],
    response_ids: list[int],
    eos_id: int,
    mask_prompt: bool = True,
    append_eos: bool = True,
    mask_eos_bug: bool = False,
    ignore_index: int = IGNORE_INDEX,
) -> SFTExample:
    """Build causal next-token input/target tensors with assistant-only masking.

    Given full token sequence z = [p_0, ..., p_{P-1}, r_0, ..., r_{R-1}, EOS]:
      - Model input at step t is z[t] for t = 0 .. L-2 (length T = L - 1).
      - Target label at step t is z[t + 1] (next-token prediction).
      - When mask_prompt=True, target positions predicting prompt tokens
        (i.e. t = 0 .. P - 2, whose target z[t + 1] is inside the prompt) are set
        to ignore_index (-100). Position t = P - 1 (the final prompt / assistant-header
        token) predicts r_0, so it is UNMASKED!
    """
    if len(prompt_ids) < 1:
        raise ValueError("prompt_ids must contain at least one token")
    if len(response_ids) < 1:
        raise ValueError("response_ids must contain at least one token")

    resp = list(response_ids)
    has_eos = False
    if append_eos:
        if not resp or resp[-1] != eos_id:
            resp.append(eos_id)
        has_eos = True
    else:
        has_eos = len(resp) > 0 and resp[-1] == eos_id

    full = list(prompt_ids) + resp
    p_len = len(prompt_ids)
    r_len = len(resp)

    inp = np.array(full[:-1], dtype=np.int64)
    lbl = np.array(full[1:], dtype=np.int64)

    if mask_prompt:
        # Targets lbl[0 .. p_len-2] correspond to prompt tokens full[1 .. p_len-1].
        # Target lbl[p_len-1] is full[p_len] = first assistant response token r_0.
        if p_len > 1:
            lbl[: p_len - 1] = ignore_index

    if mask_eos_bug and has_eos:
        lbl[-1] = ignore_index

    eos_unmasked = bool(has_eos and lbl[-1] == eos_id)
    return SFTExample(
        input_ids=inp,
        labels=lbl,
        prompt_len=p_len,
        response_len=r_len,
        has_eos=has_eos,
        eos_unmasked=eos_unmasked,
    )


@dataclass(frozen=True)
class BlockDiagonalMaskResult:
    """Explicit causal mask comparing naive packing against block-diagonal packing."""

    seq_len: int
    doc_ids: np.ndarray  # shape (S,), -1 for padding
    position_ids: np.ndarray  # shape (S,), resets to 0 per document
    causal_mask_naive: np.ndarray  # bool (S, S): True where allowed
    causal_mask_block_diag: np.ndarray  # bool (S, S): True where allowed
    cross_doc_leaked_pairs: int
    allowed_block_diag_pairs: int


@dataclass(frozen=True)
class PackedBatch:
    """Packed fixed-length sequences with block-diagonal attention masks."""

    input_ids: np.ndarray  # (N_packs, max_seq_len)
    labels: np.ndarray  # (N_packs, max_seq_len)
    position_ids: np.ndarray  # (N_packs, max_seq_len)
    doc_ids: np.ndarray  # (N_packs, max_seq_len), -1 for padding
    block_diag_masks: list[BlockDiagonalMaskResult]
    num_examples: int
    num_packs: int
    total_real_tokens: int
    total_padded_slots_unpacked: int
    total_packed_slots: int
    unpacked_efficiency: float
    packed_efficiency: float
    throughput_gain_ratio: float


def build_block_diagonal_mask(doc_ids: np.ndarray, position_ids: np.ndarray) -> BlockDiagonalMaskResult:
    """Construct both naive causal mask and leak-free block-diagonal causal mask."""
    S = doc_ids.shape[0]
    row = np.arange(S)[:, None]
    col = np.arange(S)[None, :]
    is_real_q = doc_ids[:, None] >= 0
    is_real_k = doc_ids[None, :] >= 0
    causal = (col <= row) & is_real_q & is_real_k
    same_doc = doc_ids[:, None] == doc_ids[None, :]
    block_diag = causal & same_doc
    leaked = int(np.sum(causal & (~same_doc)))
    allowed = int(np.sum(block_diag))
    return BlockDiagonalMaskResult(
        seq_len=S,
        doc_ids=doc_ids.copy(),
        position_ids=position_ids.copy(),
        causal_mask_naive=causal,
        causal_mask_block_diag=block_diag,
        cross_doc_leaked_pairs=leaked,
        allowed_block_diag_pairs=allowed,
    )


def pack_sequences(
    examples: list[SFTExample],
    max_seq_len: int,
    pad_id: int = 0,
    ignore_index: int = IGNORE_INDEX,
) -> PackedBatch:
    """First-fit-decreasing sequence packing with RoPE position resets and block-diagonal masks.

    Guarantees:
      - No example boundary ever leaks across labels: the final token of document d
        predicts EOS (already aligned inside each SFTExample), never the first token
        of document d+1.
      - position_ids reset to 0 at every new example start.
      - Block-diagonal mask forbids any token in document d2 from attending to document d1.
    """
    if not examples:
        raise ValueError("examples must be non-empty")
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")

    # Sort descending by length for tight first-fit-decreasing bin packing
    ordered = sorted(examples, key=lambda ex: ex.input_ids.size, reverse=True)
    if ordered[0].input_ids.size > max_seq_len:
        raise ValueError(
            f"Example length {ordered[0].input_ids.size} exceeds max_seq_len={max_seq_len}"
        )

    bins: list[list[SFTExample]] = []
    bin_rem: list[int] = []
    for ex in ordered:
        L = ex.input_ids.size
        placed = False
        for idx, rem in enumerate(bin_rem):
            if rem >= L:
                bins[idx].append(ex)
                bin_rem[idx] -= L
                placed = True
                break
        if not placed:
            bins.append([ex])
            bin_rem.append(max_seq_len - L)

    n_packs = len(bins)
    inp_arr = np.full((n_packs, max_seq_len), pad_id, dtype=np.int64)
    lbl_arr = np.full((n_packs, max_seq_len), ignore_index, dtype=np.int64)
    pos_arr = np.zeros((n_packs, max_seq_len), dtype=np.int64)
    doc_arr = np.full((n_packs, max_seq_len), -1, dtype=np.int64)
    masks: list[BlockDiagonalMaskResult] = []

    total_real = 0
    for p_idx, group in enumerate(bins):
        cursor = 0
        for d_idx, ex in enumerate(group):
            L = ex.input_ids.size
            inp_arr[p_idx, cursor : cursor + L] = ex.input_ids
            lbl_arr[p_idx, cursor : cursor + L] = ex.labels
            pos_arr[p_idx, cursor : cursor + L] = np.arange(L, dtype=np.int64)
            doc_arr[p_idx, cursor : cursor + L] = d_idx
            cursor += L
            total_real += L
        masks.append(build_block_diagonal_mask(doc_arr[p_idx], pos_arr[p_idx]))

    unpacked_slots = len(examples) * max_seq_len
    packed_slots = n_packs * max_seq_len
    unpacked_eff = total_real / unpacked_slots
    packed_eff = total_real / packed_slots
    gain = unpacked_slots / packed_slots

    return PackedBatch(
        input_ids=inp_arr,
        labels=lbl_arr,
        position_ids=pos_arr,
        doc_ids=doc_arr,
        block_diag_masks=masks,
        num_examples=len(examples),
        num_packs=n_packs,
        total_real_tokens=total_real,
        total_padded_slots_unpacked=unpacked_slots,
        total_packed_slots=packed_slots,
        unpacked_efficiency=unpacked_eff,
        packed_efficiency=packed_eff,
        throughput_gain_ratio=gain,
    )


def masked_cross_entropy(
    logits: np.ndarray,
    labels: np.ndarray,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[float, np.ndarray, int]:
    """Exact numerically stable causal cross-entropy with -100 assistant masking.

    Args:
        logits: shape (..., V)
        labels: shape (...), integer token IDs or ignore_index (-100)

    Returns:
        (mean_loss, d_logits, unmasked_count)
    """
    orig_shape = logits.shape
    V = orig_shape[-1]
    flat_logits = logits.reshape(-1, V).astype(np.float64)
    flat_labels = labels.reshape(-1)

    valid_mask = flat_labels != ignore_index
    m = int(np.sum(valid_mask))
    d_logits = np.zeros_like(flat_logits)
    if m == 0:
        return 0.0, d_logits.reshape(orig_shape), 0

    valid_logits = flat_logits[valid_mask]
    valid_targets = flat_labels[valid_mask]

    # Log-sum-exp trick for numerical stability
    max_z = np.max(valid_logits, axis=-1, keepdims=True)
    shifted = valid_logits - max_z
    exp_z = np.exp(shifted)
    sum_exp = np.sum(exp_z, axis=-1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)
    probs = exp_z / sum_exp

    nll = -log_probs[np.arange(m), valid_targets]
    loss = float(np.mean(nll))

    grad_valid = probs.copy()
    grad_valid[np.arange(m), valid_targets] -= 1.0
    grad_valid /= float(m)
    d_logits[valid_mask] = grad_valid
    return loss, d_logits.reshape(orig_shape), m


def compare_gradient_accumulation_bug(
    microbatch_token_losses: list[list[float]],
) -> dict[str, float]:
    """Quantify the gradient-accumulation averaging bug on variable-length responses.

    When G micro-batches have different numbers of unmasked assistant tokens M_g:
      - Buggy naive average: (1/G) * sum_g ( (1/M_g) * sum_{t in g} l_t )
        overweights short responses by (M_avg / M_g)!
      - Exact global token mean: (sum_g sum_{t in g} l_t) / (sum_g M_g)
    """
    if not microbatch_token_losses:
        raise ValueError("microbatch_token_losses must be non-empty")
    per_mb_means = [float(np.mean(losses)) for losses in microbatch_token_losses]
    naive_mean = float(np.mean(per_mb_means))
    all_losses = [x for losses in microbatch_token_losses for x in losses]
    exact_mean = float(np.mean(all_losses))
    counts = [len(losses) for losses in microbatch_token_losses]
    max_weight_ratio = max(counts) / min(counts)
    return {
        "naive_microbatch_mean": round(naive_mean, 6),
        "exact_token_weighted_mean": round(exact_mean, 6),
        "absolute_bias": round(naive_mean - exact_mean, 6),
        "relative_error_pct": round(100.0 * abs(naive_mean - exact_mean) / max(exact_mean, 1e-12), 3),
        "short_to_long_token_weight_ratio": round(max_weight_ratio, 3),
    }


class LoRALinear:
    """Linear layer with LoRA / rsLoRA adapter: y = x W_0^T + s * (x A^T) B^T.

    Shapes:
      W_0: (d_out, d_in) frozen base matrix
      A:   (r, d_in)     initialised ~ N(0, sigma^2)
      B:   (d_out, r)    initialised to exact zeros (guarantees step-0 identity!)
    Scaling:
      - Standard LoRA: s = alpha / r
      - rsLoRA:        s = alpha / sqrt(r)
    """

    def __init__(
        self,
        W0: np.ndarray,
        rank: int,
        alpha: float,
        use_rslora: bool = False,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.W0 = np.asarray(W0, dtype=np.float64).copy()
        self.d_out, self.d_in = self.W0.shape
        self.rank = rank
        self.alpha = float(alpha)
        self.use_rslora = use_rslora
        self.scale = self.alpha / math.sqrt(rank) if use_rslora else self.alpha / float(rank)

        gen = np.random.default_rng(0) if rng is None else rng
        # Kaiming-style Gaussian init for A; exact zeros for B
        sigma = 1.0 / math.sqrt(self.d_in)
        self.A = gen.normal(0.0, sigma, size=(rank, self.d_in)).astype(np.float64)
        self.B = np.zeros((self.d_out, rank), dtype=np.float64)

        self.grad_A = np.zeros_like(self.A)
        self.grad_B = np.zeros_like(self.B)
        self._cache_x: np.ndarray | None = None
        self._cache_xa: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute y = x W0^T + scale * (x A^T) B^T for x of shape (..., d_in)."""
        x_f64 = np.asarray(x, dtype=np.float64)
        xa = x_f64 @ self.A.T  # (..., r)
        out = (x_f64 @ self.W0.T) + self.scale * (xa @ self.B.T)
        self._cache_x = x_f64
        self._cache_xa = xa
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        """Analytical backward pass accumulating grad_A, grad_B and returning d_x."""
        assert self._cache_x is not None and self._cache_xa is not None
        x_2d = self._cache_x.reshape(-1, self.d_in)
        xa_2d = self._cache_xa.reshape(-1, self.rank)
        dy_2d = d_out.reshape(-1, self.d_out)

        # dL/dB = scale * dy^T @ (x A^T)
        self.grad_B += self.scale * (dy_2d.T @ xa_2d)
        # dL/d(xa) = scale * dy @ B
        d_xa = self.scale * (dy_2d @ self.B)
        # dL/dA = d_xa^T @ x
        self.grad_A += d_xa.T @ x_2d
        # dL/dx = dy @ W0 + d_xa @ A
        d_x = (dy_2d @ self.W0) + (d_xa @ self.A)
        return d_x.reshape(self._cache_x.shape)

    def zero_grad(self) -> None:
        self.grad_A.fill(0.0)
        self.grad_B.fill(0.0)

    def merged_weight(self) -> np.ndarray:
        """Exact merged weight W_merged = W0 + scale * (B @ A)."""
        return self.W0 + self.scale * (self.B @ self.A)

    def forward_merged(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) @ self.merged_weight().T

    def trainable_params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.A, self.grad_A), (self.B, self.grad_B)]


class DoRALinear:
    """Weight-Decomposed Low-Rank Adaptation (DoRA, Liu et al. 2024).

    Parameterises the effective weight matrix row-wise (per output channel):
      V  = W_0 + s * (B @ A)
      c  = ||V||_c  (L2 norm across input dimension d_in for each output row)
      W' = diag(m) @ (V / c) = (m / c)[:, None] * V
      y  = x @ W'^T

    Initialising B = 0 and m = ||W_0||_c guarantees exact step-0 identity:
      W'(0) = ||W_0||_c * (W_0 / ||W_0||_c) = W_0.

    Supports both exact analytical gradients through c = ||V||_c and the
    detached-norm memory-saving approximation from Liu et al. (2024).
    """

    def __init__(
        self,
        W0: np.ndarray,
        rank: int,
        alpha: float,
        use_rslora: bool = False,
        detach_norm: bool = False,
        eps: float = 1e-12,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.W0 = np.asarray(W0, dtype=np.float64).copy()
        self.d_out, self.d_in = self.W0.shape
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / math.sqrt(rank) if use_rslora else self.alpha / float(rank)
        self.detach_norm = detach_norm
        self.eps = eps

        gen = np.random.default_rng(0) if rng is None else rng
        sigma = 1.0 / math.sqrt(self.d_in)
        self.A = gen.normal(0.0, sigma, size=(rank, self.d_in)).astype(np.float64)
        self.B = np.zeros((self.d_out, rank), dtype=np.float64)
        # Magnitude vector initialised to row-wise L2 norm of W0 (exact step-0 identity)
        self.m = np.linalg.norm(self.W0, axis=1).astype(np.float64)

        self.grad_A = np.zeros_like(self.A)
        self.grad_B = np.zeros_like(self.B)
        self.grad_m = np.zeros_like(self.m)
        self._cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def _effective_weight(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        V = self.W0 + self.scale * (self.B @ self.A)
        c = np.sqrt(np.sum(V * V, axis=1) + self.eps)  # (d_out,)
        W_eff = (self.m / c)[:, None] * V
        return V, c, W_eff

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_f64 = np.asarray(x, dtype=np.float64)
        V, c, W_eff = self._effective_weight()
        out = x_f64 @ W_eff.T
        self._cache = (x_f64, V, c, W_eff)
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_f64, V, c, W_eff = self._cache
        x_2d = x_f64.reshape(-1, self.d_in)
        dy_2d = d_out.reshape(-1, self.d_out)

        # Gradient w.r.t. effective weight W_eff: (d_out, d_in)
        dW_eff = dy_2d.T @ x_2d
        # dL/dm_i = sum_j dW_eff[i, j] * (V[i, j] / c_i)
        self.grad_m += np.sum(dW_eff * (V / c[:, None]), axis=1)

        if self.detach_norm:
            # Liu et al. (2024) detached-norm shortcut treats c as constant in backprop
            dV = (self.m / c)[:, None] * dW_eff
        else:
            # Exact quotient rule through c_i = ||V_i||_2:
            # dL/dV_i = (m_i / c_i) * (dW_eff_i - (<dW_eff_i, V_i> / c_i^2) * V_i)
            proj = np.sum(dW_eff * V, axis=1) / (c * c)
            dV = (self.m / c)[:, None] * (dW_eff - proj[:, None] * V)

        self.grad_B += self.scale * (dV @ self.A.T)
        self.grad_A += self.scale * (self.B.T @ dV)
        d_x = dy_2d @ W_eff
        return d_x.reshape(x_f64.shape)

    def zero_grad(self) -> None:
        self.grad_A.fill(0.0)
        self.grad_B.fill(0.0)
        self.grad_m.fill(0.0)

    def merged_weight(self) -> np.ndarray:
        _, _, W_eff = self._effective_weight()
        return W_eff

    def forward_merged(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) @ self.merged_weight().T

    def trainable_params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.A, self.grad_A), (self.B, self.grad_B), (self.m, self.grad_m)]


class FullLinear:
    """Standard trainable linear layer for Full Fine-Tuning comparisons."""

    def __init__(self, W0: np.ndarray) -> None:
        self.W = np.asarray(W0, dtype=np.float64).copy()
        self.d_out, self.d_in = self.W.shape
        self.grad_W = np.zeros_like(self.W)
        self._cache_x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_f64 = np.asarray(x, dtype=np.float64)
        self._cache_x = x_f64
        return x_f64 @ self.W.T

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        assert self._cache_x is not None
        x_2d = self._cache_x.reshape(-1, self.d_in)
        dy_2d = d_out.reshape(-1, self.d_out)
        self.grad_W += dy_2d.T @ x_2d
        return (dy_2d @ self.W).reshape(self._cache_x.shape)

    def zero_grad(self) -> None:
        self.grad_W.fill(0.0)

    def merged_weight(self) -> np.ndarray:
        return self.W.copy()

    def forward_merged(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) @ self.W.T

    def trainable_params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.W, self.grad_W)]


AdapterMode = Literal["full", "lora", "rslora", "dora"]


class MiniCausalSFTModel:
    """Deterministic single-block causal Transformer in pure NumPy for T0 SFT labs.

    Architecture:
      Token Embedding + Positional Embedding
      -> Causal Self-Attention (Q, K, V, O projections; supports block-diagonal mask)
      -> Residual + Tanh MLP (W_up, W_down)
      -> Residual + Frozen LM Head (vocab projection)

    Adapters (LoRA / rsLoRA / DoRA / Full) attach to Q, K, V, O, W_up, W_down.
    """

    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 24,
        d_ff: int = 48,
        max_seq_len: int = 64,
        mode: AdapterMode = "lora",
        rank: int = 4,
        alpha: float = 8.0,
        seed: int = 5500,
    ) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.mode = mode
        self.rank = rank
        self.alpha = alpha

        base_rng = np.random.default_rng(seed)
        scale_w = 1.0 / math.sqrt(d_model)
        self.tok_emb = base_rng.normal(0.0, 0.25, size=(vocab_size, d_model))
        self.pos_emb = base_rng.normal(0.0, 0.08, size=(max_seq_len, d_model))
        self.lm_head = base_rng.normal(0.0, scale_w, size=(vocab_size, d_model))

        W_q0 = base_rng.normal(0.0, scale_w, size=(d_model, d_model))
        W_k0 = base_rng.normal(0.0, scale_w, size=(d_model, d_model))
        W_v0 = base_rng.normal(0.0, scale_w, size=(d_model, d_model))
        W_o0 = base_rng.normal(0.0, scale_w, size=(d_model, d_model))
        W_up0 = base_rng.normal(0.0, scale_w, size=(d_ff, d_model))
        W_dn0 = base_rng.normal(0.0, 1.0 / math.sqrt(d_ff), size=(d_model, d_ff))

        adapt_rng = np.random.default_rng(seed + 101)
        self.q_proj = self._make_layer(W_q0, adapt_rng)
        self.k_proj = self._make_layer(W_k0, adapt_rng)
        self.v_proj = self._make_layer(W_v0, adapt_rng)
        self.o_proj = self._make_layer(W_o0, adapt_rng)
        self.up_proj = self._make_layer(W_up0, adapt_rng)
        self.down_proj = self._make_layer(W_dn0, adapt_rng)
        self.layers = [
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj,
            self.up_proj,
            self.down_proj,
        ]
        self._cache: dict[str, np.ndarray] = {}

    def _make_layer(
        self, W0: np.ndarray, rng: np.random.Generator
    ) -> FullLinear | LoRALinear | DoRALinear:
        if self.mode == "full":
            return FullLinear(W0)
        if self.mode == "lora":
            return LoRALinear(W0, rank=self.rank, alpha=self.alpha, use_rslora=False, rng=rng)
        if self.mode == "rslora":
            return LoRALinear(W0, rank=self.rank, alpha=self.alpha, use_rslora=True, rng=rng)
        if self.mode == "dora":
            return DoRALinear(W0, rank=self.rank, alpha=self.alpha, use_rslora=False, rng=rng)
        raise ValueError(f"Unknown mode: {self.mode}")

    def forward(
        self,
        input_ids: np.ndarray,
        position_ids: np.ndarray | None = None,
        attn_mask: np.ndarray | None = None,
        use_merged: bool = False,
    ) -> np.ndarray:
        """Forward pass for a single sequence (S,) returning logits (S, V)."""
        S = input_ids.shape[0]
        pos = np.arange(S, dtype=np.int64) if position_ids is None else position_ids
        x = self.tok_emb[input_ids] + self.pos_emb[pos]

        fwd = (lambda layer, inp: layer.forward_merged(inp)) if use_merged else (lambda layer, inp: layer.forward(inp))
        Q = fwd(self.q_proj, x)
        K = fwd(self.k_proj, x)
        V = fwd(self.v_proj, x)

        inv_sqrt_d = 1.0 / math.sqrt(self.d_model)
        scores = (Q @ K.T) * inv_sqrt_d
        if attn_mask is None:
            mask = np.tril(np.ones((S, S), dtype=bool))
        else:
            mask = attn_mask

        masked_scores = np.where(mask, scores, -1e9)
        max_s = np.max(masked_scores, axis=-1, keepdims=True)
        exp_s = np.where(mask, np.exp(masked_scores - max_s), 0.0)
        denom = np.maximum(np.sum(exp_s, axis=-1, keepdims=True), 1e-12)
        attn_probs = exp_s / denom

        ctx = attn_probs @ V
        o = fwd(self.o_proj, ctx)
        h1 = x + o

        up_pre = fwd(self.up_proj, h1)
        act = np.tanh(up_pre)
        mlp_out = fwd(self.down_proj, act)
        h2 = h1 + mlp_out
        logits = h2 @ self.lm_head.T

        if not use_merged:
            self._cache = {
                "Q": Q,
                "K": K,
                "V": V,
                "attn_probs": attn_probs,
                "act": act,
                "h2": h2,
            }
        return logits

    def backward(self, d_logits: np.ndarray) -> None:
        """Exact analytical backward pass through LM head, MLP, and causal attention."""
        d_h2 = d_logits @ self.lm_head
        d_act = self.down_proj.backward(d_h2)
        act = self._cache["act"]
        d_up_pre = d_act * (1.0 - act * act)
        d_h1 = d_h2 + self.up_proj.backward(d_up_pre)

        d_ctx = self.o_proj.backward(d_h1)
        attn_probs = self._cache["attn_probs"]
        Q = self._cache["Q"]
        K = self._cache["K"]
        V = self._cache["V"]

        d_V = attn_probs.T @ d_ctx
        d_probs = d_ctx @ V.T
        # Softmax Jacobian: d_scores = probs * (d_probs - sum(probs * d_probs))
        dot = np.sum(attn_probs * d_probs, axis=-1, keepdims=True)
        d_scores = attn_probs * (d_probs - dot)

        inv_sqrt_d = 1.0 / math.sqrt(self.d_model)
        d_Q = (d_scores @ K) * inv_sqrt_d
        d_K = (d_scores.T @ Q) * inv_sqrt_d

        self.v_proj.backward(d_V)
        self.k_proj.backward(d_K)
        self.q_proj.backward(d_Q)

    def zero_grad(self) -> None:
        for layer in self.layers:
            layer.zero_grad()

    def trainable_params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        params: list[tuple[np.ndarray, np.ndarray]] = []
        for layer in self.layers:
            params.extend(layer.trainable_params())
        return params

    def num_trainable_params(self) -> int:
        return sum(p.size for p, _ in self.trainable_params())


class _AdamW:
    """Minimal exact FP64 AdamW optimiser for CPU reference SFT runs."""

    def __init__(
        self,
        params: list[tuple[np.ndarray, np.ndarray]],
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]

    def step(self, lr_override: float | None = None) -> None:
        self.t += 1
        lr = self.lr if lr_override is None else lr_override
        b1_corr = 1.0 - self.beta1**self.t
        b2_corr = 1.0 - self.beta2**self.t
        for i, (p, g) in enumerate(self.params):
            if self.weight_decay > 0.0:
                p *= 1.0 - lr * self.weight_decay
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / b1_corr
            v_hat = self.v[i] / b2_corr
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


def build_synthetic_triage_corpus(
    mask_prompt: bool = True,
    mask_eos_bug: bool = False,
) -> list[SFTExample]:
    """Build deterministic synthetic Saffron tax-notice triage SFT examples.

    Vocabulary (size 32):
      0: PAD, 1: SYS_OPEN, 2..9: shared system-prompt policy tokens,
      10..17: notice-type input cues (GST/TDS/IT/ROC cues),
      18: ASST_OPEN, 19..28: structured JSON queue/priority response tokens,
      29: EOS.
    """
    eos_id = 29
    sys_prefix = [1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4]  # 12 shared system tokens
    pairs = [
        # (user_cue_tokens, structured_assistant_tokens)
        ([10, 11, 10, 12], [19, 20, 21, 22]),  # GST urgent queue
        ([10, 11, 13, 12], [19, 20, 21, 23]),  # GST standard queue
        ([14, 15, 14, 12], [24, 25, 21, 22]),  # TDS urgent queue
        ([14, 15, 13, 12], [24, 25, 21, 23]),  # TDS standard queue
        ([16, 17, 16, 12], [26, 27, 28, 22]),  # Income-tax urgent queue
        ([16, 17, 13, 12], [26, 27, 28, 23]),  # Income-tax standard queue
    ]
    examples: list[SFTExample] = []
    for user_cue, resp in pairs:
        prompt = sys_prefix + user_cue + [18]
        examples.append(
            build_sft_example(
                prompt_ids=prompt,
                response_ids=resp,
                eos_id=eos_id,
                mask_prompt=mask_prompt,
                append_eos=True,
                mask_eos_bug=mask_eos_bug,
            )
        )
    return examples


@dataclass(frozen=True)
class TrainingRunResult:
    """Deterministic results of a CPU T0 SFT training run."""

    mode: AdapterMode
    mask_prompt: bool
    mask_eos_bug: bool
    rank: int
    alpha: float
    trainable_params: int
    step0_identity_max_diff: float
    initial_assistant_loss: float
    final_assistant_loss: float
    assistant_loss_history: list[float]
    final_eos_prob: float
    merge_max_abs_diff: float
    monotonic_decrease: bool


def run_sft_experiment(
    mode: AdapterMode = "lora",
    mask_prompt: bool = True,
    mask_eos_bug: bool = False,
    rank: int = 4,
    alpha: float = 8.0,
    steps: int = 45,
    lr: float = 0.025,
    seed: int = 5500,
) -> TrainingRunResult:
    """Run an end-to-end deterministic CPU SFT training loop and verify invariants."""
    train_examples = build_synthetic_triage_corpus(
        mask_prompt=mask_prompt,
        mask_eos_bug=mask_eos_bug,
    )
    # Always evaluate assistant-only loss on the canonical assistant-masked labels
    eval_examples = build_synthetic_triage_corpus(mask_prompt=True, mask_eos_bug=False)

    base_model = MiniCausalSFTModel(mode="full", seed=seed)
    model = MiniCausalSFTModel(mode=mode, rank=rank, alpha=alpha, seed=seed)

    # Check exact step-0 identity against base weights
    max_step0_diff = 0.0
    for ex in eval_examples:
        z_base = base_model.forward(ex.input_ids)
        z_init = model.forward(ex.input_ids)
        max_step0_diff = max(max_step0_diff, float(np.max(np.abs(z_base - z_init))))

    def eval_assistant_metrics() -> tuple[float, float]:
        total_nll = 0.0
        total_tok = 0
        eos_probs: list[float] = []
        for ex in eval_examples:
            z = model.forward(ex.input_ids)
            loss_i, _, m_i = masked_cross_entropy(z, ex.labels)
            total_nll += loss_i * m_i
            total_tok += m_i
            # EOS emission probability at the final position
            z_last = z[-1] - np.max(z[-1])
            p_last = np.exp(z_last) / np.sum(np.exp(z_last))
            eos_probs.append(float(p_last[29]))
        return total_nll / max(1, total_tok), float(np.mean(eos_probs))

    opt = _AdamW(model.trainable_params(), lr=lr, weight_decay=0.0)
    history: list[float] = []
    init_loss, _ = eval_assistant_metrics()
    history.append(round(init_loss, 6))

    for step in range(steps):
        model.zero_grad()
        # Exact token-weighted accumulation across all examples in the batch
        total_m = sum(int(np.sum(ex.labels != IGNORE_INDEX)) for ex in train_examples)
        for ex in train_examples:
            z = model.forward(ex.input_ids)
            _, d_z, m_i = masked_cross_entropy(z, ex.labels)
            if m_i > 0:
                model.backward(d_z * (m_i / float(total_m)))
        # Mild cosine decay on final 20% of steps
        step_lr = lr * (0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1))) * 0.9 + 0.1)
        opt.step(lr_override=step_lr)
        asst_loss, _ = eval_assistant_metrics()
        history.append(round(asst_loss, 6))

    final_loss, final_eos_prob = eval_assistant_metrics()

    # Check exact merge equivalence: adapter forward == merged weight forward
    max_merge_diff = 0.0
    for ex in eval_examples:
        z_adapt = model.forward(ex.input_ids, use_merged=False)
        z_merged = model.forward(ex.input_ids, use_merged=True)
        max_merge_diff = max(max_merge_diff, float(np.max(np.abs(z_adapt - z_merged))))

    monotonic = all(history[i + 1] <= history[i] + 1e-6 for i in range(len(history) - 1))

    return TrainingRunResult(
        mode=mode,
        mask_prompt=mask_prompt,
        mask_eos_bug=mask_eos_bug,
        rank=rank,
        alpha=alpha,
        trainable_params=model.num_trainable_params(),
        step0_identity_max_diff=max_step0_diff,
        initial_assistant_loss=round(init_loss, 6),
        final_assistant_loss=round(final_loss, 6),
        assistant_loss_history=history,
        final_eos_prob=round(final_eos_prob, 6),
        merge_max_abs_diff=max_merge_diff,
        monotonic_decrease=monotonic,
    )


def rank_scaling_experiment(
    ranks: tuple[int, ...] = (4, 16, 64, 256),
    d_in: int = 256,
    d_out: int = 256,
    alpha: float = 16.0,
    lr: float = 1e-3,
    seed: int = 5502,
) -> list[dict[str, float]]:
    """Compare gradient norm ||grad_B||_F and first AdamW update ||Delta W||_F across ranks.

    At step 1 (from B = 0, A ~ N(0, 1/d_in)):
      - Gradient norm ||grad_B||_F = s * ||dy^T x A^T||_F scales as s * sqrt(r):
          * Standard LoRA (s = alpha / r):        ||grad_B||_F ~ alpha / sqrt(r) -> collapses!
          * rsLoRA (s = alpha / sqrt(r)):         ||grad_B||_F ~ alpha = Theta(1) -> invariant!
      - Under AdamW, step 1 normalises each coordinate to +/- lr (Delta B = -lr * sign(grad_B)),
        so entries of Delta W = s * (Delta B) @ A are sums of r terms of scale s * lr / sqrt(d_in),
        giving ||Delta W||_F ~ s * sqrt(r):
          * Standard LoRA: ||Delta W||_F ~ alpha / sqrt(r) -> collapses at high rank!
          * rsLoRA:        ||Delta W||_F ~ alpha = Theta(1) -> rank-stabilised!
    """
    rng = np.random.default_rng(seed)
    W0 = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_out, d_in))
    x = rng.normal(0.0, 1.0, size=(16, d_in))
    dy = rng.normal(0.0, 1.0 / math.sqrt(16 * d_out), size=(16, d_out))

    rows: list[dict[str, float]] = []
    for r in ranks:
        row: dict[str, float] = {"rank": float(r)}
        for name, use_rs in (("lora", False), ("rslora", True)):
            layer = LoRALinear(
                W0, rank=r, alpha=alpha, use_rslora=use_rs, rng=np.random.default_rng(seed + r)
            )
            layer.forward(x)
            layer.backward(dy)
            # First AdamW step: m_hat / (sqrt(v_hat) + eps) = sign(grad_B)
            B_adam = layer.B - lr * np.sign(layer.grad_B)
            delta_W_adam = layer.scale * (B_adam @ layer.A)
            row[f"{name}_scale"] = round(layer.scale, 6)
            row[f"{name}_grad_B_norm"] = round(float(np.linalg.norm(layer.grad_B)), 6)
            row[f"{name}_delta_W_fro"] = round(float(np.linalg.norm(delta_W_adam)), 6)
        rows.append(row)
    return rows
