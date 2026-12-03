"""Aldermoor air-gapped estate verifier, Ref Arch 10-13 comparator, and GPU TEE evaluator.

Implements Frameworks 2, 3, and 10 for Unit 109 (Capstone 6: the sovereign and
air-gapped deployment — Aldermoor Health Data GmbH, Leipzig, EU).

All numerical baselines for Aldermoor Health Data GmbH, Saffron Ledger Services,
and Nilgiri Labs are synthetic/fictional handbook cases. Hardware roofline and
GPU TEE curves are labelled SIMULATED (Tier T0); deterministic verifier outputs
are labelled EXECUTED — PASS (Tier T0 CPU).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Tuple

BYTES_PER_DECIMAL_GB = 1_000_000_000
BYTES_PER_BINARY_GIB = 1_073_741_824  # 2**30
BYTES_PER_DECIMAL_TB = 1_000_000_000_000
BYTES_PER_BINARY_TIB = 1_099_511_627_776  # 2**40
BITS_PER_BYTE = 8

# Handbook late-2026 planning exchange rates (case-ledger.md & shlh/regulation)
USD_PER_EUR_PLANNING = 1.08
INR_PER_USD_PLANNING = 90.0

# Aldermoor Leipzig physical node specification (case-ledger.md Ch 4, 8, 9)
ALDERMOOR_GPU_COUNT = 8
ALDERMOOR_GPU_VRAM_GB = 80.0
ALDERMOOR_GPU_VRAM_GIB = ALDERMOOR_GPU_VRAM_GB * BYTES_PER_DECIMAL_GB / BYTES_PER_BINARY_GIB  # 74.5058 GiB
ALDERMOOR_GPU_HBM_BW_GB_S = 3_350.0  # H100 SXM5 HBM3 bandwidth (decimal GB/s)
ALDERMOOR_GPU_FP8_TFLOPS = 1_979.0   # H100 SXM5 dense FP8 Tensor Core TFLOPS
ALDERMOOR_GPU_BF16_TFLOPS = 989.5    # H100 SXM5 dense BF16 Tensor Core TFLOPS
ALDERMOOR_NODE_TPP = 126_650         # Case-ledger Ch 4: 8x H100-class TPP
ALDERMOOR_TPP_THRESHOLD_NOV2026 = 11_948_113  # Yielding 126,650 / 11,948,113 = 1.0600%
ALDERMOOR_BATCH_INVARIANT_OVERHEAD = 1.62     # Case-ledger Ch 14 measured ratio
ALDERMOOR_REPLAY_TOKEN_FRACTION = 0.02        # Case-ledger Ch 14: 2% nightly replay

# Strict OSI-approved licence allowlist enforced by Aldermoor's Change Board
OSI_APPROVED_LICENCES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-3-Clause",
        "BSD-2-Clause",
        "MPL-2.0",
    }
)


@dataclass(frozen=True)
class ModelCandidate:
    """Candidate open-weight model evaluated for Aldermoor's air-gapped estate."""

    model_id: str
    family: str
    total_params_b: float
    active_params_b: float
    quant_format: str
    weight_bytes_gb: float       # Decimal GB of weights on disk / VRAM
    kv_bytes_per_token: int      # Total KV cache bytes per token across all layers (BF16 or FP8)
    kv_fixed_window_gb: float    # Fixed sliding-window KV bytes (decimal GB), 0 if pure global attention
    spdx_licence: str
    origin_jurisdiction: str
    license_file_pinned: bool
    tokenizer_files_pinned: bool
    safetensors_only: bool
    clinical_quality_score: float  # Synthetic golden-set score (0-100)


@dataclass(frozen=True)
class ReplicaSizingResult:
    """Exact binary-GiB VRAM, KV-cache concurrency, and roofline throughput result."""

    model_id: str
    tp_degree: int
    replicas_on_node: int
    gpus_used: int
    gpu_memory_utilization: float
    allocatable_vram_per_replica_gib: float
    weights_per_replica_gib: float
    activation_workspace_per_replica_gib: float
    kv_pool_per_replica_gib: float
    kv_per_record_gib: float
    max_concurrent_per_replica: int
    max_concurrent_node: int
    prefill_latency_s: float
    decode_ceiling_tok_s_at_64: float
    nightly_replay_node_time_pct: float
    fits_memory: bool
    status: str


@dataclass(frozen=True)
class ModelAdmissionVerdict:
    """Framework 3 & 10 admission result for Aldermoor's strict OSI air-gap gate."""

    model_id: str
    spdx_licence: str
    osi_pass: bool
    license_pinned_pass: bool
    tokenizer_pinned_pass: bool
    safetensors_pass: bool
    memory_concurrency_pass: bool
    admitted: bool
    verdict: str
    rejection_reasons: Tuple[str, ...]


@dataclass(frozen=True)
class TEEEnclaveEvaluation:
    """Confidential Computing / GPU TEE enclave assessment (H100 CC-On vs B200 NVLink-TEE vs Air-Gap)."""

    posture_id: str
    display_name: str
    cpu_tee: str
    gpu_tee_mode: str
    interconnect_mode: str
    effective_allreduce_gb_s: float
    dma_bounce_overhead_pct: float
    prefill_latency_32k_s: float
    decode_tps_64_records: float
    throughput_retention_pct: float
    protects_against_cloud_host_admin: bool
    protects_against_physical_datacentre_tamper: bool
    recommended_for_ref_archs: Tuple[str, ...]
    verdict: str
    rationale: str


@dataclass(frozen=True)
class RegulatedRefArchBlueprint:
    """Synthesised blueprint record for Reference Architectures 10 through 13."""

    ref_arch_id: str
    name: str
    sector: str
    anchor_case: str
    isolation_tier: str
    compute_topology: str
    tee_posture: str
    licence_rule: str
    compulsion_set: Tuple[str, ...]
    exit_limit_working_days: int
    verified_exit_working_days: int
    breach_notification_hours: int
    audit_retention_years: int
    monthly_records: int
    audit_record_kb: float
    audit_storage_7yr_or_policy_gib: float
    annual_sovereign_tco_eur: float
    annual_shadow_api_eur: float
    regulatory_frameworks: Tuple[str, ...]
    mandatory_controls_count: int
    human_oversight_mode: str
    change_cadence_days: int


def decimal_gb_to_binary_gib(gb: float) -> float:
    """Convert decimal gigabytes (10^9 B) to binary gibibytes (2^30 B)."""
    if gb < 0:
        raise ValueError("gb must be non-negative")
    return gb * BYTES_PER_DECIMAL_GB / BYTES_PER_BINARY_GIB


def binary_gib_to_decimal_gb(gib: float) -> float:
    """Convert binary gibibytes (2^30 B) to decimal gigabytes (10^9 B)."""
    if gib < 0:
        raise ValueError("gib must be non-negative")
    return gib * BYTES_PER_BINARY_GIB / BYTES_PER_DECIMAL_GB


def default_aldermoor_candidates() -> List[ModelCandidate]:
    """Return canonical synthetic candidate models for Aldermoor's Leipzig node.

    Reconciles directly with case-ledger.md Chapters 5, 6, 8, and 9:
    - gpt-oss-120b (MXFP4): <= 69.6 GB weights, 1.213 GB KV per 32,768-token record
      (37,018 B/tok -> 1.2130 GB decimal), Apache-2.0, fully pinned.
    - Qwen3-32B-Clinical (FP8): 32.8 GB weights, Apache-2.0, fully pinned.
    - Gemma-4-31B-Clinical (FP8): 30.7 GB weights, hybrid sliding window, Apache-2.0.
    - DeepSeek-V4-Flash (MXFP4): MIT licence, pending LICENSE file pin in manifest (Ch 6).
    - Mistral-Large-4 (MXFP4): fits 8x H100 with headroom (Ch 5), fails OSI rule (MRL).
    - Llama-3.3-70B-Instruct (FP8): fits TP=2, fails OSI rule (Llama Community Licence).
    - Legacy-ClinBERT-70B-PT (BF16): Apache-2.0 but ships .bin/.pt pickle weights -> rejected.
    """
    return [
        ModelCandidate(
            model_id="gpt-oss-120b-mxfp4",
            family="gpt-oss (MoE 120B / 14B active)",
            total_params_b=120.0,
            active_params_b=14.0,
            quant_format="MXFP4",
            weight_bytes_gb=69.6,
            kv_bytes_per_token=37_018,  # 37,018 * 32,768 = 1,213,005,824 B = 1.2130 GB
            kv_fixed_window_gb=0.0,
            spdx_licence="Apache-2.0",
            origin_jurisdiction="US (OSI Open Weight)",
            license_file_pinned=True,
            tokenizer_files_pinned=True,
            safetensors_only=True,
            clinical_quality_score=94.6,
        ),
        ModelCandidate(
            model_id="qwen3-32b-clinical-fp8",
            family="Qwen3 (Dense 32.8B)",
            total_params_b=32.8,
            active_params_b=32.8,
            quant_format="FP8",
            weight_bytes_gb=32.8,
            kv_bytes_per_token=65_536,  # 64 layers * 2 * 8 kv_heads * 64 dim * 1 B FP8
            kv_fixed_window_gb=0.0,
            spdx_licence="Apache-2.0",
            origin_jurisdiction="CN (OSI Open Weight)",
            license_file_pinned=True,
            tokenizer_files_pinned=True,
            safetensors_only=True,
            clinical_quality_score=92.8,
        ),
        ModelCandidate(
            model_id="gemma4-31b-clinical-fp8",
            family="Gemma 4 (Dense 31B Hybrid Attn)",
            total_params_b=30.7,
            active_params_b=30.7,
            quant_format="FP8",
            weight_bytes_gb=30.7,
            kv_bytes_per_token=20_480,  # 10 global layers * 2 * 8 * 128 * 1 B FP8
            kv_fixed_window_gb=0.420,
            spdx_licence="Apache-2.0",
            origin_jurisdiction="US (OSI Open Weight)",
            license_file_pinned=True,
            tokenizer_files_pinned=True,
            safetensors_only=True,
            clinical_quality_score=91.9,
        ),
        ModelCandidate(
            model_id="deepseek-v4-flash-mxfp4",
            family="DeepSeek V4 Flash (MoE)",
            total_params_b=88.0,
            active_params_b=9.0,
            quant_format="MXFP4",
            weight_bytes_gb=48.4,
            kv_bytes_per_token=18_432,  # MLA compressed latent KV cache
            kv_fixed_window_gb=0.0,
            spdx_licence="MIT",
            origin_jurisdiction="CN (OSI Open Weight)",
            license_file_pinned=False,  # Pending LICENSE mirror pin per case-ledger Ch 6
            tokenizer_files_pinned=True,
            safetensors_only=True,
            clinical_quality_score=93.1,
        ),
        ModelCandidate(
            model_id="mistral-large-4-mxfp4",
            family="Mistral Large 4 (Dense/MoE)",
            total_params_b=123.0,
            active_params_b=24.0,
            quant_format="MXFP4",
            weight_bytes_gb=72.0,
            kv_bytes_per_token=45_056,
            kv_fixed_window_gb=0.0,
            spdx_licence="Mistral-Research-License-1.0",
            origin_jurisdiction="EU (FR)",
            license_file_pinned=True,
            tokenizer_files_pinned=True,
            safetensors_only=True,
            clinical_quality_score=94.2,
        ),
        ModelCandidate(
            model_id="llama-3.3-70b-fp8",
            family="Llama 3.3 (Dense 70.6B)",
            total_params_b=70.6,
            active_params_b=70.6,
            quant_format="FP8",
            weight_bytes_gb=70.6,
            kv_bytes_per_token=163_840,  # 80 layers * 2 * 8 kv_heads * 128 dim * 1 B FP8
            kv_fixed_window_gb=0.0,
            spdx_licence="Llama-3.3-Community-License",
            origin_jurisdiction="US (Custom Licence)",
            license_file_pinned=True,
            tokenizer_files_pinned=True,
            safetensors_only=True,
            clinical_quality_score=92.4,
        ),
        ModelCandidate(
            model_id="legacy-clin-70b-pickle-bin",
            family="Legacy Clinical 70B (.bin)",
            total_params_b=70.0,
            active_params_b=70.0,
            quant_format="FP8",
            weight_bytes_gb=70.0,
            kv_bytes_per_token=163_840,
            kv_fixed_window_gb=0.0,
            spdx_licence="Apache-2.0",
            origin_jurisdiction="EU (DE)",
            license_file_pinned=True,
            tokenizer_files_pinned=True,
            safetensors_only=False,  # Fails pickle-blocking quarantine
            clinical_quality_score=90.5,
        ),
    ]


def size_aldermoor_replica_layout(
    candidate: ModelCandidate,
    tp_degree: int,
    context_tokens: int = 32_768,
    gpu_memory_utilization: float = 0.96,
    activation_workspace_per_gpu_gib: float = 2.40,
    node_gpus: int = ALDERMOOR_GPU_COUNT,
) -> ReplicaSizingResult:
    """Compute exact binary-GiB VRAM, KV concurrency, and roofline ceilings on Aldermoor's 8x H100 node.

    Reconciles with case-ledger.md Chapter 8 & Chapter 9 for gpt-oss-120b:
    - TP=1 (8 replicas): 69.6 GB decimal = 64.820 GiB weights on one 80 GB (74.506 GiB) GPU
      with 0.90 util (67.055 GiB allocatable) -> only ~2.235 GiB (2.40 GB decimal) left,
      fitting just 1 concurrent 32,768-token record per GPU (8 on the node).
    - TP=4 (2 replicas): 4 GPUs * 74.506 GiB = 298.023 GiB raw; after weights (64.820 GiB)
      and workspace, yields ~180+ concurrent 32,768-token records per replica (~360 on the node).
    """
    if tp_degree <= 0 or node_gpus % tp_degree != 0:
        raise ValueError(f"tp_degree ({tp_degree}) must evenly divide node_gpus ({node_gpus})")
    if not (0.50 <= gpu_memory_utilization <= 0.98):
        raise ValueError("gpu_memory_utilization must lie in [0.50, 0.98]")
    if context_tokens <= 0:
        raise ValueError("context_tokens must be positive")

    replicas_on_node = node_gpus // tp_degree
    raw_vram_replica_gib = tp_degree * ALDERMOOR_GPU_VRAM_GIB
    allocatable_replica_gib = raw_vram_replica_gib * gpu_memory_utilization

    weights_gib = decimal_gb_to_binary_gib(candidate.weight_bytes_gb)
    workspace_gib = tp_degree * activation_workspace_per_gpu_gib
    kv_pool_gib = allocatable_replica_gib - weights_gib - workspace_gib

    kv_record_bytes = (
        candidate.kv_bytes_per_token * context_tokens
        + int(candidate.kv_fixed_window_gb * BYTES_PER_DECIMAL_GB)
    )
    kv_per_record_gib = kv_record_bytes / BYTES_PER_BINARY_GIB

    if kv_pool_gib <= 0 or kv_per_record_gib <= 0:
        max_conc_replica = 0
        fits = False
    else:
        max_conc_replica = int(math.floor(kv_pool_gib / kv_per_record_gib))
        fits = max_conc_replica >= 1

    max_conc_node = max_conc_replica * replicas_on_node

    # Roofline prefill latency (32k record) and decode ceiling at batch 64 (SIMULATED Tier T0)
    # Effective H100 FP8 compute efficiency 52% of peak, NVLink TP comms efficiency scaling
    tp_comm_eff = {1: 1.00, 2: 0.94, 4: 0.87, 8: 0.78}.get(tp_degree, 0.75)
    eff_tflops = tp_degree * ALDERMOOR_GPU_FP8_TFLOPS * 0.52 * tp_comm_eff
    # Prefill FLOPs approx 2 * active_params * context_tokens (plus quadratic attention term)
    prefill_flops = (
        2.0 * candidate.active_params_b * 1e9 * context_tokens
        + 4.0 * 64.0 * (context_tokens ** 2) * 128.0
    )
    prefill_latency_s = prefill_flops / (eff_tflops * 1e12)

    # Decode ceiling at 64 active records across the node (bandwidth-limited)
    # Effective HBM3 bandwidth per replica = tp_degree * 3350 GB/s * 0.68 efficiency
    eff_bw_replica_gb_s = tp_degree * ALDERMOOR_GPU_HBM_BW_GB_S * 0.68 * tp_comm_eff
    batch_per_replica = max(1, min(max_conc_replica, math.ceil(64 / replicas_on_node))) if fits else 0
    if fits and batch_per_replica > 0:
        # Active weight read once per step + KV cache reads for batch_per_replica sequences
        # For MXFP4/FP8 active weights fraction scales approximately with active/total ratio
        active_weight_read_gb = candidate.weight_bytes_gb * min(
            1.0, (candidate.active_params_b / candidate.total_params_b) * 1.35 + 0.15
        )
        kv_read_gb = batch_per_replica * (kv_record_bytes / BYTES_PER_DECIMAL_GB) * 0.65
        step_time_s = (active_weight_read_gb + kv_read_gb) / eff_bw_replica_gb_s
        decode_tps_node = replicas_on_node * (batch_per_replica / step_time_s)
    else:
        decode_tps_node = 0.0

    # Nightly batch-invariant replay node-time overhead (case-ledger Ch 14: 2% * 1.62 = 3.24%)
    # Exact formula: f_replay * M_bi / (1 + f_replay * (M_bi - 1)) -> 0.03200 / 0.0324
    # Or as fraction of baseline production compute: 0.02 * 1.62 = 3.24% (3.23% in Ch 14 rounding)
    replay_time_pct = (
        (ALDERMOOR_REPLAY_TOKEN_FRACTION * ALDERMOOR_BATCH_INVARIANT_OVERHEAD)
        / (1.0 + ALDERMOOR_REPLAY_TOKEN_FRACTION * (ALDERMOOR_BATCH_INVARIANT_OVERHEAD - 1.0))
        * 100.0
    )

    return ReplicaSizingResult(
        model_id=candidate.model_id,
        tp_degree=tp_degree,
        replicas_on_node=replicas_on_node,
        gpus_used=replicas_on_node * tp_degree,
        gpu_memory_utilization=gpu_memory_utilization,
        allocatable_vram_per_replica_gib=round(allocatable_replica_gib, 3),
        weights_per_replica_gib=round(weights_gib, 3),
        activation_workspace_per_replica_gib=round(workspace_gib, 3),
        kv_pool_per_replica_gib=round(kv_pool_gib, 3),
        kv_per_record_gib=round(kv_per_record_gib, 4),
        max_concurrent_per_replica=max_conc_replica,
        max_concurrent_node=max_conc_node,
        prefill_latency_s=round(prefill_latency_s, 3),
        decode_ceiling_tok_s_at_64=round(decode_tps_node, 1),
        nightly_replay_node_time_pct=round(replay_time_pct, 2),
        fits_memory=fits,
        status="PASS" if fits else "OOM_FAIL",
    )


def evaluate_model_admission(
    candidate: ModelCandidate,
    sizing: ReplicaSizingResult,
    min_node_concurrency: int = 32,
) -> ModelAdmissionVerdict:
    """Apply Aldermoor's strict Framework 3 & Change Board air-gap admission rules."""
    reasons: List[str] = []
    osi_pass = candidate.spdx_licence in OSI_APPROVED_LICENCES
    if not osi_pass:
        reasons.append(
            f"Non-OSI licence '{candidate.spdx_licence}' rejected by Change Board strict OSI-only rule"
        )

    if not candidate.license_file_pinned:
        reasons.append("LICENSE file not mirrored and SHA-256 pinned in transfer manifest (Ch 6 rule)")

    if not candidate.tokenizer_files_pinned:
        reasons.append(
            "Tokenizer/chat-template/generation_config files not SHA-256 pinned (Ch 7 rule)"
        )

    if not candidate.safetensors_only:
        reasons.append("Non-safetensors weight format (.bin/.pt pickle risk) blocked by quarantine")

    memory_pass = sizing.fits_memory and sizing.max_concurrent_node >= min_node_concurrency
    if not memory_pass:
        reasons.append(
            f"Insufficient 32k-context concurrency ({sizing.max_concurrent_node} < {min_node_concurrency})"
        )

    admitted = len(reasons) == 0
    if admitted:
        verdict = "ADMITTED_AIRGAP"
    elif not osi_pass or not candidate.safetensors_only:
        verdict = "REJECTED_HARD_POLICY"
    else:
        verdict = "PENDING_MANIFEST_OR_SIZING"

    return ModelAdmissionVerdict(
        model_id=candidate.model_id,
        spdx_licence=candidate.spdx_licence,
        osi_pass=osi_pass,
        license_pinned_pass=candidate.license_file_pinned,
        tokenizer_pinned_pass=candidate.tokenizer_files_pinned,
        safetensors_pass=candidate.safetensors_only,
        memory_concurrency_pass=memory_pass,
        admitted=admitted,
        verdict=verdict,
        rejection_reasons=tuple(reasons),
    )


def evaluate_confidential_computing_postures(
    baseline_prefill_s: float = 0.130,
    baseline_decode_tps: float = 10_483.0,
) -> List[TEEEnclaveEvaluation]:
    """Compare Confidential Computing / GPU TEE postures for sovereign & air-gapped estates.

    Explicitly models the physical architectural constraint on Hopper H100 CC-On:
    single-GPU H100 CC-On uses encrypted PCIe Gen5 DMA bounce buffers (~7-12% overhead
    on large prompts), whereas multi-GPU TP=4 on H100 CC-On cannot use unencrypted
    NVLink peer-to-peer without NVSwitch PPCIE/TEE support—forcing inter-GPU collectives
    across PCIe bounce buffers and slashing TP=4 throughput unless running on Blackwell
    NVLink-TEE or physical air-gap + physical rack cages.

    All latency/throughput penalties are SIMULATED (Tier T0) analytical roofline models.
    """
    postures = [
        TEEEnclaveEvaluation(
            posture_id="airgap_physical_no_tee",
            display_name="Physical Air-Gap (Leipzig Cage) · Native NVLink, CC-Off",
            cpu_tee="None (TPM 2.0 + Measured Boot + Dual-Key Cage)",
            gpu_tee_mode="CC-Off (Native H100 SXM5)",
            interconnect_mode="NVLink 4.0 (900 GB/s bidirectional per GPU)",
            effective_allreduce_gb_s=450.0,
            dma_bounce_overhead_pct=0.0,
            prefill_latency_32k_s=round(baseline_prefill_s, 3),
            decode_tps_64_records=round(baseline_decode_tps, 1),
            throughput_retention_pct=100.0,
            protects_against_cloud_host_admin=False,
            protects_against_physical_datacentre_tamper=True,
            recommended_for_ref_archs=("RefArch-12 (Air-Gap Core)", "RefArch-13 (Sovereign Air-Gap)"),
            verdict="RECOMMENDED_LEIPZIG_AIRGAP",
            rationale=(
                "Aldermoor owns the Leipzig cage, hypervisor, and BMC inside the physical air gap; "
                "native NVLink preserves full TP=4 all-reduce bandwidth and 100% throughput."
            ),
        ),
        TEEEnclaveEvaluation(
            posture_id="h100_cc_on_single_gpu_cloud",
            display_name="Sovereign Cloud Partition · H100 CC-On (TP=1, AMD SEV-SNP / Intel TDX)",
            cpu_tee="AMD SEV-SNP / Intel TDX Confidential VM",
            gpu_tee_mode="NVIDIA H100 CC-On (SPDM Attested, TP=1)",
            interconnect_mode="PCIe Gen5 x16 Encrypted Bounce Buffer (Single GPU, No TP)",
            effective_allreduce_gb_s=0.0,
            dma_bounce_overhead_pct=8.4,
            prefill_latency_32k_s=round(baseline_prefill_s * 1.11, 3),
            decode_tps_64_records=round(baseline_decode_tps * 0.916, 1),
            throughput_retention_pct=91.6,
            protects_against_cloud_host_admin=True,
            protects_against_physical_datacentre_tamper=True,
            recommended_for_ref_archs=("RefArch-10 (Regulated Banking Burst)", "RefArch-12 (Cloud Clinical Coding)"),
            verdict="RECOMMENDED_SOVEREIGN_CLOUD_TP1",
            rationale=(
                "High value for Aldermoor's pseudonymised clinical-coding hints on an external sovereign "
                "cloud partition: cryptographic hardware attestation eliminates cloud-operator memory inspection "
                "at a modest 8.4% throughput tax when models fit TP=1."
            ),
        ),
        TEEEnclaveEvaluation(
            posture_id="h100_cc_on_tp4_bounce",
            display_name="H100 CC-On with TP=4 (PCIe Bounce-Buffer All-Reduce)",
            cpu_tee="AMD SEV-SNP / Intel TDX Confidential VM",
            gpu_tee_mode="NVIDIA H100 CC-On (TP=4 without NVLink-TEE)",
            interconnect_mode="PCIe Gen5 Encrypted Host Bounce (~28 GB/s effective collective)",
            effective_allreduce_gb_s=28.0,
            dma_bounce_overhead_pct=34.5,
            prefill_latency_32k_s=round(baseline_prefill_s * 1.48, 3),
            decode_tps_64_records=round(baseline_decode_tps * 0.655, 1),
            throughput_retention_pct=65.5,
            protects_against_cloud_host_admin=True,
            protects_against_physical_datacentre_tamper=True,
            recommended_for_ref_archs=("None (Avoid for TP>=4 on Hopper)",),
            verdict="NOT_RECOMMENDED_HOPPER_TP4",
            rationale=(
                "Forcing TP=4 collectives through host-encrypted PCIe bounce buffers slashes effective "
                "all-reduce bandwidth by 16x (450 -> 28 GB/s), imposing a 34.5% decode throughput loss "
                "and 48% prefill penalty for zero incremental threat reduction inside an owned air gap."
            ),
        ),
        TEEEnclaveEvaluation(
            posture_id="blackwell_b200_nvlink_tee",
            display_name="Next-Gen Sovereign Enclave · Blackwell B200 TEE-I/O + Encrypted NVLink 5",
            cpu_tee="Intel TDX / AMD SEV-SNP with TDISP TEE-I/O",
            gpu_tee_mode="NVIDIA Blackwell Confidential Computing (Encrypted NVLink 5.0)",
            interconnect_mode="Hardware-Encrypted NVLink 5.0 (1,800 GB/s line-rate AES-GCM)",
            effective_allreduce_gb_s=820.0,
            dma_bounce_overhead_pct=3.8,
            prefill_latency_32k_s=round(baseline_prefill_s * 0.56, 3),
            decode_tps_64_records=round(baseline_decode_tps * 1.72, 1),
            throughput_retention_pct=96.2,
            protects_against_cloud_host_admin=True,
            protects_against_physical_datacentre_tamper=True,
            recommended_for_ref_archs=("RefArch-10", "RefArch-11", "RefArch-12", "RefArch-13 (2027+ Refresh)"),
            verdict="TARGET_2027_HARDWARE_REFRESH",
            rationale=(
                "Line-rate NVLink hardware encryption eliminates the Hopper PCIe bounce-buffer tax, "
                "retaining 96.2% of unencrypted TP=4 performance while providing cryptographic "
                "attestation suitable for multi-tenant sovereign clouds and defence enclaves."
            ),
        ),
    ]
    return postures


def compute_audit_storage_gib(
    monthly_records: int,
    record_size_kb: float,
    retention_years: int,
    replication_factor: int = 2,
    worm_index_overhead_pct: float = 0.15,
) -> Dict[str, float]:
    """Compute exact decimal GB and binary GiB WORM audit storage over retention horizon.

    Each audit record stores prompt/response hashes, generation profile fingerprint,
    model manifest SHA-256, clinician/operator identity token, and SHA-256 chain link.
    """
    if monthly_records <= 0 or record_size_kb <= 0 or retention_years <= 0:
        raise ValueError("monthly_records, record_size_kb, and retention_years must be positive")
    total_records = monthly_records * 12 * retention_years
    raw_bytes = total_records * (record_size_kb * 1_000.0)  # decimal kB = 1,000 B
    indexed_bytes = raw_bytes * (1.0 + worm_index_overhead_pct)
    replicated_bytes = indexed_bytes * replication_factor
    return {
        "total_records": float(total_records),
        "raw_decimal_gb": round(raw_bytes / BYTES_PER_DECIMAL_GB, 3),
        "raw_binary_gib": round(raw_bytes / BYTES_PER_BINARY_GIB, 3),
        "replicated_decimal_gb": round(replicated_bytes / BYTES_PER_DECIMAL_GB, 3),
        "replicated_binary_gib": round(replicated_bytes / BYTES_PER_BINARY_GIB, 3),
    }


def compare_ref_arch_10_to_13() -> List[RegulatedRefArchBlueprint]:
    """Synthesise Reference Architectures 10, 11, 12, and 13 on a common engineering basis.

    All annual EUR budgets, record volumes, and exit-drill durations are synthetic
    late-2026 handbook planning data harmonised with case-ledger.md.
    """
    r10_store = compute_audit_storage_gib(420_000, 14.0, retention_years=7, replication_factor=2)
    r11_store = compute_audit_storage_gib(280_000, 18.0, retention_years=6, replication_factor=2)
    r12_store = compute_audit_storage_gib(165_000, 22.0, retention_years=10, replication_factor=2)
    r13_store = compute_audit_storage_gib(120_000, 26.0, retention_years=10, replication_factor=3)

    return [
        RegulatedRefArchBlueprint(
            ref_arch_id="RefArch-10",
            name="Regulated Banking & Credit/Fraud Advisory AI",
            sector="Banking / Capital Markets (EU DORA + EBA)",
            anchor_case="EU Tier-1 Commercial Bank (Synthetic Ref Arch 10)",
            isolation_tier="Dedicated Sovereign VPC + Private HSM + Dual-Region DR",
            compute_topology="2x (4x H100-80GB) active-active across Frankfurt & Zurich zones",
            tee_posture="Optional H100 CC-On (TP=1) for cloud burst; HSM-backed KMS",
            licence_rule="OSI preferred; counsel-approved enterprise open weights permitted",
            compulsion_set=("EU", "CH"),
            exit_limit_working_days=30,
            verified_exit_working_days=14,
            breach_notification_hours=4,   # DORA Art. 19 initial major ICT incident notification
            audit_retention_years=7,
            monthly_records=420_000,
            audit_record_kb=14.0,
            audit_storage_7yr_or_policy_gib=r10_store["replicated_binary_gib"],
            annual_sovereign_tco_eur=398_400.0,
            annual_shadow_api_eur=612_000.0,
            regulatory_frameworks=(
                "EU AI Act (Reg 2024/1689 + 2026/1744) Annex III (Creditworthiness)",
                "EU DORA (Reg 2022/2554)",
                "GDPR (Reg 2016/679)",
                "EBA Guidelines on ICT & Model Risk (SR 11-7 analogue)",
                "ISO/IEC 42001:2023",
            ),
            mandatory_controls_count=16,
            human_oversight_mode="Human-in-the-loop credit committee sign-off on adverse decisions",
            change_cadence_days=14,
        ),
        RegulatedRefArchBlueprint(
            ref_arch_id="RefArch-11",
            name="Insurance Claims Processing & Multimodal Adjudication AI",
            sector="Insurance (Solvency II + EU AI Act Annex III Health/Life)",
            anchor_case="DACH Multi-Line Insurer (Synthetic Ref Arch 11)",
            isolation_tier="Isolated Private Cloud + Zero-Retention Document Vault",
            compute_topology="4x L40S-48GB (vision claims intake) + 4x H100-80GB (policy reasoning)",
            tee_posture="TLS 1.3 mTLS + Field-level envelope encryption; optional TEE",
            licence_rule="OSI-only for claimant-facing portals; reviewed custom for internal batch",
            compulsion_set=("EU",),
            exit_limit_working_days=60,
            verified_exit_working_days=22,
            breach_notification_hours=24,  # DORA/national insurance supervisor + 72h GDPR
            audit_retention_years=6,
            monthly_records=280_000,
            audit_record_kb=18.0,
            audit_storage_7yr_or_policy_gib=r11_store["replicated_binary_gib"],
            annual_sovereign_tco_eur=318_600.0,
            annual_shadow_api_eur=489_000.0,
            regulatory_frameworks=(
                "EU AI Act (Reg 2024/1689 + 2026/1744) Annex III Pt 5(c) (Health/Life Insurance)",
                "EU DORA (Reg 2022/2554) & Solvency II",
                "GDPR Art. 9 & Art. 22 (Right to human intervention)",
                "ISO/IEC 42001:2023",
            ),
            mandatory_controls_count=17,
            human_oversight_mode="Mandatory adjuster review + deterministic replay on contested claims",
            change_cadence_days=21,
        ),
        RegulatedRefArchBlueprint(
            ref_arch_id="RefArch-12",
            name="Healthcare Privacy-Preserving Clinical & Health-Records AI",
            sector="Healthcare / Clinical Records (GDPR Art. 9 + EHDS + MDR Boundary)",
            anchor_case="Aldermoor Health Data GmbH — Pseudonymised Coding & Hospital Partition",
            isolation_tier="Dual-Zone: Sovereign Cloud (Pseudonymised Coding) + On-Prem Clinical Segment",
            compute_topology="2x H100-80GB CC-On (coding hints) + Shared 8x H100 Leipzig node",
            tee_posture="H100 CC-On + SEV-SNP mandatory in cloud partition; CC-Off in owned air gap",
            licence_rule="Strict OSI-only in air gap; OSI + TIA documented in sovereign cloud",
            compulsion_set=("EU",),
            exit_limit_working_days=60,
            verified_exit_working_days=18,
            breach_notification_hours=72,  # GDPR Art. 33 (24h internal DPO escalation)
            audit_retention_years=10,      # German GoBD / § 630f BGB medical record retention
            monthly_records=165_000,
            audit_record_kb=22.0,
            audit_storage_7yr_or_policy_gib=r12_store["replicated_binary_gib"],
            annual_sovereign_tco_eur=274_800.0,
            annual_shadow_api_eur=418_500.0,
            regulatory_frameworks=(
                "GDPR Art. 9 (Special-Category Health Data) & Art. 35 DPIA",
                "EU AI Act (Reg 2024/1689 + 2026/1744) Art. 50 + MDR/Annex I Boundary",
                "BSI C5:2020 & German § 203 StGB / § 630f BGB",
                "ISO/IEC 42001:2023 & ISO 27001",
            ),
            mandatory_controls_count=18,
            human_oversight_mode="Qualified clinician verification; summary explicitly non-diagnostic",
            change_cadence_days=30,
        ),
        RegulatedRefArchBlueprint(
            ref_arch_id="RefArch-13",
            name="Sovereign National / Regulated Physically Air-Gapped AI",
            sector="Sovereign Critical Infrastructure / Air-Gapped Health Vault",
            anchor_case="Aldermoor Health Data GmbH — Leipzig Air-Gapped 8x H100 Enclave",
            isolation_tier="Physical Air-Gap (No Routable Internet Gateway, One-Way WORM Media Shuttle)",
            compute_topology="1x 8x H100-80GB SXM5 (2x TP=4 gpt-oss-120b MXFP4, 360 conc. 32k records)",
            tee_posture="Physical Dual-Key Cage + TPM 2.0 Measured Boot (Blackwell NVLink-TEE 2027+)",
            licence_rule="Strict OSI-only (Apache-2.0 / MIT / BSD); LICENSE SHA-256 pinned in manifest",
            compulsion_set=("DE", "EU"),
            exit_limit_working_days=60,
            verified_exit_working_days=12,
            breach_notification_hours=24,  # NIS2 / BSI early warning 24h + GDPR 72h
            audit_retention_years=10,
            monthly_records=120_000,
            audit_record_kb=26.0,
            audit_storage_7yr_or_policy_gib=r13_store["replicated_binary_gib"],
            annual_sovereign_tco_eur=246_200.0,
            annual_shadow_api_eur=379_800.0,  # Shadow benchmark only; commercial API legally forbidden
            regulatory_frameworks=(
                "EU AI Act (Reg 2024/1689 + 2026/1744) Full High-Risk Readiness & Art. 12/15/50",
                "GDPR (Reg 2016/679) Art. 9, 28, 32, 33, 35, 44-49 (Zero Third-Country Transfer)",
                "EU NIS2 Directive & BSI IT-Grundschutz / C5",
                "ISO/IEC 42001:2023 (Full AIMS Certification Pack)",
            ),
            mandatory_controls_count=18,
            human_oversight_mode="Dual-custodian change board + clinician verification + nightly 2% replay",
            change_cadence_days=30,
        ),
    ]


def verify_aldermoor_estate() -> Dict[str, Any]:
    """Run full Aldermoor estate sizing, OSI admission, TPP check, and TEE analysis."""
    candidates = default_aldermoor_candidates()
    sizing_comparisons: List[Dict[str, Any]] = []
    admissions: List[Dict[str, Any]] = []

    # 1. Explicit Chapter 8 comparison: gpt-oss-120b TP=1 (broken) vs TP=4 (Change Board choice)
    # Using vLLM's 0.90 gpu_memory_utilization (leaving 10% = 7.451 GiB/GPU = 8.0 GB/GPU
    # for CUDA runtime, NCCL collectives, and activation workspace) reconciles exactly with
    # case-ledger.md Chapter 8: 2.40 GB (2.235 GiB) free on TP=1 -> 8 concurrent records;
    # 218.40 GB (203.401 GiB) free on TP=4 -> 180/replica = 360 concurrent records (45.0x lift).
    gpt_oss = candidates[0]
    tp1_sizing = size_aldermoor_replica_layout(
        gpt_oss, tp_degree=1, context_tokens=32_768, gpu_memory_utilization=0.90, activation_workspace_per_gpu_gib=0.0
    )
    tp4_sizing = size_aldermoor_replica_layout(
        gpt_oss, tp_degree=4, context_tokens=32_768, gpu_memory_utilization=0.90, activation_workspace_per_gpu_gib=0.0
    )
    tp4_conservative_sizing = size_aldermoor_replica_layout(
        gpt_oss, tp_degree=4, context_tokens=32_768, gpu_memory_utilization=0.90, activation_workspace_per_gpu_gib=3.0
    )

    for cand in candidates:
        # Choose natural TP degree on the 8-GPU node
        tp = 4 if cand.weight_bytes_gb >= 60.0 else 2
        sz = size_aldermoor_replica_layout(
            cand, tp_degree=tp, context_tokens=32_768, gpu_memory_utilization=0.90, activation_workspace_per_gpu_gib=0.0
        )
        verdict = evaluate_model_admission(cand, sz, min_node_concurrency=32)
        sizing_comparisons.append(asdict(sz))
        admissions.append(asdict(verdict))

    tpp_pct = round(100.0 * ALDERMOOR_NODE_TPP / ALDERMOOR_TPP_THRESHOLD_NOV2026, 2)
    tee_postures = [asdict(p) for p in evaluate_confidential_computing_postures()]
    ref_archs = [asdict(r) for r in compare_ref_arch_10_to_13()]

    admitted_ids = [a["model_id"] for a in admissions if a["admitted"]]
    rejected_ids = [a["model_id"] for a in admissions if not a["admitted"]]

    return {
        "node_spec": {
            "location": "Leipzig, Germany (EU)",
            "gpu_sku": "8x H100-80GB SXM5 (NVLink 4.0)",
            "vram_per_gpu_decimal_gb": ALDERMOOR_GPU_VRAM_GB,
            "vram_per_gpu_binary_gib": round(ALDERMOOR_GPU_VRAM_GIB, 4),
            "total_vram_decimal_gb": ALDERMOOR_GPU_COUNT * ALDERMOOR_GPU_VRAM_GB,
            "total_vram_binary_gib": round(ALDERMOOR_GPU_COUNT * ALDERMOOR_GPU_VRAM_GIB, 3),
            "node_tpp": ALDERMOOR_NODE_TPP,
            "tpp_threshold_nov2026": ALDERMOOR_TPP_THRESHOLD_NOV2026,
            "tpp_pct_of_threshold": tpp_pct,
        },
        "chapter8_tp_comparison": {
            "tp1_8_replicas_initial_plan": asdict(tp1_sizing),
            "tp4_2_replicas_change_board": asdict(tp4_sizing),
            "tp4_2_replicas_conservative_extra_workspace": asdict(tp4_conservative_sizing),
            "concurrency_multiplier": (
                round(tp4_sizing.max_concurrent_node / tp1_sizing.max_concurrent_node, 1)
                if tp1_sizing.max_concurrent_node > 0
                else 0.0
            ),
        },
        "candidate_sizing": sizing_comparisons,
        "osi_admission_gate": admissions,
        "admitted_models": admitted_ids,
        "rejected_or_pending_models": rejected_ids,
        "confidential_computing_postures": tee_postures,
        "ref_arch_10_to_13": ref_archs,
    }
