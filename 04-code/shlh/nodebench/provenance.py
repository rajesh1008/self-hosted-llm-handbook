"""Immutable benchmark provenance report schema, integrity digest, and governance gates.

Operationalises Framework 5 (single-node capacity envelope) and feeds Framework 12
(promotion and change-control gates) for both Saffron Ledger Services and Aldermoor
Health Data GmbH's offline air-gapped deterministic benchmark harness.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


SHA_HEX_RE = re.compile(r"^[0-9a-f]{7,64}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class HardwareSpec:
    gpu_sku: str
    gpu_count: int
    gpu_memory_gib: float
    graphics_clock_mhz: int
    memory_clock_mhz: int
    clocks_locked: bool
    persistence_mode: bool
    power_cap_watts: float
    driver_version: str
    cuda_version: str
    os_kernel: str


@dataclass(frozen=True)
class SoftwareStackSpec:
    engine_name: str
    engine_version: str
    engine_commit_sha: str
    engine_flags: Dict[str, Any]
    model_id: str
    model_revision_sha: str
    model_weights_sha256: str
    tokenizer_sha256: str
    quantisation_recipe: str
    kv_cache_dtype: str
    offline_airgap_mode: bool = False


@dataclass(frozen=True)
class WorkloadSpec:
    workload_mode: str  # "open_loop_poisson", "open_loop_trace", "closed_loop"
    dataset_name: str
    dataset_digest_sha256: str
    prompt_tokens_p50: float
    prompt_tokens_p95: float
    output_tokens_p50: float
    output_tokens_p95: float
    prefix_cache_mode: str  # "cold_isolated", "warm_isolated", "production_mixed", "unseparated"
    prefix_cache_hit_ratio: float
    seed: int
    warmup_requests_excluded: int
    measured_requests: int


@dataclass(frozen=True)
class GoodputSummary:
    slo_ttft_p95_ms: float
    slo_itl_p95_ms: float
    slo_max_error_rate: float
    lambda_max_rps: float
    recommended_admission_rps: float
    goodput_pct_at_lambda_max: float
    p95_ttft_ms_at_lambda_max: float
    p95_ttft_ci95_ms: Tuple[float, float]
    p95_itl_ms_at_lambda_max: float
    p95_itl_ci95_ms: Tuple[float, float]
    raw_output_tok_s_at_lambda_max: float
    goodput_output_tok_s_at_lambda_max: float


@dataclass(frozen=True)
class EnergySummary:
    measurement_method: str  # e.g. "nvml_100ms_poll", "simulated_tier_t0"
    mean_power_w_at_lambda_max: float
    joules_per_output_token_at_lambda_max: float
    joules_per_good_output_token_at_lambda_max: float
    joules_per_output_token_with_host: float


@dataclass(frozen=True)
class BenchmarkReport:
    """Immutable single-node benchmark provenance report."""

    schema_version: str
    report_id: str
    created_utc: str
    organisation: str
    evidence_tier: str  # e.g. "SIMULATED (Tier T0)", "EXECUTED — PASS (Tier T2 GPU)"
    hardware: HardwareSpec
    software: SoftwareStackSpec
    workload: WorkloadSpec
    goodput: GoodputSummary
    energy: EnergySummary
    report_sha256: str = ""

    def canonical_payload(self) -> str:
        """Return deterministic canonical JSON excluding the self-referential report_sha256."""
        data = asdict(self)
        data.pop("report_sha256", None)
        return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def compute_digest(self) -> str:
        """Compute SHA-256 hex digest of the canonical payload."""
        return hashlib.sha256(self.canonical_payload().encode("utf-8")).hexdigest()

    def seal(self) -> "BenchmarkReport":
        """Return a copy of the report with report_sha256 populated."""
        digest = self.compute_digest()
        return BenchmarkReport(
            schema_version=self.schema_version,
            report_id=self.report_id,
            created_utc=self.created_utc,
            organisation=self.organisation,
            evidence_tier=self.evidence_tier,
            hardware=self.hardware,
            software=self.software,
            workload=self.workload,
            goodput=self.goodput,
            energy=self.energy,
            report_sha256=digest,
        )

    def verify_integrity(self) -> bool:
        """Verify that report_sha256 matches the recomputed canonical digest."""
        if not self.report_sha256 or not SHA256_RE.match(self.report_sha256):
            return False
        return self.report_sha256 == self.compute_digest()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateValidationResult:
    """Framework 12 / change-board governance gate verdict on a benchmark report."""

    passed: bool
    violations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def validate_report_for_gate(
    report: BenchmarkReport,
    require_open_loop: bool = True,
    require_locked_clocks: bool = True,
    require_airgap_pinning: bool = False,
    min_measured_requests: int = 500,
) -> GateValidationResult:
    """Validate an immutable benchmark report against Framework 12 promotion gates."""
    violations: List[str] = []
    warnings: List[str] = []

    if not report.verify_integrity():
        violations.append("Report SHA-256 integrity check failed (unsealed or tampered payload).")

    if require_open_loop and report.workload.workload_mode == "closed_loop":
        violations.append(
            "Closed-loop concurrency evidence rejected for interactive SLO gate due to coordinated omission."
        )

    if report.workload.prefix_cache_mode == "unseparated":
        violations.append("Prefix-cache mode is 'unseparated'; cold and warm prefix regimes must be isolated.")

    if report.workload.warmup_requests_excluded <= 0:
        violations.append("warmup_requests_excluded must be > 0 to exclude cold-start bias.")

    if report.workload.measured_requests < min_measured_requests:
        violations.append(
            f"measured_requests ({report.workload.measured_requests}) below minimum ({min_measured_requests}) for tail-latency CI."
        )

    if not SHA_HEX_RE.match(report.software.engine_commit_sha):
        violations.append("engine_commit_sha must be a valid hex commit SHA (7-64 chars).")

    if not SHA_HEX_RE.match(report.software.model_revision_sha):
        violations.append("model_revision_sha must be a pinned commit/revision hex SHA.")

    if not SHA256_RE.match(report.software.model_weights_sha256):
        violations.append("model_weights_sha256 must be a full 64-char SHA-256 digest.")

    if not SHA256_RE.match(report.workload.dataset_digest_sha256):
        violations.append("dataset_digest_sha256 must be a full 64-char SHA-256 digest.")

    if require_locked_clocks and not report.hardware.clocks_locked:
        violations.append("GPU clocks must be locked (nvidia-smi -lgc) for reproducible single-node benchmarking.")

    if report.hardware.power_cap_watts <= 0:
        violations.append("power_cap_watts must be recorded and positive.")

    if require_airgap_pinning:
        if not report.software.offline_airgap_mode:
            violations.append("Air-gap gate requires offline_airgap_mode=True (HF_HUB_OFFLINE=1, local mirror).")
        if not SHA256_RE.match(report.software.tokenizer_sha256):
            violations.append("Air-gap gate requires full 64-char tokenizer_sha256 digest.")

    # Check bootstrap CI width warning (> 15% half-width around p95 TTFT)
    lo, hi = report.goodput.p95_ttft_ci95_ms
    pt = max(report.goodput.p95_ttft_ms_at_lambda_max, 1e-6)
    if ((hi - lo) / 2.0) / pt > 0.15:
        warnings.append("p95 TTFT 95% CI half-width exceeds 15%; increase steady-state sample count.")

    if report.workload.prompt_tokens_p50 == report.workload.prompt_tokens_p95:
        warnings.append("Prompt length distribution has zero variance (fixed-length synthetic test detected).")

    return GateValidationResult(
        passed=(len(violations) == 0),
        violations=violations,
        warnings=warnings,
    )


def verify_reproducibility(
    run_a: BenchmarkReport,
    run_b: BenchmarkReport,
    max_lambda_rel_diff: float = 0.03,
    max_ttft_rel_diff: float = 0.05,
) -> Tuple[bool, List[str]]:
    """Verify two independent benchmark reports match provenance and reproduce within tolerance.

    Used by Aldermoor's offline deterministic benchmark harness before change-board sign-off.
    """
    issues: List[str] = []
    if not run_a.verify_integrity() or not run_b.verify_integrity():
        issues.append("One or both reports failed SHA-256 integrity verification.")
    if run_a.software != run_b.software:
        issues.append("Software stack provenance differs between Run A and Run B.")
    if run_a.hardware != run_b.hardware:
        issues.append("Hardware specification differs between Run A and Run B.")
    if run_a.workload.dataset_digest_sha256 != run_b.workload.dataset_digest_sha256:
        issues.append("Dataset SHA-256 digest differs between Run A and Run B.")

    lam_a = run_a.goodput.lambda_max_rps
    lam_b = run_b.goodput.lambda_max_rps
    lam_diff = abs(lam_a - lam_b) / max(lam_a, lam_b, 1e-6)
    if lam_diff > max_lambda_rel_diff:
        issues.append(
            f"Goodput lambda_max drifted by {lam_diff*100:.2f}% (limit {max_lambda_rel_diff*100:.1f}%)."
        )

    t_a = run_a.goodput.p95_ttft_ms_at_lambda_max
    t_b = run_b.goodput.p95_ttft_ms_at_lambda_max
    t_diff = abs(t_a - t_b) / max(t_a, t_b, 1e-6)
    if t_diff > max_ttft_rel_diff:
        issues.append(
            f"p95 TTFT at lambda_max drifted by {t_diff*100:.2f}% (limit {max_ttft_rel_diff*100:.1f}%)."
        )

    return (len(issues) == 0), issues


def build_vllm_bench_command(
    base_url: str,
    model_id: str,
    dataset_path: str,
    request_rate_rps: float,
    num_prompts: int,
    seed: int,
    result_filename: str,
    burstiness: float = 1.0,
) -> List[str]:
    """Generate a canonical, reproducible `vllm bench serve` open-loop CLI command."""
    if request_rate_rps <= 0.0:
        raise ValueError("request_rate_rps must be > 0 for open-loop benchmarking.")
    return [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai-chat",
        "--base-url",
        base_url,
        "--model",
        model_id,
        "--dataset-name",
        "custom",
        "--dataset-path",
        dataset_path,
        "--request-rate",
        f"{request_rate_rps:.2f}",
        "--burstiness",
        f"{burstiness:.2f}",
        "--num-prompts",
        str(num_prompts),
        "--seed",
        str(seed),
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,90,95,99",
        "--save-result",
        "--result-filename",
        result_filename,
    ]


def build_guidellm_sweep_spec(
    target_url: str,
    model_id: str,
    dataset_path: str,
    rates_rps: Sequence[float],
    max_requests_per_rate: int,
    slo_ttft_p95_ms: float,
    slo_itl_p95_ms: float,
    seed: int,
) -> Dict[str, Any]:
    """Produce a deterministic GuideLLM-class open-loop sweep specification dictionary."""
    if not rates_rps:
        raise ValueError("rates_rps must be non-empty.")
    return {
        "schema": "shlh.guidellm_sweep.v1",
        "target": target_url,
        "model": model_id,
        "data": dataset_path,
        "rate_type": "poisson",
        "rates_rps": [round(float(r), 3) for r in sorted(rates_rps)],
        "max_requests_per_rate": int(max_requests_per_rate),
        "seed": int(seed),
        "slo_gates": {
            "p95_ttft_ms": float(slo_ttft_p95_ms),
            "p95_itl_ms": float(slo_itl_p95_ms),
        },
        "separate_cold_warm_prefix": True,
    }
