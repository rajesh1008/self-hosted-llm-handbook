"""Pareto-optimal profile search, version-pinned YAML/CLI generation, and regression gates.

Implements:
- Grid search and exact 2D Pareto frontier extraction (minimise p95 ITL, maximise goodput)
- One-at-a-time (OAT) single-variable sensitivity sweeps for hypothesis-driven tuning
- Deterministic SHA-256 profile fingerprinting and reproducible YAML / vLLM / SGLang rendering
- Automated CI regression gate verification and change-control diff classification
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

import yaml

from shlh.slotune.model import (
    HardwareSpec,
    ModelSpec,
    SLOContract,
    ServerFlags,
    SimulationResult,
    WorkloadProfile,
    evaluate_config,
)


@dataclass(frozen=True)
class ParetoResult:
    """Result of searching a flag grid against an explicit SLO contract."""

    workload_name: str
    total_evaluated: int
    feasible_count: int
    pareto_frontier: tuple[SimulationResult, ...]
    recommended: SimulationResult | None
    all_results: tuple[SimulationResult, ...]


@dataclass(frozen=True)
class VersionedProfile:
    """Immutable, version-pinned production serving profile with fingerprint."""

    schema_version: str
    profile_id: str
    profile_version: str
    engine: str  # 'vllm' or 'sglang'
    engine_version: str
    model_id: str
    model_sha256: str
    hardware_name: str
    slo_contract: dict[str, Any]
    flags: dict[str, Any]
    expected_baseline: dict[str, Any]
    regression_tolerances: dict[str, float]
    fingerprint: str


@dataclass(frozen=True)
class RegressionGateResult:
    """Automated CI regression gate verdict comparing candidate vs baseline + SLOs."""

    passed: bool
    profile_id: str
    profile_fingerprint: str
    checks: tuple[dict[str, Any], ...]
    failed_checks: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "profile_id": self.profile_id,
            "profile_fingerprint": self.profile_fingerprint,
            "checks": list(self.checks),
            "failed_checks": list(self.failed_checks),
        }


@dataclass(frozen=True)
class ProfileDiff:
    """Auditable change-control diff between two versioned profiles."""

    old_fingerprint: str
    new_fingerprint: str
    changed_flags: dict[str, dict[str, Any]]
    requires_golden_set_eval: bool
    requires_load_test: bool
    risk_level: str  # 'NONE', 'LOW', 'MEDIUM', 'HIGH'
    rationale: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_fingerprint": self.old_fingerprint,
            "new_fingerprint": self.new_fingerprint,
            "changed_flags": self.changed_flags,
            "requires_golden_set_eval": self.requires_golden_set_eval,
            "requires_load_test": self.requires_load_test,
            "risk_level": self.risk_level,
            "rationale": list(self.rationale),
        }


def _extract_pareto_2d(candidates: Sequence[SimulationResult]) -> list[SimulationResult]:
    """Extract non-dominated configs: lower p95_itl_ms AND higher goodput_output_tok_per_s."""
    # Sort by p95_itl_ms ascending, then goodput descending
    ordered = sorted(
        candidates,
        key=lambda r: (r.p95_itl_ms, -r.goodput_output_tok_per_s, r.p95_ttft_ms),
    )
    frontier: list[SimulationResult] = []
    best_goodput = -1.0
    for item in ordered:
        if item.goodput_output_tok_per_s > best_goodput + 1e-6:
            frontier.append(item)
            best_goodput = item.goodput_output_tok_per_s
    return frontier


def search_pareto_profiles(
    hw: HardwareSpec,
    model: ModelSpec,
    workload: WorkloadProfile,
    slo: SLOContract,
    *,
    gpu_memory_utilizations: Sequence[float] = (0.88, 0.90, 0.92),
    max_num_seqs_grid: Sequence[int] = (32, 64, 128, 192, 256),
    max_num_batched_tokens_grid: Sequence[int] = (512, 1024, 2048, 4096, 8192),
    kv_cache_dtypes: Sequence[str] = ("bf16", "fp8"),
    speculative_options: Sequence[bool] = (False, True),
    block_sizes: Sequence[int] = (16,),
    tensor_parallel_size: int = 1,
    allow_fp8_kv: bool = True,
    objective: str = "max_goodput",  # 'max_goodput' or 'min_p95_itl'
) -> ParetoResult:
    """Search flag combinations, filter by strict SLO compliance, and extract Pareto frontier."""
    dtypes = [d for d in kv_cache_dtypes if (d != "fp8" or (allow_fp8_kv and hw.supports_fp8_kv))]
    all_results: list[SimulationResult] = []

    for u in gpu_memory_utilizations:
        for seqs in max_num_seqs_grid:
            for batched in max_num_batched_tokens_grid:
                if batched < seqs:
                    continue
                for dtype in dtypes:
                    for spec in speculative_options:
                        for b_blk in block_sizes:
                            cg_max = max(64, min(256, seqs))
                            flags = ServerFlags(
                                gpu_memory_utilization=u,
                                max_num_seqs=seqs,
                                max_num_batched_tokens=batched,
                                enable_chunked_prefill=True,
                                block_size=b_blk,
                                enable_prefix_caching=True,
                                enforce_eager=False,
                                cuda_graph_max_bs=cg_max,
                                kv_cache_dtype=dtype,
                                speculative_enabled=spec,
                                speculative_k=5,
                                tensor_parallel_size=tensor_parallel_size,
                            )
                            res = evaluate_config(hw, model, workload, flags, slo)
                            all_results.append(res)

    feasible = [r for r in all_results if r.slo_pass and not r.oom_infeasible]
    frontier = _extract_pareto_2d(feasible)

    recommended: SimulationResult | None = None
    if frontier:
        if objective == "min_p95_itl":
            recommended = min(frontier, key=lambda r: (r.p95_itl_ms, -r.goodput_output_tok_per_s))
        else:
            # Maximise goodput tok/s/USD (with tie-breaking towards lower p95 ITL and lower VRAM util)
            recommended = max(
                frontier,
                key=lambda r: (
                    r.output_tok_per_s_per_usd_hr,
                    -r.p95_itl_ms,
                    -r.flags["gpu_memory_utilization"],
                ),
            )

    return ParetoResult(
        workload_name=workload.name,
        total_evaluated=len(all_results),
        feasible_count=len(feasible),
        pareto_frontier=tuple(frontier),
        recommended=recommended,
        all_results=tuple(all_results),
    )


def oat_sensitivity_sweep(
    hw: HardwareSpec,
    model: ModelSpec,
    workload: WorkloadProfile,
    base_flags: ServerFlags,
    slo: SLOContract,
    flag_name: str,
    values: Sequence[Any],
) -> list[dict[str, Any]]:
    """Run a strict one-at-a-time (OAT) ablation sweep varying exactly one flag."""
    if not hasattr(base_flags, flag_name):
        raise ValueError(f"Unknown ServerFlags attribute: {flag_name!r}")
    rows: list[dict[str, Any]] = []
    for val in values:
        mutated = replace(base_flags, **{flag_name: val})
        sim = evaluate_config(hw, model, workload, mutated, slo)
        rows.append(
            {
                "flag": flag_name,
                "value": val,
                "p95_ttft_ms": sim.p95_ttft_ms,
                "p50_itl_ms": sim.p50_itl_ms,
                "p95_itl_ms": sim.p95_itl_ms,
                "p99_itl_ms": sim.p99_itl_ms,
                "itl_jitter_p99_p50": sim.itl_jitter_ratio_p99_p50,
                "kv_utilisation": sim.kv_utilisation,
                "preemption_rate_per_1k": sim.preemption_rate_per_1k,
                "goodput_tok_per_s": sim.goodput_output_tok_per_s,
                "tok_per_s_per_usd_hr": sim.output_tok_per_s_per_usd_hr,
                "slo_pass": sim.slo_pass,
                "oom_infeasible": sim.oom_infeasible,
            }
        )
    return rows


def compute_profile_fingerprint(payload: dict[str, Any]) -> str:
    """Deterministic 16-hex-character SHA-256 fingerprint over canonicalised profile fields."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def build_versioned_profile(
    *,
    profile_id: str,
    profile_version: str,
    engine: str,
    engine_version: str,
    model_id: str,
    model_sha256: str,
    hw: HardwareSpec,
    slo: SLOContract,
    flags: ServerFlags,
    sim: SimulationResult,
    regression_tolerances: dict[str, float] | None = None,
) -> VersionedProfile:
    """Create a version-pinned, fingerprinted production profile from a validated simulation."""
    if engine not in ("vllm", "sglang"):
        raise ValueError(f"Unsupported engine: {engine!r}")
    tolerances = regression_tolerances or {
        "max_p95_ttft_regression_pct": 10.0,
        "max_p95_itl_regression_pct": 8.0,
        "max_goodput_drop_pct": 5.0,
    }
    slo_dict = asdict(slo)
    flags_dict = asdict(flags)
    baseline_dict = {
        "p95_ttft_ms": sim.p95_ttft_ms,
        "p50_itl_ms": sim.p50_itl_ms,
        "p95_itl_ms": sim.p95_itl_ms,
        "p99_itl_ms": sim.p99_itl_ms,
        "preemption_rate_per_1k": sim.preemption_rate_per_1k,
        "goodput_output_tok_per_s": sim.goodput_output_tok_per_s,
        "output_tok_per_s_per_usd_hr": sim.output_tok_per_s_per_usd_hr,
        "kv_utilisation": sim.kv_utilisation,
        "vram_headroom_gb": sim.vram["unreserved_headroom_gb"],
    }
    fp_payload = {
        "schema_version": "slotune.v1",
        "profile_id": profile_id,
        "profile_version": profile_version,
        "engine": engine,
        "engine_version": engine_version,
        "model_id": model_id,
        "model_sha256": model_sha256,
        "slo_contract": slo_dict,
        "flags": flags_dict,
    }
    fp = compute_profile_fingerprint(fp_payload)
    return VersionedProfile(
        schema_version="slotune.v1",
        profile_id=profile_id,
        profile_version=profile_version,
        engine=engine,
        engine_version=engine_version,
        model_id=model_id,
        model_sha256=model_sha256,
        hardware_name=hw.name,
        slo_contract=slo_dict,
        flags=flags_dict,
        expected_baseline=baseline_dict,
        regression_tolerances=dict(tolerances),
        fingerprint=fp,
    )


def render_profile_yaml(profile: VersionedProfile) -> str:
    """Render a deterministic, human-auditable YAML manifest for GitOps / change control."""
    data = asdict(profile)
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)


def render_vllm_cli(profile: VersionedProfile) -> str:
    """Render an exact, reproducible `vllm serve` CLI command from a VersionedProfile."""
    f = profile.flags
    parts = [
        f"vllm serve {profile.model_id}",
        f"--tensor-parallel-size {f['tensor_parallel_size']}",
        f"--gpu-memory-utilization {f['gpu_memory_utilization']:.2f}",
        f"--max-num-seqs {f['max_num_seqs']}",
        f"--max-num-batched-tokens {f['max_num_batched_tokens']}",
        f"--block-size {f['block_size']}",
        f"--kv-cache-dtype {'fp8' if f['kv_cache_dtype'] == 'fp8' else 'auto'}",
    ]
    if f["enable_chunked_prefill"]:
        parts.append("--enable-chunked-prefill")
    else:
        parts.append("--no-enable-chunked-prefill")
    if f["enable_prefix_caching"]:
        parts.append("--enable-prefix-caching")
    else:
        parts.append("--no-enable-prefix-caching")
    if f["enforce_eager"]:
        parts.append("--enforce-eager")
    else:
        max_bs = int(f["cuda_graph_max_bs"])
        sizes = sorted({s for s in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if s <= max_bs} | {max_bs})
        parts.append(
            f"--compilation-config '{{\"cudagraph_capture_sizes\": {json.dumps(sizes)}}}'"
        )
    if f["speculative_enabled"]:
        parts.append(
            f"--speculative-config '{{\"method\": \"ngram\", \"num_speculative_tokens\": {f['speculative_k']}, \"prompt_lookup_max\": 5}}'"
        )
    return " \\\n  ".join(parts)


def render_sglang_cli(profile: VersionedProfile) -> str:
    """Render an equivalent `sglang.launch_server` CLI command from a VersionedProfile."""
    f = profile.flags
    parts = [
        f"python3 -m sglang.launch_server --model-path {profile.model_id}",
        f"--tp-size {f['tensor_parallel_size']}",
        f"--mem-fraction-static {f['gpu_memory_utilization']:.2f}",
        f"--max-running-requests {f['max_num_seqs']}",
        f"--chunked-prefill-size {f['max_num_batched_tokens'] if f['enable_chunked_prefill'] else -1}",
        f"--page-size {f['block_size']}",
        f"--kv-cache-dtype {'fp8_e4m3' if f['kv_cache_dtype'] == 'fp8' else 'auto'}",
    ]
    if not f["enable_prefix_caching"]:
        parts.append("--disable-radix-cache")
    if f["enforce_eager"]:
        parts.append("--disable-cuda-graph")
    else:
        parts.append(f"--cuda-graph-max-bs {f['cuda_graph_max_bs']}")
    if f["speculative_enabled"]:
        parts.append(
            f"--speculative-algorithm NGRAM --speculative-num-draft-tokens {f['speculative_k']}"
        )
    return " \\\n  ".join(parts)


def check_regression_gate(
    profile: VersionedProfile,
    candidate_metrics: dict[str, float],
) -> RegressionGateResult:
    """Verify candidate benchmark/canary metrics against both SLO contract and baseline tolerances."""
    slo = profile.slo_contract
    base = profile.expected_baseline
    tol = profile.regression_tolerances

    checks: list[dict[str, Any]] = []
    failed: list[str] = []

    def _record(name: str, ok: bool, observed: float, limit: float, unit: str) -> None:
        checks.append(
            {
                "check": name,
                "passed": ok,
                "observed": round(observed, 4),
                "limit": round(limit, 4),
                "unit": unit,
            }
        )
        if not ok:
            failed.append(f"{name}: observed {observed:.2f} {unit} violates limit {limit:.2f} {unit}")

    # Hard SLO contract checks
    _record("slo_p95_ttft_ms", candidate_metrics["p95_ttft_ms"] <= slo["max_p95_ttft_ms"], candidate_metrics["p95_ttft_ms"], slo["max_p95_ttft_ms"], "ms")
    _record("slo_p95_itl_ms", candidate_metrics["p95_itl_ms"] <= slo["max_p95_itl_ms"], candidate_metrics["p95_itl_ms"], slo["max_p95_itl_ms"], "ms")
    _record("slo_p99_itl_ms", candidate_metrics["p99_itl_ms"] <= slo["max_p99_itl_ms"], candidate_metrics["p99_itl_ms"], slo["max_p99_itl_ms"], "ms")
    _record(
        "slo_preemption_rate",
        candidate_metrics["preemption_rate_per_1k"] <= slo["max_preemption_rate_per_1k"],
        candidate_metrics["preemption_rate_per_1k"],
        slo["max_preemption_rate_per_1k"],
        "per_1k",
    )
    _record(
        "slo_min_goodput",
        candidate_metrics["goodput_output_tok_per_s"] >= slo["min_goodput_tok_per_s"],
        candidate_metrics["goodput_output_tok_per_s"],
        slo["min_goodput_tok_per_s"],
        "tok/s",
    )

    # Relative regression checks against pinned baseline
    max_ttft_reg = base["p95_ttft_ms"] * (1.0 + tol["max_p95_ttft_regression_pct"] / 100.0)
    _record(
        "baseline_p95_ttft_regression",
        candidate_metrics["p95_ttft_ms"] <= max_ttft_reg,
        candidate_metrics["p95_ttft_ms"],
        max_ttft_reg,
        "ms",
    )
    max_itl_reg = base["p95_itl_ms"] * (1.0 + tol["max_p95_itl_regression_pct"] / 100.0)
    _record(
        "baseline_p95_itl_regression",
        candidate_metrics["p95_itl_ms"] <= max_itl_reg,
        candidate_metrics["p95_itl_ms"],
        max_itl_reg,
        "ms",
    )
    min_goodput_reg = base["goodput_output_tok_per_s"] * (1.0 - tol["max_goodput_drop_pct"] / 100.0)
    _record(
        "baseline_goodput_regression",
        candidate_metrics["goodput_output_tok_per_s"] >= min_goodput_reg,
        candidate_metrics["goodput_output_tok_per_s"],
        min_goodput_reg,
        "tok/s",
    )

    return RegressionGateResult(
        passed=(len(failed) == 0),
        profile_id=profile.profile_id,
        profile_fingerprint=profile.fingerprint,
        checks=tuple(checks),
        failed_checks=tuple(failed),
    )


def diff_profiles(old_profile: VersionedProfile, new_profile: VersionedProfile) -> ProfileDiff:
    """Compute change-control diff and required verification gates between two profiles."""
    changed: dict[str, dict[str, Any]] = {}
    all_keys = sorted(set(old_profile.flags.keys()) | set(new_profile.flags.keys()))
    for k in all_keys:
        v_old = old_profile.flags.get(k)
        v_new = new_profile.flags.get(k)
        if v_old != v_new:
            changed[k] = {"old": v_old, "new": v_new}

    if not changed and old_profile.model_sha256 == new_profile.model_sha256 and old_profile.engine_version == new_profile.engine_version:
        return ProfileDiff(
            old_fingerprint=old_profile.fingerprint,
            new_fingerprint=new_profile.fingerprint,
            changed_flags={},
            requires_golden_set_eval=False,
            requires_load_test=False,
            risk_level="NONE",
            rationale=("Profiles are flag-identical.",),
        )

    rationale: list[str] = []
    requires_golden = False
    requires_load = len(changed) > 0 or old_profile.engine_version != new_profile.engine_version

    # Numerically or statistically sensitive changes require a golden-set quality gate
    if "kv_cache_dtype" in changed:
        requires_golden = True
        rationale.append("kv_cache_dtype changed: requires golden-set KLD/accuracy verification.")
    if "speculative_enabled" in changed or "speculative_k" in changed:
        requires_golden = True
        rationale.append("Speculative decoding config changed: requires audit-replay & crossover check.")
    if old_profile.model_sha256 != new_profile.model_sha256:
        requires_golden = True
        rationale.append("Model weights SHA-256 changed: full golden-set qualification required.")
    if old_profile.engine_version != new_profile.engine_version:
        requires_golden = True
        rationale.append("Serving engine version changed: golden-set & regression gate required.")

    # High-risk memory / OOM / TP topology changes
    high_risk_flags = {"gpu_memory_utilization", "tensor_parallel_size", "kv_cache_dtype"}
    medium_risk_flags = {"max_num_seqs", "max_num_batched_tokens", "enable_chunked_prefill", "enforce_eager"}

    if any(k in high_risk_flags for k in changed) or old_profile.model_sha256 != new_profile.model_sha256:
        risk = "HIGH"
        if "gpu_memory_utilization" in changed:
            rationale.append("gpu_memory_utilization changed: soak-test OOM headroom under peak burst.")
        if "tensor_parallel_size" in changed:
            rationale.append("tensor_parallel_size changed: re-verify NCCL collectives and cluster goodput.")
    elif any(k in medium_risk_flags for k in changed) or requires_golden:
        risk = "MEDIUM"
        rationale.append("Scheduler or execution-graph flags changed: run p95 TTFT/ITL & preemption soak test.")
    else:
        risk = "LOW"
        rationale.append("Minor tuning flag change: run standard regression gate.")

    return ProfileDiff(
        old_fingerprint=old_profile.fingerprint,
        new_fingerprint=new_profile.fingerprint,
        changed_flags=changed,
        requires_golden_set_eval=requires_golden,
        requires_load_test=requires_load,
        risk_level=risk,
        rationale=tuple(rationale),
    )
