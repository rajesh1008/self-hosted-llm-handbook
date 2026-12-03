"""Reachability-aware CVE triage, VEX justification, and GPU container slimming economics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Call-graph / runtime import reachability factors R in [0, 1].
REACHABILITY_FACTOR: dict[str, float] = {
    "build_toolchain": 0.05,       # gcc, nvcc, cmake left in devel image (not invoked at serve time)
    "os_base_unused": 0.08,        # dpkg, perl, tar, curl present in base OS, not called by inference loop
    "python_inactive": 0.12,       # installed wheel never imported by serving entrypoint
    "runtime_loaded": 0.55,        # imported inside vllm / torch / transformers process memory
    "network_exposed": 1.00,       # directly reachable on HTTP/gRPC ingress, tokenizer, or Jinja2 render path
}

EXPOSURE_FACTOR: dict[str, float] = {
    "air_gapped": 0.30,            # Aldermoor isolated clinical segment
    "vpc_private_gateway": 0.55,   # Saffron internal workloads behind authenticated gateway
    "multi_tenant_internal": 0.75, # Shared enterprise internal platform
    "external_portal": 1.00,       # Saffron Ask client-facing portal
}


@dataclass(frozen=True)
class CVERecord:
    """Single vulnerability finding from a container/wheel scanner (e.g., Trivy/Grype)."""

    cve_id: str
    package: str
    layer: str  # build_toolchain, os_base_unused, python_inactive, runtime_loaded, network_exposed
    cvss_base: float  # 0.0..10.0
    epss: float  # 0.0..1.0
    is_kev: bool
    fix_available: bool
    summary: str


@dataclass(frozen=True)
class CVETriageDecision:
    """Reachability-adjusted risk score and remediation action for one CVE."""

    cve_id: str
    package: str
    layer: str
    cvss_base: float
    reachability_r: float
    exposure_e: float
    controls_multiplier: float
    effective_score: float
    action: str  # BLOCK_DEPLOY, PATCH_NEXT_SPRINT, STRIP_AT_BUILD, DEFER_WITH_VEX
    vex_status: str  # affected, under_investigation, not_affected
    vex_justification: str | None


@dataclass(frozen=True)
class CVEInventoryReport:
    """Aggregate reachability-aware triage report across an entire container image."""

    image_profile: str
    deployment_exposure: str
    total_cves: int
    raw_critical_high_count: int
    action_counts: dict[str, int]
    deploy_blocked: bool
    noise_reduction_pct: float
    estimated_triage_hours_naive: float
    estimated_triage_hours_reachable: float
    decisions: tuple[CVETriageDecision, ...]


@dataclass(frozen=True)
class ContainerProfile:
    """GPU inference container image build profile for slimming comparison."""

    name: str
    base_image: str
    compressed_gib: float
    uncompressed_gib: float
    total_cves: int
    critical_high_raw: int
    reachable_blockers: int
    pull_time_1gbps_s: float
    pull_time_10gbps_s: float


def compute_controls_multiplier(
    read_only_rootfs: bool = True,
    non_root: bool = True,
    seccomp_restricted: bool = True,
    egress_denied: bool = True,
) -> float:
    """Compute compensating runtime controls multiplier M_c in [0.68, 1.0].

    Compensating controls reduce post-exploitation blast radius without ever zeroing
    out an actively reachable vulnerability (floor = 0.68).
    """
    m = 1.0
    if read_only_rootfs:
        m *= 0.90
    if non_root:
        m *= 0.90
    if seccomp_restricted:
        m *= 0.92
    if egress_denied:
        m *= 0.91
    return round(max(0.68, m), 4)


def evaluate_cve(
    cve: CVERecord,
    deployment_exposure: str = "vpc_private_gateway",
    controls_multiplier: float = 0.72,
) -> CVETriageDecision:
    """Score a CVE with reachability, deployment exposure, KEV, and compensating controls."""
    if cve.layer not in REACHABILITY_FACTOR:
        raise ValueError(f"Unknown layer {cve.layer!r}")
    if deployment_exposure not in EXPOSURE_FACTOR:
        raise ValueError(f"Unknown exposure {deployment_exposure!r}")

    r = REACHABILITY_FACTOR[cve.layer]
    e = EXPOSURE_FACTOR[deployment_exposure]
    mc = max(0.68, min(1.0, controls_multiplier))

    kev_boost = 2.0 if (cve.is_kev and r >= 0.50) else (0.5 if cve.is_kev else 0.0)
    raw_eff = cve.cvss_base * (0.15 + 0.85 * r) * (0.40 + 0.60 * e) * mc + kev_boost
    effective = round(min(10.0, max(0.0, raw_eff)), 2)

    # Hard security guardrails: never defer a reachable network Critical/High or active KEV.
    if (
        effective >= 7.0
        or (cve.is_kev and r >= 0.50)
        or (cve.layer == "network_exposed" and cve.cvss_base >= 7.0)
    ):
        action = "BLOCK_DEPLOY"
        vex_status = "affected"
        vex_just = None
    elif effective >= 4.0 or (cve.layer == "runtime_loaded" and cve.cvss_base >= 7.0):
        action = "PATCH_NEXT_SPRINT"
        vex_status = "affected"
        vex_just = None
    elif cve.layer in ("build_toolchain", "os_base_unused"):
        action = "STRIP_AT_BUILD"
        vex_status = "not_affected"
        vex_just = "component_not_present_after_multistage_strip"
    else:
        action = "DEFER_WITH_VEX"
        vex_status = "not_affected"
        vex_just = "vulnerable_code_not_in_execute_path"

    return CVETriageDecision(
        cve_id=cve.cve_id,
        package=cve.package,
        layer=cve.layer,
        cvss_base=cve.cvss_base,
        reachability_r=r,
        exposure_e=e,
        controls_multiplier=mc,
        effective_score=effective,
        action=action,
        vex_status=vex_status,
        vex_justification=vex_just,
    )


def triage_cve_inventory(
    cves: list[CVERecord],
    image_profile: str,
    deployment_exposure: str = "vpc_private_gateway",
    controls_multiplier: float = 0.72,
    minutes_per_raw_alert: float = 12.0,
) -> CVEInventoryReport:
    """Evaluate an entire container CVE list and compute noise-reduction and analyst-time metrics."""
    decisions = tuple(
        evaluate_cve(c, deployment_exposure=deployment_exposure, controls_multiplier=controls_multiplier)
        for c in cves
    )
    action_counts: dict[str, int] = {
        "BLOCK_DEPLOY": 0,
        "PATCH_NEXT_SPRINT": 0,
        "STRIP_AT_BUILD": 0,
        "DEFER_WITH_VEX": 0,
    }
    for d in decisions:
        action_counts[d.action] += 1

    raw_crit_high = sum(1 for c in cves if c.cvss_base >= 7.0)
    actionable = action_counts["BLOCK_DEPLOY"] + action_counts["PATCH_NEXT_SPRINT"]
    if raw_crit_high > 0:
        # Fraction of raw Critical/High alerts eliminated as immediate runtime emergencies
        non_blocking_ch = sum(
            1
            for d in decisions
            if d.cvss_base >= 7.0 and d.action in ("STRIP_AT_BUILD", "DEFER_WITH_VEX")
        )
        noise_red = round(100.0 * non_blocking_ch / raw_crit_high, 1)
    else:
        noise_red = 0.0

    # Naive triage inspects every Critical/High finding manually; reachability-aware focuses on actionable
    # plus a fixed 15-minute review for automated multi-stage strip/VEX summary.
    naive_hours = round((raw_crit_high * minutes_per_raw_alert) / 60.0, 2)
    reachable_hours = round(((actionable * minutes_per_raw_alert) + 15.0) / 60.0, 2) if cves else 0.0

    return CVEInventoryReport(
        image_profile=image_profile,
        deployment_exposure=deployment_exposure,
        total_cves=len(cves),
        raw_critical_high_count=raw_crit_high,
        action_counts=action_counts,
        deploy_blocked=action_counts["BLOCK_DEPLOY"] > 0,
        noise_reduction_pct=noise_red,
        estimated_triage_hours_naive=naive_hours,
        estimated_triage_hours_reachable=reachable_hours,
        decisions=decisions,
    )


def build_synthetic_gpu_container_cves(profile: str = "cuda_devel_fat") -> list[CVERecord]:
    """Generate a deterministic synthetic GPU inference container CVE inventory.

    Profiles:
    - ``cuda_devel_fat``: 286 CVEs (fat nvidia/cuda:12.6-devel + Ubuntu + full pip stack)
    - ``cuda_runtime_std``: 94 CVEs (nvidia/cuda:12.6-runtime + Debian slim)
    - ``multistage_hardened``: 31 CVEs (multi-stage build stripping compilers, shells, unused wheels)
    """
    # Representative named runtime & network CVEs (synthetic IDs clearly marked 2026-9xxxx)
    core_network_and_runtime = [
        CVERecord(
            "CVE-2026-90001", "jinja2", "network_exposed", 9.1, 0.72, True, True,
            "Sandbox escape via |attr() filter in chat template rendering",
        ),
        CVERecord(
            "CVE-2026-90002", "uvicorn-httptools", "network_exposed", 8.2, 0.41, False, True,
            "HTTP/1.1 request smuggling in chunked transfer decoding",
        ),
        CVERecord(
            "CVE-2026-90003", "transformers", "runtime_loaded", 7.8, 0.35, False, True,
            "Unrestricted pickle fallback when safetensors shard missing",
        ),
        CVERecord(
            "CVE-2026-90004", "torch-distributed", "runtime_loaded", 8.6, 0.28, False, True,
            "Unauthenticated TCPStore deserialisation on bound pod interface",
        ),
        CVERecord(
            "CVE-2026-90005", "openssl-libssl", "runtime_loaded", 7.5, 0.19, False, True,
            "TLS certificate chain verification DoS under crafted client cert",
        ),
        CVERecord(
            "CVE-2026-90006", "pydantic-core", "network_exposed", 6.5, 0.12, False, True,
            "Quadratic regex backtracking on malformed JSON schema constraint",
        ),
        CVERecord(
            "CVE-2026-90007", "libnccl2", "runtime_loaded", 5.9, 0.04, False, False,
            "Local shared-memory race in intra-node NCCL initialisation",
        ),
    ]

    if profile == "multistage_hardened":
        # Patched the two Critical/High network CVEs; leaves 31 low/medium/inactive findings.
        records: list[CVERecord] = list(core_network_and_runtime[4:])  # 3 runtime/network (1 High, 2 Med)
        for i in range(1, 15):
            records.append(
                CVERecord(
                    f"CVE-2026-910{i:02d}",
                    f"py-inactive-pkg-{i}",
                    "python_inactive",
                    7.4 if i <= 3 else 5.3,
                    0.02,
                    False,
                    True,
                    "Unimported auxiliary Python package finding",
                )
            )
        for i in range(1, 15):
            records.append(
                CVERecord(
                    f"CVE-2026-920{i:02d}",
                    f"lib-os-minimal-{i}",
                    "os_base_unused",
                    5.5 if i <= 5 else 3.7,
                    0.01,
                    False,
                    False,
                    "Minimal runtime shared library non-invoked code path",
                )
            )
        return records  # 3 + 14 + 14 = 31

    if profile == "cuda_runtime_std":
        records = list(core_network_and_runtime)  # 7
        for i in range(1, 29):
            records.append(
                CVERecord(
                    f"CVE-2026-930{i:02d}",
                    f"py-extra-wheel-{i}",
                    "python_inactive",
                    7.8 if i <= 9 else 5.4,
                    0.03,
                    False,
                    True,
                    "Transitive Python wheel unused by serving worker",
                )
            )
        for i in range(1, 60):
            records.append(
                CVERecord(
                    f"CVE-2026-940{i:02d}",
                    f"debian-base-util-{i}",
                    "os_base_unused",
                    8.1 if i <= 14 else (6.2 if i <= 35 else 4.0),
                    0.02,
                    False,
                    False,
                    "OS userland utility not invoked by vLLM container entrypoint",
                )
            )
        return records  # 7 + 28 + 59 = 94

    if profile == "cuda_devel_fat":
        records = list(core_network_and_runtime)  # 7
        # 128 build toolchain CVEs (gcc, g++, nvcc, binutils, cmake, git, perl, make)
        for i in range(1, 129):
            records.append(
                CVERecord(
                    f"CVE-2026-95{i:03d}",
                    f"cuda-devel-toolchain-{i}",
                    "build_toolchain",
                    8.8 if i <= 26 else (7.3 if i <= 58 else 5.2),
                    0.01,
                    False,
                    False,
                    "Compiler/linker/SDK build-time package retained in devel base image",
                )
            )
        # 96 unused OS base packages
        for i in range(1, 97):
            records.append(
                CVERecord(
                    f"CVE-2026-96{i:03d}",
                    f"ubuntu-base-pkg-{i}",
                    "os_base_unused",
                    8.4 if i <= 18 else (6.5 if i <= 54 else 4.1),
                    0.02,
                    False,
                    False,
                    "OS package unused during container inference execution",
                )
            )
        # 55 inactive Python wheels (notebook, scipy, matplotlib, setuptools, etc.)
        for i in range(1, 56):
            records.append(
                CVERecord(
                    f"CVE-2026-97{i:03d}",
                    f"py-inactive-wheel-{i}",
                    "python_inactive",
                    7.9 if i <= 15 else 5.1,
                    0.03,
                    False,
                    True,
                    "Unused Python package installed in broad base image",
                )
            )
        return records  # 7 + 128 + 96 + 55 = 286

    raise ValueError(f"Unknown synthetic GPU container profile: {profile}")


def compare_container_profiles(
    deployment_exposure: str = "vpc_private_gateway",
    controls_multiplier: float = 0.72,
) -> list[dict[str, Any]]:
    """Compare fat devel, runtime, and multi-stage hardened GPU container profiles.

    Pull-time arithmetic uses binary GiB converted to bits:
    ``size_bits = compressed_gib * (1024**3) * 8`` divided by link throughput in bit/s
    (1 Gbps = 10^9 bit/s, 10 Gbps = 10^10 bit/s) at 80% effective TCP/registry efficiency.
    """
    specs = [
        ("cuda_devel_fat", "nvidia/cuda:12.6.3-devel-ubuntu24.04", 7.8, 14.2),
        ("cuda_runtime_std", "nvidia/cuda:12.6.3-runtime-ubuntu24.04", 4.6, 8.1),
        ("multistage_hardened", "multi-stage debian-12-slim + cuda-runtime libs", 3.1, 5.8),
    ]
    rows: list[dict[str, Any]] = []
    eff = 0.80  # 80% effective link utilisation
    for prof_name, base_img, comp_gib, uncomp_gib in specs:
        cves = build_synthetic_gpu_container_cves(prof_name)
        rep = triage_cve_inventory(
            cves,
            image_profile=prof_name,
            deployment_exposure=deployment_exposure,
            controls_multiplier=controls_multiplier,
        )
        bits = comp_gib * (1024**3) * 8
        pull_1g = round(bits / (1e9 * eff), 1)
        pull_10g = round(bits / (10e9 * eff), 1)
        rows.append(
            {
                "profile": prof_name,
                "base_image": base_img,
                "compressed_gib": comp_gib,
                "uncompressed_gib": uncomp_gib,
                "total_cves": rep.total_cves,
                "raw_critical_high": rep.raw_critical_high_count,
                "block_deploy": rep.action_counts["BLOCK_DEPLOY"],
                "patch_next_sprint": rep.action_counts["PATCH_NEXT_SPRINT"],
                "strip_at_build": rep.action_counts["STRIP_AT_BUILD"],
                "defer_with_vex": rep.action_counts["DEFER_WITH_VEX"],
                "noise_reduction_pct": rep.noise_reduction_pct,
                "triage_hours_naive": rep.estimated_triage_hours_naive,
                "triage_hours_reachable": rep.estimated_triage_hours_reachable,
                "pull_time_1gbps_s": pull_1g,
                "pull_time_10gbps_s": pull_10g,
            }
        )
    return rows
