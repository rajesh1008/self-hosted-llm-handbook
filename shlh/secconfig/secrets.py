"""Secrets management lifecycle, exposure scanning, envelope encryption, and rotation analysis.

Covers short-lived dynamic workload identities (SPIFFE/SVID, OpenBao/Vault leases),
KMS envelope encryption DEK sizing, Shannon-entropy & signature secret leakage scanning
across container build layers, Kubernetes manifests, CrashLoopBackOff logs, and env dumps,
plus zero-downtime rotation-window compliance verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class ExposureWindowAnalysis:
    """Analytical blast-radius exposure window for static vs dynamic credentials."""

    credential_mode: str
    rotation_interval_hours: float
    detect_hours: float
    revoke_hours: float
    max_undetected_hours: float
    expected_residual_hours: float
    expected_detected_hours: float


def compute_exposure_window(
    credential_mode: str,
    rotation_interval_hours: float,
    detect_hours: float = 24.0,
    revoke_hours: float = 2.0,
) -> ExposureWindowAnalysis:
    """Compute credential exposure windows under uniform compromise arrival.

    If a credential rotates every T_rot hours and compromise occurs uniformly within
    a rotation cycle:
      - Undetected worst-case window: W_max = T_rot
      - Undetected expected residual window: E[W_resid] = T_rot / 2
      - With detection time T_d and revocation time T_r, the active response cap is
        T_resp = T_d + T_r, so expected exposure is bounded by:
        E[W_det] = T_rot / 2                                  if T_resp >= T_rot
                 = T_resp - (T_resp^2) / (2 * T_rot)          if T_resp < T_rot
        (exact expectation of min(U, T_resp) where U ~ Uniform(0, T_rot)).
    """
    if rotation_interval_hours <= 0:
        raise ValueError("rotation_interval_hours must be > 0")
    if detect_hours < 0 or revoke_hours < 0:
        raise ValueError("detect_hours and revoke_hours must be >= 0")

    t_resp = detect_hours + revoke_hours
    if t_resp >= rotation_interval_hours:
        expected_detected = rotation_interval_hours / 2.0
    else:
        expected_detected = t_resp - (t_resp * t_resp) / (2.0 * rotation_interval_hours)

    return ExposureWindowAnalysis(
        credential_mode=credential_mode,
        rotation_interval_hours=rotation_interval_hours,
        detect_hours=detect_hours,
        revoke_hours=revoke_hours,
        max_undetected_hours=rotation_interval_hours,
        expected_residual_hours=rotation_interval_hours / 2.0,
        expected_detected_hours=expected_detected,
    )


@dataclass(frozen=True)
class KmsEnvelopeModel:
    """KMS envelope encryption call rate, cost, and AES-256-GCM nonce-safety budget."""

    events_per_day: int
    dek_rotation_hours: float
    active_writers: int
    kms_cost_per_10k_requests_usd: float
    kms_calls_per_day: float
    kms_calls_per_month: float
    monthly_kms_cost_usd: float
    invocations_per_dek: float
    aes_gcm_random_iv_limit: int  # NIST SP 800-38D: 2^32 for random 96-bit IVs
    nonce_wear_fraction: float
    nonce_safe: bool


def model_kms_envelope(
    events_per_day: int,
    dek_rotation_hours: float = 24.0,
    active_writers: int = 8,
    kms_cost_per_10k_requests_usd: float = 0.03,
    days_per_month: float = 30.0,
) -> KmsEnvelopeModel:
    """Calculate KMS API demand, cost, and NIST SP 800-38D random-IV wear for envelope encryption.

    Each active writer requests a fresh wrapped DEK every `dek_rotation_hours` (1 GenerateDataKey
    call per writer per rotation; plus 1 Decrypt call on restart/verification accounted as 2x factor
    or explicit writer unwrap). We model 1 GenerateDataKey per writer per rotation cycle and 1
    Decrypt per daily audit verification sweep per writer.
    """
    if events_per_day < 0:
        raise ValueError("events_per_day must be >= 0")
    if dek_rotation_hours <= 0:
        raise ValueError("dek_rotation_hours must be > 0")
    if active_writers < 1:
        raise ValueError("active_writers must be >= 1")

    rotations_per_day = 24.0 / dek_rotation_hours
    # 1 GenerateDataKey + 1 Decrypt check per DEK lifecycle per writer
    kms_calls_per_day = active_writers * rotations_per_day * 2.0
    kms_calls_per_month = kms_calls_per_day * days_per_month
    monthly_cost = (kms_calls_per_month / 10_000.0) * kms_cost_per_10k_requests_usd

    invocations_per_dek = (events_per_day / active_writers) / rotations_per_day
    gcm_limit = 2**32  # 4,294,967,296 invocations per key with random 96-bit IV
    wear_fraction = invocations_per_dek / gcm_limit
    # Require safety margin <= 1% of the 2^32 NIST SP 800-38D collision ceiling
    nonce_safe = wear_fraction <= 0.01

    return KmsEnvelopeModel(
        events_per_day=events_per_day,
        dek_rotation_hours=dek_rotation_hours,
        active_writers=active_writers,
        kms_cost_per_10k_requests_usd=kms_cost_per_10k_requests_usd,
        kms_calls_per_day=kms_calls_per_day,
        kms_calls_per_month=kms_calls_per_month,
        monthly_kms_cost_usd=monthly_cost,
        invocations_per_dek=invocations_per_dek,
        aes_gcm_random_iv_limit=gcm_limit,
        nonce_wear_fraction=wear_fraction,
        nonce_safe=nonce_safe,
    )


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy H(X) in bits per character."""
    if not text:
        return 0.0
    length = len(text)
    counts: Dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return entropy


SECRET_PATTERNS: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    ("HF_TOKEN", "Hugging Face access token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OPENAI_KEY", "API bearer key (sk-*)", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("AWS_ACCESS_KEY", "Cloud access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("VAULT_TOKEN", "Vault/OpenBao service token", re.compile(r"\bhvs\.[A-Za-z0-9_-]{20,}\b")),
    (
        "PEM_PRIVATE_KEY",
        "PEM private key block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    ),
    (
        "JWT_BEARER",
        "Signed JWT token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
)

ASSIGNMENT_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|API_KEY|PRIVATE_KEY|CREDENTIAL)[A-Z0-9_]*)\s*[:=]\s*['\"]?([^\s'\",;}{]+)['\"]?"
)

DOCKER_SECRET_LAYER_RE = re.compile(
    r"(?i)^\s*(?:ARG|ENV)\s+([A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|API_KEY)[A-Z0-9_]*)\s*=?\s*(\S+)?"
)


@dataclass(frozen=True)
class SecretLeakFinding:
    """Detected secret exposure in a build layer, manifest, env dump, or crash log."""

    source_name: str
    vector: str  # "BUILD_LAYER", "POD_ENV", "CRASH_LOG", "ENV_DUMP", "CONFIGMAP"
    line_number: int
    rule_id: str
    severity: str
    entropy_bits: float
    redacted_preview: str
    remediation: str


def _redact_token(token: str) -> str:
    if len(token) <= 8:
        return "***"
    return f"{token[:4]}...{token[-4:]}"


def scan_artifact_for_secrets(
    source_name: str,
    vector: str,
    content: str,
    entropy_threshold: float = 3.8,
    min_entropy_len: int = 20,
) -> List[SecretLeakFinding]:
    """Scan a Dockerfile, manifest, log, or env dump for leaked secrets."""
    findings: List[SecretLeakFinding] = []
    seen_keys: set[Tuple[int, str]] = set()

    for idx, line in enumerate(content.splitlines(), start=1):
        # 1. Explicit signature matches
        for rule_id, desc, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(line):
                val = match.group(0)
                key = (idx, rule_id)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                findings.append(
                    SecretLeakFinding(
                        source_name=source_name,
                        vector=vector,
                        line_number=idx,
                        rule_id=rule_id,
                        severity="CRITICAL",
                        entropy_bits=round(shannon_entropy(val), 3),
                        redacted_preview=_redact_token(val),
                        remediation=(
                            f"Revoke {desc} immediately; inject via CSI Secrets Store tmpfs mount "
                            "or BuildKit --mount=type=secret instead of persisting in layers, env, or logs."
                        ),
                    )
                )

        # 2. Container build layer ARG/ENV secret baking
        if vector == "BUILD_LAYER":
            m_layer = DOCKER_SECRET_LAYER_RE.match(line)
            if m_layer:
                var_name = m_layer.group(1)
                val = m_layer.group(2) or ""
                key = (idx, "DOCKER_ARG_ENV_SECRET")
                if key not in seen_keys:
                    seen_keys.add(key)
                    findings.append(
                        SecretLeakFinding(
                            source_name=source_name,
                            vector=vector,
                            line_number=idx,
                            rule_id="DOCKER_ARG_ENV_SECRET",
                            severity="CRITICAL",
                            entropy_bits=round(shannon_entropy(val), 3),
                            redacted_preview=f"{var_name}={_redact_token(val) if val else '<declared>'}",
                            remediation=(
                                "Remove ARG/ENV secret declaration; use BuildKit "
                                "RUN --mount=type=secret,id=... so credentials never enter image history."
                            ),
                        )
                    )

        # 3. High-entropy secret assignments (env dumps, CrashLoopBackOff traces, manifests)
        for m_assign in ASSIGNMENT_RE.finditer(line):
            var_name = m_assign.group(1)
            val = m_assign.group(2)
            # Ignore obvious safe template placeholders
            if val.startswith(("${", "{{", "<")) or val.lower() in {"redacted", "changeme", "none", "null"}:
                continue
            ent = shannon_entropy(val)
            if len(val) >= min_entropy_len and ent >= entropy_threshold:
                key = (idx, f"HIGH_ENTROPY_{var_name}")
                if key not in seen_keys:
                    seen_keys.add(key)
                    findings.append(
                        SecretLeakFinding(
                            source_name=source_name,
                            vector=vector,
                            line_number=idx,
                            rule_id="HIGH_ENTROPY_ASSIGNMENT",
                            severity="HIGH",
                            entropy_bits=round(ent, 3),
                            redacted_preview=f"{var_name}={_redact_token(val)}",
                            remediation=(
                                "Mount secret as memory-backed file (tmpfs/CSI) with mode 0400, "
                                "scrub env dumps in startup/crash handlers, and enable log redaction."
                            ),
                        )
                    )

    return findings


@dataclass(frozen=True)
class SecretRecord:
    """Inventory record for a secret or dynamic credential in an LLM platform."""

    secret_id: str
    owner: str
    mechanism: str  # "dynamic-vault", "eso-kms", "spiffe-svid", "static-k8s-secret"
    age_hours: float
    max_age_hours: float
    overlap_minutes: float
    propagation_minutes: float
    drain_minutes: float
    mounted_as_env: bool = False


@dataclass(frozen=True)
class RotationEvaluation:
    """Compliance verdict for a single secret record."""

    secret_id: str
    compliant: bool
    stale: bool
    overlap_safe: bool
    env_exposure_violation: bool
    remaining_hours: float
    min_required_overlap_minutes: float
    issues: Tuple[str, ...]


@dataclass(frozen=True)
class RotationComplianceSummary:
    """Portfolio-level rotation compliance summary."""

    total_secrets: int
    compliant_count: int
    non_compliant_count: int
    compliance_pct: float
    evaluations: Tuple[RotationEvaluation, ...]


def evaluate_rotation_compliance(
    records: Iterable[SecretRecord],
) -> RotationComplianceSummary:
    """Check secret age, zero-downtime overlap safety, and env-var avoidance.

    Zero-downtime dual-active rotation requires:
        T_overlap >= T_propagation + T_drain
    """
    evals: List[RotationEvaluation] = []
    for rec in records:
        issues: List[str] = []
        stale = rec.age_hours > rec.max_age_hours
        if stale:
            issues.append(
                f"Age {rec.age_hours:.1f} h exceeds policy ceiling {rec.max_age_hours:.1f} h."
            )

        min_overlap = rec.propagation_minutes + rec.drain_minutes
        overlap_safe = rec.overlap_minutes >= min_overlap
        if not overlap_safe:
            issues.append(
                f"Overlap {rec.overlap_minutes:.1f} min < propagation+drain ({min_overlap:.1f} min); risk of mid-rotation 401s."
            )

        env_violation = rec.mounted_as_env
        if env_violation:
            issues.append(
                "Secret injected via environment variable (leaks via /proc/PID/environ and crash dumps)."
            )

        if rec.mechanism == "static-k8s-secret" and rec.max_age_hours > 24.0 * 30.0:
            issues.append(
                "Long-lived static Kubernetes Secret exceeds 30-day ceiling; migrate to ESO/OpenBao dynamic lease."
            )

        compliant = len(issues) == 0
        evals.append(
            RotationEvaluation(
                secret_id=rec.secret_id,
                compliant=compliant,
                stale=stale,
                overlap_safe=overlap_safe,
                env_exposure_violation=env_violation,
                remaining_hours=round(rec.max_age_hours - rec.age_hours, 2),
                min_required_overlap_minutes=round(min_overlap, 2),
                issues=tuple(issues),
            )
        )

    total = len(evals)
    compliant_count = sum(1 for e in evals if e.compliant)
    pct = (100.0 * compliant_count / total) if total > 0 else 100.0
    return RotationComplianceSummary(
        total_secrets=total,
        compliant_count=compliant_count,
        non_compliant_count=total - compliant_count,
        compliance_pct=round(pct, 2),
        evaluations=tuple(evals),
    )
