"""Experiment-record schema, SHA-256 provenance builder, validator, and secret scanner.

Unit 27 (Cheap and free laboratories) — Self-Hosted LLM Handbook.
Enforces immutable pinning of container digests, CUDA/driver versions, serving engine
versions, model revision SHAs, random seeds, prompt-set digests, thermal/clock states,
and data-classification policies across free notebooks, spot clouds, and local labs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import re
from typing import Any

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
CONTAINER_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

ALLOWED_LAB_TIERS = frozenset(
    {
        "free_notebook",
        "spot_per_second",
        "on_demand_per_second",
        "local_cpu_t0",
        "dedicated_single_gpu",
        "air_gapped_node",
    }
)

ALLOWED_DATA_CLASSIFICATIONS = frozenset(
    {
        "public",
        "synthetic",
        "internal_non_client",
        "client_restricted",
    }
)

ALLOWED_EXECUTION_STATUSES = frozenset(
    {
        "EXECUTED_T0_CPU",
        "NOT_EXECUTED_REMOTE_GPU",
        "EXECUTED_REMOTE_GPU",
        "SIMULATED_T0",
    }
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key_id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{30,}\b")),
    (
        "inline_bearer_secret",
        re.compile(r"Authorization\s*[:=]\s*['\"]?Bearer\s+[A-Za-z0-9._-]{20,}"),
    ),
)


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize a JSON-compatible object to canonical UTF-8 bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def sha256_hex(data: bytes) -> str:
    """Return lowercase 64-character hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def hash_prompt_set(prompts: list[str] | tuple[str, ...]) -> str:
    """Compute a deterministic SHA-256 digest over an ordered prompt set."""
    if not prompts:
        raise ValueError("Prompt set must contain at least one prompt.")
    payload = {"count": len(prompts), "prompts": list(prompts)}
    return sha256_hex(canonical_json_bytes(payload))


@dataclass(frozen=True)
class ThermalClockState:
    """Hardware, driver, thermal, and clock snapshot captured at run time."""

    gpu_name: str
    gpu_arch: str
    vram_gib: float
    driver_version: str
    cuda_version: str
    power_limit_watts: float
    temp_celsius: float
    sm_clock_mhz: int
    mem_clock_mhz: int
    throttled: bool = False
    throttle_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuntimePin:
    """Pinned container image digest, serving engine version, and CLI flags."""

    container_image: str
    container_digest: str
    engine_name: str
    engine_version: str
    python_version: str
    torch_version: str
    vllm_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelPin:
    """Pinned model artefact identity by git revision and file SHA-256 hashes."""

    repo_id: str
    revision_sha: str
    quantisation_format: str
    weights_sha256: str
    tokenizer_sha256: str
    chat_template_sha256: str


@dataclass(frozen=True)
class WorkloadPin:
    """Pinned workload dataset digest, seed, sequence limits, and data tier."""

    dataset_name: str
    prompt_set_sha256: str
    prompt_count: int
    seed: int
    max_model_len: int
    max_tokens: int
    data_classification: str


@dataclass(frozen=True)
class ExperimentRecord:
    """Immutable provenance record for any cheap, free, or production GPU experiment."""

    schema_version: str
    experiment_id: str
    created_utc: str
    organisation: str
    owner: str
    lab_tier: str
    execution_status: str
    runtime: RuntimePin
    model: ModelPin
    workload: WorkloadPin
    hardware: ThermalClockState
    provenance_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert record to a JSON-serialisable dictionary."""
        raw = asdict(self)
        raw["runtime"]["vllm_flags"] = list(self.runtime.vllm_flags)
        raw["hardware"]["throttle_reasons"] = list(self.hardware.throttle_reasons)
        return raw

    def payload_without_provenance(self) -> dict[str, Any]:
        """Return record dictionary excluding provenance_sha256 for digest verification."""
        d = self.to_dict()
        d.pop("provenance_sha256", None)
        return d


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating an ExperimentRecord against reproducibility & security rules."""

    valid: bool
    thermal_validity: str  # "NOMINAL", "DEGRADED", or "NOT_APPLICABLE_CPU"
    computed_provenance_sha256: str
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SecretFinding:
    """Potential credential or API key detected in notebook code or launch scripts."""

    rule_name: str
    line_number: int
    redacted_match: str


def build_experiment_record(
    *,
    experiment_id: str,
    created_utc: str,
    organisation: str,
    owner: str,
    lab_tier: str,
    execution_status: str,
    runtime: RuntimePin,
    model: ModelPin,
    workload: WorkloadPin,
    hardware: ThermalClockState,
    schema_version: str = "1.0.0",
) -> ExperimentRecord:
    """Construct an ExperimentRecord with a deterministic SHA-256 provenance digest."""
    draft = ExperimentRecord(
        schema_version=schema_version,
        experiment_id=experiment_id,
        created_utc=created_utc,
        organisation=organisation,
        owner=owner,
        lab_tier=lab_tier,
        execution_status=execution_status,
        runtime=runtime,
        model=model,
        workload=workload,
        hardware=hardware,
        provenance_sha256="",
    )
    digest = sha256_hex(canonical_json_bytes(draft.payload_without_provenance()))
    return ExperimentRecord(
        schema_version=draft.schema_version,
        experiment_id=draft.experiment_id,
        created_utc=draft.created_utc,
        organisation=draft.organisation,
        owner=draft.owner,
        lab_tier=draft.lab_tier,
        execution_status=draft.execution_status,
        runtime=draft.runtime,
        model=draft.model,
        workload=draft.workload,
        hardware=draft.hardware,
        provenance_sha256=digest,
    )


def validate_experiment_record(record: ExperimentRecord) -> ValidationReport:
    """Validate pinning completeness, digest integrity, data policy, and thermal state."""
    errors: list[str] = []
    warnings: list[str] = []

    if not record.experiment_id.strip():
        errors.append("MISSING_EXPERIMENT_ID: experiment_id must be non-empty.")

    if record.lab_tier not in ALLOWED_LAB_TIERS:
        errors.append(f"INVALID_LAB_TIER: '{record.lab_tier}' is not an allowed tier.")

    if record.execution_status not in ALLOWED_EXECUTION_STATUSES:
        errors.append(
            f"INVALID_EXECUTION_STATUS: '{record.execution_status}' is not recognised."
        )

    # 1. Container & runtime pinning
    if ":latest" in record.runtime.container_image:
        errors.append(
            "MUTABLE_CONTAINER_TAG: container_image must not reference ':latest'."
        )
    if not CONTAINER_DIGEST_RE.match(record.runtime.container_digest):
        errors.append(
            "UNPINNED_CONTAINER_DIGEST: container_digest must match 'sha256:<64 hex>'."
        )
    if not record.runtime.engine_version.strip():
        errors.append("MISSING_ENGINE_VERSION: engine_version must be explicitly pinned.")

    # 2. Model revision & artefact hashes
    if not HEX40_RE.match(record.model.revision_sha):
        errors.append(
            "UNPINNED_MODEL_REVISION: revision_sha must be a 40-char lowercase git SHA "
            "(never 'main' or a branch tag)."
        )
    for label, digest in (
        ("weights_sha256", record.model.weights_sha256),
        ("tokenizer_sha256", record.model.tokenizer_sha256),
        ("chat_template_sha256", record.model.chat_template_sha256),
    ):
        if not HEX64_RE.match(digest):
            errors.append(f"INVALID_{label.upper()}: must be a 64-char hex SHA-256.")

    # 3. Workload pinning
    if not HEX64_RE.match(record.workload.prompt_set_sha256):
        errors.append("INVALID_PROMPT_SET_SHA256: must be a 64-char hex SHA-256.")
    if record.workload.prompt_count <= 0:
        errors.append("INVALID_PROMPT_COUNT: prompt_count must be positive.")
    if record.workload.max_model_len <= 0 or record.workload.max_tokens <= 0:
        errors.append("INVALID_TOKEN_LIMITS: max_model_len and max_tokens must be positive.")
    if record.workload.max_tokens >= record.workload.max_model_len:
        errors.append(
            "TOKEN_LIMIT_CONFLICT: max_tokens must be strictly less than max_model_len."
        )
    if record.workload.data_classification not in ALLOWED_DATA_CLASSIFICATIONS:
        errors.append(
            f"INVALID_DATA_CLASSIFICATION: '{record.workload.data_classification}'."
        )

    # 4. Data-governance & residency gate (Aldermoor / Saffron rule)
    if record.workload.data_classification == "client_restricted":
        if record.lab_tier in {"free_notebook", "spot_per_second", "on_demand_per_second"}:
            errors.append(
                "DATA_RESIDENCY_VIOLATION: client_restricted data is strictly prohibited "
                f"on lab_tier='{record.lab_tier}'."
            )
    if record.workload.data_classification == "internal_non_client":
        if record.lab_tier == "free_notebook":
            errors.append(
                "EPHEMERAL_NOTEBOOK_EXPOSURE: internal_non_client data must not be "
                "uploaded to free hosted notebooks; use public or synthetic data only."
            )

    # 5. Hardware & thermal validity
    if record.lab_tier == "local_cpu_t0":
        thermal_validity = "NOT_APPLICABLE_CPU"
    else:
        if record.hardware.vram_gib <= 0:
            errors.append("INVALID_VRAM_GIB: GPU VRAM must be positive.")
        if not record.hardware.driver_version.strip() or not record.hardware.cuda_version.strip():
            errors.append(
                "MISSING_CUDA_DRIVER_PIN: driver_version and cuda_version must be recorded."
            )
        if record.hardware.throttled or record.hardware.temp_celsius >= 83.0:
            thermal_validity = "DEGRADED"
            warnings.append(
                "THERMAL_OR_POWER_THROTTLE: GPU reported throttling or temperature "
                f"{record.hardware.temp_celsius:.1f} C >= 83.0 C; latency figures are "
                "not valid as steady-state baselines."
            )
        else:
            thermal_validity = "NOMINAL"

    # 6. Provenance SHA-256 verification
    computed = sha256_hex(canonical_json_bytes(record.payload_without_provenance()))
    if record.provenance_sha256 != computed:
        errors.append(
            "PROVENANCE_DIGEST_MISMATCH: record contents do not match provenance_sha256."
        )

    # 7. Flag hygiene check for secrets embedded in vLLM flags
    joined_flags = " ".join(record.runtime.vllm_flags)
    flag_secrets = scan_text_for_secrets(joined_flags)
    if flag_secrets:
        errors.append(
            "SECRET_IN_RUNTIME_FLAGS: credential-like token detected in vllm_flags; "
            "never persist secrets in experiment_record.json."
        )

    return ValidationReport(
        valid=(len(errors) == 0),
        thermal_validity=thermal_validity,
        computed_provenance_sha256=computed,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def scan_text_for_secrets(text: str) -> list[SecretFinding]:
    """Scan notebook cells, shell scripts, or CLI flags for hardcoded credentials."""
    findings: list[SecretFinding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule_name, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(line):
                token = match.group(0)
                if len(token) > 10:
                    redacted = f"{token[:6]}...{token[-4:]}"
                else:
                    redacted = "***"
                findings.append(
                    SecretFinding(
                        rule_name=rule_name,
                        line_number=line_no,
                        redacted_match=redacted,
                    )
                )
    return findings
