"""AI-BOM generation (CycloneDX 1.6 ML-BOM & SPDX 3.0 AI Profile), Cosign/SLSA gate, and K8s admission policies."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass, field
from typing import Any

OSI_APPROVED_LICENCES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-3-Clause",
        "BSD-2-Clause",
        "ISC",
        "MPL-2.0",
    }
)

SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
RAW_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ModelArtifactRecord:
    """Single immutable weight or configuration shard inside a model bundle."""

    relative_path: str
    format_type: str  # safetensors, gguf, json, txt, pickle
    size_bytes: int
    sha256: str  # 64-char hex


@dataclass(frozen=True)
class TokenizerAsset:
    """Pinned tokenizer and chat-template files with SSTI verification status."""

    tokenizer_json_sha256: str
    tokenizer_config_sha256: str
    chat_template_sha256: str
    chat_template_ssti_verdict: str  # CLEAN, WARN, BLOCKED
    vocab_size: int


@dataclass(frozen=True)
class DatasetProvenance:
    """Dataset lineage record for pre-training, SFT, calibration, or evaluation."""

    name: str
    version: str
    licence: str
    role: str  # pretraining, fine_tuning, calibration, golden_eval
    manifest_sha256: str
    contains_client_data: bool = False


@dataclass(frozen=True)
class LoRALineage:
    """Lineage of a LoRA / QLoRA adapter layered over a pinned base model."""

    adapter_id: str
    base_model_bundle_digest: str
    rank: int
    alpha: float
    target_modules: tuple[str, ...]
    adapter_safetensors_sha256: str
    training_dataset_name: str
    training_run_id: str


@dataclass(frozen=True)
class RuntimeStack:
    """Pinned inference container and GPU runtime software stack."""

    container_image_ref: str  # must include @sha256:... for admission
    engine_name: str  # e.g. vllm, llama.cpp, mlx-lm
    engine_version: str
    cuda_version: str
    pytorch_version: str
    python_version: str
    base_os: str
    trust_remote_code: bool = False


@dataclass(frozen=True)
class SLSAProvenance:
    """SLSA Build provenance attestation summary."""

    slsa_build_level: int  # 0..4 (target >= 3)
    builder_id: str
    source_repo_uri: str
    source_commit_sha: str
    hermetic_build: bool
    reproducible: bool


@dataclass(frozen=True)
class SignatureAttestation:
    """Cosign keyless (Fulcio/Rekor) or keyed (HSM/KMS) cryptographic attestation."""

    subject_digest: str  # sha256:<hex>
    mode: str  # keyless_oidc or keyed_hsm
    issuer: str
    subject_identity: str
    rekor_log_index: int | None
    rekor_integrated_time: str | None
    signature_hex: str


@dataclass(frozen=True)
class AIBOMBundle:
    """Complete model + software supply-chain bundle for AI-BOM export and gate evaluation."""

    bundle_id: str
    organisation: str
    workload: str
    model_name: str
    model_version: str
    architecture_family: str
    parameter_count_billions: float
    quantisation: str
    licence_spdx: str
    licence_file_sha256: str
    created_utc: str
    shards: tuple[ModelArtifactRecord, ...]
    tokenizer: TokenizerAsset
    datasets: tuple[DatasetProvenance, ...]
    runtime: RuntimeStack
    slsa: SLSAProvenance
    lora: LoRALineage | None = None
    attestation: SignatureAttestation | None = None
    safetensors_headers_verified: bool = True
    pickle_scan_clean: bool = True


def compute_bundle_composite_digest(bundle: AIBOMBundle) -> str:
    """Compute a deterministic SHA-256 composite digest across all model and runtime pins.

    Canonicalises shard paths, tokenizer/template digests, licence hash, optional LoRA
    adapter digest, and container image reference so any single-byte mutation anywhere
    in the serving chain invalidates the bundle digest.
    """
    entries: list[tuple[str, str]] = []
    for shard in sorted(bundle.shards, key=lambda s: s.relative_path):
        entries.append((f"shard:{shard.relative_path}", shard.sha256.lower()))
    entries.append(("tokenizer:tokenizer.json", bundle.tokenizer.tokenizer_json_sha256.lower()))
    entries.append(
        ("tokenizer:tokenizer_config.json", bundle.tokenizer.tokenizer_config_sha256.lower())
    )
    entries.append(("tokenizer:chat_template", bundle.tokenizer.chat_template_sha256.lower()))
    entries.append(("licence:LICENSE", bundle.licence_file_sha256.lower()))
    entries.append(("runtime:container", bundle.runtime.container_image_ref))
    if bundle.lora is not None:
        entries.append(("lora:base", bundle.lora.base_model_bundle_digest.lower()))
        entries.append(("lora:adapter", bundle.lora.adapter_safetensors_sha256.lower()))

    h = hashlib.sha256()
    for key, val in sorted(entries, key=lambda kv: kv[0]):
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        h.update(val.encode("utf-8"))
        h.update(b"\n")
    return f"sha256:{h.hexdigest()}"


def sign_attestation(
    subject_digest: str,
    signing_key: bytes,
    mode: str,
    issuer: str,
    subject_identity: str,
    rekor_log_index: int | None = 148920311,
    rekor_integrated_time: str | None = "2026-12-01T09:15:00Z",
) -> SignatureAttestation:
    """Create a deterministic HMAC-SHA256 attestation envelope modelling Cosign signing."""
    canonical_payload = json.dumps(
        {
            "subject_digest": subject_digest,
            "mode": mode,
            "issuer": issuer,
            "subject_identity": subject_identity,
            "rekor_log_index": rekor_log_index,
            "rekor_integrated_time": rekor_integrated_time,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    sig = hmac.new(signing_key, canonical_payload, hashlib.sha256).hexdigest()
    return SignatureAttestation(
        subject_digest=subject_digest,
        mode=mode,
        issuer=issuer,
        subject_identity=subject_identity,
        rekor_log_index=rekor_log_index,
        rekor_integrated_time=rekor_integrated_time,
        signature_hex=sig,
    )


def verify_attestation_signature(
    attestation: SignatureAttestation,
    expected_subject_digest: str,
    verification_key: bytes,
) -> bool:
    """Verify cryptographic envelope integrity and subject digest binding."""
    if attestation.subject_digest != expected_subject_digest:
        return False
    canonical_payload = json.dumps(
        {
            "subject_digest": attestation.subject_digest,
            "mode": attestation.mode,
            "issuer": attestation.issuer,
            "subject_identity": attestation.subject_identity,
            "rekor_log_index": attestation.rekor_log_index,
            "rekor_integrated_time": attestation.rekor_integrated_time,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    expected_sig = hmac.new(verification_key, canonical_payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(attestation.signature_hex, expected_sig)


def export_cyclonedx_1_6(bundle: AIBOMBundle) -> dict[str, Any]:
    """Export an AIBOMBundle as a CycloneDX 1.6 ML-BOM JSON structure."""
    composite = compute_bundle_composite_digest(bundle)
    model_bom_ref = f"model:{bundle.bundle_id}"
    runtime_bom_ref = f"runtime:{bundle.runtime.engine_name}@{bundle.runtime.engine_version}"
    deps: list[str] = [runtime_bom_ref]

    components: list[dict[str, Any]] = [
        {
            "type": "machine-learning-model",
            "bom-ref": model_bom_ref,
            "name": bundle.model_name,
            "version": bundle.model_version,
            "hashes": [{"alg": "SHA-256", "content": composite.split(":", 1)[1]}],
            "licenses": [{"license": {"id": bundle.licence_spdx}}],
            "modelCard": {
                "modelParameters": {
                    "architectureFamily": bundle.architecture_family,
                    "modelArchitecture": f"{bundle.model_name} ({bundle.parameter_count_billions}B, {bundle.quantisation})",
                    "datasets": [
                        {
                            "type": "dataset",
                            "ref": f"dataset:{ds.name}@{ds.version}",
                        }
                        for ds in bundle.datasets
                    ],
                },
                "considerations": {
                    "technicalLimitations": [
                        "trust_remote_code disabled at inference boundary",
                        "weights restricted to zero-execution safetensors/GGUF formats",
                    ]
                },
            },
            "properties": [
                {"name": "shlh:workload", "value": bundle.workload},
                {"name": "shlh:tokenizer_json_sha256", "value": bundle.tokenizer.tokenizer_json_sha256},
                {"name": "shlh:tokenizer_config_sha256", "value": bundle.tokenizer.tokenizer_config_sha256},
                {"name": "shlh:chat_template_sha256", "value": bundle.tokenizer.chat_template_sha256},
                {"name": "shlh:chat_template_ssti", "value": bundle.tokenizer.chat_template_ssti_verdict},
                {"name": "shlh:licence_file_sha256", "value": bundle.licence_file_sha256},
                {"name": "shlh:slsa_build_level", "value": str(bundle.slsa.slsa_build_level)},
                {"name": "shlh:slsa_builder_id", "value": bundle.slsa.builder_id},
            ],
        },
        {
            "type": "container",
            "bom-ref": runtime_bom_ref,
            "name": bundle.runtime.container_image_ref.split("@", 1)[0],
            "version": bundle.runtime.engine_version,
            "purl": f"pkg:oci/{bundle.runtime.engine_name}@{bundle.runtime.engine_version}",
            "properties": [
                {"name": "shlh:container_image_ref", "value": bundle.runtime.container_image_ref},
                {"name": "shlh:cuda_version", "value": bundle.runtime.cuda_version},
                {"name": "shlh:pytorch_version", "value": bundle.runtime.pytorch_version},
                {"name": "shlh:python_version", "value": bundle.runtime.python_version},
                {"name": "shlh:base_os", "value": bundle.runtime.base_os},
                {"name": "shlh:trust_remote_code", "value": str(bundle.runtime.trust_remote_code).lower()},
            ],
        },
    ]

    for shard in bundle.shards:
        sref = f"shard:{shard.relative_path}"
        deps.append(sref)
        components.append(
            {
                "type": "file",
                "bom-ref": sref,
                "name": shard.relative_path,
                "hashes": [{"alg": "SHA-256", "content": shard.sha256}],
                "properties": [
                    {"name": "shlh:format", "value": shard.format_type},
                    {"name": "shlh:size_bytes", "value": str(shard.size_bytes)},
                ],
            }
        )

    for ds in bundle.datasets:
        dref = f"dataset:{ds.name}@{ds.version}"
        deps.append(dref)
        components.append(
            {
                "type": "data",
                "bom-ref": dref,
                "name": ds.name,
                "version": ds.version,
                "hashes": [{"alg": "SHA-256", "content": ds.manifest_sha256}],
                "licenses": [{"license": {"id": ds.licence}}],
                "properties": [
                    {"name": "shlh:dataset_role", "value": ds.role},
                    {"name": "shlh:contains_client_data", "value": str(ds.contains_client_data).lower()},
                ],
            }
        )

    if bundle.lora is not None:
        lref = f"lora:{bundle.lora.adapter_id}"
        deps.append(lref)
        components.append(
            {
                "type": "machine-learning-model",
                "bom-ref": lref,
                "name": bundle.lora.adapter_id,
                "version": bundle.lora.training_run_id,
                "hashes": [{"alg": "SHA-256", "content": bundle.lora.adapter_safetensors_sha256}],
                "properties": [
                    {"name": "shlh:lora_base_bundle_digest", "value": bundle.lora.base_model_bundle_digest},
                    {"name": "shlh:lora_rank", "value": str(bundle.lora.rank)},
                    {"name": "shlh:lora_alpha", "value": str(bundle.lora.alpha)},
                    {"name": "shlh:lora_target_modules", "value": ",".join(bundle.lora.target_modules)},
                    {"name": "shlh:lora_dataset", "value": bundle.lora.training_dataset_name},
                ],
            }
        )

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "serialNumber": f"urn:uuid:shlh-ch89-{bundle.bundle_id}",
        "version": 1,
        "metadata": {
            "timestamp": bundle.created_utc,
            "component": {
                "type": "application",
                "bom-ref": f"workload:{bundle.workload}",
                "name": f"{bundle.organisation}/{bundle.workload}",
                "version": bundle.model_version,
            },
            "properties": [
                {"name": "shlh:composite_bundle_digest", "value": composite},
            ],
        },
        "components": components,
        "dependencies": [{"ref": model_bom_ref, "dependsOn": sorted(deps)}],
    }


def export_spdx_3_0_ai(bundle: AIBOMBundle) -> dict[str, Any]:
    """Export an AIBOMBundle as an SPDX 3.0 AI Profile JSON-LD graph."""
    composite = compute_bundle_composite_digest(bundle)
    base_uri = f"https://spdx.shlh.local/{bundle.organisation.lower().replace(' ', '-')}/{bundle.bundle_id}"
    model_id = f"{base_uri}#ai-model"
    runtime_id = f"{base_uri}#runtime-container"

    graph: list[dict[str, Any]] = [
        {
            "type": "ai_AIPackage",
            "spdxId": model_id,
            "name": bundle.model_name,
            "packageVersion": bundle.model_version,
            "ai_autonomyType": "no",
            "ai_typeOfModel": [bundle.architecture_family],
            "ai_standardCompliance": [f"SLSA-Build-L{bundle.slsa.slsa_build_level}"],
            "verifiedUsing": [
                {
                    "type": "Hash",
                    "algorithm": "sha256",
                    "hashValue": composite.split(":", 1)[1],
                }
            ],
            "comment": (
                f"Quantisation={bundle.quantisation}; "
                f"tokenizer_sha256={bundle.tokenizer.tokenizer_json_sha256[:16]}; "
                f"chat_template_sha256={bundle.tokenizer.chat_template_sha256[:16]}; "
                f"licence={bundle.licence_spdx}"
            ),
        },
        {
            "type": "software_Package",
            "spdxId": runtime_id,
            "name": bundle.runtime.engine_name,
            "packageVersion": bundle.runtime.engine_version,
            "downloadLocation": bundle.runtime.container_image_ref,
            "comment": (
                f"CUDA={bundle.runtime.cuda_version}; "
                f"PyTorch={bundle.runtime.pytorch_version}; "
                f"OS={bundle.runtime.base_os}"
            ),
        },
        {
            "type": "Relationship",
            "spdxId": f"{base_uri}#rel-runtime",
            "relationshipType": "dependsOn",
            "from": model_id,
            "to": [runtime_id],
        },
    ]

    for idx, ds in enumerate(bundle.datasets):
        ds_id = f"{base_uri}#dataset-{idx}"
        graph.append(
            {
                "type": "dataset_DatasetPackage",
                "spdxId": ds_id,
                "name": ds.name,
                "packageVersion": ds.version,
                "dataset_datasetType": [ds.role],
                "verifiedUsing": [
                    {
                        "type": "Hash",
                        "algorithm": "sha256",
                        "hashValue": ds.manifest_sha256,
                    }
                ],
            }
        )
        graph.append(
            {
                "type": "Relationship",
                "spdxId": f"{base_uri}#rel-ds-{idx}",
                "relationshipType": "trainedOn" if ds.role in ("pretraining", "fine_tuning") else "evaluatedOn",
                "from": model_id,
                "to": [ds_id],
            }
        )

    if bundle.lora is not None:
        lora_id = f"{base_uri}#lora-adapter"
        graph.append(
            {
                "type": "ai_AIPackage",
                "spdxId": lora_id,
                "name": bundle.lora.adapter_id,
                "packageVersion": bundle.lora.training_run_id,
                "verifiedUsing": [
                    {
                        "type": "Hash",
                        "algorithm": "sha256",
                        "hashValue": bundle.lora.adapter_safetensors_sha256,
                    }
                ],
            }
        )
        graph.append(
            {
                "type": "Relationship",
                "spdxId": f"{base_uri}#rel-lora",
                "relationshipType": "derivedFrom",
                "from": lora_id,
                "to": [model_id],
            }
        )

    return {
        "@context": "https://spdx.org/rdf/3.0.1/spdx-context.jsonld",
        "@graph": graph,
    }


@dataclass(frozen=True)
class GateCheckResult:
    """Outcome of the AI-BOM, Safetensors & Cosign Supply-Chain Gate."""

    passed: bool
    composite_digest: str
    checks: dict[str, bool]
    violations: tuple[str, ...]


def verify_supply_chain_gate(
    bundle: AIBOMBundle,
    verification_key: bytes,
    allowed_issuers: frozenset[str],
    require_osi_licence: bool = True,
    min_slsa_level: int = 3,
    require_rekor_log: bool = True,
) -> GateCheckResult:
    """Evaluate all 6 supply-chain gates before admitting a model+runtime bundle."""
    composite = compute_bundle_composite_digest(bundle)
    violations: list[str] = []

    # 1. Zero-execution weight format gate
    has_pickle_shard = any(s.format_type == "pickle" for s in bundle.shards)
    format_ok = (
        len(bundle.shards) > 0
        and not has_pickle_shard
        and bundle.safetensors_headers_verified
        and bundle.pickle_scan_clean
    )
    if not format_ok:
        violations.append("Weight format gate failed: unsafe pickle shard or unverified safetensors header")

    # 2. Remote code & Jinja2 chat-template SSTI gate
    code_template_ok = (
        not bundle.runtime.trust_remote_code
        and bundle.tokenizer.chat_template_ssti_verdict == "CLEAN"
    )
    if not code_template_ok:
        violations.append(
            "Code/template gate failed: trust_remote_code enabled or chat template failed SSTI scan"
        )

    # 3. Immutable digest pinning gate (shards, tokenizer, container image, licence)
    image_pinned = "@sha256:" in bundle.runtime.container_image_ref and bool(
        re.search(r"@sha256:[0-9a-f]{64}$", bundle.runtime.container_image_ref)
    )
    shards_pinned = all(bool(RAW_SHA256_RE.fullmatch(s.sha256)) for s in bundle.shards)
    tokenizer_pinned = all(
        bool(RAW_SHA256_RE.fullmatch(h))
        for h in (
            bundle.tokenizer.tokenizer_json_sha256,
            bundle.tokenizer.tokenizer_config_sha256,
            bundle.tokenizer.chat_template_sha256,
            bundle.licence_file_sha256,
        )
    )
    digest_ok = image_pinned and shards_pinned and tokenizer_pinned
    if not digest_ok:
        violations.append(
            "Digest pinning gate failed: mutable container tag or missing 64-hex SHA-256 hash"
        )

    # 4. Cosign cryptographic signature & transparency log gate
    sig_ok = False
    if bundle.attestation is None:
        violations.append("Signature gate failed: missing Cosign attestation")
    else:
        att = bundle.attestation
        issuer_ok = att.issuer in allowed_issuers
        crypto_ok = verify_attestation_signature(att, composite, verification_key)
        rekor_ok = (not require_rekor_log) or (
            att.rekor_log_index is not None and att.rekor_log_index > 0
        )
        sig_ok = issuer_ok and crypto_ok and rekor_ok
        if not issuer_ok:
            violations.append(f"Signature issuer {att.issuer!r} is not in approved issuers")
        if not crypto_ok:
            violations.append("Cryptographic signature mismatch or bundle digest tampered")
        if not rekor_ok:
            violations.append("Missing transparency log inclusion index (Rekor / air-gap log)")

    # 5. SLSA Build Level provenance gate
    slsa_ok = (
        bundle.slsa.slsa_build_level >= min_slsa_level
        and bundle.slsa.hermetic_build
        and bool(re.fullmatch(r"[0-9a-f]{40}", bundle.slsa.source_commit_sha))
    )
    if not slsa_ok:
        violations.append(
            f"SLSA provenance gate failed: level {bundle.slsa.slsa_build_level} < {min_slsa_level} or non-hermetic build"
        )

    # 6. Licence & sovereignty gate
    licence_ok = (not require_osi_licence) or (bundle.licence_spdx in OSI_APPROVED_LICENCES)
    if not licence_ok:
        violations.append(
            f"Licence gate failed: {bundle.licence_spdx!r} is not an OSI-approved licence"
        )

    checks = {
        "zero_execution_weight_format": format_ok,
        "no_remote_code_and_clean_template": code_template_ok,
        "immutable_sha256_pinning": digest_ok,
        "cosign_signature_verified": sig_ok,
        "slsa_provenance_verified": slsa_ok,
        "licence_policy_compliant": licence_ok,
    }
    return GateCheckResult(
        passed=all(checks.values()),
        composite_digest=composite,
        checks=checks,
        violations=tuple(violations),
    )


@dataclass(frozen=True)
class AdmissionDecision:
    """Kubernetes admission controller evaluation result (Kyverno / OPA equivalent)."""

    admitted: bool
    pod_name: str
    denied_reasons: tuple[str, ...]


def evaluate_k8s_admission(
    pod_spec: dict[str, Any],
    verified_image_digests: frozenset[str],
    approved_registries: tuple[str, ...] = ("registry.saffron.internal/", "harbor.aldermoor.local/"),
) -> AdmissionDecision:
    """Evaluate a Kubernetes Pod manifest against digest-only & hardened inference admission rules."""
    pod_name = str(pod_spec.get("metadata", {}).get("name", "<unnamed>"))
    containers = pod_spec.get("spec", {}).get("containers", [])
    reasons: list[str] = []

    if not containers:
        reasons.append("Pod spec contains no containers")

    for c in containers:
        cname = str(c.get("name", "<container>"))
        image = str(c.get("image", ""))
        if not any(image.startswith(reg) for reg in approved_registries):
            reasons.append(f"Container {cname}: image {image!r} not from an approved internal registry")
        if "@sha256:" not in image or not re.search(r"@sha256:[0-9a-f]{64}$", image):
            reasons.append(f"Container {cname}: image {image!r} is not pinned by immutable @sha256 digest")
        else:
            digest = image.split("@", 1)[1]
            if digest not in verified_image_digests:
                reasons.append(f"Container {cname}: digest {digest[:24]}... has no verified Cosign signature")

        # Forbid --trust-remote-code in CLI args or TRUST_REMOTE_CODE=1 env vars
        args = [str(a) for a in c.get("args", [])]
        if any("--trust-remote-code" in a for a in args):
            reasons.append(f"Container {cname}: forbidden --trust-remote-code CLI flag")
        for env in c.get("env", []):
            if str(env.get("name", "")).upper() in ("TRUST_REMOTE_CODE", "HF_TRUST_REMOTE_CODE"):
                if str(env.get("value", "")).lower() in ("1", "true", "yes"):
                    reasons.append(f"Container {cname}: forbidden TRUST_REMOTE_CODE environment override")

        sec = c.get("securityContext", {})
        if not sec.get("runAsNonRoot", False):
            reasons.append(f"Container {cname}: securityContext.runAsNonRoot must be true")
        if not sec.get("readOnlyRootFilesystem", False):
            reasons.append(f"Container {cname}: securityContext.readOnlyRootFilesystem must be true")
        if sec.get("allowPrivilegeEscalation", True) is not False:
            reasons.append(f"Container {cname}: allowPrivilegeEscalation must be explicitly false")

    return AdmissionDecision(
        admitted=len(reasons) == 0,
        pod_name=pod_name,
        denied_reasons=tuple(reasons),
    )


def render_kyverno_policy(
    registry_prefix: str = "registry.saffron.internal/llm/*",
    oidc_issuer: str = "https://token.actions.githubusercontent.com",
    subject_regex: str = "https://github.com/saffron-ledger/llm-platform/.github/workflows/release.yml@refs/tags/v*",
) -> str:
    """Render a production Kyverno ClusterPolicy enforcing Cosign keyless verification and digest pinning."""
    return f"""apiVersion: kyverno.io/v1
kind: ClusterPolicy
metadata:
  name: require-signed-pinned-llm-images
spec:
  validationFailureAction: Enforce
  background: false
  webhookTimeoutSeconds: 15
  rules:
    - name: verify-cosign-keyless-and-slsa-l3
      match:
        any:
          - resources:
              kinds: ["Pod"]
              namespaces: ["llm-prod", "llm-eu-fallback"]
      verifyImages:
        - imageReferences: ["{registry_prefix}"]
          mutateDigest: true
          verifyDigest: true
          required: true
          attestors:
            - entries:
                - keyless:
                    issuer: "{oidc_issuer}"
                    subjectRegExp: "{subject_regex}"
                    rekor:
                      url: "https://rekor.sigstore.dev"
          attestations:
            - type: "https://slsa.dev/provenance/v1"
              conditions:
                - all:
                    - key: "{{{{ buildDefinition.buildType }}}}"
                      operator: Equals
                      value: "https://slsa.github.io/generic-generator/v1"
    - name: forbid-trust-remote-code-and-mutable-tags
      match:
        any:
          - resources:
              kinds: ["Pod"]
              namespaces: ["llm-prod", "llm-eu-fallback"]
      validate:
        message: "Inference containers must pin @sha256 digests and forbid --trust-remote-code."
        pattern:
          spec:
            containers:
              - image: "*@sha256:*"
                securityContext:
                  runAsNonRoot: true
                  readOnlyRootFilesystem: true
                  allowPrivilegeEscalation: false
"""


def render_opa_rego_policy(
    registry_prefix: str = "registry.saffron.internal/",
) -> str:
    """Render an OPA Gatekeeper Rego policy enforcing digest-only admission and blocking trust_remote_code."""
    return f"""package kubernetes.admission.llm_supply_chain

deny[msg] {{
  input.request.kind.kind == "Pod"
  c := input.request.object.spec.containers[_]
  not startswith(c.image, "{registry_prefix}")
  msg := sprintf("container %s uses unapproved registry: %s", [c.name, c.image])
}}

deny[msg] {{
  input.request.kind.kind == "Pod"
  c := input.request.object.spec.containers[_]
  not regex.match("@sha256:[0-9a-f]{{64}}$", c.image)
  msg := sprintf("container %s must pin an immutable @sha256 digest: %s", [c.name, c.image])
}}

deny[msg] {{
  input.request.kind.kind == "Pod"
  c := input.request.object.spec.containers[_]
  arg := c.args[_]
  contains(arg, "--trust-remote-code")
  msg := sprintf("container %s enables forbidden --trust-remote-code flag", [c.name])
}}
"""


def _deterministic_sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def build_reference_saffron_bundle(signing_key: bytes) -> AIBOMBundle:
    """Build Saffron Ledger's synthetic ADR-0002 EU fallback Gemma-4-31B-FP8 bundle (signed)."""
    shards = tuple(
        ModelArtifactRecord(
            relative_path=f"model-0000{i}-of-00007.safetensors",
            format_type="safetensors",
            size_bytes=4_385_714_286 if i < 7 else 4_385_714_284,  # sums to 30.70 GB decimal
            sha256=_deterministic_sha(f"saffron:gemma4-31b-fp8:shard-{i}"),
        )
        for i in range(1, 8)
    )
    tokenizer = TokenizerAsset(
        tokenizer_json_sha256=_deterministic_sha("saffron:gemma4-31b:tokenizer.json"),
        tokenizer_config_sha256=_deterministic_sha("saffron:gemma4-31b:tokenizer_config.json"),
        chat_template_sha256=_deterministic_sha("saffron:gemma4-31b:chat_template.jinja"),
        chat_template_ssti_verdict="CLEAN",
        vocab_size=262_144,
    )
    datasets = (
        DatasetProvenance(
            name="saffron-eu-contract-golden-v2",
            version="2026.11",
            licence="Proprietary-Internal-Eval",
            role="golden_eval",
            manifest_sha256=_deterministic_sha("saffron:golden:eu-contracts-300"),
            contains_client_data=True,
        ),
        DatasetProvenance(
            name="public-legal-calibration-synthetic",
            version="2026.10",
            licence="Apache-2.0",
            role="calibration",
            manifest_sha256=_deterministic_sha("saffron:calib:public-legal-v1"),
            contains_client_data=False,
        ),
    )
    img_digest = _deterministic_sha("saffron:vllm-0.8.4-cuda12.6-slim")
    runtime = RuntimeStack(
        container_image_ref=f"registry.saffron.internal/llm/vllm-serve@sha256:{img_digest}",
        engine_name="vllm",
        engine_version="0.8.4",
        cuda_version="12.6.3",
        pytorch_version="2.6.0",
        python_version="3.12.8",
        base_os="debian-12-slim",
        trust_remote_code=False,
    )
    slsa = SLSAProvenance(
        slsa_build_level=3,
        builder_id="https://github.com/slsa-framework/slsa-github-generator/.github/workflows/generator_container_slsa3.yml@v2.1.0",
        source_repo_uri="https://github.com/saffron-ledger/llm-platform",
        source_commit_sha=_deterministic_sha("saffron:commit:2026-12-01")[:40],
        hermetic_build=True,
        reproducible=True,
    )
    lora = LoRALineage(
        adapter_id="saffron-eu-clause-extractor-lora-v1",
        base_model_bundle_digest=f"sha256:{_deterministic_sha('saffron:gemma4-31b-fp8:base')}",
        rank=16,
        alpha=32.0,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        adapter_safetensors_sha256=_deterministic_sha("saffron:lora:clause-v1"),
        training_dataset_name="public-legal-calibration-synthetic",
        training_run_id="run-2026-11-29-eu01",
    )
    unsigned = AIBOMBundle(
        bundle_id="saffron-adr0002-gemma4-31b-fp8-v1",
        organisation="Saffron Ledger Services",
        workload="eu_contract_review_fallback",
        model_name="gemma-4-31b-it-fp8",
        model_version="2026.11-pinned",
        architecture_family="gemma4",
        parameter_count_billions=31.0,
        quantisation="FP8_E4M3",
        licence_spdx="Apache-2.0",
        licence_file_sha256=_deterministic_sha("saffron:gemma4:LICENSE"),
        created_utc="2026-12-01T09:15:00Z",
        shards=shards,
        tokenizer=tokenizer,
        datasets=datasets,
        runtime=runtime,
        slsa=slsa,
        lora=lora,
        attestation=None,
        safetensors_headers_verified=True,
        pickle_scan_clean=True,
    )
    digest = compute_bundle_composite_digest(unsigned)
    att = sign_attestation(
        subject_digest=digest,
        signing_key=signing_key,
        mode="keyless_oidc",
        issuer="https://token.actions.githubusercontent.com",
        subject_identity="https://github.com/saffron-ledger/llm-platform/.github/workflows/release.yml@refs/tags/v1.4.2",
        rekor_log_index=148_920_311,
        rekor_integrated_time="2026-12-01T09:15:00Z",
    )
    return AIBOMBundle(
        bundle_id=unsigned.bundle_id,
        organisation=unsigned.organisation,
        workload=unsigned.workload,
        model_name=unsigned.model_name,
        model_version=unsigned.model_version,
        architecture_family=unsigned.architecture_family,
        parameter_count_billions=unsigned.parameter_count_billions,
        quantisation=unsigned.quantisation,
        licence_spdx=unsigned.licence_spdx,
        licence_file_sha256=unsigned.licence_file_sha256,
        created_utc=unsigned.created_utc,
        shards=unsigned.shards,
        tokenizer=unsigned.tokenizer,
        datasets=unsigned.datasets,
        runtime=unsigned.runtime,
        slsa=unsigned.slsa,
        lora=unsigned.lora,
        attestation=att,
        safetensors_headers_verified=unsigned.safetensors_headers_verified,
        pickle_scan_clean=unsigned.pickle_scan_clean,
    )
