"""Private model registry engine: OCI v1.1 artefact manifests, immutable Model
Card contract validation, organisation admission gates, and provenance lineage.

Implements running-case registry policies for:
- Saffron Ledger Services (private OCI Harbor/ORAS registry, atomic pinning,
  single-or-dual signing, OSI gate on client-facing models)
- Aldermoor Health Data GmbH (air-gapped 2-of-2 dual-signed strict OSI-only
  admission gate with explicit hardware envelope & zero external hub URLs)
- Nilgiri Labs (lean single-signed atomic manifest + stop-token guard)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from shlh.registry.packaging import (
    AtomicModelBundle,
    BundleSigner,
    canonical_json_bytes,
    sha256_bytes,
)

OCI_MANIFEST_MEDIA_TYPE = "application/vnd.oci.image.manifest.v1+json"
SHLH_ARTIFACT_TYPE = "application/vnd.shlh.llm-bundle.v1+json"
SHLH_CONFIG_MEDIA_TYPE = "application/vnd.shlh.llm-bundle.config.v1+json"
SHLH_BASE_WEIGHTS_MEDIA_TYPE = "application/vnd.shlh.llm-weights.base.v1+safetensors"
SHLH_ADAPTER_MEDIA_TYPE = "application/vnd.shlh.llm-adapter.lora.v1+safetensors"
SHLH_MERGED_MEDIA_TYPE = "application/vnd.shlh.llm-weights.merged.v1+bin"
SHLH_TOKENIZER_MEDIA_TYPE = "application/vnd.shlh.llm-tokenizer-pack.v1+json"
SHLH_MODEL_CARD_MEDIA_TYPE = "application/vnd.shlh.llm-model-card.v1+json"


@dataclass(frozen=True)
class OCILayerDescriptor:
    """Single content-addressable OCI layer descriptor."""

    media_type: str
    digest: str
    size_bytes: int
    title: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mediaType": self.media_type,
            "digest": self.digest,
            "size": self.size_bytes,
            "annotations": {"org.opencontainers.image.title": self.title},
        }


@dataclass(frozen=True)
class OCIArtifactManifest:
    """OCI Image Specification v1.1 artefact manifest for an LLM bundle."""

    repository: str
    tag: str
    config_digest: str
    config_size: int
    layers: Tuple[OCILayerDescriptor, ...]
    annotations: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schemaVersion": 2,
            "mediaType": OCI_MANIFEST_MEDIA_TYPE,
            "artifactType": SHLH_ARTIFACT_TYPE,
            "config": {
                "mediaType": SHLH_CONFIG_MEDIA_TYPE,
                "digest": self.config_digest,
                "size": self.config_size,
            },
            "layers": [layer.to_dict() for layer in self.layers],
            "annotations": dict(sorted(self.annotations.items())),
        }

    def manifest_digest(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.to_dict()))

    def total_referenced_bytes(self) -> int:
        return self.config_size + sum(layer.size_bytes for layer in self.layers)


def build_oci_manifest(
    repository: str,
    tag: str,
    bundle: AtomicModelBundle,
    layer_sizes: Dict[str, int],
    model_card_digest: str,
    model_card_size: int = 4096,
) -> OCIArtifactManifest:
    """Construct an OCI v1.1 artefact manifest from an AtomicModelBundle."""
    if not tag or tag.lower() == "latest":
        raise ValueError(
            "Mutable tag ':latest' is forbidden in production OCI model registries; "
            "use an immutable semantic version or digest tag."
        )
    bundle_bytes = canonical_json_bytes(bundle.core_payload())
    bundle_digest = bundle.compute_digest()

    layers: List[OCILayerDescriptor] = []
    for shard_name, shard_digest in sorted(bundle.base_weights_digests.items()):
        size = layer_sizes.get(shard_name, 0)
        if size <= 0:
            raise ValueError(f"Missing positive byte size for shard {shard_name!r}")
        media = (
            SHLH_MERGED_MEDIA_TYPE
            if bundle.adaptation_kind == "merged_weights"
            else SHLH_BASE_WEIGHTS_MEDIA_TYPE
        )
        layers.append(
            OCILayerDescriptor(
                media_type=media,
                digest=shard_digest,
                size_bytes=size,
                title=shard_name,
            )
        )

    if bundle.adaptation_kind == "lora_adapter":
        adapter_digest = str(bundle.adaptation_payload.get("adapter_weights_digest", ""))
        adapter_size = int(layer_sizes.get("adapter_model.safetensors", 0))
        if not adapter_digest.startswith("sha256:") or adapter_size <= 0:
            raise ValueError(
                "LoRA adapter bundle must supply valid adapter_weights_digest and positive size"
            )
        layers.append(
            OCILayerDescriptor(
                media_type=SHLH_ADAPTER_MEDIA_TYPE,
                digest=adapter_digest,
                size_bytes=adapter_size,
                title="adapter_model.safetensors",
            )
        )

    # Atomic tokenizer + chat_template + generation_config pack layer
    tok_pack_digest = sha256_bytes(
        canonical_json_bytes(
            {
                "tokenizer_json": bundle.tokenizer_json_digest,
                "tokenizer_config": bundle.tokenizer_config_digest,
                "chat_template": bundle.chat_template_digest,
                "generation_config": bundle.generation_config_digest,
                "stop_tokens": bundle.stop_tokens,
            }
        )
    )
    layers.append(
        OCILayerDescriptor(
            media_type=SHLH_TOKENIZER_MEDIA_TYPE,
            digest=tok_pack_digest,
            size_bytes=layer_sizes.get("tokenizer_pack.json", 512_000),
            title="tokenizer_pack.json",
        )
    )
    layers.append(
        OCILayerDescriptor(
            media_type=SHLH_MODEL_CARD_MEDIA_TYPE,
            digest=model_card_digest,
            size_bytes=model_card_size,
            title="model_card.json",
        )
    )

    annotations = {
        "org.opencontainers.image.title": bundle.bundle_name,
        "org.opencontainers.image.version": bundle.semantic_version,
        "org.opencontainers.image.created": bundle.created_at_utc,
        "org.opencontainers.image.licenses": bundle.licence_spdx,
        "shlh.bundle.digest": bundle_digest,
        "shlh.adaptation.kind": bundle.adaptation_kind,
        "shlh.generation.profile": bundle.generation_profile_fingerprint,
    }
    return OCIArtifactManifest(
        repository=repository,
        tag=tag,
        config_digest=bundle_digest,
        config_size=len(bundle_bytes),
        layers=tuple(layers),
        annotations=annotations,
    )


def registry_dedup_accounting(manifests: Sequence[OCIArtifactManifest]) -> Dict[str, float]:
    """Compute exact content-addressable deduplication across a list of OCI manifests."""
    gross_bytes = 0
    unique_blobs: Dict[str, int] = {}
    for m in manifests:
        gross_bytes += m.total_referenced_bytes()
        unique_blobs[m.config_digest] = m.config_size
        for layer in m.layers:
            unique_blobs[layer.digest] = layer.size_bytes
    unique_bytes = sum(unique_blobs.values())
    saved_bytes = gross_bytes - unique_bytes
    return {
        "manifest_count": float(len(manifests)),
        "unique_blob_count": float(len(unique_blobs)),
        "gross_bytes": float(gross_bytes),
        "unique_bytes": float(unique_bytes),
        "saved_bytes": float(saved_bytes),
        "dedup_ratio": (gross_bytes / unique_bytes) if unique_bytes > 0 else 1.0,
        "storage_saved_pct": (100.0 * saved_bytes / gross_bytes) if gross_bytes > 0 else 0.0,
    }


@dataclass(frozen=True)
class HardwareEnvelope:
    """Aldermoor Chapter 8 rule: every 'fits' claim states hardware, context & concurrency."""

    target_hardware: str
    max_context_tokens: int
    validated_concurrency: int
    vram_or_ram_gib: float


@dataclass(frozen=True)
class ModelCardContract:
    """Immutable Model Card contract attached to every promoted registry bundle."""

    model_id: str
    semantic_version: str
    bundle_digest: str
    intended_use: str
    prohibited_uses: Tuple[str, ...]
    client_facing: bool
    licence_spdx: str
    osi_approved: bool
    parent_bundle_digests: Tuple[str, ...]
    adaptation_or_merge_summary: str
    tokenizer_chat_template_digest: str
    hardware_envelope: HardwareEnvelope
    golden_set_id: str
    evaluation_metrics: Dict[str, float]
    known_limitations: Tuple[str, ...]
    owner_email: str
    review_cadence_days: int

    def digest(self) -> str:
        payload = {
            "model_id": self.model_id,
            "semantic_version": self.semantic_version,
            "bundle_digest": self.bundle_digest,
            "intended_use": self.intended_use,
            "prohibited_uses": list(self.prohibited_uses),
            "client_facing": self.client_facing,
            "licence_spdx": self.licence_spdx,
            "osi_approved": self.osi_approved,
            "parent_bundle_digests": list(self.parent_bundle_digests),
            "adaptation_or_merge_summary": self.adaptation_or_merge_summary,
            "tokenizer_chat_template_digest": self.tokenizer_chat_template_digest,
            "hardware_envelope": {
                "target_hardware": self.hardware_envelope.target_hardware,
                "max_context_tokens": self.hardware_envelope.max_context_tokens,
                "validated_concurrency": self.hardware_envelope.validated_concurrency,
                "vram_or_ram_gib": self.hardware_envelope.vram_or_ram_gib,
            },
            "golden_set_id": self.golden_set_id,
            "evaluation_metrics": dict(sorted(self.evaluation_metrics.items())),
            "known_limitations": list(self.known_limitations),
            "owner_email": self.owner_email,
            "review_cadence_days": self.review_cadence_days,
        }
        return sha256_bytes(canonical_json_bytes(payload))


def validate_model_card(
    card: ModelCardContract, bundle: AtomicModelBundle
) -> Tuple[bool, List[str]]:
    """Validate completeness and cross-field consistency between Model Card and bundle."""
    errors: List[str] = []
    if not card.model_id.strip():
        errors.append("CARD_MISSING_MODEL_ID")
    if card.bundle_digest != bundle.compute_digest():
        errors.append("CARD_BUNDLE_DIGEST_MISMATCH")
    if card.tokenizer_chat_template_digest != bundle.chat_template_digest:
        errors.append("CARD_CHAT_TEMPLATE_MISMATCH")
    if card.licence_spdx != bundle.licence_spdx or card.osi_approved != bundle.osi_approved:
        errors.append("CARD_LICENCE_MISMATCH")
    if not card.intended_use.strip():
        errors.append("CARD_MISSING_INTENDED_USE")
    if not card.prohibited_uses:
        errors.append("CARD_MISSING_PROHIBITED_USES")
    if not card.known_limitations:
        errors.append("CARD_MISSING_KNOWN_LIMITATIONS")
    if not card.golden_set_id.strip() or not card.evaluation_metrics:
        errors.append("CARD_MISSING_EVALUATION_EVIDENCE")
    if (
        card.hardware_envelope.max_context_tokens <= 0
        or card.hardware_envelope.validated_concurrency <= 0
        or card.hardware_envelope.vram_or_ram_gib <= 0.0
    ):
        errors.append("CARD_INVALID_HARDWARE_ENVELOPE")
    if card.review_cadence_days <= 0 or card.review_cadence_days > 365:
        errors.append("CARD_INVALID_REVIEW_CADENCE")
    return (len(errors) == 0), errors


@dataclass(frozen=True)
class OrgRegistryPolicy:
    """Declarative admission policy for an organisation's private model registry."""

    org_name: str
    min_signatures: int
    required_roles: Tuple[str, ...]
    require_osi_always: bool
    require_osi_for_client_facing: bool
    require_offline_only: bool
    require_model_card: bool
    min_golden_accuracy: float = 0.0
    min_json_contract_rate: float = 0.0


SAFFRON_OCI_POLICY = OrgRegistryPolicy(
    org_name="Saffron Ledger Services",
    min_signatures=1,
    required_roles=("engineering",),
    require_osi_always=False,
    require_osi_for_client_facing=True,
    require_offline_only=False,
    require_model_card=True,
    min_golden_accuracy=0.80,
    min_json_contract_rate=0.95,
)

ALDERMOOR_AIRGAP_POLICY = OrgRegistryPolicy(
    org_name="Aldermoor Health Data GmbH",
    min_signatures=2,
    required_roles=("engineering", "change_board"),
    require_osi_always=True,
    require_osi_for_client_facing=True,
    require_offline_only=True,
    require_model_card=True,
    min_golden_accuracy=0.82,
    min_json_contract_rate=0.0,
)

NILGIRI_LEAN_POLICY = OrgRegistryPolicy(
    org_name="Nilgiri Labs",
    min_signatures=1,
    required_roles=("engineering",),
    require_osi_always=False,
    require_osi_for_client_facing=True,
    require_offline_only=False,
    require_model_card=False,
    min_golden_accuracy=0.75,
    min_json_contract_rate=0.0,
)


@dataclass(frozen=True)
class AdmissionVerdict:
    """Structured accept/reject decision emitted by the registry admission gate."""

    org_name: str
    bundle_name: str
    bundle_digest: str
    admitted: bool
    reasons: Tuple[str, ...]


def evaluate_admission_gate(
    policy: OrgRegistryPolicy,
    signer: BundleSigner,
    bundle: AtomicModelBundle,
    card: Optional[ModelCardContract] = None,
    observed_component_bytes: Optional[Dict[str, bytes]] = None,
    client_facing: bool = False,
    tag: str = "v1.0.0",
) -> AdmissionVerdict:
    """Run all cryptographic, integrity, licence, Model Card, and metric gates."""
    reasons: List[str] = []

    if not tag or tag.lower() == "latest":
        reasons.append("MUTABLE_TAG_FORBIDDEN:latest")

    # Cryptographic + component-pinning verification
    ok_sig, sig_errors = signer.verify_bundle(
        bundle=bundle,
        required_roles=policy.required_roles,
        min_valid_signatures=policy.min_signatures,
        observed_component_bytes=observed_component_bytes,
    )
    if not ok_sig:
        reasons.extend(sig_errors)

    # Licence governance (Chapters 5 & 6)
    if policy.require_osi_always and not bundle.osi_approved:
        reasons.append(f"NON_OSI_LICENCE_REJECTED:{bundle.licence_spdx}")
    elif policy.require_osi_for_client_facing and client_facing and not bundle.osi_approved:
        reasons.append(f"CLIENT_FACING_NON_OSI_REJECTED:{bundle.licence_spdx}")

    # Air-gap egress invariance (Chapter 4 & 10)
    if policy.require_offline_only and not bundle.offline_only:
        reasons.append("EXTERNAL_HUB_RESOLUTION_FORBIDDEN")

    # Model Card contract check
    if policy.require_model_card:
        if card is None:
            reasons.append("MISSING_MODEL_CARD")
        else:
            ok_card, card_errors = validate_model_card(card, bundle)
            if not ok_card:
                reasons.extend(card_errors)
            if card.client_facing and policy.require_osi_for_client_facing and not bundle.osi_approved:
                if f"CLIENT_FACING_NON_OSI_REJECTED:{bundle.licence_spdx}" not in reasons:
                    reasons.append(f"CLIENT_FACING_NON_OSI_REJECTED:{bundle.licence_spdx}")

    # Quantitative golden-set gates
    if policy.min_golden_accuracy > 0.0:
        acc = bundle.eval_metrics.get("golden_accuracy")
        if acc is None or acc < policy.min_golden_accuracy:
            reasons.append(
                f"GOLDEN_ACCURACY_BELOW_GATE:actual={acc}:min={policy.min_golden_accuracy}"
            )
    if policy.min_json_contract_rate > 0.0:
        jrate = bundle.eval_metrics.get("strict_json_contract_rate")
        if jrate is None or jrate < policy.min_json_contract_rate:
            reasons.append(
                f"JSON_CONTRACT_BELOW_GATE:actual={jrate}:min={policy.min_json_contract_rate}"
            )

    return AdmissionVerdict(
        org_name=policy.org_name,
        bundle_name=bundle.bundle_name,
        bundle_digest=bundle.compute_digest(),
        admitted=(len(reasons) == 0),
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class LineageNode:
    """Node in the private model registry's immutable provenance DAG."""

    digest: str
    name: str
    stage: str  # "base" | "sft" | "dpo" | "rlvr" | "merged" | "quantised"
    parents: Tuple[str, ...]
    dataset_digest: str


class LineageGraph:
    """Directed acyclic provenance graph supporting root verification and blast-radius queries."""

    def __init__(self) -> None:
        self._nodes: Dict[str, LineageNode] = {}
        self._children: Dict[str, Set[str]] = {}

    def register(self, node: LineageNode) -> None:
        if node.digest in self._nodes:
            raise ValueError(f"Duplicate digest already registered: {node.digest}")
        for parent in node.parents:
            if parent == node.digest:
                raise ValueError("Self-loop forbidden in provenance DAG")
            if parent not in self._nodes:
                raise ValueError(f"Unknown parent digest {parent!r} for {node.name!r}")
        self._nodes[node.digest] = node
        self._children.setdefault(node.digest, set())
        for parent in node.parents:
            self._children.setdefault(parent, set()).add(node.digest)

    def ancestors(self, digest: str) -> List[str]:
        """Return all upstream ancestor digests (BFS order, excluding self)."""
        if digest not in self._nodes:
            raise KeyError(f"Unknown digest: {digest}")
        visited: List[str] = []
        seen: Set[str] = set()
        queue = list(self._nodes[digest].parents)
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            visited.append(cur)
            queue.extend(self._nodes[cur].parents)
        return visited

    def blast_radius(self, compromised_digest: str) -> List[str]:
        """Return all downstream descendants impacted if a base model or adapter is recalled."""
        if compromised_digest not in self._nodes:
            raise KeyError(f"Unknown digest: {compromised_digest}")
        impacted: List[str] = []
        seen: Set[str] = set()
        queue = sorted(self._children.get(compromised_digest, set()))
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            impacted.append(cur)
            queue.extend(sorted(self._children.get(cur, set())))
        return impacted

    def root_bases(self, digest: str) -> List[str]:
        """Return all root base-model digests (in-degree 0) feeding this artefact."""
        if digest not in self._nodes:
            raise KeyError(f"Unknown digest: {digest}")
        all_nodes = [digest] + self.ancestors(digest)
        return sorted(d for d in all_nodes if len(self._nodes[d].parents) == 0)
