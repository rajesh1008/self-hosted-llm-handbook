"""Legal, Terms-of-Service, OSI-licence, and data-provenance hard gate for
knowledge distillation pipelines.

Educational engineering validator for Unit 59 — NOT legal advice. Every real
production distillation programme must be confirmed by qualified legal counsel.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Literal, Optional


OSI_APPROVED_LICENCES = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-3-Clause",
        "BSD-2-Clause",
        "ISC",
    }
)


@dataclass(frozen=True)
class TeacherSpec:
    """Governance metadata for a candidate teacher model or API."""

    model_id: str
    provider: str
    delivery_mode: Literal["closed_api", "open_weights_hosted", "open_weights_local"]
    licence_spdx: str
    is_osi_approved: bool
    allows_synthetic_output_training: bool
    allows_competing_model_distillation: bool
    requires_attribution_notice: bool
    output_use_restriction_note: str
    air_gap_eligible: bool
    weights_sha256: Optional[str] = None
    licence_file_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DistillationRequest:
    """Proposed distillation run submitted to the hard-gate validator."""

    request_id: str
    organisation: Literal["saffron", "nilgiri", "aldermoor"]
    workload: str
    teacher: TeacherSpec
    student_model_id: str
    student_licence_spdx: str
    deployment_scope: Literal[
        "internal_pipeline",
        "commercial_portal_or_api",
        "redistributed_weights",
        "air_gapped_production",
    ]
    uses_client_documents_as_prompts: bool
    client_training_clause_signed: bool
    counsel_review_completed: bool = False
    require_osi_only: bool = False
    require_pinned_manifest: bool = False

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GateCheck:
    """Outcome of a single named governance gate."""

    gate_id: str
    status: Literal["PASS", "WARN", "BLOCK"]
    summary: str
    remediation: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GateVerdict:
    """Overall hard-gate verdict for a distillation request."""

    request_id: str
    organisation: str
    workload: str
    teacher_model_id: str
    student_model_id: str
    decision: Literal["PASS", "CONDITIONAL_REVIEW", "BLOCK"]
    checks: List[GateCheck] = field(default_factory=list)
    legal_disclaimer: str = (
        "Engineering hard-gate check for educational modelling only; not legal advice."
    )

    def to_dict(self) -> Dict[str, object]:
        return {
            "request_id": self.request_id,
            "organisation": self.organisation,
            "workload": self.workload,
            "teacher_model_id": self.teacher_model_id,
            "student_model_id": self.student_model_id,
            "decision": self.decision,
            "checks": [c.to_dict() for c in self.checks],
            "legal_disclaimer": self.legal_disclaimer,
        }


def evaluate_distillation_gate(req: DistillationRequest) -> GateVerdict:
    """Run deterministic legal, licence, privacy, and air-gap hard gates.

    Gate evaluation order:
      1. GATE_TOS_DISTILL: Teacher Terms of Service / output-distillation clause.
      2. GATE_OSI_POLICY: Organisation OSI-only or client-facing licence policy.
      3. GATE_CLIENT_CONSENT: Client data / prompt training consent gate.
      4. GATE_AIRGAP_PROVENANCE: Air-gap eligibility, weights hash, LICENSE hash.
      5. GATE_STUDENT_COMPAT: Student licence compatibility & attribution notice.
    """
    checks: List[GateCheck] = []
    t = req.teacher

    # 1. Terms-of-Service / Output Distillation Hard Gate
    if not t.allows_synthetic_output_training or not t.allows_competing_model_distillation:
        checks.append(
            GateCheck(
                gate_id="GATE_TOS_DISTILL",
                status="BLOCK",
                summary=(
                    f"Teacher '{t.model_id}' ({t.provider}, {t.licence_spdx}) prohibits "
                    f"using outputs to train or distil a separate model ({t.output_use_restriction_note})."
                ),
                remediation=(
                    "Replace teacher with an OSI-licensed open-weight model (e.g., Apache-2.0 or MIT) "
                    "or obtain an explicit written enterprise distillation addendum before generating data."
                ),
            )
        )
    else:
        checks.append(
            GateCheck(
                gate_id="GATE_TOS_DISTILL",
                status="PASS",
                summary=(
                    f"Teacher '{t.model_id}' ({t.licence_spdx}) permits synthetic output generation "
                    f"and commercial student distillation."
                ),
                remediation="None.",
            )
        )

    # 2. OSI-only & Commercial Portal / Redistribution Gate
    osi_verified = t.is_osi_approved and (t.licence_spdx in OSI_APPROVED_LICENCES)
    if req.require_osi_only and not osi_verified:
        checks.append(
            GateCheck(
                gate_id="GATE_OSI_POLICY",
                status="BLOCK",
                summary=(
                    f"Organisation '{req.organisation}' enforces strict OSI-only teachers, "
                    f"but '{t.model_id}' carries non-OSI licence '{t.licence_spdx}'."
                ),
                remediation=(
                    "Select an OSI-approved teacher (Apache-2.0, MIT, BSD-3-Clause) whose LICENSE "
                    "file can be mirrored into the register without custom-clause review."
                ),
            )
        )
    elif (
        req.deployment_scope in ("commercial_portal_or_api", "redistributed_weights")
        and not osi_verified
        and not req.counsel_review_completed
    ):
        checks.append(
            GateCheck(
                gate_id="GATE_OSI_POLICY",
                status="WARN",
                summary=(
                    f"External/redistributed scope '{req.deployment_scope}' uses non-OSI teacher "
                    f"'{t.licence_spdx}' without completed counsel review."
                ),
                remediation=(
                    "Complete formal counsel review (Chapter 6: ~8 h at USD 300/h) or switch to "
                    "an OSI-licensed teacher."
                ),
            )
        )
    else:
        checks.append(
            GateCheck(
                gate_id="GATE_OSI_POLICY",
                status="PASS",
                summary=(
                    f"Teacher licence '{t.licence_spdx}' satisfies '{req.organisation}' policy "
                    f"for scope '{req.deployment_scope}'."
                ),
                remediation="None.",
            )
        )

    # 3. Client-Document Consent Gate (Saffron Ledger's Leena Kapoor Rule)
    if req.uses_client_documents_as_prompts and not req.client_training_clause_signed:
        checks.append(
            GateCheck(
                gate_id="GATE_CLIENT_CONSENT",
                status="BLOCK",
                summary=(
                    "Client documents are flagged as distillation prompts, but the engagement "
                    "letter lacks a signed training/distillation clause."
                ),
                remediation=(
                    "Do not feed raw client documents into teacher prompt generation. Use synthetic "
                    "or public-domain statutory notice templates until 2027 renewal clauses are signed."
                ),
            )
        )
    else:
        checks.append(
            GateCheck(
                gate_id="GATE_CLIENT_CONSENT",
                status="PASS",
                summary=(
                    "Prompt corpus uses authorised synthetic/public data or has a signed client "
                    "training clause."
                ),
                remediation="None.",
            )
        )

    # 4. Air-Gap & Cryptographic Manifest Gate (Aldermoor Rule)
    if req.deployment_scope == "air_gapped_production" or req.require_pinned_manifest:
        missing: List[str] = []
        if not t.air_gap_eligible:
            missing.append("teacher is not air-gap eligible (hosted/API only)")
        if not t.weights_sha256 or len(t.weights_sha256) < 16:
            missing.append("teacher weights SHA-256 digest missing")
        if not t.licence_file_sha256 or len(t.licence_file_sha256) < 16:
            missing.append("mirrored LICENSE file SHA-256 digest missing")

        if missing:
            checks.append(
                GateCheck(
                    gate_id="GATE_AIRGAP_PROVENANCE",
                    status="BLOCK",
                    summary="Air-gap provenance check failed: " + "; ".join(missing) + ".",
                    remediation=(
                        "Mirror local open weights and the verbatim LICENSE file through the "
                        "signed one-way transfer manifest before running teacher generation."
                    ),
                )
            )
        else:
            checks.append(
                GateCheck(
                    gate_id="GATE_AIRGAP_PROVENANCE",
                    status="PASS",
                    summary=(
                        "Teacher weights and LICENSE file are pinned by SHA-256 inside the "
                        "air-gap manifest."
                    ),
                    remediation="None.",
                )
            )
    else:
        checks.append(
            GateCheck(
                gate_id="GATE_AIRGAP_PROVENANCE",
                status="PASS",
                summary="Non-air-gapped scope; standard model-lock tracking applies.",
                remediation="Record teacher snapshot ID and dataset SHA-256 in the model lock.",
            )
        )

    # 5. Student Licence & Attribution Propagation Check
    student_osi = req.student_licence_spdx in OSI_APPROVED_LICENCES
    if req.require_osi_only and not student_osi:
        checks.append(
            GateCheck(
                gate_id="GATE_STUDENT_COMPAT",
                status="BLOCK",
                summary=(
                    f"Student base '{req.student_model_id}' ({req.student_licence_spdx}) "
                    f"is not OSI-approved under strict OSI-only policy."
                ),
                remediation="Choose an OSI-licensed student base (Apache-2.0 or MIT).",
            )
        )
    elif t.requires_attribution_notice and req.deployment_scope == "redistributed_weights":
        checks.append(
            GateCheck(
                gate_id="GATE_STUDENT_COMPAT",
                status="WARN",
                summary=(
                    f"Redistributing student weights distilled from '{t.model_id}' requires "
                    f"preserving upstream licence/attribution notices ({t.licence_spdx})."
                ),
                remediation=(
                    "Bundle upstream NOTICE/LICENSE text and model-card provenance record "
                    "inside the distributed desktop package."
                ),
            )
        )
    else:
        checks.append(
            GateCheck(
                gate_id="GATE_STUDENT_COMPAT",
                status="PASS",
                summary=(
                    f"Student '{req.student_model_id}' ({req.student_licence_spdx}) is compatible "
                    f"with teacher '{t.model_id}' for '{req.deployment_scope}'."
                ),
                remediation="None.",
            )
        )

    statuses = {c.status for c in checks}
    if "BLOCK" in statuses:
        decision: Literal["PASS", "CONDITIONAL_REVIEW", "BLOCK"] = "BLOCK"
    elif "WARN" in statuses:
        decision = "CONDITIONAL_REVIEW"
    else:
        decision = "PASS"

    return GateVerdict(
        request_id=req.request_id,
        organisation=req.organisation,
        workload=req.workload,
        teacher_model_id=t.model_id,
        student_model_id=req.student_model_id,
        decision=decision,
        checks=checks,
    )


@dataclass(frozen=True)
class ProvenanceManifest:
    """Cryptographic audit record binding a synthetic distillation dataset to its teacher."""

    dataset_id: str
    teacher_model_id: str
    teacher_licence_spdx: str
    teacher_weights_sha256: str
    prompt_corpus_sha256: str
    verifier_version: str
    raw_candidates_generated: int
    accepted_examples: int
    generation_seed: int
    created_date_utc: str
    contains_client_pii: bool

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["manifest_sha256"] = self.digest()
        out["acceptance_rate"] = round(
            self.accepted_examples / max(self.raw_candidates_generated, 1), 4
        )
        return out


def verify_provenance_manifest(manifest: ProvenanceManifest) -> Tuple[bool, List[str]]:
    """Validate completeness and integrity invariants of a distillation manifest."""
    errors: List[str] = []
    if manifest.teacher_licence_spdx not in OSI_APPROVED_LICENCES:
        errors.append(
            f"Non-OSI teacher licence '{manifest.teacher_licence_spdx}' requires explicit waiver."
        )
    if len(manifest.teacher_weights_sha256) != 64:
        errors.append("teacher_weights_sha256 must be a 64-character hex SHA-256 digest.")
    if len(manifest.prompt_corpus_sha256) != 64:
        errors.append("prompt_corpus_sha256 must be a 64-character hex SHA-256 digest.")
    if manifest.raw_candidates_generated <= 0:
        errors.append("raw_candidates_generated must be positive.")
    if not (0 < manifest.accepted_examples <= manifest.raw_candidates_generated):
        errors.append("accepted_examples must lie in (0, raw_candidates_generated].")
    if manifest.contains_client_pii:
        errors.append("Distillation dataset must not contain unredacted client PII.")
    return (len(errors) == 0, errors)


def build_case_study_gate_scenarios() -> List[GateVerdict]:
    """Evaluate the four running-case distillation proposals for Saffron, Nilgiri, and Aldermoor."""
    frontier_closed_teacher = TeacherSpec(
        model_id="frontier-api-2026-10",
        provider="Commercial Frontier Vendor (illustrative)",
        delivery_mode="closed_api",
        licence_spdx="Proprietary-ToS",
        is_osi_approved=False,
        allows_synthetic_output_training=False,
        allows_competing_model_distillation=False,
        requires_attribution_notice=False,
        output_use_restriction_note="ToS prohibits using API outputs to train or develop competing models",
        air_gap_eligible=False,
    )
    osi_120b_teacher = TeacherSpec(
        model_id="gpt-oss-120b",
        provider="Open-Weight OSI Release",
        delivery_mode="open_weights_local",
        licence_spdx="Apache-2.0",
        is_osi_approved=True,
        allows_synthetic_output_training=True,
        allows_competing_model_distillation=True,
        requires_attribution_notice=True,
        output_use_restriction_note="Permissive Apache-2.0; preserve LICENSE/NOTICE if redistributing",
        air_gap_eligible=True,
        weights_sha256="a4f9c2e1b8d07346" * 4,
        licence_file_sha256="7e11d3f4a90b5c82" * 4,
    )
    custom_non_osi_teacher = TeacherSpec(
        model_id="mistral-large-4-nonprod",
        provider="Custom Non-OSI Vendor",
        delivery_mode="open_weights_local",
        licence_spdx="MRL-Custom",
        is_osi_approved=False,
        allows_synthetic_output_training=True,
        allows_competing_model_distillation=False,
        requires_attribution_notice=True,
        output_use_restriction_note="Custom research/non-competing clause blocks commercial distillation",
        air_gap_eligible=True,
        weights_sha256="b1c2d3e4f5a60718" * 4,
        licence_file_sha256="9f8e7d6c5b4a3210" * 4,
    )

    requests = [
        # 1. Nilgiri Labs: blocked trying to distil from a restricted commercial frontier API
        DistillationRequest(
            request_id="GATE-NILGIRI-01",
            organisation="nilgiri",
            workload="commit_diff_desktop_8b",
            teacher=frontier_closed_teacher,
            student_model_id="qwen3-8b-base",
            student_licence_spdx="Apache-2.0",
            deployment_scope="redistributed_weights",
            uses_client_documents_as_prompts=False,
            client_training_clause_signed=False,
            require_osi_only=False,
        ),
        # 2. Saffron Ledger: blocked first attempt using raw client tax notices without 2027 clause
        DistillationRequest(
            request_id="GATE-SAFFRON-01-RAW",
            organisation="saffron",
            workload="tax_notice_triage",
            teacher=osi_120b_teacher,
            student_model_id="llama-or-qwen-8b-osi",
            student_licence_spdx="Apache-2.0",
            deployment_scope="internal_pipeline",
            uses_client_documents_as_prompts=True,
            client_training_clause_signed=False,
            require_osi_only=True,
        ),
        # 3. Saffron Ledger: approved clean pipeline (OSI teacher + synthetic/public prompts)
        DistillationRequest(
            request_id="GATE-SAFFRON-02-CLEAN",
            organisation="saffron",
            workload="tax_notice_triage",
            teacher=osi_120b_teacher,
            student_model_id="qwen3-8b-osi",
            student_licence_spdx="Apache-2.0",
            deployment_scope="internal_pipeline",
            uses_client_documents_as_prompts=False,
            client_training_clause_signed=False,
            require_osi_only=True,
        ),
        # 4. Aldermoor Health Data GmbH: blocked custom licence vs approved OSI air-gapped teacher
        DistillationRequest(
            request_id="GATE-ALDERMOOR-01-CUSTOM",
            organisation="aldermoor",
            workload="airgap_records_triage_8b",
            teacher=custom_non_osi_teacher,
            student_model_id="qwen3-8b-osi",
            student_licence_spdx="Apache-2.0",
            deployment_scope="air_gapped_production",
            uses_client_documents_as_prompts=False,
            client_training_clause_signed=True,
            require_osi_only=True,
            require_pinned_manifest=True,
        ),
        DistillationRequest(
            request_id="GATE-ALDERMOOR-02-OSI",
            organisation="aldermoor",
            workload="airgap_records_triage_8b",
            teacher=osi_120b_teacher,
            student_model_id="qwen3-8b-osi",
            student_licence_spdx="Apache-2.0",
            deployment_scope="air_gapped_production",
            uses_client_documents_as_prompts=False,
            client_training_clause_signed=True,
            require_osi_only=True,
            require_pinned_manifest=True,
        ),
    ]
    return [evaluate_distillation_gate(r) for r in requests]
