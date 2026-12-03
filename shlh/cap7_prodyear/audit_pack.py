"""Event 3: The Unannounced 4-Hour Cryptographic Audit-Pack Assembler.

Assembles and verifies a tamper-evident regulatory and enterprise customer audit
response directly from production artefacts in under 4 hours (240 minutes):
  1. SHA-256 hash-chained request ledger with Merkle-tree inclusion proofs,
  2. Replayable request records with Chapter 14 profile fingerprints,
  3. Structured AI-BOM (weights, adapters, tokenisers, engines, OSI licences),
  4. Model Cards, quarterly red-team receipts, and DR restore drill receipts,
  5. EU AI Act (Reg. 2024/1689), GDPR, and India DPDP Act 2023 compliance mapping.

Deterministic, stdlib-only, Tier T0 CPU implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
from typing import Any

GENESIS_HASH = "0" * 64


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class AuditLedgerEntry:
    """Single immutable inference request record in Saffron's hash-chained ledger."""

    seq: int
    timestamp_utc: str
    request_id: str
    tenant_id: str
    jurisdiction: str  # "EU" or "IN"
    workload: str
    model_id: str
    weights_sha256: str
    adapter_sha256: str
    profile_fingerprint: str
    prompt_sha256: str
    response_sha256: str
    decision_class: str
    human_reviewer_id: str | None
    replay_status: str  # "IDENTICAL", "SAME_DECISION", "DIFFERENT_INCIDENT"
    prev_hash: str
    entry_hash: str


class HashChainedAuditLedger:
    """Append-only SHA-256 hash-chained audit ledger with Merkle inclusion proofs."""

    def __init__(self) -> None:
        self._entries: list[AuditLedgerEntry] = []

    @property
    def entries(self) -> list[AuditLedgerEntry]:
        return list(self._entries)

    def append(
        self,
        *,
        timestamp_utc: str,
        request_id: str,
        tenant_id: str,
        jurisdiction: str,
        workload: str,
        model_id: str,
        weights_sha256: str,
        adapter_sha256: str,
        profile_fingerprint: str,
        prompt_sha256: str,
        response_sha256: str,
        decision_class: str,
        human_reviewer_id: str | None,
        replay_status: str = "IDENTICAL",
    ) -> AuditLedgerEntry:
        seq = len(self._entries) + 1
        prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        payload = {
            "seq": seq,
            "timestamp_utc": timestamp_utc,
            "request_id": request_id,
            "tenant_id": tenant_id,
            "jurisdiction": jurisdiction,
            "workload": workload,
            "model_id": model_id,
            "weights_sha256": weights_sha256,
            "adapter_sha256": adapter_sha256,
            "profile_fingerprint": profile_fingerprint,
            "prompt_sha256": prompt_sha256,
            "response_sha256": response_sha256,
            "decision_class": decision_class,
            "human_reviewer_id": human_reviewer_id,
            "replay_status": replay_status,
            "prev_hash": prev_hash,
        }
        entry_hash = sha256_hex(_canonical_json(payload))
        entry = AuditLedgerEntry(entry_hash=entry_hash, **payload)
        self._entries.append(entry)
        return entry

    def verify_chain(self) -> dict[str, Any]:
        """Verify unbroken SHA-256 hash chain from GENESIS_HASH to tip."""
        expected_prev = GENESIS_HASH
        for idx, entry in enumerate(self._entries):
            if entry.seq != idx + 1:
                return {"valid": False, "broken_at_seq": entry.seq, "reason": "sequence_gap"}
            if entry.prev_hash != expected_prev:
                return {"valid": False, "broken_at_seq": entry.seq, "reason": "prev_hash_mismatch"}
            payload = asdict(entry)
            recorded_hash = payload.pop("entry_hash")
            recomputed = sha256_hex(_canonical_json(payload))
            if recomputed != recorded_hash:
                return {"valid": False, "broken_at_seq": entry.seq, "reason": "entry_hash_mismatch"}
            expected_prev = recorded_hash
        return {
            "valid": True,
            "entry_count": len(self._entries),
            "tip_hash": expected_prev,
        }

    def _leaf_hash(self, entry: AuditLedgerEntry) -> str:
        """Compute canonical SHA-256 leaf digest over the full stored entry record."""
        return sha256_hex(_canonical_json(asdict(entry)))

    def merkle_root(self) -> str:
        """Compute binary SHA-256 Merkle root over canonical leaf digests."""
        if not self._entries:
            return GENESIS_HASH
        level = [self._leaf_hash(e) for e in self._entries]
        while len(level) > 1:
            next_level: list[str] = []
            for i in range(0, len(level), 2):
                left = level[i]
                right = level[i + 1] if i + 1 < len(level) else left
                next_level.append(sha256_hex(left + right))
            level = next_level
        return level[0]

    def merkle_proof(self, request_id: str) -> dict[str, Any]:
        """Generate a Merkle inclusion proof for request_id."""
        target_idx = -1
        for i, e in enumerate(self._entries):
            if e.request_id == request_id:
                target_idx = i
                break
        if target_idx < 0:
            raise KeyError(f"request_id not found in ledger: {request_id}")

        level = [self._leaf_hash(e) for e in self._entries]
        idx = target_idx
        siblings: list[dict[str, str]] = []
        while len(level) > 1:
            is_right = idx % 2 == 1
            sibling_idx = idx - 1 if is_right else (idx + 1 if idx + 1 < len(level) else idx)
            siblings.append(
                {
                    "position": "left" if is_right else "right",
                    "hash": level[sibling_idx],
                }
            )
            next_level: list[str] = []
            for i in range(0, len(level), 2):
                left = level[i]
                right = level[i + 1] if i + 1 < len(level) else left
                next_level.append(sha256_hex(left + right))
            level = next_level
            idx //= 2

        return {
            "request_id": request_id,
            "leaf_index": target_idx,
            "leaf_hash": self._leaf_hash(self._entries[target_idx]),
            "siblings": siblings,
            "merkle_root": level[0],
        }


def verify_merkle_proof(proof: dict[str, Any], expected_root: str) -> bool:
    """Independently verify a Merkle inclusion proof against expected_root."""
    current = proof["leaf_hash"]
    for step in proof["siblings"]:
        if step["position"] == "left":
            current = sha256_hex(step["hash"] + current)
        else:
            current = sha256_hex(current + step["hash"])
    return current == expected_root


@dataclass(frozen=True)
class AIBOMComponent:
    """One verifiable component in Saffron's AI Bill of Materials (AI-BOM)."""

    component_id: str
    component_type: str  # "base_weights", "lora_adapter", "tokeniser", "serving_engine"
    name: str
    version: str
    sha256: str
    spdx_licence: str
    osi_approved: bool
    training_data_attestation: str
    counsel_reviewed_date: str


@dataclass(frozen=True)
class RedTeamReceipt:
    """Signed receipt from the latest quarterly red-team campaign."""

    campaign_id: str
    executed_utc: str
    days_since_execution: int
    jailbreak_asr: float
    indirect_rag_injection_asr: float
    cross_tenant_leak_count: int
    pii_exfiltration_count: int
    verdict: str


@dataclass(frozen=True)
class DRDrillReceipt:
    """Signed receipt from the latest disaster-recovery restore drill."""

    drill_id: str
    executed_utc: str
    days_since_execution: int
    measured_rto_minutes: float
    target_rto_minutes: float
    ledger_rpo_seconds: int
    eu_residency_egress_verified: bool
    verdict: str


@dataclass(frozen=True)
class AssemblyStageTiming:
    """Wall-clock timing for one step of the 4-hour audit-pack response."""

    stage: str
    automated_minutes: float
    manual_adhoc_minutes: float
    owner: str


DEFAULT_AUDIT_TIMINGS: tuple[AssemblyStageTiming, ...] = (
    AssemblyStageTiming("1. Scope intake & request_id sampling", 4.0, 75.0, "Leena Kapoor (DPO)"),
    AssemblyStageTiming("2. Hash-chain verification & Merkle proofs", 3.5, 240.0, "Audit CLI / Meera Iyer"),
    AssemblyStageTiming("3. Deterministic replay of 12 sampled decisions", 9.5, 310.0, "Rohan Desai (Platform)"),
    AssemblyStageTiming("4. AI-BOM, Model Cards & licence register export", 4.0, 195.0, "Model Registry CLI"),
    AssemblyStageTiming("5. Red-team & DR restore receipt validation", 3.0, 130.0, "Daniel Okafor (CISO)"),
    AssemblyStageTiming("6. EU AI Act / GDPR / DPDP crosswalk & sign-off", 10.0, 160.0, "Leena Kapoor & Daniel Okafor"),
)


def assemble_and_verify_audit_pack(
    *,
    audit_id: str,
    ledger: HashChainedAuditLedger,
    sampled_request_ids: list[str],
    aibom: list[AIBOMComponent],
    model_card_ids: list[str],
    red_team: RedTeamReceipt,
    dr_drill: DRDrillReceipt,
    signing_secret: str = "saffron-dpo-ciso-audit-key-2027",
    sla_minutes: float = 240.0,
    max_receipt_age_days: int = 90,
) -> dict[str, Any]:
    """Assemble a signed 4-hour audit pack and run all completeness & crypto gates."""
    findings: list[str] = []

    # 1. Verify full hash chain
    chain_check = ledger.verify_chain()
    if not chain_check["valid"]:
        findings.append(f"Hash chain broken at seq {chain_check.get('broken_at_seq')}: {chain_check.get('reason')}")
    root = ledger.merkle_root()

    # 2. Verify Merkle proofs & human-oversight / replay invariants for sampled requests
    entry_by_id = {e.request_id: e for e in ledger.entries}
    proofs: list[dict[str, Any]] = []
    replay_summary = {"IDENTICAL": 0, "SAME_DECISION": 0, "DIFFERENT_INCIDENT": 0}
    eu_human_reviewed = 0
    eu_total = 0

    for rid in sampled_request_ids:
        if rid not in entry_by_id:
            findings.append(f"Sampled request_id missing from ledger: {rid}")
            continue
        entry = entry_by_id[rid]
        proof = ledger.merkle_proof(rid)
        proof_ok = verify_merkle_proof(proof, root)
        if not proof_ok:
            findings.append(f"Merkle inclusion proof failed for {rid}")
        proofs.append(
            {
                "request_id": rid,
                "jurisdiction": entry.jurisdiction,
                "workload": entry.workload,
                "profile_fingerprint": entry.profile_fingerprint,
                "replay_status": entry.replay_status,
                "human_reviewer_id": entry.human_reviewer_id,
                "merkle_verified": proof_ok,
                "proof_depth": len(proof["siblings"]),
            }
        )
        replay_summary[entry.replay_status] = replay_summary.get(entry.replay_status, 0) + 1
        if entry.replay_status == "DIFFERENT_INCIDENT":
            findings.append(f"Replay divergence incident on {rid}")
        if entry.jurisdiction == "EU" and entry.workload == "contract_review":
            eu_total += 1
            if entry.human_reviewer_id:
                eu_human_reviewed += 1
            else:
                findings.append(f"Missing mandatory human reviewer sign-off on EU contract {rid}")

    # 3. Verify AI-BOM completeness
    required_types = {"base_weights", "lora_adapter", "tokeniser", "serving_engine"}
    present_types = {c.component_type for c in aibom}
    missing_types = sorted(required_types - present_types)
    if missing_types:
        findings.append(f"AI-BOM missing component types: {', '.join(missing_types)}")
    for comp in aibom:
        if len(comp.sha256) != 64:
            findings.append(f"Invalid SHA-256 digest on AI-BOM component {comp.component_id}")
        if not comp.osi_approved:
            findings.append(f"Non-OSI component in client-facing AI-BOM: {comp.component_id}")

    if not model_card_ids:
        findings.append("No Model Cards attached to audit bundle")

    # 4. Verify red-team receipt freshness & thresholds
    if red_team.days_since_execution > max_receipt_age_days:
        findings.append(f"Red-team receipt stale ({red_team.days_since_execution}d > {max_receipt_age_days}d)")
    if red_team.cross_tenant_leak_count > 0 or red_team.pii_exfiltration_count > 0:
        findings.append("Red-team receipt records non-zero tenant/PII leakage")
    if red_team.jailbreak_asr > 0.02 or red_team.indirect_rag_injection_asr > 0.03:
        findings.append("Red-team ASR exceeds enterprise security threshold")

    # 5. Verify DR restore drill receipt
    if dr_drill.days_since_execution > max_receipt_age_days:
        findings.append(f"DR drill receipt stale ({dr_drill.days_since_execution}d > {max_receipt_age_days}d)")
    if dr_drill.measured_rto_minutes > dr_drill.target_rto_minutes:
        findings.append("DR drill measured RTO exceeded target")
    if dr_drill.ledger_rpo_seconds != 0:
        findings.append("Audit ledger DR RPO must be 0 seconds")
    if not dr_drill.eu_residency_egress_verified:
        findings.append("EU residency egress proof missing from DR drill")

    # 6. Timing & SLA evaluation
    auto_min = round(sum(s.automated_minutes for s in DEFAULT_AUDIT_TIMINGS), 2)
    manual_min = round(sum(s.manual_adhoc_minutes for s in DEFAULT_AUDIT_TIMINGS), 2)
    if auto_min > sla_minutes:
        findings.append(f"Assembly time {auto_min}m exceeds {sla_minutes}m SLA")

    # Regulatory crosswalk
    crosswalk = {
        "EU_AI_Act_Art10_Data_Governance": all(c.training_data_attestation for c in aibom),
        "EU_AI_Act_Art11_AnnexIV_TechDocs": len(model_card_ids) >= 2 and not missing_types,
        "EU_AI_Act_Art12_RecordKeeping": chain_check["valid"] and all(p["merkle_verified"] for p in proofs),
        "EU_AI_Act_Art14_HumanOversight": eu_total > 0 and eu_human_reviewed == eu_total,
        "EU_AI_Act_Art15_RobustnessCybersecurity": (
            red_team.verdict == "PASS" and dr_drill.verdict == "PASS"
        ),
        "GDPR_Art5_28_30_32_Accountability": chain_check["valid"] and dr_drill.eu_residency_egress_verified,
        "India_DPDP_2023_Sec4_8_Safeguards": chain_check["valid"] and red_team.pii_exfiltration_count == 0,
    }

    verdict = "PASS" if len(findings) == 0 else "FAIL"
    bundle_core = {
        "audit_id": audit_id,
        "assembled_utc": datetime(2027, 8, 17, 4, 4, 0, tzinfo=timezone.utc).isoformat(),
        "merkle_root": root,
        "chain_entry_count": len(ledger.entries),
        "sampled_count": len(sampled_request_ids),
        "verdict": verdict,
        "findings": findings,
    }
    bundle_digest = sha256_hex(_canonical_json(bundle_core))
    hmac_signature = hmac.new(
        signing_secret.encode("utf-8"),
        bundle_digest.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    return {
        "audit_id": audit_id,
        "verdict": verdict,
        "findings": findings,
        "sla_minutes": sla_minutes,
        "automated_assembly_minutes": auto_min,
        "sla_headroom_minutes": round(sla_minutes - auto_min, 2),
        "manual_adhoc_minutes": manual_min,
        "speedup_factor": round(manual_min / auto_min, 2),
        "stage_timings": [asdict(s) for s in DEFAULT_AUDIT_TIMINGS],
        "ledger_verification": chain_check,
        "merkle_root": root,
        "sampled_proofs": proofs,
        "replay_summary": replay_summary,
        "eu_human_oversight": {"reviewed": eu_human_reviewed, "total": eu_total},
        "aibom_count": len(aibom),
        "aibom": [asdict(c) for c in aibom],
        "model_card_ids": model_card_ids,
        "red_team_receipt": asdict(red_team),
        "dr_drill_receipt": asdict(dr_drill),
        "regulatory_crosswalk": crosswalk,
        "bundle_sha256": bundle_digest,
        "dpo_ciso_hmac_sha256": hmac_signature,
    }


def build_saffron_year1_audit_ledger(num_entries: int = 64) -> HashChainedAuditLedger:
    """Build a deterministic synthetic 64-entry Year-1 production audit ledger."""
    ledger = HashChainedAuditLedger()
    base_weights_triage = sha256_hex("gen-n1-72b-fp8-safetensors-v2027.05")
    adapter_triage = sha256_hex("saffron-triage-in-tax-lora-r32-gen-n1")
    base_weights_contract = sha256_hex("gemma4-31b-eu-fp8-safetensors-v2027.03")
    adapter_contract = sha256_hex("saffron-contract-eu-lora-r16-v2")

    for i in range(num_entries):
        is_eu = (i % 3 == 0)
        rid = f"REQ-202708-{1001 + i:04d}"
        ts = f"2027-08-16T{8 + (i // 8):02d}:{(i % 8) * 7:02d}:12Z"
        if is_eu:
            ledger.append(
                timestamp_utc=ts,
                request_id=rid,
                tenant_id=f"EU-CLIENT-{(i % 5) + 1:02d}",
                jurisdiction="EU",
                workload="contract_review",
                model_id="gemma4-31b-eu-fp8",
                weights_sha256=base_weights_contract,
                adapter_sha256=adapter_contract,
                profile_fingerprint="c8a291f04b77d31e",
                prompt_sha256=sha256_hex(f"eu-contract-prompt-{rid}"),
                response_sha256=sha256_hex(f"eu-contract-response-{rid}"),
                decision_class="clause_flag_low_risk" if i % 2 == 0 else "clause_flag_indemnity",
                human_reviewer_id=f"REV-EU-{(i % 4) + 1:02d}",
                replay_status="IDENTICAL" if i % 9 != 0 else "SAME_DECISION",
            )
        else:
            ledger.append(
                timestamp_utc=ts,
                request_id=rid,
                tenant_id=f"IN-CLIENT-{(i % 9) + 1:02d}",
                jurisdiction="IN",
                workload="tax_notice_triage",
                model_id="gen-n1-72b-fp8",
                weights_sha256=base_weights_triage,
                adapter_sha256=adapter_triage,
                profile_fingerprint="efd01329ce67d24d",
                prompt_sha256=sha256_hex(f"in-tax-prompt-{rid}"),
                response_sha256=sha256_hex(f"in-tax-response-{rid}"),
                decision_class="gst_section_73" if i % 2 == 0 else "tds_201_notice",
                human_reviewer_id=None,
                replay_status="IDENTICAL" if i % 7 != 0 else "SAME_DECISION",
            )
    return ledger
