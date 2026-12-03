"""Golden-set schema, PII redaction checks, stratified coverage and SHA-256 versioning.

Implements the dataset integrity and contamination-control foundations of Framework 6
(Unit 29 / Consolidated Section 22.1) for The Self-Hosted LLM Handbook.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple


# Regex patterns for common Indian, EU and generic client PII that must NEVER appear
# unredacted in a golden set (unless replaced by explicit [REDACTED_*] tokens).
PII_PATTERNS: Dict[str, re.Pattern[str]] = {
    "indian_pan": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "indian_gstin": re.compile(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b"),
    "indian_aadhaar": re.compile(r"\b[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "iban": re.compile(r"\b[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}\b"),
    "phone_intl": re.compile(r"(?<!\w)(?:\+91|\+49|\+44|\+1)[ -]?[0-9]{8,12}\b"),
}

VALID_SPLITS = ("dev", "validation", "held_out")


def _canonical_json(obj: Any) -> bytes:
    """Serialise an object deterministically to UTF-8 JSON bytes for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_hex(payload: bytes) -> str:
    """Return the lowercase 64-character SHA-256 hex digest of payload."""
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class GoldenItem:
    """A single de-identified, rubric-labelled evaluation item."""

    item_id: str
    workload: str
    split: str
    language: str
    complexity: str
    input_text: str
    reference_label: str
    severe_risk_tag: str = "none"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def content_digest(self) -> str:
        """SHA-256 digest of the immutable evaluation content of this item."""
        payload = {
            "item_id": self.item_id,
            "workload": self.workload,
            "split": self.split,
            "language": self.language,
            "complexity": self.complexity,
            "input_text": self.input_text,
            "reference_label": self.reference_label,
            "severe_risk_tag": self.severe_risk_tag,
            "metadata": self.metadata,
        }
        return sha256_hex(_canonical_json(payload))


@dataclass(frozen=True)
class SliceTarget:
    """Target proportion and minimum absolute item count for a stratified slice."""

    dimension: str  # e.g., "language" or "complexity"
    value: str      # e.g., "en", "hi", "mr", "complex"
    target_share: float
    tolerance_abs: float = 0.02
    min_count: int = 1


@dataclass(frozen=True)
class RedactionFinding:
    """A detected unredacted PII pattern inside a golden-set item."""

    item_id: str
    pattern_name: str
    matched_text: str


@dataclass(frozen=True)
class ContaminationFinding:
    """Exact or near-duplicate overlap between splits (e.g., dev vs held_out)."""

    item_a: str
    split_a: str
    item_b: str
    split_b: str
    match_type: str  # "exact_text" or "near_duplicate_shingle"
    similarity: float


@dataclass(frozen=True)
class GoldenSetManifest:
    """Cryptographically sealed manifest pinning dataset, rubric and schema version."""

    dataset_name: str
    dataset_version: str
    rubric_version: str
    rubric_sha256: str
    item_count: int
    split_counts: Dict[str, int]
    language_counts: Dict[str, int]
    complexity_counts: Dict[str, int]
    items_merkle_sha256: str
    manifest_sha256: str
    pii_clean: bool
    contamination_clean: bool


def scan_item_pii(item: GoldenItem) -> List[RedactionFinding]:
    """Scan an item's input text and reference label for unredacted PII patterns."""
    findings: List[RedactionFinding] = []
    combined = f"{item.input_text}\n{item.reference_label}"
    for name, pattern in PII_PATTERNS.items():
        for m in pattern.finditer(combined):
            findings.append(
                RedactionFinding(
                    item_id=item.item_id,
                    pattern_name=name,
                    matched_text=m.group(0),
                )
            )
    return findings


def scan_dataset_pii(items: Sequence[GoldenItem]) -> List[RedactionFinding]:
    """Scan all items in a dataset for unredacted PII."""
    findings: List[RedactionFinding] = []
    for item in items:
        findings.extend(scan_item_pii(item))
    return findings


def _text_shingles(text: str, word_k: int = 4, char_k: int = 5) -> Set[str]:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    words = re.findall(r"[a-z0-9_\[\]-]+", norm)
    if len(words) >= word_k + 2:
        return {" ".join(words[i : i + word_k]) for i in range(len(words) - word_k + 1)}
    if len(norm) < char_k:
        return {norm} if norm else set()
    return {norm[i : i + char_k] for i in range(len(norm) - char_k + 1)}


def detect_cross_split_contamination(
    items: Sequence[GoldenItem],
    jaccard_threshold: float = 0.65,
    shingle_k: int = 3,
) -> List[ContaminationFinding]:
    """Detect exact duplicates and high-Jaccard near-duplicates crossing split boundaries.

    Uses normalised word n-gram shingles (falling back to character shingles for very
    short strings) with an inverted index so O(N) checks stay fast even at N >= 2,000.
    Any exact or near-duplicate shared between ``dev``/``validation`` and ``held_out``
    invalidates the held-out evaluation discipline of Framework 6.
    """
    findings: List[ContaminationFinding] = []
    # Exact normalised text check across splits (O(N))
    by_text: Dict[str, List[GoldenItem]] = {}
    for it in items:
        key = re.sub(r"\s+", " ", it.input_text.strip().lower())
        by_text.setdefault(key, []).append(it)

    exact_pairs: Set[Tuple[str, str]] = set()
    for group in by_text.values():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if a.split != b.split:
                    pair = tuple(sorted((a.item_id, b.item_id)))
                    exact_pairs.add(pair)
                    findings.append(
                        ContaminationFinding(
                            item_a=a.item_id,
                            split_a=a.split,
                            item_b=b.item_id,
                            split_b=b.split,
                            match_type="exact_text",
                            similarity=1.0,
                        )
                    )

    held_out = [it for it in items if it.split == "held_out"]
    non_held = [it for it in items if it.split != "held_out"]
    if not held_out or not non_held:
        return findings

    held_map = {it.item_id: it for it in held_out}
    held_shingles = {it.item_id: _text_shingles(it.input_text, word_k=shingle_k) for it in held_out}

    # Build inverted index over shingles of held_out items; ignore ultra-frequent boilerplate shingles
    inv: Dict[str, List[str]] = {}
    for iid, sh in held_shingles.items():
        for token in sh:
            inv.setdefault(token, []).append(iid)

    checked: Set[Tuple[str, str]] = set(exact_pairs)
    for b in non_held:
        sh_b = _text_shingles(b.input_text, word_k=shingle_k)
        if not sh_b:
            continue
        cand_overlap: Dict[str, int] = {}
        for token in sh_b:
            postings = inv.get(token)
            if postings is None:
                continue
            for hid in postings:
                cand_overlap[hid] = cand_overlap.get(hid, 0) + 1
        len_b = len(sh_b)
        for hid, inter in cand_overlap.items():
            pair = tuple(sorted((hid, b.item_id)))
            if pair in checked:
                continue
            len_a = len(held_shingles[hid])
            union = len_a + len_b - inter
            sim = (inter / union) if union else 0.0
            if sim >= jaccard_threshold:
                checked.add(pair)
                findings.append(
                    ContaminationFinding(
                        item_a=hid,
                        split_a=held_map[hid].split,
                        item_b=b.item_id,
                        split_b=b.split,
                        match_type="near_duplicate_shingle",
                        similarity=round(sim, 4),
                    )
                )
    return findings


def validate_slice_coverage(
    items: Sequence[GoldenItem],
    targets: Sequence[SliceTarget],
) -> Dict[str, Any]:
    """Check whether observed slice counts and proportions satisfy stratified targets."""
    n = len(items)
    if n == 0:
        raise ValueError("Cannot validate slice coverage on an empty golden set.")

    results: List[Dict[str, Any]] = []
    all_pass = True
    for tgt in targets:
        if tgt.dimension == "language":
            count = sum(1 for it in items if it.language == tgt.value)
        elif tgt.dimension == "complexity":
            count = sum(1 for it in items if it.complexity == tgt.value)
        elif tgt.dimension == "split":
            count = sum(1 for it in items if it.split == tgt.value)
        else:
            count = sum(1 for it in items if str(it.metadata.get(tgt.dimension)) == tgt.value)

        share = count / n
        share_ok = abs(share - tgt.target_share) <= tgt.tolerance_abs + 1e-12
        count_ok = count >= tgt.min_count
        passed = share_ok and count_ok
        if not passed:
            all_pass = False
        results.append(
            {
                "dimension": tgt.dimension,
                "value": tgt.value,
                "count": count,
                "observed_share": round(share, 4),
                "target_share": tgt.target_share,
                "tolerance_abs": tgt.tolerance_abs,
                "min_count": tgt.min_count,
                "passed": passed,
            }
        )
    return {"total_items": n, "all_passed": all_pass, "slices": results}


def compute_items_merkle_digest(items: Sequence[GoldenItem]) -> str:
    """Compute a deterministic SHA-256 digest over sorted (item_id, content_digest) pairs.

    Sorting by item_id makes the digest invariant to file row shuffling while detecting
    any single-byte alteration, addition or deletion of an item.
    """
    seen: Set[str] = set()
    ordered: List[Tuple[str, str]] = []
    for it in items:
        if it.item_id in seen:
            raise ValueError(f"Duplicate item_id detected: {it.item_id}")
        if it.split not in VALID_SPLITS:
            raise ValueError(f"Invalid split '{it.split}' for item {it.item_id}; expected one of {VALID_SPLITS}")
        seen.add(it.item_id)
        ordered.append((it.item_id, it.content_digest()))
    ordered.sort(key=lambda pair: pair[0])
    return sha256_hex(_canonical_json(ordered))


def build_manifest(
    dataset_name: str,
    dataset_version: str,
    rubric_version: str,
    rubric_text: str,
    items: Sequence[GoldenItem],
    jaccard_threshold: float = 0.65,
) -> GoldenSetManifest:
    """Validate and cryptographically seal a golden set into a GoldenSetManifest."""
    if not items:
        raise ValueError("Cannot seal an empty golden set.")

    rubric_sha = sha256_hex(rubric_text.strip().encode("utf-8"))
    merkle_sha = compute_items_merkle_digest(items)
    pii_findings = scan_dataset_pii(items)
    contam_findings = detect_cross_split_contamination(items, jaccard_threshold=jaccard_threshold)

    split_counts: Dict[str, int] = {}
    lang_counts: Dict[str, int] = {}
    comp_counts: Dict[str, int] = {}
    for it in items:
        split_counts[it.split] = split_counts.get(it.split, 0) + 1
        lang_counts[it.language] = lang_counts.get(it.language, 0) + 1
        comp_counts[it.complexity] = comp_counts.get(it.complexity, 0) + 1

    header = {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "rubric_version": rubric_version,
        "rubric_sha256": rubric_sha,
        "item_count": len(items),
        "split_counts": split_counts,
        "language_counts": lang_counts,
        "complexity_counts": comp_counts,
        "items_merkle_sha256": merkle_sha,
        "pii_clean": len(pii_findings) == 0,
        "contamination_clean": len(contam_findings) == 0,
    }
    manifest_sha = sha256_hex(_canonical_json(header))
    return GoldenSetManifest(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        rubric_version=rubric_version,
        rubric_sha256=rubric_sha,
        item_count=len(items),
        split_counts=split_counts,
        language_counts=lang_counts,
        complexity_counts=comp_counts,
        items_merkle_sha256=merkle_sha,
        manifest_sha256=manifest_sha,
        pii_clean=len(pii_findings) == 0,
        contamination_clean=len(contam_findings) == 0,
    )


def verify_manifest(
    manifest: GoldenSetManifest,
    rubric_text: str,
    items: Sequence[GoldenItem],
) -> Tuple[bool, List[str]]:
    """Verify that items and rubric_text match a previously sealed GoldenSetManifest."""
    errors: List[str] = []
    if len(items) != manifest.item_count:
        errors.append(f"item_count mismatch: expected {manifest.item_count}, got {len(items)}")
    rubric_sha = sha256_hex(rubric_text.strip().encode("utf-8"))
    if rubric_sha != manifest.rubric_sha256:
        errors.append("rubric_sha256 mismatch: rubric text was altered after sealing")
    try:
        merkle_sha = compute_items_merkle_digest(items)
    except ValueError as exc:
        errors.append(str(exc))
        return False, errors
    if merkle_sha != manifest.items_merkle_sha256:
        errors.append("items_merkle_sha256 mismatch: dataset items were modified after sealing")
    rebuilt = build_manifest(
        dataset_name=manifest.dataset_name,
        dataset_version=manifest.dataset_version,
        rubric_version=manifest.rubric_version,
        rubric_text=rubric_text,
        items=items,
    )
    if rebuilt.manifest_sha256 != manifest.manifest_sha256:
        errors.append("manifest_sha256 mismatch")
    return len(errors) == 0, errors


def manifest_to_dict(manifest: GoldenSetManifest) -> Dict[str, Any]:
    """Convert GoldenSetManifest to a JSON-serialisable dictionary."""
    return asdict(manifest)
