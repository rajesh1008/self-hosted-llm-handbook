#!/usr/bin/env python3
"""Reusable checkpoint packager for canonical R-series waves.

Usage:
  python tools/package_checkpoint.py <checkpoint_id> <parent_id> <parent_zip> <parent_sha> <units_json_path>
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path


def main() -> None:
    ckpt, parent_id, parent_zip_s, parent_sha, spec_path_s = sys.argv[1:6]
    base = Path("/Users/rajeshmahapatra/.gemini/antigravity/scratch/self-hosted-llm-handbook")
    ws = base / "workspace"
    plan = ws / "00-plan"
    stage = base / f"_{ckpt.lower()}_stage"
    stage.mkdir(exist_ok=True)

    spec = json.loads(Path(spec_path_s).read_text(encoding="utf-8"))
    unit_updates: dict[str, list[str]] = spec["unit_updates"]
    preview_units: list[int] = spec.get("preview_units", [])
    audit_date: str = spec.get("audit_date", "2026-12-03")

    # 1. Update MASTERY_COVERAGE
    prev_csv = plan / f"MASTERY_COVERAGE_{parent_id}.csv"
    with prev_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fieldnames = list(rows[0].keys())

    for r in rows:
        u = r["chapter"]
        if u in unit_updates:
            loc, lab_ev, note = unit_updates[u]
            r["chapter_exists"] = "True"
            r["chapter_project_status"] = "done"
            r["coverage_verdict"] = "SCOPED_CPU_AUDITED_TARGET_PENDING"
            r["evidence_locator"] = loc
            r["evidence_depth"] = "COMPLETE_CPU_VERIFIED_TARGET_PENDING"
            r["laboratory_evidence"] = lab_ev
            r["research_requirement"] = f"VERIFIED_{audit_date}"
            r["implementation_requirement"] = "IMPLEMENTED_AND_TESTED_CPU"
            r["audit_date"] = audit_date
            r["audit_note"] = note

    out_csv = plan / f"MASTERY_COVERAGE_{ckpt}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    (plan / f"MASTERY_COVERAGE_{ckpt}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. Rebuild all 7 consolidation artefacts
    subprocess.run([str(base / ".venv/bin/python"), str(ws / "04-code/tools/build_consolidation_artifacts.py")], check=True)

    # 3. Verify 100% parent path retention & build cumulative ZIP
    parent_zip = Path(parent_zip_s)
    with zipfile.ZipFile(parent_zip, "r") as zp:
        p_hashes = {info.filename: hashlib.sha256(zp.read(info.filename)).hexdigest() for info in zp.infolist() if not info.is_dir()}

    c_files: dict[str, Path] = {}
    for p in sorted(ws.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ws).as_posix()
        if "/__pycache__/" in rel or rel.endswith(".pyc") or rel.endswith(".DS_Store"):
            continue
        if "/.pytest_cache/" in rel and rel not in p_hashes:
            continue
        c_files[rel] = p

    missing_parent = sorted(set(p_hashes) - set(c_files))
    assert not missing_parent, f"Parent {parent_id} paths missing: {missing_parent[:10]}"

    revised, added, retained, manifest_entries = [], [], [], []
    for rel, p in sorted(c_files.items()):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if rel not in p_hashes:
            added.append(rel)
        elif p_hashes[rel] != h:
            revised.append(rel)
        else:
            retained.append(rel)
        manifest_entries.append({"path": rel, "bytes": p.stat().st_size, "sha256": h})

    manifest_path = plan / f"{ckpt}_SOURCE_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(
            {
                "checkpoint": ckpt,
                "parent_checkpoint": parent_id,
                "parent_archive_sha256": parent_sha,
                "parent_entries_retained": len(p_hashes),
                "unchanged_count": len(retained),
                "revised_count": len(revised),
                "added_count": len(added) + 1,
                "revised_paths": revised,
                "added_paths": added + [f"00-plan/{ckpt}_SOURCE_MANIFEST.json"],
                "entries": manifest_entries,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    c_files[f"00-plan/{ckpt}_SOURCE_MANIFEST.json"] = manifest_path

    out_zip = stage / f"Self_Hosted_LLM_Handbook_{ckpt}_Cumulative_Source_PRIVATE_NONFINAL.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zc:
        for rel in sorted(c_files):
            zc.write(c_files[rel], arcname=rel)

    with zipfile.ZipFile(out_zip, "r") as zc:
        assert zc.testzip() is None
        zcount = len(zc.infolist())

    zip_bytes = out_zip.stat().st_size
    zip_sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()

    for u in preview_units:
        html = (ws / "02-manuscript" / f"ch{u:02d}.xhtml").read_text(encoding="utf-8")

        def inline_img(m: re.Match[str], u: int = u) -> str:
            p = ws / "03-figures" / f"ch{u:02d}" / m.group(1)
            return f'src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode("ascii")}"'

        prev = re.sub(r'src="images/([^"]+\.png)"', inline_img, html)
        (stage / f"SHLH_{ckpt}_Unit{u:02d}_PRIVATE_preview.html").write_text(prev, encoding="utf-8")

    summary = {
        "checkpoint": ckpt,
        "zip_path": str(out_zip),
        "zip_bytes": zip_bytes,
        "zip_sha256": zip_sha,
        "zip_entries": zcount,
        "parent_retained": len(p_hashes),
        "revised_count": len(revised),
        "added_count": len(added) + 1,
    }
    (stage / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
