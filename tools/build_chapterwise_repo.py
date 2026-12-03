#!/usr/bin/env python3
"""Organise companion code chapter-wise (chapters/ch01..ch25) inside 04-code/ and companion-repo/
while preserving shlh/, labs/, runs/, and tests/ so all 2,584 pytest tests continue to pass."""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
from pathlib import Path

ROOT = Path("/Users/rajeshmahapatra/.gemini/antigravity/scratch/self-hosted-llm-handbook")
WS = ROOT / "workspace"
CODE = WS / "04-code"
PLAN = WS / "00-plan"
REPO = ROOT / "companion-repo"
REPO_URL = "https://github.com/rajesh1008/self-hosted-llm-handbook"

PART_META = [
    (1, "Part I — Foundations and Architectural Decision-Making", [1, 2, 3]),
    (2, "Part II — Local AI Engineering", [4, 5, 6, 7, 8, 9, 10]),
    (3, "Part III — Performance Engineering and Inference Infrastructure", [11, 12, 13, 14, 15]),
    (4, "Part IV — Model Customisation and Specialisation", [16, 17, 18]),
    (5, "Part V — Cloud-Native and Enterprise Infrastructure", [19, 20, 21]),
    (6, "Part VI — Operating and Governing Production AI", [22, 23, 24]),
    (7, "Part VII — Enterprise Architectural Mastery", [25]),
]


def discover_unit_pkg(uid: int) -> str | None:
    """Inspect labs/chXX/run_chXX.py and tests/test_chXX*.py to find primary shlh/<pkg>."""
    candidates = []
    lab_p = CODE / "labs" / f"ch{uid:02d}" / f"run_ch{uid:02d}.py"
    if lab_p.exists():
        candidates.append(lab_p.read_text(encoding="utf-8", errors="ignore"))
    for tp in sorted((CODE / "tests").glob(f"test_ch{uid:02d}*.py")):
        candidates.append(tp.read_text(encoding="utf-8", errors="ignore"))
    counts: dict[str, int] = {}
    for txt in candidates:
        for m in re.finditer(r"\bshlh\.([A-Za-z0-9_]+)\b", txt):
            pkg = m.group(1)
            if (CODE / "shlh" / pkg).is_dir():
                counts[pkg] = counts.get(pkg, 0) + 1
    if not counts:
        return None
    # Prefer non-synth package if multiple
    non_synth = {k: v for k, v in counts.items() if k != "synth"}
    pool = non_synth or counts
    return max(pool.items(), key=lambda kv: kv[1])[0]


def load_crosswalk() -> dict[int, list[dict[str, str]]]:
    chapters: dict[int, list[dict[str, str]]] = {c: [] for c in range(1, 26)}
    with open(PLAN / "chapter_crosswalk.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ch = int(row["new_chapter"])
            chapters[ch].append(row)

    def sec_key(r: dict[str, str]) -> tuple[int, int, int]:
        m = re.match(r"(\d+)\.(\d+)", r["new_section"].strip())
        u = int(r["original_unit_id"][1:])
        return (int(m.group(1)), int(m.group(2)), u) if m else (99, 99, u)

    for ch in chapters:
        chapters[ch].sort(key=sec_key)
    return chapters


def build_chapterwise() -> dict[int, dict]:
    chapters_map = load_crosswalk()
    ch_root = CODE / "chapters"
    if ch_root.exists():
        shutil.rmtree(ch_root)
    ch_root.mkdir(parents=True)

    chapter_index: dict[int, dict] = {}

    for cnum in range(1, 26):
        rows = chapters_map[cnum]
        ctitle = rows[0]["new_chapter_title"]
        cdir = ch_root / f"ch{cnum:02d}"
        cdir.mkdir(parents=True)

        unit_entries = []
        lab_relpaths = []
        test_relpaths = []
        pkgs_seen = []

        for s_idx, r in enumerate(rows, start=1):
            uid = int(r["original_unit_id"][1:])
            pkg = discover_unit_pkg(uid)
            lab_rel = f"labs/ch{uid:02d}/run_ch{uid:02d}.py"
            lab_exists = (CODE / lab_rel).exists()
            tests = sorted(
                str(p.relative_to(CODE))
                for p in (CODE / "tests").glob(f"test_ch{uid:02d}*.py")
            )
            if lab_exists:
                lab_relpaths.append(lab_rel)
            test_relpaths.extend(tests)
            if pkg and pkg not in pkgs_seen:
                pkgs_seen.append(pkg)

            # Create convenient chapter-local section lab wrapper
            if lab_exists:
                slug = re.sub(r"[^a-z0-9]+", "_", r["original_title"].lower()).strip("_")[:36]
                wrapper = cdir / f"sec_{cnum:02d}_{s_idx:02d}_{slug}.py"
                wrapper.write_text(
                    f'#!/usr/bin/env python3\n'
                    f'"""Chapter {cnum}, Section {cnum}.{s_idx}: {r["original_title"]}\n'
                    f'Delegates cleanly to `{lab_rel}` (package: `shlh/{pkg or "core"}`).\n'
                    f'"""\n'
                    f'import os, runpy, sys\n'
                    f'from pathlib import Path\n\n'
                    f'REPO_ROOT = Path(__file__).resolve().parents[2]\n'
                    f'sys.path.insert(0, str(REPO_ROOT))\n'
                    f'os.chdir(REPO_ROOT)\n'
                    f'runpy.run_path(str(REPO_ROOT / "{lab_rel}"), run_name="__main__")\n',
                    encoding="utf-8",
                )

            unit_entries.append({
                "section": f"{cnum}.{s_idx}",
                "unit_id": r["original_unit_id"],
                "unit_num": uid,
                "title": r["original_title"],
                "pkg": pkg,
                "pkg_url": f"{REPO_URL}/tree/main/shlh/{pkg}" if pkg else f"{REPO_URL}/tree/main/shlh",
                "lab_rel": lab_rel if lab_exists else None,
                "lab_url": f"{REPO_URL}/blob/main/{lab_rel}" if lab_exists else None,
                "tests": tests,
                "test_urls": [f"{REPO_URL}/blob/main/{t}" for t in tests],
                "labs_family": r["laboratory_families"],
                "frameworks": r["decision_frameworks"],
            })

        # Write run_chapter.py runner
        runner_lines = [
            "#!/usr/bin/env python3",
            f'"""Run all companion labs for Chapter {cnum}: {ctitle}."""',
            "import os, subprocess, sys",
            "from pathlib import Path",
            "",
            "REPO_ROOT = Path(__file__).resolve().parents[2]",
            f"LABS = {json.dumps(lab_relpaths, indent=2)}",
            "",
            "def main() -> None:",
            "    env = dict(os.environ)",
            "    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')",
            "    for lab in LABS:",
            "        print(f'=== Running {lab} ===')",
            "        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)",
            f"    print('Chapter {cnum} labs completed successfully.')",
            "",
            "if __name__ == '__main__':",
            "    main()",
            "",
        ]
        (cdir / "run_chapter.py").write_text("\n".join(runner_lines), encoding="utf-8")

        # Write chapter README.md
        md = [
            f"# Chapter {cnum}: {ctitle}",
            "",
            f"Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter {cnum}** of *The Self-Hosted LLM Handbook*.",
            "",
            "## Quick Start",
            "",
            "```bash",
            f"# Run all Chapter {cnum} labs",
            f"python chapters/ch{cnum:02d}/run_chapter.py",
            "",
            f"# Run all Chapter {cnum} unit tests",
            f"PYTHONPATH=. pytest -q {' '.join(test_relpaths)}",
            "```",
            "",
            "## Section-by-Section Code Map",
            "",
            "| Section | Topic | Package | Lab Runner | Test Suite |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for ue in unit_entries:
            pkg_cell = f"[`shlh/{ue['pkg']}`](../../shlh/{ue['pkg']})" if ue["pkg"] else "—"
            lab_cell = f"[`{ue['lab_rel']}`](../../{ue['lab_rel']})" if ue["lab_rel"] else "—"
            t_cell = ", ".join(f"[`{Path(t).name}`](../../{t})" for t in ue["tests"]) or "—"
            md.append(f"| **{ue['section']}** | {ue['title']} | {pkg_cell} | {lab_cell} | {t_cell} |")
        md.append("")
        (cdir / "README.md").write_text("\n".join(md), encoding="utf-8")

        chapter_index[cnum] = {
            "chapter": cnum,
            "title": ctitle,
            "chapter_url": f"{REPO_URL}/tree/main/chapters/ch{cnum:02d}",
            "runner_url": f"{REPO_URL}/blob/main/chapters/ch{cnum:02d}/run_chapter.py",
            "packages": pkgs_seen,
            "tests": test_relpaths,
            "units": unit_entries,
        }

    # Save machine-readable map for build_consolidated_edition.py
    (CODE / "chapters" / "chapter_code_map.json").write_text(
        json.dumps(chapter_index, indent=2), encoding="utf-8"
    )

    # Update root README.md for companion-repo (clean 25-chapter map, zero draft/edition markers)
    readme = [
        "# The Self-Hosted LLM Handbook — Companion Code",
        "",
        "**Author:** Rajesh Ranjan Mahapatra · **Licence:** Apache-2.0 (code, labs, tests, synthetic fixtures)",
        "",
        "This repository contains the complete chapter-wise companion Python libraries (`shlh/`), deterministic Tier T0 CPU laboratories (`chapters/ch01`–`ch25` and `labs/`), synthetic running-case generators (Saffron Ledger Services, Nilgiri Labs, Aldermoor Health Data GmbH), and automated verification suite (**2,584 passing CPU tests**) for *The Self-Hosted LLM Handbook: From First Principles to Production-Scale Model Infrastructure*.",
        "",
        "> **Note:** This public repository contains companion code, laboratories, synthetic datasets, and build tooling **only**. Manuscript chapters, interview Q&A banks, EPUB, and PDF files are not stored here.",
        "",
        "## Quick Start",
        "",
        "```bash",
        "python3.12 -m venv .venv && source .venv/bin/activate",
        "pip install -e env/  # or install requirements: pytest numpy scipy pandas matplotlib lxml PyMuPDF==1.26.7 mcp==2.3.0 pyyaml httpx fastapi",
        "",
        "# Run a specific chapter's labs (Chapters 1–25)",
        "python chapters/ch01/run_chapter.py",
        "",
        "# Run the full Tier T0 CPU verification suite",
        "PYTHONPATH=. pytest -q -rs",
        "```",
        "",
        "## Chapter-Wise Companion Code (Chapters 1–25)",
        "",
    ]
    for _, part_title, ch_nums in PART_META:
        readme.append(f"### {part_title}")
        readme.append("")
        readme.append("| Chapter | Title | Chapter Folder | Core Packages |")
        readme.append("| :--- | :--- | :--- | :--- |")
        for cnum in ch_nums:
            ci = chapter_index[cnum]
            pkgs = ", ".join(f"`shlh/{p}`" for p in ci["packages"][:5])
            if len(ci["packages"]) > 5:
                pkgs += f" (+{len(ci['packages']) - 5} more)"
            readme.append(
                f"| **Chapter {cnum}** | {ci['title']} | "
                f"[`chapters/ch{cnum:02d}/`](chapters/ch{cnum:02d}/) | {pkgs or '—'} |"
            )
        readme.append("")

    (REPO / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"Built chapter-wise code layout for 25 chapters ({sum(len(v['units']) for v in chapter_index.values())} sections mapped).")
    return chapter_index


if __name__ == "__main__":
    build_chapterwise()
