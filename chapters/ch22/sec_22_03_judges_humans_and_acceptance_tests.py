#!/usr/bin/env python3
"""Chapter 22, Section 22.3: Judges, humans and acceptance tests
Delegates cleanly to `labs/ch32/run_ch32.py` (package: `shlh/judges`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch32/run_ch32.py"), run_name="__main__")
