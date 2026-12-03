#!/usr/bin/env python3
"""Chapter 22, Section 22.1: The golden set: an evaluation built from your own work
Delegates cleanly to `labs/ch29/run_ch29.py` (package: `shlh/goldenset`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch29/run_ch29.py"), run_name="__main__")
