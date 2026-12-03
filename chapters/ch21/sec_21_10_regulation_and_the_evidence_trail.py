#!/usr/bin/env python3
"""Chapter 21, Section 21.10: Regulation and the evidence trail
Delegates cleanly to `labs/ch101/run_ch101.py` (package: `shlh/regulation`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch101/run_ch101.py"), run_name="__main__")
