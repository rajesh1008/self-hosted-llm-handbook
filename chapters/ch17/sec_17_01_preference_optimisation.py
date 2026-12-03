#!/usr/bin/env python3
"""Chapter 17, Section 17.1: Preference optimisation
Delegates cleanly to `labs/ch57/run_ch57.py` (package: `shlh/prefopt`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch57/run_ch57.py"), run_name="__main__")
