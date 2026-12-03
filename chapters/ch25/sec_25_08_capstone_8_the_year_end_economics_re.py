#!/usr/bin/env python3
"""Chapter 25, Section 25.8: Capstone 8: the year-end economics review
Delegates cleanly to `labs/ch111/run_ch111.py` (package: `shlh/cap8_econreview`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch111/run_ch111.py"), run_name="__main__")
