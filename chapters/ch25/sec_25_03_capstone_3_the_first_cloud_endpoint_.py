#!/usr/bin/env python3
"""Chapter 25, Section 25.3: Capstone 3: the first cloud endpoint with proof
Delegates cleanly to `labs/ch106/run_ch106.py` (package: `shlh/cap3_cloud`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch106/run_ch106.py"), run_name="__main__")
