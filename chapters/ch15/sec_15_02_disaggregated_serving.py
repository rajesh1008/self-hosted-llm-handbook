#!/usr/bin/env python3
"""Chapter 15, Section 15.2: Disaggregated serving
Delegates cleanly to `labs/ch51/run_ch51.py` (package: `shlh/disagg`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch51/run_ch51.py"), run_name="__main__")
