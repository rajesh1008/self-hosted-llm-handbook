#!/usr/bin/env python3
"""Chapter 5, Section 5.1: A professional local environment
Delegates cleanly to `labs/ch10/run_ch10.py` (package: `shlh/platformteam`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch10/run_ch10.py"), run_name="__main__")
