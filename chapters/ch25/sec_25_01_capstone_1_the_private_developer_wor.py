#!/usr/bin/env python3
"""Chapter 25, Section 25.1: Capstone 1: the private developer workstation
Delegates cleanly to `labs/ch104/run_ch104.py` (package: `shlh/cap1_workstation`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch104/run_ch104.py"), run_name="__main__")
