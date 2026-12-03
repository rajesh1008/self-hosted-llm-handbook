#!/usr/bin/env python3
"""Chapter 24, Section 24.7: Energy, power and sustainability
Delegates cleanly to `labs/ch102/run_ch102.py` (package: `shlh/energy`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch102/run_ch102.py"), run_name="__main__")
