#!/usr/bin/env python3
"""Chapter 24, Section 24.4: Capacity planning
Delegates cleanly to `labs/ch28/run_ch28.py` (package: `shlh/capacity`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch28/run_ch28.py"), run_name="__main__")
