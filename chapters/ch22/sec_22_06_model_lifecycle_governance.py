#!/usr/bin/env python3
"""Chapter 22, Section 22.6: Model lifecycle governance
Delegates cleanly to `labs/ch100/run_ch100.py` (package: `shlh/lifecycle`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch100/run_ch100.py"), run_name="__main__")
