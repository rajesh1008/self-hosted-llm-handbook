#!/usr/bin/env python3
"""Chapter 20, Section 20.1: Model weights logistics and cold starts
Delegates cleanly to `labs/ch74/run_ch74.py` (package: `shlh/weightlog`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch74/run_ch74.py"), run_name="__main__")
