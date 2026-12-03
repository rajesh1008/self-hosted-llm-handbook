#!/usr/bin/env python3
"""Chapter 7, Section 7.2: Your first private application
Delegates cleanly to `labs/ch15/run_ch15.py` (package: `shlh/app`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch15/run_ch15.py"), run_name="__main__")
