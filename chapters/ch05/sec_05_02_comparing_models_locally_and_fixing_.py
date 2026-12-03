#!/usr/bin/env python3
"""Chapter 5, Section 5.2: Comparing models locally and fixing what breaks
Delegates cleanly to `labs/ch19/run_ch19.py` (package: `shlh/localbench`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch19/run_ch19.py"), run_name="__main__")
