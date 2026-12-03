#!/usr/bin/env python3
"""Chapter 1, Section 1.1: The token bill: discovering what language models actually cost you
Delegates cleanly to `labs/ch01/run_ch01.py` (package: `shlh/calculators`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch01/run_ch01.py"), run_name="__main__")
