#!/usr/bin/env python3
"""Chapter 4, Section 4.3: The memory budget
Delegates cleanly to `labs/ch22/run_ch22.py` (package: `shlh/membudget`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch22/run_ch22.py"), run_name="__main__")
