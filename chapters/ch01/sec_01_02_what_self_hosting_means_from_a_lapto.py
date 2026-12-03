#!/usr/bin/env python3
"""Chapter 1, Section 1.2: What self-hosting means: from a laptop to a sovereign cluster
Delegates cleanly to `labs/ch02/run_ch02.py` (package: `shlh/calculators`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch02/run_ch02.py"), run_name="__main__")
