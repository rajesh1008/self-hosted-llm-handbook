#!/usr/bin/env python3
"""Chapter 24, Section 24.6: FinOps for self-hosted inference
Delegates cleanly to `labs/ch99/run_ch99.py` (package: `shlh/finops`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch99/run_ch99.py"), run_name="__main__")
