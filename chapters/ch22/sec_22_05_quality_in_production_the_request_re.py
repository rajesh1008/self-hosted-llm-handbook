#!/usr/bin/env python3
"""Chapter 22, Section 22.5: Quality in production: the request record, monitoring and drift
Delegates cleanly to `labs/ch95/run_ch95.py` (package: `shlh/proddrift`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch95/run_ch95.py"), run_name="__main__")
