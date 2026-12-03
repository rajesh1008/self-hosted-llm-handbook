#!/usr/bin/env python3
"""Chapter 19, Section 19.8: Multi-cluster, multi-region and hybrid estates
Delegates cleanly to `labs/ch79/run_ch79.py` (package: `shlh/multicluster`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch79/run_ch79.py"), run_name="__main__")
