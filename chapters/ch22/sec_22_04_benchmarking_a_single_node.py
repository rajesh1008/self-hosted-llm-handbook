#!/usr/bin/env python3
"""Chapter 22, Section 22.4: Benchmarking a single node
Delegates cleanly to `labs/ch41/run_ch41.py` (package: `shlh/nodebench`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch41/run_ch41.py"), run_name="__main__")
