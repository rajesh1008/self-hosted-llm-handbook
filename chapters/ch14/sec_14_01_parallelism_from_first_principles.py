#!/usr/bin/env python3
"""Chapter 14, Section 14.1: Parallelism from first principles
Delegates cleanly to `labs/ch48/run_ch48.py` (package: `shlh/parallelism`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch48/run_ch48.py"), run_name="__main__")
