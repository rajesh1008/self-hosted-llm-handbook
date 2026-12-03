#!/usr/bin/env python3
"""Chapter 23, Section 23.1: Observability for inference
Delegates cleanly to `labs/ch94/run_ch94.py` (package: `shlh/observability`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch94/run_ch94.py"), run_name="__main__")
