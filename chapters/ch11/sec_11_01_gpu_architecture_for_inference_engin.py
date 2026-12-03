#!/usr/bin/env python3
"""Chapter 11, Section 11.1: GPU architecture for inference engineers
Delegates cleanly to `labs/ch21/run_ch21.py` (package: `shlh/gpuarch`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch21/run_ch21.py"), run_name="__main__")
