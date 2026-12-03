#!/usr/bin/env python3
"""Chapter 12, Section 12.1: Number formats from first principles
Delegates cleanly to `labs/ch45/run_ch45.py` (package: `shlh/numformats`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch45/run_ch45.py"), run_name="__main__")
