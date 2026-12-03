#!/usr/bin/env python3
"""Chapter 9, Section 9.1: Local retrieval-augmented generation
Delegates cleanly to `labs/ch17/run_ch17.py` (package: `shlh/rag`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch17/run_ch17.py"), run_name="__main__")
