#!/usr/bin/env python3
"""Chapter 19, Section 19.5: llm-d and the well-lit paths
Delegates cleanly to `labs/ch76/run_ch76.py` (package: `shlh/llmd`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch76/run_ch76.py"), run_name="__main__")
