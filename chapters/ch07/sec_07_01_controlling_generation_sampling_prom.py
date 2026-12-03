#!/usr/bin/env python3
"""Chapter 7, Section 7.1: Controlling generation: sampling, prompts, templates and structure
Delegates cleanly to `labs/ch14/run_ch14.py` (package: `shlh/gen`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch14/run_ch14.py"), run_name="__main__")
