#!/usr/bin/env python3
"""Chapter 3, Section 3.1: How a language model makes a token
Delegates cleanly to `labs/ch07/run_ch07.py` (package: `shlh/token`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch07/run_ch07.py"), run_name="__main__")
