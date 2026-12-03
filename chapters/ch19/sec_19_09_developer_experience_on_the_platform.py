#!/usr/bin/env python3
"""Chapter 19, Section 19.9: Developer experience on the platform
Delegates cleanly to `labs/ch85/run_ch85.py` (package: `shlh/devexp`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch85/run_ch85.py"), run_name="__main__")
