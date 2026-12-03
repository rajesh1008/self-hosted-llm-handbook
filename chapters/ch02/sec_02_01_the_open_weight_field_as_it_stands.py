#!/usr/bin/env python3
"""Chapter 2, Section 2.1: The open-weight field as it stands
Delegates cleanly to `labs/ch05/run_ch05.py` (package: `shlh/field`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch05/run_ch05.py"), run_name="__main__")
