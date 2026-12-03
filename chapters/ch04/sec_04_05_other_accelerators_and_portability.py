#!/usr/bin/env python3
"""Chapter 4, Section 4.5: Other accelerators and portability
Delegates cleanly to `labs/ch52/run_ch52.py` (package: `shlh/altaccel`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch52/run_ch52.py"), run_name="__main__")
