#!/usr/bin/env python3
"""Chapter 10, Section 10.2: Serving agents at platform scale
Delegates cleanly to `labs/ch86/run_ch86.py` (package: `shlh/platformagents`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch86/run_ch86.py"), run_name="__main__")
