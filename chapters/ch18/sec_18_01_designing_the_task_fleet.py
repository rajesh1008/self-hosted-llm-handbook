#!/usr/bin/env python3
"""Chapter 18, Section 18.1: Designing the task fleet
Delegates cleanly to `labs/ch61/run_ch61.py` (package: `shlh/taskfleet`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch61/run_ch61.py"), run_name="__main__")
