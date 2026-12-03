#!/usr/bin/env python3
"""Chapter 25, Section 25.7: Capstone 7: a year in production
Delegates cleanly to `labs/ch110/run_ch110.py` (package: `shlh/cap7_prodyear`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch110/run_ch110.py"), run_name="__main__")
