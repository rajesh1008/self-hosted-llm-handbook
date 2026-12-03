#!/usr/bin/env python3
"""Chapter 18, Section 18.6: Measuring the split
Delegates cleanly to `labs/ch69/run_ch69.py` (package: `shlh/splitmeas`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch69/run_ch69.py"), run_name="__main__")
