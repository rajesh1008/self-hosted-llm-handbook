#!/usr/bin/env python3
"""Chapter 25, Section 25.5: Capstone 5: the specialised fleet
Delegates cleanly to `labs/ch108/run_ch108.py` (package: `shlh/cap5_fleet`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch108/run_ch108.py"), run_name="__main__")
