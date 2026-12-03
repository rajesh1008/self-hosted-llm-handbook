#!/usr/bin/env python3
"""Chapter 25, Section 25.2: Capstone 2: the team box
Delegates cleanly to `labs/ch105/run_ch105.py` (package: `shlh/cap2_teambox`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch105/run_ch105.py"), run_name="__main__")
