#!/usr/bin/env python3
"""Chapter 25, Section 25.6: Capstone 6: the sovereign and air-gapped deployment
Delegates cleanly to `labs/ch109/run_ch109.py` (package: `shlh/cap6_sovereign`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch109/run_ch109.py"), run_name="__main__")
