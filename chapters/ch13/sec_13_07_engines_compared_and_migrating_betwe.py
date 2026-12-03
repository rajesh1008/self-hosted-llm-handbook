#!/usr/bin/env python3
"""Chapter 13, Section 13.7: Engines compared, and migrating between them
Delegates cleanly to `labs/ch43/run_ch43.py` (package: `shlh/engcompare`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch43/run_ch43.py"), run_name="__main__")
