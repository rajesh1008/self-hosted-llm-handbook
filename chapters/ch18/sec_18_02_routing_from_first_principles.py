#!/usr/bin/env python3
"""Chapter 18, Section 18.2: Routing from first principles
Delegates cleanly to `labs/ch65/run_ch65.py` (package: `shlh/routing`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch65/run_ch65.py"), run_name="__main__")
