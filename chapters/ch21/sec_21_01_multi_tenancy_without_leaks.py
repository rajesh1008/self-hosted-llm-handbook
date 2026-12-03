#!/usr/bin/env python3
"""Chapter 21, Section 21.1: Multi-tenancy without leaks
Delegates cleanly to `labs/ch82/run_ch82.py` (package: `shlh/tenancy`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch82/run_ch82.py"), run_name="__main__")
