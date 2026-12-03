#!/usr/bin/env python3
"""Chapter 24, Section 24.5: Metering, chargeback and token budgets
Delegates cleanly to `labs/ch84/run_ch84.py` (package: `shlh/metering`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch84/run_ch84.py"), run_name="__main__")
