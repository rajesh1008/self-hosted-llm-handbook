#!/usr/bin/env python3
"""Chapter 23, Section 23.2: SLOs, error budgets and on-call
Delegates cleanly to `labs/ch96/run_ch96.py` (package: `shlh/slosre`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch96/run_ch96.py"), run_name="__main__")
