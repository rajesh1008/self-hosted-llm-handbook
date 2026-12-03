#!/usr/bin/env python3
"""Chapter 21, Section 21.6: Protecting weights, adapters and training data
Delegates cleanly to `labs/ch90/run_ch90.py` (package: `shlh/confidential`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch90/run_ch90.py"), run_name="__main__")
