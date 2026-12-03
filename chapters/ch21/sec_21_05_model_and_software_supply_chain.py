#!/usr/bin/env python3
"""Chapter 21, Section 21.5: Model and software supply chain
Delegates cleanly to `labs/ch89/run_ch89.py` (package: `shlh/supplychain`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch89/run_ch89.py"), run_name="__main__")
