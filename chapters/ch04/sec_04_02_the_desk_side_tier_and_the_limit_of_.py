#!/usr/bin/env python3
"""Chapter 4, Section 4.2: The desk-side tier and the limit of one machine
Delegates cleanly to `labs/ch20/run_ch20.py` (package: `shlh/deskside`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch20/run_ch20.py"), run_name="__main__")
