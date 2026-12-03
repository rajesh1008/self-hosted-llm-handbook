#!/usr/bin/env python3
"""Chapter 15, Section 15.1: Speculative decoding
Delegates cleanly to `labs/ch40/run_ch40.py` (package: `shlh/specdecode`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch40/run_ch40.py"), run_name="__main__")
