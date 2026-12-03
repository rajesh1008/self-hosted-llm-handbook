#!/usr/bin/env python3
"""Chapter 13, Section 13.2: Inside a modern inference engine
Delegates cleanly to `labs/ch36/run_ch36.py` (package: `shlh/enginecore`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch36/run_ch36.py"), run_name="__main__")
