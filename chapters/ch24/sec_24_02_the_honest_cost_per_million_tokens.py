#!/usr/bin/env python3
"""Chapter 24, Section 24.2: The honest cost per million tokens
Delegates cleanly to `labs/ch25/run_ch25.py` (package: `shlh/tokencost`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch25/run_ch25.py"), run_name="__main__")
