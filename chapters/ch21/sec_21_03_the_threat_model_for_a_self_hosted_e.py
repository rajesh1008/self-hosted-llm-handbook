#!/usr/bin/env python3
"""Chapter 21, Section 21.3: The threat model for a self-hosted estate
Delegates cleanly to `labs/ch87/run_ch87.py` (package: `shlh/threatmodel`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch87/run_ch87.py"), run_name="__main__")
