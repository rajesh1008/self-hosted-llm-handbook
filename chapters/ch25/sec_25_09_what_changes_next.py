#!/usr/bin/env python3
"""Chapter 25, Section 25.9: What changes next
Delegates cleanly to `labs/ch112/run_ch112.py` (package: `shlh/cap_future`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch112/run_ch112.py"), run_name="__main__")
