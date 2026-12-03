#!/usr/bin/env python3
"""Chapter 18, Section 18.4: Egress policy: what may leave and how
Delegates cleanly to `labs/ch67/run_ch67.py` (package: `shlh/egress`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch67/run_ch67.py"), run_name="__main__")
