#!/usr/bin/env python3
"""Chapter 14, Section 14.2: Multi-GPU and multi-node serving
Delegates cleanly to `labs/ch49/run_ch49.py` (package: `shlh/multinode`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch49/run_ch49.py"), run_name="__main__")
