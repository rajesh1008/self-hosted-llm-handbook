#!/usr/bin/env python3
"""Chapter 18, Section 18.5: Fallback, degradation and multi-provider failover
Delegates cleanly to `labs/ch68/run_ch68.py` (package: `shlh/failover`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch68/run_ch68.py"), run_name="__main__")
