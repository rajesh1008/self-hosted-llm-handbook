#!/usr/bin/env python3
"""Chapter 1, Section 1.3: The self-host decision: privacy, cost, control, latency, capability, and when not to
Delegates cleanly to `labs/ch03/run_ch03.py` (package: `shlh/decide`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch03/run_ch03.py"), run_name="__main__")
