#!/usr/bin/env python3
"""Chapter 4, Section 4.4: Throughput and latency arithmetic
Delegates cleanly to `labs/ch23/run_ch23.py` (package: `shlh/roofline`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch23/run_ch23.py"), run_name="__main__")
