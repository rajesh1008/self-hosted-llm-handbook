#!/usr/bin/env python3
"""Chapter 22, Section 22.2: Benchmarks, leaderboards and what they cannot tell you
Delegates cleanly to `labs/ch30/run_ch30.py` (package: `shlh/benchcritique`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch30/run_ch30.py"), run_name="__main__")
