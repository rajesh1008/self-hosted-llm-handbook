#!/usr/bin/env python3
"""Chapter 21, Section 21.4: Perimeter, egress control and air-gapped deployment
Delegates cleanly to `labs/ch88/run_ch88.py` (package: `shlh/airgap`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch88/run_ch88.py"), run_name="__main__")
