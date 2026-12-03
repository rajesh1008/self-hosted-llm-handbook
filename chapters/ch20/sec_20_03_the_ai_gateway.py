#!/usr/bin/env python3
"""Chapter 20, Section 20.3: The AI gateway
Delegates cleanly to `labs/ch81/run_ch81.py` (package: `shlh/aigateway`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch81/run_ch81.py"), run_name="__main__")
