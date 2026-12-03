#!/usr/bin/env python3
"""Chapter 12, Section 12.2: Post-training quantisation and its true cost
Delegates cleanly to `labs/ch46/run_ch46.py` (package: `shlh/ptq`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch46/run_ch46.py"), run_name="__main__")
