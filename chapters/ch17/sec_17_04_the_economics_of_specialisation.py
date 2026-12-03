#!/usr/bin/env python3
"""Chapter 17, Section 17.4: The economics of specialisation
Delegates cleanly to `labs/ch64/run_ch64.py` (package: `shlh/spececon`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch64/run_ch64.py"), run_name="__main__")
