#!/usr/bin/env python3
"""Chapter 2, Section 2.4: Small language models and the size ladder
Delegates cleanly to `labs/ch33/run_ch33.py` (package: `shlh/sizeladder`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch33/run_ch33.py"), run_name="__main__")
