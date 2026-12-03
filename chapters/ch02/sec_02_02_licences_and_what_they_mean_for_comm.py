#!/usr/bin/env python3
"""Chapter 2, Section 2.2: Licences and what they mean for commercial deployment
Delegates cleanly to `labs/ch06/run_ch06.py` (package: `shlh/licence`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch06/run_ch06.py"), run_name="__main__")
