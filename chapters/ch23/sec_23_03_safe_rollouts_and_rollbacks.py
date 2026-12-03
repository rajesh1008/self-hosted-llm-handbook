#!/usr/bin/env python3
"""Chapter 23, Section 23.3: Safe rollouts and rollbacks
Delegates cleanly to `labs/ch97/run_ch97.py` (package: `shlh/rollouts`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch97/run_ch97.py"), run_name="__main__")
