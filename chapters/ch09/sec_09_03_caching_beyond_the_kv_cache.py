#!/usr/bin/env python3
"""Chapter 9, Section 9.3: Caching beyond the KV cache
Delegates cleanly to `labs/ch70/run_ch70.py` (package: `shlh/semcache`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch70/run_ch70.py"), run_name="__main__")
