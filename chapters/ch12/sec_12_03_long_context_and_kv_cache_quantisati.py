#!/usr/bin/env python3
"""Chapter 12, Section 12.3: Long context and KV-cache quantisation
Delegates cleanly to `labs/ch47/run_ch47.py` (package: `shlh/longctx`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch47/run_ch47.py"), run_name="__main__")
