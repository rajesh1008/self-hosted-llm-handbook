#!/usr/bin/env python3
"""Chapter 13, Section 13.1: Your first vLLM endpoint
Delegates cleanly to `labs/ch35/run_ch35.py` (package: `shlh/vllmserve`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch35/run_ch35.py"), run_name="__main__")
