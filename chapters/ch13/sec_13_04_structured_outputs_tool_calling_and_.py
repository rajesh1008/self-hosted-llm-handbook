#!/usr/bin/env python3
"""Chapter 13, Section 13.4: Structured outputs, tool calling and reasoning at the server
Delegates cleanly to `labs/ch38/run_ch38.py` (package: `shlh/structured`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch38/run_ch38.py"), run_name="__main__")
