#!/usr/bin/env python3
"""Chapter 10, Section 10.1: Local agents, tools and MCP
Delegates cleanly to `labs/ch18/run_ch18.py` (package: `shlh/agent`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch18/run_ch18.py"), run_name="__main__")
