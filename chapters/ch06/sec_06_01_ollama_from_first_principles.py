#!/usr/bin/env python3
"""Chapter 6, Section 6.1: Ollama from first principles
Delegates cleanly to `labs/ch11/run_ch11.py` (package: `shlh/ollama`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch11/run_ch11.py"), run_name="__main__")
