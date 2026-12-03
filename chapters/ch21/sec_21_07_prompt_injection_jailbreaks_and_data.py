#!/usr/bin/env python3
"""Chapter 21, Section 21.7: Prompt injection, jailbreaks and data extraction
Delegates cleanly to `labs/ch91/run_ch91.py` (package: `shlh/promptsec`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch91/run_ch91.py"), run_name="__main__")
