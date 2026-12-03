#!/usr/bin/env python3
"""Chapter 6, Section 6.2: llama.cpp, GGUF and LM Studio: down to the metal
Delegates cleanly to `labs/ch12/run_ch12.py` (package: `shlh/gguf`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch12/run_ch12.py"), run_name="__main__")
