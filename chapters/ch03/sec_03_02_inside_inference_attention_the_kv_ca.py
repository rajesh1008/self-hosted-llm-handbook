#!/usr/bin/env python3
"""Chapter 3, Section 3.2: Inside inference: attention, the KV cache, prefill and decode
Delegates cleanly to `labs/ch08/run_ch08.py` (package: `shlh/attn`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch08/run_ch08.py"), run_name="__main__")
