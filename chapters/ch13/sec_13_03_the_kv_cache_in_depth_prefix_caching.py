#!/usr/bin/env python3
"""Chapter 13, Section 13.3: The KV cache in depth: prefix caching and offloading tiers
Delegates cleanly to `labs/ch37/run_ch37.py` (package: `shlh/kvcache`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch37/run_ch37.py"), run_name="__main__")
