#!/usr/bin/env python3
"""Chapter 19, Section 19.4: Inference-aware routing with the Gateway API Inference Extension
Delegates cleanly to `labs/ch75/run_ch75.py` (package: `shlh/gaie`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch75/run_ch75.py"), run_name="__main__")
