#!/usr/bin/env python3
"""Chapter 17, Section 17.3: Distillation: teaching small models from large ones
Delegates cleanly to `labs/ch59/run_ch59.py` (package: `shlh/distill`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch59/run_ch59.py"), run_name="__main__")
