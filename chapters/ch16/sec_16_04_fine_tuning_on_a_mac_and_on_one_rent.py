#!/usr/bin/env python3
"""Chapter 16, Section 16.4: Fine-tuning on a Mac and on one rented GPU
Delegates cleanly to `labs/ch56/run_ch56.py` (package: `shlh/finetuneops`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch56/run_ch56.py"), run_name="__main__")
