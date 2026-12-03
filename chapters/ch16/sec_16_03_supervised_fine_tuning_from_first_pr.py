#!/usr/bin/env python3
"""Chapter 16, Section 16.3: Supervised fine-tuning from first principles
Delegates cleanly to `labs/ch55/run_ch55.py` (package: `shlh/sftmath`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch55/run_ch55.py"), run_name="__main__")
