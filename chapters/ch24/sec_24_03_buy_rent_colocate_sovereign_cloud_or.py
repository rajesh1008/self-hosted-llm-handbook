#!/usr/bin/env python3
"""Chapter 24, Section 24.3: Buy, rent, colocate, sovereign cloud — or keep the API
Delegates cleanly to `labs/ch26/run_ch26.py` (package: `shlh/sourcing`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch26/run_ch26.py"), run_name="__main__")
