#!/usr/bin/env python3
"""Chapter 20, Section 20.2: Managed Kubernetes, neoclouds and bare metal
Delegates cleanly to `labs/ch80/run_ch80.py` (package: `shlh/iaccluster`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch80/run_ch80.py"), run_name="__main__")
