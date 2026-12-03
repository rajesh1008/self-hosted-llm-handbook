#!/usr/bin/env python3
"""Chapter 25, Section 25.4: Capstone 4: the company AI endpoint on Kubernetes
Delegates cleanly to `labs/ch107/run_ch107.py` (package: `shlh/cap4_k8s`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch107/run_ch107.py"), run_name="__main__")
