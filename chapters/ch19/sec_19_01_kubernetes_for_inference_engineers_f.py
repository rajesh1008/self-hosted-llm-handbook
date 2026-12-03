#!/usr/bin/env python3
"""Chapter 19, Section 19.1: Kubernetes for inference engineers, from first principles
Delegates cleanly to `labs/ch71/run_ch71.py` (package: `shlh/k8score`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch71/run_ch71.py"), run_name="__main__")
