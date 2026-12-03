#!/usr/bin/env python3
"""Chapter 19, Section 19.7: Autoscaling language models
Delegates cleanly to `labs/ch78/run_ch78.py` (package: `shlh/k8sscale`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch78/run_ch78.py"), run_name="__main__")
