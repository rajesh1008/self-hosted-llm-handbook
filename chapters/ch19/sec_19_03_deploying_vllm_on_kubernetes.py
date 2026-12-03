#!/usr/bin/env python3
"""Chapter 19, Section 19.3: Deploying vLLM on Kubernetes
Delegates cleanly to `labs/ch73/run_ch73.py` (package: `shlh/k8svllm`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch73/run_ch73.py"), run_name="__main__")
