#!/usr/bin/env python3
"""Chapter 6, Section 6.3: MLX and mlx-lm
Delegates cleanly to `labs/ch13/run_ch13.py` (package: `shlh/mlxq`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch13/run_ch13.py"), run_name="__main__")
