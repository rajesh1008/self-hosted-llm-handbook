#!/usr/bin/env python3
"""Chapter 8, Section 8.2: Beyond text: vision, documents, speech, embeddings and rerankers
Delegates cleanly to `labs/ch34/run_ch34.py` (package: `shlh/multimodal`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch34/run_ch34.py"), run_name="__main__")
