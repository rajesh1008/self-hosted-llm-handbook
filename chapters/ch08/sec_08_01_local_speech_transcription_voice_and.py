#!/usr/bin/env python3
"""Chapter 8, Section 8.1: Local speech: transcription, voice and the audio pipeline
Delegates cleanly to `labs/ch16/run_ch16.py` (package: `shlh/audio`).
"""
import os, runpy, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
runpy.run_path(str(REPO_ROOT / "labs/ch16/run_ch16.py"), run_name="__main__")
