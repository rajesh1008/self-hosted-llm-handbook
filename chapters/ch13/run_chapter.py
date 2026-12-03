#!/usr/bin/env python3
"""Run all companion labs for Chapter 13: High-Performance Inference with vLLM, SGLang and TensorRT-LLM."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch35/run_ch35.py",
  "labs/ch36/run_ch36.py",
  "labs/ch37/run_ch37.py",
  "labs/ch38/run_ch38.py",
  "labs/ch39/run_ch39.py",
  "labs/ch42/run_ch42.py",
  "labs/ch43/run_ch43.py",
  "labs/ch44/run_ch44.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 13 labs completed successfully.')

if __name__ == '__main__':
    main()
