#!/usr/bin/env python3
"""Run all companion labs for Chapter 15: Advanced Serving, Scheduling and Disaggregated Inference."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch40/run_ch40.py",
  "labs/ch51/run_ch51.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 15 labs completed successfully.')

if __name__ == '__main__':
    main()
