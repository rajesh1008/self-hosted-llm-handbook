#!/usr/bin/env python3
"""Run all companion labs for Chapter 22: Evaluation, Benchmarking and Model Governance."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch29/run_ch29.py",
  "labs/ch30/run_ch30.py",
  "labs/ch32/run_ch32.py",
  "labs/ch41/run_ch41.py",
  "labs/ch95/run_ch95.py",
  "labs/ch100/run_ch100.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 22 labs completed successfully.')

if __name__ == '__main__':
    main()
