#!/usr/bin/env python3
"""Run all companion labs for Chapter 24: AI FinOps, Capacity Planning and Performance Economics."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch24/run_ch24.py",
  "labs/ch25/run_ch25.py",
  "labs/ch26/run_ch26.py",
  "labs/ch28/run_ch28.py",
  "labs/ch84/run_ch84.py",
  "labs/ch99/run_ch99.py",
  "labs/ch102/run_ch102.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 24 labs completed successfully.')

if __name__ == '__main__':
    main()
