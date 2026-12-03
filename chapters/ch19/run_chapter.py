#!/usr/bin/env python3
"""Run all companion labs for Chapter 19: Containers, Kubernetes and Cloud-Native Model Serving."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch71/run_ch71.py",
  "labs/ch72/run_ch72.py",
  "labs/ch73/run_ch73.py",
  "labs/ch75/run_ch75.py",
  "labs/ch76/run_ch76.py",
  "labs/ch77/run_ch77.py",
  "labs/ch78/run_ch78.py",
  "labs/ch79/run_ch79.py",
  "labs/ch85/run_ch85.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 19 labs completed successfully.')

if __name__ == '__main__':
    main()
