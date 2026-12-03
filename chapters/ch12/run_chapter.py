#!/usr/bin/env python3
"""Run all companion labs for Chapter 12: Quantisation, Compression and Memory Optimisation."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch45/run_ch45.py",
  "labs/ch46/run_ch46.py",
  "labs/ch47/run_ch47.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 12 labs completed successfully.')

if __name__ == '__main__':
    main()
