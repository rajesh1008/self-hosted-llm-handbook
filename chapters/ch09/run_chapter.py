#!/usr/bin/env python3
"""Run all companion labs for Chapter 9: Retrieval-Augmented Generation and Context Engineering."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch17/run_ch17.py",
  "labs/ch63/run_ch63.py",
  "labs/ch70/run_ch70.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 9 labs completed successfully.')

if __name__ == '__main__':
    main()
