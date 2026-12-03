#!/usr/bin/env python3
"""Run all companion labs for Chapter 3: Transformer Architecture and Language Model Internals."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch07/run_ch07.py",
  "labs/ch08/run_ch08.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 3 labs completed successfully.')

if __name__ == '__main__':
    main()
