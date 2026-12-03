#!/usr/bin/env python3
"""Run all companion labs for Chapter 2: Model Selection, Open Weights, Licensing and Sovereignty."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch05/run_ch05.py",
  "labs/ch06/run_ch06.py",
  "labs/ch31/run_ch31.py",
  "labs/ch33/run_ch33.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 2 labs completed successfully.')

if __name__ == '__main__':
    main()
