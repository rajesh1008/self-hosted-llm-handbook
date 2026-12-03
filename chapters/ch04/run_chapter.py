#!/usr/bin/env python3
"""Run all companion labs for Chapter 4: Hardware Architecture, Memory and Compute."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch09/run_ch09.py",
  "labs/ch20/run_ch20.py",
  "labs/ch22/run_ch22.py",
  "labs/ch23/run_ch23.py",
  "labs/ch52/run_ch52.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 4 labs completed successfully.')

if __name__ == '__main__':
    main()
