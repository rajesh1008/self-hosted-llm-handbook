#!/usr/bin/env python3
"""Run all companion labs for Chapter 25: Enterprise Reference Architectures and End-to-End Implementation."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch104/run_ch104.py",
  "labs/ch105/run_ch105.py",
  "labs/ch106/run_ch106.py",
  "labs/ch107/run_ch107.py",
  "labs/ch108/run_ch108.py",
  "labs/ch109/run_ch109.py",
  "labs/ch110/run_ch110.py",
  "labs/ch111/run_ch111.py",
  "labs/ch112/run_ch112.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 25 labs completed successfully.')

if __name__ == '__main__':
    main()
