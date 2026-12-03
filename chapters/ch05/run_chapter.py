#!/usr/bin/env python3
"""Run all companion labs for Chapter 5: Professional Local Development on macOS, Windows and Linux."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch10/run_ch10.py",
  "labs/ch19/run_ch19.py",
  "labs/ch27/run_ch27.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 5 labs completed successfully.')

if __name__ == '__main__':
    main()
