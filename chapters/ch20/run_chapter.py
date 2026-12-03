#!/usr/bin/env python3
"""Run all companion labs for Chapter 20: Infrastructure as Code, Networking and Storage."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch74/run_ch74.py",
  "labs/ch80/run_ch80.py",
  "labs/ch81/run_ch81.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 20 labs completed successfully.')

if __name__ == '__main__':
    main()
