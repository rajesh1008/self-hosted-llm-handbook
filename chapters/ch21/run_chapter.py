#!/usr/bin/env python3
"""Run all companion labs for Chapter 21: Security, Privacy, Sovereignty and Confidential Computing."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch82/run_ch82.py",
  "labs/ch83/run_ch83.py",
  "labs/ch87/run_ch87.py",
  "labs/ch88/run_ch88.py",
  "labs/ch89/run_ch89.py",
  "labs/ch90/run_ch90.py",
  "labs/ch91/run_ch91.py",
  "labs/ch92/run_ch92.py",
  "labs/ch93/run_ch93.py",
  "labs/ch101/run_ch101.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 21 labs completed successfully.')

if __name__ == '__main__':
    main()
