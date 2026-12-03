#!/usr/bin/env python3
"""Run all companion labs for Chapter 1: Self-Hosted LLMs: Foundations, Strategy and Economics."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch01/run_ch01.py",
  "labs/ch02/run_ch02.py",
  "labs/ch03/run_ch03.py",
  "labs/ch04/run_ch04.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 1 labs completed successfully.')

if __name__ == '__main__':
    main()
