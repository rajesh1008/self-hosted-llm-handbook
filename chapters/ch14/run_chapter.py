#!/usr/bin/env python3
"""Run all companion labs for Chapter 14: Distributed Inference, Parallelism and Communication."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch48/run_ch48.py",
  "labs/ch49/run_ch49.py",
  "labs/ch50/run_ch50.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 14 labs completed successfully.')

if __name__ == '__main__':
    main()
