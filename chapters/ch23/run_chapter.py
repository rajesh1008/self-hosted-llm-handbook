#!/usr/bin/env python3
"""Run all companion labs for Chapter 23: Production Engineering, Observability, SRE and Disaster Recovery."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch94/run_ch94.py",
  "labs/ch96/run_ch96.py",
  "labs/ch97/run_ch97.py",
  "labs/ch98/run_ch98.py",
  "labs/ch103/run_ch103.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 23 labs completed successfully.')

if __name__ == '__main__':
    main()
