#!/usr/bin/env python3
"""Run all companion labs for Chapter 18: Specialised Models, Model Routing and Heterogeneous Fleets."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch61/run_ch61.py",
  "labs/ch65/run_ch65.py",
  "labs/ch66/run_ch66.py",
  "labs/ch67/run_ch67.py",
  "labs/ch68/run_ch68.py",
  "labs/ch69/run_ch69.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 18 labs completed successfully.')

if __name__ == '__main__':
    main()
