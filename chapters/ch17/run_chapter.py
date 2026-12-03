#!/usr/bin/env python3
"""Run all companion labs for Chapter 17: Preference Optimisation, Reinforcement Learning and Distillation."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch57/run_ch57.py",
  "labs/ch58/run_ch58.py",
  "labs/ch59/run_ch59.py",
  "labs/ch64/run_ch64.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 17 labs completed successfully.')

if __name__ == '__main__':
    main()
