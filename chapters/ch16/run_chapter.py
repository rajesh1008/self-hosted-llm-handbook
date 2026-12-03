#!/usr/bin/env python3
"""Run all companion labs for Chapter 16: Fine-Tuning, Supervised Learning, LoRA and QLoRA."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch53/run_ch53.py",
  "labs/ch54/run_ch54.py",
  "labs/ch55/run_ch55.py",
  "labs/ch56/run_ch56.py",
  "labs/ch60/run_ch60.py",
  "labs/ch62/run_ch62.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 16 labs completed successfully.')

if __name__ == '__main__':
    main()
