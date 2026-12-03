#!/usr/bin/env python3
"""Run all companion labs for Chapter 10: Local Agents, MCP, Tools and Coding Agents."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch18/run_ch18.py",
  "labs/ch86/run_ch86.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 10 labs completed successfully.')

if __name__ == '__main__':
    main()
