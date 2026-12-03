#!/usr/bin/env python3
"""Run all companion labs for Chapter 6: Local Inference with Ollama, llama.cpp, GGUF, LM Studio and MLX."""
import os, subprocess, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LABS = [
  "labs/ch11/run_ch11.py",
  "labs/ch12/run_ch12.py",
  "labs/ch13/run_ch13.py"
]

def main() -> None:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for lab in LABS:
        print(f'=== Running {lab} ===')
        subprocess.run([sys.executable, str(REPO_ROOT / lab)], cwd=str(REPO_ROOT), env=env, check=True)
    print('Chapter 6 labs completed successfully.')

if __name__ == '__main__':
    main()
