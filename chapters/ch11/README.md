# Chapter 11: GPU Architecture, CUDA, Kernels and Profiling

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 11** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 11 labs
python chapters/ch11/run_chapter.py

# Run all Chapter 11 unit tests
PYTHONPATH=. pytest -q tests/test_ch21.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **11.1** | GPU architecture for inference engineers | [`shlh/gpuarch`](../../shlh/gpuarch) | [`labs/ch21/run_ch21.py`](../../labs/ch21/run_ch21.py) | [`test_ch21.py`](../../tests/test_ch21.py) |
