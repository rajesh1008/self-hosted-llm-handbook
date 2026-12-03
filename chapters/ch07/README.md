# Chapter 7: Generation Control and Private AI Applications

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 7** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 7 labs
python chapters/ch07/run_chapter.py

# Run all Chapter 7 unit tests
PYTHONPATH=. pytest -q tests/test_ch14.py tests/test_ch14_r013.py tests/test_ch15.py tests/test_ch15_r014.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **7.1** | Controlling generation: sampling, prompts, templates and structure | [`shlh/gen`](../../shlh/gen) | [`labs/ch14/run_ch14.py`](../../labs/ch14/run_ch14.py) | [`test_ch14.py`](../../tests/test_ch14.py), [`test_ch14_r013.py`](../../tests/test_ch14_r013.py) |
| **7.2** | Your first private application | [`shlh/app`](../../shlh/app) | [`labs/ch15/run_ch15.py`](../../labs/ch15/run_ch15.py) | [`test_ch15.py`](../../tests/test_ch15.py), [`test_ch15_r014.py`](../../tests/test_ch15_r014.py) |
