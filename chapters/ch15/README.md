# Chapter 15: Advanced Serving, Scheduling and Disaggregated Inference

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 15** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 15 labs
python chapters/ch15/run_chapter.py

# Run all Chapter 15 unit tests
PYTHONPATH=. pytest -q tests/test_ch40.py tests/test_ch51.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **15.1** | Speculative decoding | [`shlh/specdecode`](../../shlh/specdecode) | [`labs/ch40/run_ch40.py`](../../labs/ch40/run_ch40.py) | [`test_ch40.py`](../../tests/test_ch40.py) |
| **15.2** | Disaggregated serving | [`shlh/disagg`](../../shlh/disagg) | [`labs/ch51/run_ch51.py`](../../labs/ch51/run_ch51.py) | [`test_ch51.py`](../../tests/test_ch51.py) |
