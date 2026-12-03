# Chapter 14: Distributed Inference, Parallelism and Communication

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 14** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 14 labs
python chapters/ch14/run_chapter.py

# Run all Chapter 14 unit tests
PYTHONPATH=. pytest -q tests/test_ch48.py tests/test_ch49.py tests/test_ch50.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **14.1** | Parallelism from first principles | [`shlh/parallelism`](../../shlh/parallelism) | [`labs/ch48/run_ch48.py`](../../labs/ch48/run_ch48.py) | [`test_ch48.py`](../../tests/test_ch48.py) |
| **14.2** | Multi-GPU and multi-node serving | [`shlh/multinode`](../../shlh/multinode) | [`labs/ch49/run_ch49.py`](../../labs/ch49/run_ch49.py) | [`test_ch49.py`](../../tests/test_ch49.py) |
| **14.3** | Serving Mixture-of-Experts models | [`shlh/moeserve`](../../shlh/moeserve) | [`labs/ch50/run_ch50.py`](../../labs/ch50/run_ch50.py) | [`test_ch50.py`](../../tests/test_ch50.py) |
