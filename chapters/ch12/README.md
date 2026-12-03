# Chapter 12: Quantisation, Compression and Memory Optimisation

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 12** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 12 labs
python chapters/ch12/run_chapter.py

# Run all Chapter 12 unit tests
PYTHONPATH=. pytest -q tests/test_ch45.py tests/test_ch46.py tests/test_ch47.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **12.1** | Number formats from first principles | [`shlh/numformats`](../../shlh/numformats) | [`labs/ch45/run_ch45.py`](../../labs/ch45/run_ch45.py) | [`test_ch45.py`](../../tests/test_ch45.py) |
| **12.2** | Post-training quantisation and its true cost | [`shlh/ptq`](../../shlh/ptq) | [`labs/ch46/run_ch46.py`](../../labs/ch46/run_ch46.py) | [`test_ch46.py`](../../tests/test_ch46.py) |
| **12.3** | Long context and KV-cache quantisation | [`shlh/longctx`](../../shlh/longctx) | [`labs/ch47/run_ch47.py`](../../labs/ch47/run_ch47.py) | [`test_ch47.py`](../../tests/test_ch47.py) |
