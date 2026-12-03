# Chapter 3: Transformer Architecture and Language Model Internals

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 3** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 3 labs
python chapters/ch03/run_chapter.py

# Run all Chapter 3 unit tests
PYTHONPATH=. pytest -q tests/test_ch07.py tests/test_ch08.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **3.1** | How a language model makes a token | [`shlh/token`](../../shlh/token) | [`labs/ch07/run_ch07.py`](../../labs/ch07/run_ch07.py) | [`test_ch07.py`](../../tests/test_ch07.py) |
| **3.2** | Inside inference: attention, the KV cache, prefill and decode | [`shlh/attn`](../../shlh/attn) | [`labs/ch08/run_ch08.py`](../../labs/ch08/run_ch08.py) | [`test_ch08.py`](../../tests/test_ch08.py) |
