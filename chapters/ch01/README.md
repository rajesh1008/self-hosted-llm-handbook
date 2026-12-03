# Chapter 1: Self-Hosted LLMs: Foundations, Strategy and Economics

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 1** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 1 labs
python chapters/ch01/run_chapter.py

# Run all Chapter 1 unit tests
PYTHONPATH=. pytest -q tests/test_ch02.py tests/test_ch03.py tests/test_ch04.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **1.1** | The token bill: discovering what language models actually cost you | [`shlh/calculators`](../../shlh/calculators) | [`labs/ch01/run_ch01.py`](../../labs/ch01/run_ch01.py) | — |
| **1.2** | What self-hosting means: from a laptop to a sovereign cluster | [`shlh/calculators`](../../shlh/calculators) | [`labs/ch02/run_ch02.py`](../../labs/ch02/run_ch02.py) | [`test_ch02.py`](../../tests/test_ch02.py) |
| **1.3** | The self-host decision: privacy, cost, control, latency, capability, and when not to | [`shlh/decide`](../../shlh/decide) | [`labs/ch03/run_ch03.py`](../../labs/ch03/run_ch03.py) | [`test_ch03.py`](../../tests/test_ch03.py) |
| **1.4** | Sovereignty from first principles | [`shlh/sovereignty`](../../shlh/sovereignty) | [`labs/ch04/run_ch04.py`](../../labs/ch04/run_ch04.py) | [`test_ch04.py`](../../tests/test_ch04.py) |
