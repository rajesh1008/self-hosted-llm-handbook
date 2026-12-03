# Chapter 2: Model Selection, Open Weights, Licensing and Sovereignty

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 2** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 2 labs
python chapters/ch02/run_chapter.py

# Run all Chapter 2 unit tests
PYTHONPATH=. pytest -q tests/test_ch05.py tests/test_ch05_r004.py tests/test_ch06.py tests/test_ch31.py tests/test_ch33.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **2.1** | The open-weight field as it stands | [`shlh/field`](../../shlh/field) | [`labs/ch05/run_ch05.py`](../../labs/ch05/run_ch05.py) | [`test_ch05.py`](../../tests/test_ch05.py), [`test_ch05_r004.py`](../../tests/test_ch05_r004.py) |
| **2.2** | Licences and what they mean for commercial deployment | [`shlh/licence`](../../shlh/licence) | [`labs/ch06/run_ch06.py`](../../labs/ch06/run_ch06.py) | [`test_ch06.py`](../../tests/test_ch06.py) |
| **2.3** | The selection funnel | [`shlh/funnel`](../../shlh/funnel) | [`labs/ch31/run_ch31.py`](../../labs/ch31/run_ch31.py) | [`test_ch31.py`](../../tests/test_ch31.py) |
| **2.4** | Small language models and the size ladder | [`shlh/sizeladder`](../../shlh/sizeladder) | [`labs/ch33/run_ch33.py`](../../labs/ch33/run_ch33.py) | [`test_ch33.py`](../../tests/test_ch33.py) |
