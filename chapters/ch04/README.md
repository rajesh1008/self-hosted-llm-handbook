# Chapter 4: Hardware Architecture, Memory and Compute

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 4** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 4 labs
python chapters/ch04/run_chapter.py

# Run all Chapter 4 unit tests
PYTHONPATH=. pytest -q tests/test_ch09.py tests/test_ch20.py tests/test_ch22.py tests/test_ch23.py tests/test_ch52.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **4.1** | Apple silicon for inference engineers | [`shlh/mac`](../../shlh/mac) | [`labs/ch09/run_ch09.py`](../../labs/ch09/run_ch09.py) | [`test_ch09.py`](../../tests/test_ch09.py) |
| **4.2** | The desk-side tier and the limit of one machine | [`shlh/deskside`](../../shlh/deskside) | [`labs/ch20/run_ch20.py`](../../labs/ch20/run_ch20.py) | [`test_ch20.py`](../../tests/test_ch20.py) |
| **4.3** | The memory budget | [`shlh/membudget`](../../shlh/membudget) | [`labs/ch22/run_ch22.py`](../../labs/ch22/run_ch22.py) | [`test_ch22.py`](../../tests/test_ch22.py) |
| **4.4** | Throughput and latency arithmetic | [`shlh/roofline`](../../shlh/roofline) | [`labs/ch23/run_ch23.py`](../../labs/ch23/run_ch23.py) | [`test_ch23.py`](../../tests/test_ch23.py) |
| **4.5** | Other accelerators and portability | [`shlh/altaccel`](../../shlh/altaccel) | [`labs/ch52/run_ch52.py`](../../labs/ch52/run_ch52.py) | [`test_ch52.py`](../../tests/test_ch52.py) |
