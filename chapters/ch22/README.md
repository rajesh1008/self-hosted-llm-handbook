# Chapter 22: Evaluation, Benchmarking and Model Governance

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 22** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 22 labs
python chapters/ch22/run_chapter.py

# Run all Chapter 22 unit tests
PYTHONPATH=. pytest -q tests/test_ch29.py tests/test_ch30.py tests/test_ch32.py tests/test_ch41.py tests/test_ch95.py tests/test_ch100.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **22.1** | The golden set: an evaluation built from your own work | [`shlh/goldenset`](../../shlh/goldenset) | [`labs/ch29/run_ch29.py`](../../labs/ch29/run_ch29.py) | [`test_ch29.py`](../../tests/test_ch29.py) |
| **22.2** | Benchmarks, leaderboards and what they cannot tell you | [`shlh/benchcritique`](../../shlh/benchcritique) | [`labs/ch30/run_ch30.py`](../../labs/ch30/run_ch30.py) | [`test_ch30.py`](../../tests/test_ch30.py) |
| **22.3** | Judges, humans and acceptance tests | [`shlh/judges`](../../shlh/judges) | [`labs/ch32/run_ch32.py`](../../labs/ch32/run_ch32.py) | [`test_ch32.py`](../../tests/test_ch32.py) |
| **22.4** | Benchmarking a single node | [`shlh/nodebench`](../../shlh/nodebench) | [`labs/ch41/run_ch41.py`](../../labs/ch41/run_ch41.py) | [`test_ch41.py`](../../tests/test_ch41.py) |
| **22.5** | Quality in production: the request record, monitoring and drift | [`shlh/proddrift`](../../shlh/proddrift) | [`labs/ch95/run_ch95.py`](../../labs/ch95/run_ch95.py) | [`test_ch95.py`](../../tests/test_ch95.py) |
| **22.6** | Model lifecycle governance | [`shlh/lifecycle`](../../shlh/lifecycle) | [`labs/ch100/run_ch100.py`](../../labs/ch100/run_ch100.py) | [`test_ch100.py`](../../tests/test_ch100.py) |
