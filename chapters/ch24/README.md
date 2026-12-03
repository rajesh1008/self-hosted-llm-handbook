# Chapter 24: AI FinOps, Capacity Planning and Performance Economics

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 24** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 24 labs
python chapters/ch24/run_chapter.py

# Run all Chapter 24 unit tests
PYTHONPATH=. pytest -q tests/test_ch24.py tests/test_ch25.py tests/test_ch26.py tests/test_ch28.py tests/test_ch84.py tests/test_ch99.py tests/test_ch102.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **24.1** | Characterising your workload | [`shlh/workload`](../../shlh/workload) | [`labs/ch24/run_ch24.py`](../../labs/ch24/run_ch24.py) | [`test_ch24.py`](../../tests/test_ch24.py) |
| **24.2** | The honest cost per million tokens | [`shlh/tokencost`](../../shlh/tokencost) | [`labs/ch25/run_ch25.py`](../../labs/ch25/run_ch25.py) | [`test_ch25.py`](../../tests/test_ch25.py) |
| **24.3** | Buy, rent, colocate, sovereign cloud — or keep the API | [`shlh/sourcing`](../../shlh/sourcing) | [`labs/ch26/run_ch26.py`](../../labs/ch26/run_ch26.py) | [`test_ch26.py`](../../tests/test_ch26.py) |
| **24.4** | Capacity planning | [`shlh/capacity`](../../shlh/capacity) | [`labs/ch28/run_ch28.py`](../../labs/ch28/run_ch28.py) | [`test_ch28.py`](../../tests/test_ch28.py) |
| **24.5** | Metering, chargeback and token budgets | [`shlh/metering`](../../shlh/metering) | [`labs/ch84/run_ch84.py`](../../labs/ch84/run_ch84.py) | [`test_ch84.py`](../../tests/test_ch84.py) |
| **24.6** | FinOps for self-hosted inference | [`shlh/finops`](../../shlh/finops) | [`labs/ch99/run_ch99.py`](../../labs/ch99/run_ch99.py) | [`test_ch99.py`](../../tests/test_ch99.py) |
| **24.7** | Energy, power and sustainability | [`shlh/energy`](../../shlh/energy) | [`labs/ch102/run_ch102.py`](../../labs/ch102/run_ch102.py) | [`test_ch102.py`](../../tests/test_ch102.py) |
