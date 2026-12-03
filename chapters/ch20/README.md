# Chapter 20: Infrastructure as Code, Networking and Storage

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 20** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 20 labs
python chapters/ch20/run_chapter.py

# Run all Chapter 20 unit tests
PYTHONPATH=. pytest -q tests/test_ch74.py tests/test_ch80.py tests/test_ch81.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **20.1** | Model weights logistics and cold starts | [`shlh/weightlog`](../../shlh/weightlog) | [`labs/ch74/run_ch74.py`](../../labs/ch74/run_ch74.py) | [`test_ch74.py`](../../tests/test_ch74.py) |
| **20.2** | Managed Kubernetes, neoclouds and bare metal | [`shlh/iaccluster`](../../shlh/iaccluster) | [`labs/ch80/run_ch80.py`](../../labs/ch80/run_ch80.py) | [`test_ch80.py`](../../tests/test_ch80.py) |
| **20.3** | The AI gateway | [`shlh/aigateway`](../../shlh/aigateway) | [`labs/ch81/run_ch81.py`](../../labs/ch81/run_ch81.py) | [`test_ch81.py`](../../tests/test_ch81.py) |
