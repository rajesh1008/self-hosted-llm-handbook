# Chapter 18: Specialised Models, Model Routing and Heterogeneous Fleets

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 18** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 18 labs
python chapters/ch18/run_chapter.py

# Run all Chapter 18 unit tests
PYTHONPATH=. pytest -q tests/test_ch61.py tests/test_ch65.py tests/test_ch66.py tests/test_ch67.py tests/test_ch68.py tests/test_ch69.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **18.1** | Designing the task fleet | [`shlh/taskfleet`](../../shlh/taskfleet) | [`labs/ch61/run_ch61.py`](../../labs/ch61/run_ch61.py) | [`test_ch61.py`](../../tests/test_ch61.py) |
| **18.2** | Routing from first principles | [`shlh/routing`](../../shlh/routing) | [`labs/ch65/run_ch65.py`](../../labs/ch65/run_ch65.py) | [`test_ch65.py`](../../tests/test_ch65.py) |
| **18.3** | The cascade: small first, escalate on doubt | [`shlh/cascade`](../../shlh/cascade) | [`labs/ch66/run_ch66.py`](../../labs/ch66/run_ch66.py) | [`test_ch66.py`](../../tests/test_ch66.py) |
| **18.4** | Egress policy: what may leave and how | [`shlh/egress`](../../shlh/egress) | [`labs/ch67/run_ch67.py`](../../labs/ch67/run_ch67.py) | [`test_ch67.py`](../../tests/test_ch67.py) |
| **18.5** | Fallback, degradation and multi-provider failover | [`shlh/failover`](../../shlh/failover) | [`labs/ch68/run_ch68.py`](../../labs/ch68/run_ch68.py) | [`test_ch68.py`](../../tests/test_ch68.py) |
| **18.6** | Measuring the split | [`shlh/splitmeas`](../../shlh/splitmeas) | [`labs/ch69/run_ch69.py`](../../labs/ch69/run_ch69.py) | [`test_ch69.py`](../../tests/test_ch69.py) |
