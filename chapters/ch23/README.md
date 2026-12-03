# Chapter 23: Production Engineering, Observability, SRE and Disaster Recovery

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 23** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 23 labs
python chapters/ch23/run_chapter.py

# Run all Chapter 23 unit tests
PYTHONPATH=. pytest -q tests/test_ch94.py tests/test_ch96.py tests/test_ch97.py tests/test_ch98.py tests/test_ch103.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **23.1** | Observability for inference | [`shlh/observability`](../../shlh/observability) | [`labs/ch94/run_ch94.py`](../../labs/ch94/run_ch94.py) | [`test_ch94.py`](../../tests/test_ch94.py) |
| **23.2** | SLOs, error budgets and on-call | [`shlh/slosre`](../../shlh/slosre) | [`labs/ch96/run_ch96.py`](../../labs/ch96/run_ch96.py) | [`test_ch96.py`](../../tests/test_ch96.py) |
| **23.3** | Safe rollouts and rollbacks | [`shlh/rollouts`](../../shlh/rollouts) | [`labs/ch97/run_ch97.py`](../../labs/ch97/run_ch97.py) | [`test_ch97.py`](../../tests/test_ch97.py) |
| **23.4** | Incident response | [`shlh/incidents`](../../shlh/incidents) | [`labs/ch98/run_ch98.py`](../../labs/ch98/run_ch98.py) | [`test_ch98.py`](../../tests/test_ch98.py) |
| **23.5** | The inference platform team | [`shlh/platformteam`](../../shlh/platformteam) | [`labs/ch103/run_ch103.py`](../../labs/ch103/run_ch103.py) | [`test_ch103.py`](../../tests/test_ch103.py) |
