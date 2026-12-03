# Chapter 17: Preference Optimisation, Reinforcement Learning and Distillation

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 17** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 17 labs
python chapters/ch17/run_chapter.py

# Run all Chapter 17 unit tests
PYTHONPATH=. pytest -q tests/test_ch57.py tests/test_ch58.py tests/test_ch59.py tests/test_ch64.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **17.1** | Preference optimisation | [`shlh/prefopt`](../../shlh/prefopt) | [`labs/ch57/run_ch57.py`](../../labs/ch57/run_ch57.py) | [`test_ch57.py`](../../tests/test_ch57.py) |
| **17.2** | Reinforcement fine-tuning with verifiable rewards | [`shlh/rlvr`](../../shlh/rlvr) | [`labs/ch58/run_ch58.py`](../../labs/ch58/run_ch58.py) | [`test_ch58.py`](../../tests/test_ch58.py) |
| **17.3** | Distillation: teaching small models from large ones | [`shlh/distill`](../../shlh/distill) | [`labs/ch59/run_ch59.py`](../../labs/ch59/run_ch59.py) | [`test_ch59.py`](../../tests/test_ch59.py) |
| **17.4** | The economics of specialisation | [`shlh/spececon`](../../shlh/spececon) | [`labs/ch64/run_ch64.py`](../../labs/ch64/run_ch64.py) | [`test_ch64.py`](../../tests/test_ch64.py) |
