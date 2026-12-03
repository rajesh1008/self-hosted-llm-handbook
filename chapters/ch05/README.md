# Chapter 5: Professional Local Development on macOS, Windows and Linux

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 5** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 5 labs
python chapters/ch05/run_chapter.py

# Run all Chapter 5 unit tests
PYTHONPATH=. pytest -q tests/test_ch10.py tests/test_ch100.py tests/test_ch101.py tests/test_ch102.py tests/test_ch103.py tests/test_ch104.py tests/test_ch105.py tests/test_ch106.py tests/test_ch107.py tests/test_ch108.py tests/test_ch109.py tests/test_ch10_strict.py tests/test_ch19.py tests/test_ch27.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **5.1** | A professional local environment | [`shlh/platformteam`](../../shlh/platformteam) | [`labs/ch10/run_ch10.py`](../../labs/ch10/run_ch10.py) | [`test_ch10.py`](../../tests/test_ch10.py), [`test_ch100.py`](../../tests/test_ch100.py), [`test_ch101.py`](../../tests/test_ch101.py), [`test_ch102.py`](../../tests/test_ch102.py), [`test_ch103.py`](../../tests/test_ch103.py), [`test_ch104.py`](../../tests/test_ch104.py), [`test_ch105.py`](../../tests/test_ch105.py), [`test_ch106.py`](../../tests/test_ch106.py), [`test_ch107.py`](../../tests/test_ch107.py), [`test_ch108.py`](../../tests/test_ch108.py), [`test_ch109.py`](../../tests/test_ch109.py), [`test_ch10_strict.py`](../../tests/test_ch10_strict.py) |
| **5.2** | Comparing models locally and fixing what breaks | [`shlh/localbench`](../../shlh/localbench) | [`labs/ch19/run_ch19.py`](../../labs/ch19/run_ch19.py) | [`test_ch19.py`](../../tests/test_ch19.py) |
| **5.3** | Cheap and free laboratories | [`shlh/freelabs`](../../shlh/freelabs) | [`labs/ch27/run_ch27.py`](../../labs/ch27/run_ch27.py) | [`test_ch27.py`](../../tests/test_ch27.py) |
