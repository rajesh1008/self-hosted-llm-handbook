# Chapter 25: Enterprise Reference Architectures and End-to-End Implementation

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 25** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 25 labs
python chapters/ch25/run_chapter.py

# Run all Chapter 25 unit tests
PYTHONPATH=. pytest -q tests/test_ch104.py tests/test_ch105.py tests/test_ch106.py tests/test_ch107.py tests/test_ch108.py tests/test_ch109.py tests/test_ch110.py tests/test_ch111.py tests/test_ch112.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **25.1** | Capstone 1: the private developer workstation | [`shlh/cap1_workstation`](../../shlh/cap1_workstation) | [`labs/ch104/run_ch104.py`](../../labs/ch104/run_ch104.py) | [`test_ch104.py`](../../tests/test_ch104.py) |
| **25.2** | Capstone 2: the team box | [`shlh/cap2_teambox`](../../shlh/cap2_teambox) | [`labs/ch105/run_ch105.py`](../../labs/ch105/run_ch105.py) | [`test_ch105.py`](../../tests/test_ch105.py) |
| **25.3** | Capstone 3: the first cloud endpoint with proof | [`shlh/cap3_cloud`](../../shlh/cap3_cloud) | [`labs/ch106/run_ch106.py`](../../labs/ch106/run_ch106.py) | [`test_ch106.py`](../../tests/test_ch106.py) |
| **25.4** | Capstone 4: the company AI endpoint on Kubernetes | [`shlh/cap4_k8s`](../../shlh/cap4_k8s) | [`labs/ch107/run_ch107.py`](../../labs/ch107/run_ch107.py) | [`test_ch107.py`](../../tests/test_ch107.py) |
| **25.5** | Capstone 5: the specialised fleet | [`shlh/cap5_fleet`](../../shlh/cap5_fleet) | [`labs/ch108/run_ch108.py`](../../labs/ch108/run_ch108.py) | [`test_ch108.py`](../../tests/test_ch108.py) |
| **25.6** | Capstone 6: the sovereign and air-gapped deployment | [`shlh/cap6_sovereign`](../../shlh/cap6_sovereign) | [`labs/ch109/run_ch109.py`](../../labs/ch109/run_ch109.py) | [`test_ch109.py`](../../tests/test_ch109.py) |
| **25.7** | Capstone 7: a year in production | [`shlh/cap7_prodyear`](../../shlh/cap7_prodyear) | [`labs/ch110/run_ch110.py`](../../labs/ch110/run_ch110.py) | [`test_ch110.py`](../../tests/test_ch110.py) |
| **25.8** | Capstone 8: the year-end economics review | [`shlh/cap8_econreview`](../../shlh/cap8_econreview) | [`labs/ch111/run_ch111.py`](../../labs/ch111/run_ch111.py) | [`test_ch111.py`](../../tests/test_ch111.py) |
| **25.9** | What changes next | [`shlh/cap_future`](../../shlh/cap_future) | [`labs/ch112/run_ch112.py`](../../labs/ch112/run_ch112.py) | [`test_ch112.py`](../../tests/test_ch112.py) |
