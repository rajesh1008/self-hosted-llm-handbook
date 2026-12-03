# Chapter 21: Security, Privacy, Sovereignty and Confidential Computing

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 21** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 21 labs
python chapters/ch21/run_chapter.py

# Run all Chapter 21 unit tests
PYTHONPATH=. pytest -q tests/test_ch82.py tests/test_ch83.py tests/test_ch87.py tests/test_ch88.py tests/test_ch89.py tests/test_ch90.py tests/test_ch91.py tests/test_ch92.py tests/test_ch93.py tests/test_ch101.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **21.1** | Multi-tenancy without leaks | [`shlh/tenancy`](../../shlh/tenancy) | [`labs/ch82/run_ch82.py`](../../labs/ch82/run_ch82.py) | [`test_ch82.py`](../../tests/test_ch82.py) |
| **21.2** | Identity and access through the request path | [`shlh/reqidentity`](../../shlh/reqidentity) | [`labs/ch83/run_ch83.py`](../../labs/ch83/run_ch83.py) | [`test_ch83.py`](../../tests/test_ch83.py) |
| **21.3** | The threat model for a self-hosted estate | [`shlh/threatmodel`](../../shlh/threatmodel) | [`labs/ch87/run_ch87.py`](../../labs/ch87/run_ch87.py) | [`test_ch87.py`](../../tests/test_ch87.py) |
| **21.4** | Perimeter, egress control and air-gapped deployment | [`shlh/airgap`](../../shlh/airgap) | [`labs/ch88/run_ch88.py`](../../labs/ch88/run_ch88.py) | [`test_ch88.py`](../../tests/test_ch88.py) |
| **21.5** | Model and software supply chain | [`shlh/supplychain`](../../shlh/supplychain) | [`labs/ch89/run_ch89.py`](../../labs/ch89/run_ch89.py) | [`test_ch89.py`](../../tests/test_ch89.py) |
| **21.6** | Protecting weights, adapters and training data | [`shlh/confidential`](../../shlh/confidential) | [`labs/ch90/run_ch90.py`](../../labs/ch90/run_ch90.py) | [`test_ch90.py`](../../tests/test_ch90.py) |
| **21.7** | Prompt injection, jailbreaks and data extraction | [`shlh/promptsec`](../../shlh/promptsec) | [`labs/ch91/run_ch91.py`](../../labs/ch91/run_ch91.py) | [`test_ch91.py`](../../tests/test_ch91.py) |
| **21.8** | Red-teaming the estate | [`shlh/redteam`](../../shlh/redteam) | [`labs/ch92/run_ch92.py`](../../labs/ch92/run_ch92.py) | [`test_ch92.py`](../../tests/test_ch92.py) |
| **21.9** | Secure configuration and secrets | [`shlh/secconfig`](../../shlh/secconfig) | [`labs/ch93/run_ch93.py`](../../labs/ch93/run_ch93.py) | [`test_ch93.py`](../../tests/test_ch93.py) |
| **21.10** | Regulation and the evidence trail | [`shlh/regulation`](../../shlh/regulation) | [`labs/ch101/run_ch101.py`](../../labs/ch101/run_ch101.py) | [`test_ch101.py`](../../tests/test_ch101.py) |
