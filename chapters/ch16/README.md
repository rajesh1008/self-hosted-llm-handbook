# Chapter 16: Fine-Tuning, Supervised Learning, LoRA and QLoRA

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 16** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 16 labs
python chapters/ch16/run_chapter.py

# Run all Chapter 16 unit tests
PYTHONPATH=. pytest -q tests/test_ch53.py tests/test_ch54.py tests/test_ch55.py tests/test_ch56.py tests/test_ch60.py tests/test_ch62.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **16.1** | The specialisation ladder | [`shlh/specladder`](../../shlh/specladder) | [`labs/ch53/run_ch53.py`](../../labs/ch53/run_ch53.py) | [`test_ch53.py`](../../tests/test_ch53.py) |
| **16.2** | Data for specialisation | [`shlh/traindata`](../../shlh/traindata) | [`labs/ch54/run_ch54.py`](../../labs/ch54/run_ch54.py) | [`test_ch54.py`](../../tests/test_ch54.py) |
| **16.3** | Supervised fine-tuning from first principles | [`shlh/sftmath`](../../shlh/sftmath) | [`labs/ch55/run_ch55.py`](../../labs/ch55/run_ch55.py) | [`test_ch55.py`](../../tests/test_ch55.py) |
| **16.4** | Fine-tuning on a Mac and on one rented GPU | [`shlh/finetuneops`](../../shlh/finetuneops) | [`labs/ch56/run_ch56.py`](../../labs/ch56/run_ch56.py) | [`test_ch56.py`](../../tests/test_ch56.py) |
| **16.5** | Evaluating a specialised model | [`shlh/speceval`](../../shlh/speceval) | [`labs/ch60/run_ch60.py`](../../labs/ch60/run_ch60.py) | [`test_ch60.py`](../../tests/test_ch60.py) |
| **16.6** | Packaging, merging and the model registry | [`shlh/registry`](../../shlh/registry) | [`labs/ch62/run_ch62.py`](../../labs/ch62/run_ch62.py) | [`test_ch62.py`](../../tests/test_ch62.py) |
