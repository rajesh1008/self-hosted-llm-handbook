# Chapter 6: Local Inference with Ollama, llama.cpp, GGUF, LM Studio and MLX

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 6** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 6 labs
python chapters/ch06/run_chapter.py

# Run all Chapter 6 unit tests
PYTHONPATH=. pytest -q tests/test_ch11.py tests/test_ch110.py tests/test_ch111.py tests/test_ch112.py tests/test_ch11_r010.py tests/test_ch12.py tests/test_ch12_r011.py tests/test_ch13.py tests/test_ch13_r012.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **6.1** | Ollama from first principles | [`shlh/ollama`](../../shlh/ollama) | [`labs/ch11/run_ch11.py`](../../labs/ch11/run_ch11.py) | [`test_ch11.py`](../../tests/test_ch11.py), [`test_ch110.py`](../../tests/test_ch110.py), [`test_ch111.py`](../../tests/test_ch111.py), [`test_ch112.py`](../../tests/test_ch112.py), [`test_ch11_r010.py`](../../tests/test_ch11_r010.py) |
| **6.2** | llama.cpp, GGUF and LM Studio: down to the metal | [`shlh/gguf`](../../shlh/gguf) | [`labs/ch12/run_ch12.py`](../../labs/ch12/run_ch12.py) | [`test_ch12.py`](../../tests/test_ch12.py), [`test_ch12_r011.py`](../../tests/test_ch12_r011.py) |
| **6.3** | MLX and mlx-lm | [`shlh/mlxq`](../../shlh/mlxq) | [`labs/ch13/run_ch13.py`](../../labs/ch13/run_ch13.py) | [`test_ch13.py`](../../tests/test_ch13.py), [`test_ch13_r012.py`](../../tests/test_ch13_r012.py) |
