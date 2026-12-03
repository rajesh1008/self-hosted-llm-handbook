# Chapter 13: High-Performance Inference with vLLM, SGLang and TensorRT-LLM

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 13** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 13 labs
python chapters/ch13/run_chapter.py

# Run all Chapter 13 unit tests
PYTHONPATH=. pytest -q tests/test_ch35.py tests/test_ch36.py tests/test_ch37.py tests/test_ch38.py tests/test_ch39.py tests/test_ch42.py tests/test_ch43.py tests/test_ch44.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **13.1** | Your first vLLM endpoint | [`shlh/vllmserve`](../../shlh/vllmserve) | [`labs/ch35/run_ch35.py`](../../labs/ch35/run_ch35.py) | [`test_ch35.py`](../../tests/test_ch35.py) |
| **13.2** | Inside a modern inference engine | [`shlh/enginecore`](../../shlh/enginecore) | [`labs/ch36/run_ch36.py`](../../labs/ch36/run_ch36.py) | [`test_ch36.py`](../../tests/test_ch36.py) |
| **13.3** | The KV cache in depth: prefix caching and offloading tiers | [`shlh/kvcache`](../../shlh/kvcache) | [`labs/ch37/run_ch37.py`](../../labs/ch37/run_ch37.py) | [`test_ch37.py`](../../tests/test_ch37.py) |
| **13.4** | Structured outputs, tool calling and reasoning at the server | [`shlh/structured`](../../shlh/structured) | [`labs/ch38/run_ch38.py`](../../labs/ch38/run_ch38.py) | [`test_ch38.py`](../../tests/test_ch38.py) |
| **13.5** | Serving many adapters | [`shlh/multilora`](../../shlh/multilora) | [`labs/ch39/run_ch39.py`](../../labs/ch39/run_ch39.py) | [`test_ch39.py`](../../tests/test_ch39.py) |
| **13.6** | Tuning against service-level objectives | [`shlh/slotune`](../../shlh/slotune) | [`labs/ch42/run_ch42.py`](../../labs/ch42/run_ch42.py) | [`test_ch42.py`](../../tests/test_ch42.py) |
| **13.7** | Engines compared, and migrating between them | [`shlh/engcompare`](../../shlh/engcompare) | [`labs/ch43/run_ch43.py`](../../labs/ch43/run_ch43.py) | [`test_ch43.py`](../../tests/test_ch43.py) |
| **13.8** | Serving embeddings, rerankers and multimodal models | [`shlh/poolserve`](../../shlh/poolserve) | [`labs/ch44/run_ch44.py`](../../labs/ch44/run_ch44.py) | [`test_ch44.py`](../../tests/test_ch44.py) |
