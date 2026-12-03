# Chapter 9: Retrieval-Augmented Generation and Context Engineering

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 9** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 9 labs
python chapters/ch09/run_chapter.py

# Run all Chapter 9 unit tests
PYTHONPATH=. pytest -q tests/test_ch17.py tests/test_ch17_acceptance.py tests/test_ch17_pdf.py tests/test_ch17_persistent.py tests/test_ch17_policy_eval.py tests/test_ch17_provenance.py tests/test_ch17_qualification.py tests/test_ch17_review.py tests/test_ch63.py tests/test_ch70.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **9.1** | Local retrieval-augmented generation | [`shlh/rag`](../../shlh/rag) | [`labs/ch17/run_ch17.py`](../../labs/ch17/run_ch17.py) | [`test_ch17.py`](../../tests/test_ch17.py), [`test_ch17_acceptance.py`](../../tests/test_ch17_acceptance.py), [`test_ch17_pdf.py`](../../tests/test_ch17_pdf.py), [`test_ch17_persistent.py`](../../tests/test_ch17_persistent.py), [`test_ch17_policy_eval.py`](../../tests/test_ch17_policy_eval.py), [`test_ch17_provenance.py`](../../tests/test_ch17_provenance.py), [`test_ch17_qualification.py`](../../tests/test_ch17_qualification.py), [`test_ch17_review.py`](../../tests/test_ch17_review.py) |
| **9.2** | Specialising retrieval: embeddings and rerankers | [`shlh/retft`](../../shlh/retft) | [`labs/ch63/run_ch63.py`](../../labs/ch63/run_ch63.py) | [`test_ch63.py`](../../tests/test_ch63.py) |
| **9.3** | Caching beyond the KV cache | [`shlh/semcache`](../../shlh/semcache) | [`labs/ch70/run_ch70.py`](../../labs/ch70/run_ch70.py) | [`test_ch70.py`](../../tests/test_ch70.py) |
