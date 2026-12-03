# Chapter 8: Local Speech, Voice and Multimodal AI

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 8** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 8 labs
python chapters/ch08/run_chapter.py

# Run all Chapter 8 unit tests
PYTHONPATH=. pytest -q tests/test_ch16.py tests/test_ch16_acceptance.py tests/test_ch16_alignment.py tests/test_ch16_bridge.py tests/test_ch16_capture_evidence.py tests/test_ch16_contracts.py tests/test_ch16_meeting.py tests/test_ch16_streaming.py tests/test_ch34.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **8.1** | Local speech: transcription, voice and the audio pipeline | [`shlh/audio`](../../shlh/audio) | [`labs/ch16/run_ch16.py`](../../labs/ch16/run_ch16.py) | [`test_ch16.py`](../../tests/test_ch16.py), [`test_ch16_acceptance.py`](../../tests/test_ch16_acceptance.py), [`test_ch16_alignment.py`](../../tests/test_ch16_alignment.py), [`test_ch16_bridge.py`](../../tests/test_ch16_bridge.py), [`test_ch16_capture_evidence.py`](../../tests/test_ch16_capture_evidence.py), [`test_ch16_contracts.py`](../../tests/test_ch16_contracts.py), [`test_ch16_meeting.py`](../../tests/test_ch16_meeting.py), [`test_ch16_streaming.py`](../../tests/test_ch16_streaming.py) |
| **8.2** | Beyond text: vision, documents, speech, embeddings and rerankers | [`shlh/multimodal`](../../shlh/multimodal) | [`labs/ch34/run_ch34.py`](../../labs/ch34/run_ch34.py) | [`test_ch34.py`](../../tests/test_ch34.py) |
