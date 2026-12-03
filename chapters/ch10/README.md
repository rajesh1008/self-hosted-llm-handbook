# Chapter 10: Local Agents, MCP, Tools and Coding Agents

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 10** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 10 labs
python chapters/ch10/run_chapter.py

# Run all Chapter 10 unit tests
PYTHONPATH=. pytest -q tests/test_ch18.py tests/test_ch18_mcp_r014.py tests/test_ch18_r015_adapters_sdk_coding.py tests/test_ch86.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **10.1** | Local agents, tools and MCP | [`shlh/agent`](../../shlh/agent) | [`labs/ch18/run_ch18.py`](../../labs/ch18/run_ch18.py) | [`test_ch18.py`](../../tests/test_ch18.py), [`test_ch18_mcp_r014.py`](../../tests/test_ch18_mcp_r014.py), [`test_ch18_r015_adapters_sdk_coding.py`](../../tests/test_ch18_r015_adapters_sdk_coding.py) |
| **10.2** | Serving agents at platform scale | [`shlh/platformagents`](../../shlh/platformagents) | [`labs/ch86/run_ch86.py`](../../labs/ch86/run_ch86.py) | [`test_ch86.py`](../../tests/test_ch86.py) |
