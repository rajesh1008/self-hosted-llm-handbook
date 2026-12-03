# Chapter 19: Containers, Kubernetes and Cloud-Native Model Serving

Companion code, runnable Tier T0 CPU labs, and verification tests for **Chapter 19** of *The Self-Hosted LLM Handbook*.

## Quick Start

```bash
# Run all Chapter 19 labs
python chapters/ch19/run_chapter.py

# Run all Chapter 19 unit tests
PYTHONPATH=. pytest -q tests/test_ch71.py tests/test_ch72.py tests/test_ch73.py tests/test_ch75.py tests/test_ch76.py tests/test_ch77.py tests/test_ch78.py tests/test_ch79.py tests/test_ch85.py
```

## Section-by-Section Code Map

| Section | Topic | Package | Lab Runner | Test Suite |
| :--- | :--- | :--- | :--- | :--- |
| **19.1** | Kubernetes for inference engineers, from first principles | [`shlh/k8score`](../../shlh/k8score) | [`labs/ch71/run_ch71.py`](../../labs/ch71/run_ch71.py) | [`test_ch71.py`](../../tests/test_ch71.py) |
| **19.2** | GPUs in Kubernetes | [`shlh/k8sgpu`](../../shlh/k8sgpu) | [`labs/ch72/run_ch72.py`](../../labs/ch72/run_ch72.py) | [`test_ch72.py`](../../tests/test_ch72.py) |
| **19.3** | Deploying vLLM on Kubernetes | [`shlh/k8svllm`](../../shlh/k8svllm) | [`labs/ch73/run_ch73.py`](../../labs/ch73/run_ch73.py) | [`test_ch73.py`](../../tests/test_ch73.py) |
| **19.4** | Inference-aware routing with the Gateway API Inference Extension | [`shlh/gaie`](../../shlh/gaie) | [`labs/ch75/run_ch75.py`](../../labs/ch75/run_ch75.py) | [`test_ch75.py`](../../tests/test_ch75.py) |
| **19.5** | llm-d and the well-lit paths | [`shlh/llmd`](../../shlh/llmd) | [`labs/ch76/run_ch76.py`](../../labs/ch76/run_ch76.py) | [`test_ch76.py`](../../tests/test_ch76.py) |
| **19.6** | Choosing the control plane | [`shlh/k8scontrol`](../../shlh/k8scontrol) | [`labs/ch77/run_ch77.py`](../../labs/ch77/run_ch77.py) | [`test_ch77.py`](../../tests/test_ch77.py) |
| **19.7** | Autoscaling language models | [`shlh/k8sscale`](../../shlh/k8sscale) | [`labs/ch78/run_ch78.py`](../../labs/ch78/run_ch78.py) | [`test_ch78.py`](../../tests/test_ch78.py) |
| **19.8** | Multi-cluster, multi-region and hybrid estates | [`shlh/multicluster`](../../shlh/multicluster) | [`labs/ch79/run_ch79.py`](../../labs/ch79/run_ch79.py) | [`test_ch79.py`](../../tests/test_ch79.py) |
| **19.9** | Developer experience on the platform | [`shlh/devexp`](../../shlh/devexp) | [`labs/ch85/run_ch85.py`](../../labs/ch85/run_ch85.py) | [`test_ch85.py`](../../tests/test_ch85.py) |
