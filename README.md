# The Self-Hosted LLM Handbook — Companion Code

**Author:** Rajesh Ranjan Mahapatra · **Licence:** Apache-2.0 (code, labs, tests, synthetic fixtures)

This repository contains the complete chapter-wise companion Python libraries (`shlh/`), deterministic Tier T0 CPU laboratories (`chapters/ch01`–`ch25` and `labs/`), synthetic running-case generators (Saffron Ledger Services, Nilgiri Labs, Aldermoor Health Data GmbH), and automated verification suite (**2,584 passing CPU tests**) for *The Self-Hosted LLM Handbook: From First Principles to Production-Scale Model Infrastructure*.

> **Note:** This public repository contains companion code, laboratories, synthetic datasets, and build tooling **only**. Manuscript chapters, interview Q&A banks, EPUB, and PDF files are not stored here.

## Quick Start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e env/  # or install requirements: pytest numpy scipy pandas matplotlib lxml PyMuPDF==1.26.7 mcp==2.3.0 pyyaml httpx fastapi

# Run a specific chapter's labs (Chapters 1–25)
python chapters/ch01/run_chapter.py

# Run the full Tier T0 CPU verification suite
PYTHONPATH=. pytest -q -rs
```

## Chapter-Wise Companion Code (Chapters 1–25)

### Part I — Foundations and Architectural Decision-Making

| Chapter | Title | Chapter Folder | Core Packages |
| :--- | :--- | :--- | :--- |
| **Chapter 1** | Self-Hosted LLMs: Foundations, Strategy and Economics | [`chapters/ch01/`](chapters/ch01/) | `shlh/calculators`, `shlh/decide`, `shlh/sovereignty` |
| **Chapter 2** | Model Selection, Open Weights, Licensing and Sovereignty | [`chapters/ch02/`](chapters/ch02/) | `shlh/field`, `shlh/licence`, `shlh/funnel`, `shlh/sizeladder` |
| **Chapter 3** | Transformer Architecture and Language Model Internals | [`chapters/ch03/`](chapters/ch03/) | `shlh/token`, `shlh/attn` |

### Part II — Local AI Engineering

| Chapter | Title | Chapter Folder | Core Packages |
| :--- | :--- | :--- | :--- |
| **Chapter 4** | Hardware Architecture, Memory and Compute | [`chapters/ch04/`](chapters/ch04/) | `shlh/mac`, `shlh/deskside`, `shlh/membudget`, `shlh/roofline`, `shlh/altaccel` |
| **Chapter 5** | Professional Local Development on macOS, Windows and Linux | [`chapters/ch05/`](chapters/ch05/) | `shlh/platformteam`, `shlh/localbench`, `shlh/freelabs` |
| **Chapter 6** | Local Inference with Ollama, llama.cpp, GGUF, LM Studio and MLX | [`chapters/ch06/`](chapters/ch06/) | `shlh/ollama`, `shlh/gguf`, `shlh/mlxq` |
| **Chapter 7** | Generation Control and Private AI Applications | [`chapters/ch07/`](chapters/ch07/) | `shlh/gen`, `shlh/app` |
| **Chapter 8** | Local Speech, Voice and Multimodal AI | [`chapters/ch08/`](chapters/ch08/) | `shlh/audio`, `shlh/multimodal` |
| **Chapter 9** | Retrieval-Augmented Generation and Context Engineering | [`chapters/ch09/`](chapters/ch09/) | `shlh/rag`, `shlh/retft`, `shlh/semcache` |
| **Chapter 10** | Local Agents, MCP, Tools and Coding Agents | [`chapters/ch10/`](chapters/ch10/) | `shlh/agent`, `shlh/platformagents` |

### Part III — Performance Engineering and Inference Infrastructure

| Chapter | Title | Chapter Folder | Core Packages |
| :--- | :--- | :--- | :--- |
| **Chapter 11** | GPU Architecture, CUDA, Kernels and Profiling | [`chapters/ch11/`](chapters/ch11/) | `shlh/gpuarch` |
| **Chapter 12** | Quantisation, Compression and Memory Optimisation | [`chapters/ch12/`](chapters/ch12/) | `shlh/numformats`, `shlh/ptq`, `shlh/longctx` |
| **Chapter 13** | High-Performance Inference with vLLM, SGLang and TensorRT-LLM | [`chapters/ch13/`](chapters/ch13/) | `shlh/vllmserve`, `shlh/enginecore`, `shlh/kvcache`, `shlh/structured`, `shlh/multilora` (+3 more) |
| **Chapter 14** | Distributed Inference, Parallelism and Communication | [`chapters/ch14/`](chapters/ch14/) | `shlh/parallelism`, `shlh/multinode`, `shlh/moeserve` |
| **Chapter 15** | Advanced Serving, Scheduling and Disaggregated Inference | [`chapters/ch15/`](chapters/ch15/) | `shlh/specdecode`, `shlh/disagg` |

### Part IV — Model Customisation and Specialisation

| Chapter | Title | Chapter Folder | Core Packages |
| :--- | :--- | :--- | :--- |
| **Chapter 16** | Fine-Tuning, Supervised Learning, LoRA and QLoRA | [`chapters/ch16/`](chapters/ch16/) | `shlh/specladder`, `shlh/traindata`, `shlh/sftmath`, `shlh/finetuneops`, `shlh/speceval` (+1 more) |
| **Chapter 17** | Preference Optimisation, Reinforcement Learning and Distillation | [`chapters/ch17/`](chapters/ch17/) | `shlh/prefopt`, `shlh/rlvr`, `shlh/distill`, `shlh/spececon` |
| **Chapter 18** | Specialised Models, Model Routing and Heterogeneous Fleets | [`chapters/ch18/`](chapters/ch18/) | `shlh/taskfleet`, `shlh/routing`, `shlh/cascade`, `shlh/egress`, `shlh/failover` (+1 more) |

### Part V — Cloud-Native and Enterprise Infrastructure

| Chapter | Title | Chapter Folder | Core Packages |
| :--- | :--- | :--- | :--- |
| **Chapter 19** | Containers, Kubernetes and Cloud-Native Model Serving | [`chapters/ch19/`](chapters/ch19/) | `shlh/k8score`, `shlh/k8sgpu`, `shlh/k8svllm`, `shlh/gaie`, `shlh/llmd` (+4 more) |
| **Chapter 20** | Infrastructure as Code, Networking and Storage | [`chapters/ch20/`](chapters/ch20/) | `shlh/weightlog`, `shlh/iaccluster`, `shlh/aigateway` |
| **Chapter 21** | Security, Privacy, Sovereignty and Confidential Computing | [`chapters/ch21/`](chapters/ch21/) | `shlh/tenancy`, `shlh/reqidentity`, `shlh/threatmodel`, `shlh/airgap`, `shlh/supplychain` (+5 more) |

### Part VI — Operating and Governing Production AI

| Chapter | Title | Chapter Folder | Core Packages |
| :--- | :--- | :--- | :--- |
| **Chapter 22** | Evaluation, Benchmarking and Model Governance | [`chapters/ch22/`](chapters/ch22/) | `shlh/goldenset`, `shlh/benchcritique`, `shlh/judges`, `shlh/nodebench`, `shlh/proddrift` (+1 more) |
| **Chapter 23** | Production Engineering, Observability, SRE and Disaster Recovery | [`chapters/ch23/`](chapters/ch23/) | `shlh/observability`, `shlh/slosre`, `shlh/rollouts`, `shlh/incidents`, `shlh/platformteam` |
| **Chapter 24** | AI FinOps, Capacity Planning and Performance Economics | [`chapters/ch24/`](chapters/ch24/) | `shlh/workload`, `shlh/tokencost`, `shlh/sourcing`, `shlh/capacity`, `shlh/metering` (+2 more) |

### Part VII — Enterprise Architectural Mastery

| Chapter | Title | Chapter Folder | Core Packages |
| :--- | :--- | :--- | :--- |
| **Chapter 25** | Enterprise Reference Architectures and End-to-End Implementation | [`chapters/ch25/`](chapters/ch25/) | `shlh/cap1_workstation`, `shlh/cap2_teambox`, `shlh/cap3_cloud`, `shlh/cap4_k8s`, `shlh/cap5_fleet` (+4 more) |
