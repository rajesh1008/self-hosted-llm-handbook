#!/usr/bin/env python3
"""Build The Self-Hosted LLM Handbook (FULL UNABRIDGED 25-Chapter / 112-Unit Edition)
formatted cleanly in the full A5 two-column Visual Edition design system (royal navy,
gold, sage, terracotta, dashed thought-experiment, dark full-span labs, 5 rotating
light figure frames, 1-page Contents + About Author, 2-page Intro, 2-page Cheat Sheet,
2-3 page References tiles, clean cream Back Cover) WITHOUT edition pills or headers/footers.

Outputs in workspace/06-deliverables/:
1. Self_Hosted_LLM_Handbook.pdf   — A5 (148 x 210 mm) two-column full-colour print PDF
   rendered with Headless Chrome (true column-span: all on openers, labs, figures, outcomes;
   two-pass exact clickable 1-page Contents + 2-page Cheat Sheet; zero headers/footers).
2. Self_Hosted_LLM_Handbook.html  — Single self-contained HTML file with embedded base64
   WOFF webfonts + embedded WebP figures and an interactive "One column / Two columns"
   screen-reading toggle + chapter jump bar.
3. Self_Hosted_LLM_Handbook.epub  — Kindle/Apple-Books-ready EPUB 3 (W3C EPUBCheck 3.3 clean,
   zero whitespace bloat, all 6 colour-coded box types, liberal bolding, GitHub code links).
4. Self_Hosted_LLM_Handbook_HTML/ — Multi-page HTML mirror with searchable sidebar.

Zero summarisation: every single unit (U001-U112), figure (375/375), Q&A (1,540), and
appendix (A-I) is preserved losslessly. Never writes to Google Drive.
"""
from __future__ import annotations

import base64
import concurrent.futures
import csv
import datetime as dt
import hashlib
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from lxml import etree
from PIL import Image

XHTML_NS = "http://www.w3.org/1999/xhtml"
EPUB_NS = "http://www.idpf.org/2007/ops"
XML_NS = "http://www.w3.org/XML/1998/namespace"
NSMAP = {None: XHTML_NS, "epub": EPUB_NS}

ROOT = Path("/Users/rajeshmahapatra/.gemini/antigravity/scratch/self-hosted-llm-handbook")
WS = ROOT / "workspace"
MS = WS / "02-manuscript"
FIGS = WS / "03-figures"
PLAN = WS / "00-plan"
FONTS = WS / "00-fonts"
CODE = WS / "04-code"
CONS = WS / "05-consolidated"
DELIV = WS / "06-deliverables"
REPO_URL = "https://github.com/rajesh1008/self-hosted-llm-handbook"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

PART_META = [
    (1, "Part I", "Foundations and Architectural Decision-Making", [1, 2, 3]),
    (2, "Part II", "Local AI Engineering", [4, 5, 6, 7, 8, 9, 10]),
    (3, "Part III", "Performance Engineering and Inference Infrastructure", [11, 12, 13, 14, 15]),
    (4, "Part IV", "Model Customisation and Specialisation", [16, 17, 18]),
    (5, "Part V", "Cloud-Native and Enterprise Infrastructure", [19, 20, 21]),
    (6, "Part VI", "Operating and Governing Production AI", [22, 23, 24]),
    (7, "Part VII", "Enterprise Architectural Mastery", [25]),
]

APPENDICES = [
    ("app-a", "Appendix A", "Laboratory Setup Guide", "app-a-lab-setup.xhtml"),
    ("app-b", "Appendix B", "Kubernetes Onboarding for Inference Engineers", "app-b-k8s-onboarding.xhtml"),
    ("app-c", "Appendix C", "Model Licences and Commercial Deployment Register", "app-c-licence-register.xhtml"),
    ("app-d", "Appendix D", "Accelerator and Memory Architecture Reference Tables", "app-d-accelerators.xhtml"),
    ("app-e", "Appendix E", "Mathematical Notation Guide and Formula Sheet", "app-e-formula-sheet.xhtml"),
    ("app-f", "Appendix F", "Migrating from TGI to vLLM and SGLang", "app-f-tgi-migration.xhtml"),
    ("app-g", "Appendix G", "Pinned Engine Flag Reference", "app-g-engine-flags.xhtml"),
    ("app-h", "Appendix H", "Companion Repository, Laboratory and Traceability Map", "app-h-repo-traceability.xhtml"),
    ("app-i", "Appendix I", "Glossary, Recent-Terms Register, Indexes and Source Register", "app-i-glossary-indexes.xhtml"),
]

# 25-chapter Cheat Sheet ("The Book on Two Pages") — plain Ideas with bold key phrases + bold capitalised Rules
CHEATSHEET = [
    (1, "Foundations, Strategy and Economics",
     "Decompose the <strong>token bill</strong> by workload, purpose and hidden reasoning volume before buying a single GPU; self-hosting wins only on <strong>steady, checkable, high-volume or sensitive</strong> workloads.",
     "Measure cost per correct answer against serverless open-weight APIs before approving hardware."),
    (2, "Model Selection, Open Weights and Licensing",
     "Open weights differ sharply in <strong>active vs total parameters</strong>, commercial licence thresholds (MAU/revenue) and task fit; narrow your shortlist with a <strong>staged selection funnel</strong>.",
     "Pin exact weight digests and verify commercial licence terms before a model enters evaluation."),
    (3, "Transformer Architecture and Internals",
     "Prefill is <strong>compute-bound</strong> across the whole prompt, whereas decode is <strong>memory-bandwidth-bound</strong> reading all weights and the growing <strong>KV cache</strong> once per output token.",
     "Size context and concurrency from KV-cache bytes per token, never from model parameter count alone."),
    (4, "Hardware Architecture, Memory and Compute",
     "Every serving tier from <strong>Apple Silicon unified memory</strong> to multi-GPU servers sits on a <strong>memory budget</strong> and <strong>roofline capacity envelope</strong> linking bandwidth, FLOPs and batch size.",
     "Calculate weights plus KV cache plus runtime headroom in binary GiB before sizing a machine."),
    (5, "Local Development on macOS, Windows and Linux",
     "Reproducible local environments pin <strong>Python, runtimes, tokenisers and model hashes</strong>, isolate caches, and validate changes cheaply on free or rented labs before committing capital.",
     "Lock environment and model digests on day one so local benchmarks reproduce six months later."),
    (6, "Local Inference: Ollama, llama.cpp, GGUF and MLX",
     "<strong>Ollama</strong> simplifies local workflows, <strong>llama.cpp/GGUF</strong> exposes bare-metal quantisation and CPU/GPU split control, and <strong>MLX</strong> maximises unified-memory throughput on Apple Silicon.",
     "Match the local runtime to your memory architecture and verify tok/s with pinned prompts."),
    (7, "Generation Control and Private Applications",
     "Deterministic <strong>chat templates, sampling controls (temperature, top-p, min-p)</strong> and grammar-constrained JSON turn probabilistic text generators into reliable private software components.",
     "Enforce structured output schemas at decode time and log every prompt template version."),
    (8, "Local Speech, Voice and Multimodal AI",
     "End-to-end private <strong>ASR, diarisation, vision and document pipelines</strong> combine strict audio/image preprocessing, word-error-rate gates and bounded memory budgets across modalities.",
     "Gate multimodal pipelines on domain-specific extraction accuracy and latency, not demo clips."),
    (9, "RAG and Context Engineering",
     "High-precision private retrieval pairs <strong>hybrid BM25 + dense embeddings</strong> with cross-encoder <strong>rerankers</strong>, verifiable citations, and tenant-scoped semantic caching.",
     "Evaluate retrieval recall and citation faithfulness independently from generator prose quality."),
    (10, "Local Agents, MCP, Tools and Coding Agents",
     "<strong>MCP</strong> standardises tool discovery but never confers authority; production agents require <strong>least-privilege sandboxes, hard step/token budgets and sticky prefix routing</strong>.",
     "Treat every tool output as untrusted input and cap steps, wall time and spend per run."),
    (11, "GPU Architecture, CUDA, Kernels and Profiling",
     "Modern GPUs separate <strong>Tensor Core FLOPs, HBM bandwidth and SRAM</strong>; kernel fusion (<strong>FlashAttention</strong>) and <strong>Nsight profiling</strong> expose whether latency is compute, memory or launch bound.",
     "Profile on real prompt/output shapes before tuning engine flags or buying faster accelerators."),
    (12, "Quantisation, Compression and Memory",
     "<strong>FP8, INT4/AWQ and KV-cache quantisation</strong> cut memory footprints and raise batch ceilings, but every bit removed carries a measurable <strong>task-accuracy risk</strong> that varies by workload.",
     "Approve quantisation only after passing your task golden set within its quality tolerance."),
    (13, "High-Performance Inference: vLLM and SGLang",
     "<strong>PagedAttention, continuous batching, chunked prefill and prefix caching</strong> unlock order-of-magnitude goodput gains when tuned explicitly against <strong>TTFT and TPOT SLOs</strong>.",
     "Tune max-num-seqs, chunk size and prefix cache against SLO-compliant goodput, not peak tok/s."),
    (14, "Distributed Inference and Parallelism",
     "<strong>Tensor parallelism</strong> cuts single-request latency over NVLink, <strong>pipeline parallelism</strong> spans nodes with bubble overhead, and <strong>expert parallelism</strong> scales sparse MoE across all-to-all fabrics.",
     "Use tensor parallelism inside one high-bandwidth node before paying cross-node network tax."),
    (15, "Speculative Decoding and Disaggregated Serving",
     "<strong>Speculative decoding</strong> trades spare compute for lower decode latency, while <strong>prefill/decode disaggregation</strong> removes prefill interference spikes via high-speed KV transfer (NIXL).",
     "Adopt disaggregation when long prompts break interactive TPOT SLOs on shared GPU pools."),
    (16, "Fine-Tuning, SFT, LoRA and QLoRA",
     "Climb the <strong>specialisation ladder</strong> (prompt -> RAG -> LoRA -> full fine-tune) only when data quality is verified; <strong>LoRA/QLoRA</strong> adapts task behaviour at a fraction of full-training memory.",
     "Clean, deduplicated task data beats larger parameter counts in every fine-tuning project."),
    (17, "Preference Optimisation, RLVR and Distillation",
     "<strong>DPO</strong> aligns style and constraints, <strong>RLVR/GRPO</strong> sharpens verifiable reasoning, and <strong>distillation</strong> transfers frontier capability into fast, cheap small models.",
     "Use verifiable rewards where ground-truth checkers exist and measure distillation ROI in cost per answer."),
    (18, "Model Routing, Cascades and Heterogeneous Fleets",
     "<strong>Confidence-calibrated cascades</strong> send routine traffic to small specialists and escalate only hard cases, governed by a <strong>fail-closed egress policy</strong> protecting sensitive data.",
     "Prove that escalation raises overall accuracy enough to pay for its added latency and spend."),
    (19, "Containers, Kubernetes and Cloud-Native Serving",
     "Production serving on Kubernetes combines <strong>MIG/DRA GPU allocation, GAIE KV-aware routing, llm-d well-lit paths</strong> and <strong>queue/KV-driven KEDA autoscaling</strong> with hysteresis.",
     "Never autoscale LLMs on CPU or raw GPU SM utilisation; scale on queue depth and KV pressure."),
    (20, "IaC, Networking, Storage and the AI Gateway",
     "<strong>OpenTofu/Terraform IaC, immutable node images, mTLS, fast weight logistics</strong> and a single <strong>OpenAI-compatible AI Gateway</strong> decouple applications from underlying engines and clouds.",
     "Route every model call through one gateway holding virtual keys, quotas, aliases and audit logs."),
    (21, "Security, Privacy, Sovereignty and TEEs",
     "Close <strong>prefix-cache side channels, confused-deputy agent paths, pickle supply-chain RCE</strong> and egress leaks; add <strong>GPU Confidential Computing</strong> and EU/DPDP evidence trails where mandated.",
     "Enforce security in deterministic infrastructure layers, never rely on probabilistic guardrails alone."),
    (22, "Evaluation, Benchmarking and Model Governance",
     "Build a <strong>task golden set</strong> with confidence intervals, log <strong>replayable request records</strong> for drift detection, and enforce machine-checked <strong>Model Cards</strong> across the full lifecycle.",
     "Pass or fail every candidate on your own workload slices, never on public leaderboard averages."),
    (23, "Observability, SRE, Rollouts and Disaster Recovery",
     "Correlate <strong>OTel GenAI traces, prompt-stratified SLO burn rates and DCGM GPU metrics</strong>; ship every model or engine change through <strong>shadow, mSPRT canary and tested DR/chaos drills</strong>.",
     "Gate every weight, prompt or engine change behind automatic rollback triggers and tested backups."),
    (24, "AI FinOps, Capacity Planning and Sustainability",
     "Optimise <strong>reserved, on-demand and spot GPUs</strong> via diurnal load curves, allocate shared clusters by <strong>GPU-seconds rather than raw tokens</strong>, and track <strong>J/tok, PUE and Scope 2/3 carbon</strong>.",
     "Charge shared GPUs by compute and KV occupancy so long-context workloads carry their real cost."),
    (25, "Enterprise Reference Architectures and Capstones",
     "Twenty end-to-end <strong>reference architectures</strong> span offline developer Macs, team boxes, K8s estates, specialised fleets and air-gapped sovereign clusters, reconciled in a CFO P&amp;L review.",
     "Keep irregular, low-volume frontier tasks on commercial APIs and self-host your steady core."),
]

# Chapter-level outcomes for "After this chapter you can" box (4 concise capitalised bullets per chapter)
CHAPTER_OUTCOMES = {
    1: ["Decompose any commercial LLM invoice by workload, purpose and hidden reasoning tokens.", "Apply the self-host decision ledger to separate viable candidates from API-native workloads.", "Build a seven-layer sovereignty control map distinguishing residency from operational autonomy.", "Quantify configuration levers that cut token spend before purchasing any GPU hardware."],
    2: ["Distinguish true open-source licences from commercial MAU or revenue-gated open weights.", "Compare dense and Mixture-of-Experts releases using active versus total parameter budgets.", "Run a staged selection funnel to shortlist models on task fit rather than leaderboard hype.", "Match workloads across the model size ladder from 3B specialists to frontier fallbacks."],
    3: ["Trace a prompt from UTF-8 bytes and BPE merges through attention layers to sampled output.", "Compute exact KV-cache memory footprints across MHA, GQA and Multi-Head Latent Attention.", "Explain why prefill is compute-bound while autoregressive decode is memory-bandwidth-bound.", "Predict token inflation across multilingual scripts including Devanagari and Tamil."],
    4: ["Budget GPU VRAM and Apple Silicon unified memory across weights, KV cache and overhead.", "Derive roofline arithmetic intensity to predict prefill and decode ceilings on any accelerator.", "Size desk-side unified-memory boxes and identify exact concurrency limits of a single node.", "Evaluate hardware portability trade-offs across NVIDIA, AMD Instinct, Intel Gaudi and Apple Silicon."],
    5: ["Configure a pinned, reproducible local AI workstation across macOS, Windows/WSL2 and Linux.", "Benchmark local model candidates fairly and diagnose memory thrashing or template failures.", "Use cheap and free cloud GPU laboratories safely with hard spend caps and artefact exports.", "Maintain lockfiles for runtimes, tokenisers and weight SHA-256 digests across a team."],
    6: ["Operate Ollama reliably for team prototypes while understanding its concurrency defaults.", "Configure llama.cpp and GGUF quantisation splits for optimal CPU/GPU offload and KV size.", "Serve local models on Apple Silicon with MLX and mlx-lm respecting wired-memory limits.", "Select the right local runtime for interactive coding, batch extraction or offline research."],
    7: ["Control sampling stability using temperature, top-k, top-p, min-p and deterministic seeds.", "Enforce strict JSON and grammar-constrained decoding to eliminate parser retry storms.", "Assemble a complete private web and CLI application with pinned templates and audit logs.", "Prevent silent chat-template drift when upgrading model families or serving backends."],
    8: ["Engineer an offline speech-to-text, alignment and diarisation pipeline with WER quality gates.", "Serve local vision-language and document-parsing models with deterministic PDF ingestion.", "Budget unified memory and VRAM across concurrent ASR, vision, embedding and text models.", "Separate Tier T0 CPU contract verification from physical microphone and Metal/CUDA testing."],
    9: ["Build a grounded hybrid BM25 plus dense-vector RAG pipeline with cross-encoder reranking.", "Specialise domain embeddings and rerankers and measure retrieval recall independently.", "Design tenant-scoped exact and verified semantic caches with numeric/entity false-hit vetoes.", "Detect retrieval poisoning, citation hallucinations and stale-index drift before users do."],
    10: ["Implement MCP tool servers over stdio and HTTP with strict schema and directory boundaries.", "Run sandboxed coding agents inside disposable git worktrees with explicit human approval gates.", "Serve multi-turn agents on Kubernetes using session affinity to preserve prefix-cache hits.", "Enforce hard step, wall-clock, token and spend budgets across autonomous agent runs."],
    11: ["Map transformer matrix multiplies and attention onto GPU SMs, Tensor Cores, SRAM and HBM.", "Explain how FlashAttention and kernel fusion eliminate HBM round trips during attention.", "Interpret Nsight and kernel profiling traces to isolate compute, memory and launch bottlenecks.", "Predict FP16, BF16, FP8 and FP4 hardware speedups from exact accelerator ridge points."],
    12: ["Compare FP16, BF16, FP8, INT8, INT4 and MXFP4 formats including block-scaling overhead.", "Apply the Quantisation Risk Card to measure task-specific accuracy loss before deployment.", "Size long-context deployments using FP8/INT8 KV-cache quantisation without tail collapse.", "Balance throughput gains from aggressive compression against structured-output reliability."],
    13: ["Deploy and tune vLLM and SGLang endpoints with PagedAttention, chunked prefill and prefix caching.", "Serve structured JSON, tool calls, reasoning traces and hot-swapped LoRA adapters at scale.", "Optimise engine parameters against prompt-stratified TTFT and TPOT service-level objectives.", "Compare engines objectively and serve embeddings, rerankers and multimodal workloads cleanly."],
    14: ["Choose between data, tensor, pipeline and context parallelism from first-principles comm math.", "Deploy multi-GPU and multi-node models across NVLink, InfiniBand and RoCEv2 fabrics.", "Serve large sparse Mixture-of-Experts models with expert parallelism and balanced token routing.", "Diagnose all-reduce and all-to-all communication bottlenecks before scaling cluster size."],
    15: ["Calculate expected speedup and break-even acceptance rates for speculative decoding.", "Design disaggregated prefill and decode pools connected by high-bandwidth KV transfer (NIXL).", "Eliminate prefill-induced decode stalls on mixed short- and long-context production traffic.", "Size prefill-to-decode replica ratios dynamically for shifting diurnal prompt lengths."],
    16: ["Apply the specialisation ladder to decide when prompting or RAG beats fine-tuning.", "Curate, deduplicate and govern fine-tuning datasets with verifiable provenance and leakage checks.", "Compute exact SFT, LoRA and QLoRA memory budgets and run adaptation on Mac or single GPUs.", "Evaluate, merge, version and register fine-tuned adapters inside a controlled model registry."],
    17: ["Train preference-aligned models with DPO and avoid reward hacking or verbosity collapse.", "Apply reinforcement fine-tuning with verifiable rewards (RLVR/GRPO) to checkable tasks.", "Distil frontier reasoning into fast, compact student models with rigorous teacher-data hygiene.", "Model full specialisation ROI including training compute, data curation and maintenance."],
    18: ["Design a multi-tier specialised task fleet combining small, medium and frontier models.", "Build calibrated routers and confidence-gated cascades that lower cost per correct answer.", "Enforce fail-closed egress policies with deterministic PII scanning and pseudonymisation.", "Measure hybrid traffic splits with bootstrap confidence intervals and counterfactual replay."],
    19: ["Deploy LLM workloads on Kubernetes using Deployments, StatefulSets and LeaderWorkerSet.", "Partition GPUs safely with MIG, Dynamic Resource Allocation (DRA) and DCGM health checks.", "Configure Gateway API Inference Extension (GAIE) and llm-d for KV- and prefix-aware routing.", "Design non-oscillating KEDA autoscalers and multi-region hybrid Kubernetes estates."],
    20: ["Eliminate cold-start bottlenecks using NVMe caching, OCI streaming and regional weight mirrors.", "Compare EKS, GKE, AKS, neoclouds and bare metal while keeping core manifests portable.", "Implement OpenTofu/Terraform IaC, immutable node images, automated mTLS and external secrets.", "Operate a single OpenAI-compatible AI Gateway enforcing virtual keys, quotas and policy hooks."],
    21: ["Close cross-tenant prefix-cache timing side channels and noisy-neighbour GPU contention.", "Propagate human, service and agent OBO identities safely from gateway to RAG and MCP tools.", "Threat-model self-hosted estates across STRIDE, OWASP LLM and MITRE ATLAS with air-gap proofs.", "Harden supply chains (safetensors, AI-BOMs, Cosign), GPU TEEs and EU AI Act / DPDP audit trails."],
    22: ["Construct task golden sets and statistical acceptance gates that reflect real business value.", "Expose public benchmark contamination and calibrate automated LLM judges against humans.", "Benchmark single nodes honestly for SLO-compliant goodput under realistic concurrency.", "Run replayable request records, online drift detection and machine-checked Model Cards."],
    23: ["Instrument inference stacks with OpenTelemetry GenAI, custom Prometheus buckets and DCGM.", "Configure prompt-stratified SLOs, multi-burn-rate error budgets and six GPU on-call runbooks.", "Execute safe model and engine rollouts via shadow traffic, mSPRT canaries and auto-rollback.", "Verify RPO/RTO disaster recovery drills, chaos game days and humane platform team staffing."],
    24: ["Profile workload token distributions and compute realistic fully-loaded cost per million tokens.", "Evaluate buy, rent, colocate, sovereign cloud and commercial API options rigorously.", "Allocate shared GPU cluster costs fairly by GPU-seconds and reserved share rather than tokens.", "Optimise reserved/on-demand/spot portfolios and report J/tok, PUE and Scope 2/3 carbon accurately."],
    25: ["Assemble complete offline developer workstations and small-team desk-side AI servers.", "Launch production cloud and Kubernetes multi-tenant AI endpoints with CFO-grade proof.", "Operate specialised fleets and air-gapped sovereign estates meeting EU and national regulations.", "Run Day-2 outages, upgrades, audits, year-end P&L reviews and quarterly architecture refreshes."],
}

# Curated verified References tiles grouped by Part I–VII + final Regulation/Standards/Tools tile (SKILL.md §2.6)
REFERENCES_BY_PART = [
    ("Part I · Foundations, Licensing & Transformers (Ch 1–3)", [
        ("Vaswani et al. (2017)", "Attention Is All You Need (NeurIPS 2017, arXiv:1706.03762). Foundational transformer self-attention and scaled dot-product formulation."),
        ("Dao et al. (2022–2024)", "FlashAttention (arXiv:2205.14135), FlashAttention-2 (arXiv:2307.08691) and FlashAttention-3 (arXiv:2407.08608). IO-aware exact attention tiling."),
        ("DeepSeek-AI (2024)", "DeepSeek-V2 (arXiv:2405.04434) and DeepSeek-V3 Technical Report (arXiv:2412.19437). Multi-Head Latent Attention (MLA), sparse MoE and FP8 training."),
        ("OSI Open Source AI Definition (OSAID 1.0)", "Open Source Initiative criteria distinguishing true OSI open-source weights from MAU/revenue-gated open-weight licences."),
    ]),
    ("Part II · Hardware, Local Runtimes, RAG & Agents (Ch 4–10)", [
        ("Apple Silicon Local Serving Benchmark (2025)", "Comparative study of MLX, llama.cpp, Ollama, MLC-LLM and PyTorch MPS on unified memory (arXiv:2511.05502)."),
        ("Apple MLX & mlx-lm", "Official Apple ML Research framework for M-series GPU Neural Accelerators and distributed unified-memory inference (github.com/ml-explore/mlx-lm)."),
        ("llama.cpp & GGUF v3 Specification", "ggml-org bare-metal C++/CUDA/Metal inference runtime and binary quantisation format (github.com/ggml-org/llama.cpp; docs/gguf.md)."),
        ("Ollama & Modelfile Reference", "Local runtime packaging, KV concurrency defaults and Apple Silicon MLX backend releases (github.com/ollama/ollama/releases)."),
        ("Model Context Protocol (MCP 2025-11-25)", "Standardised tool, prompt and resource discovery transport (stdio / Streamable HTTP) separating schema discovery from runtime authorisation."),
    ]),
    ("Part III · GPU Kernels, Quantisation & Serving Engines (Ch 11–15)", [
        ("Kwon et al. (2023)", "Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM, SOSP 2023, arXiv:2309.06180)."),
        ("Zheng et al. (2024)", "SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention, NeurIPS 2024, arXiv:2312.07104)."),
        ("Agrawal et al. (2024)", "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (Chunked Prefill, OSDI 2024, arXiv:2403.02310)."),
        ("Zhong et al. (2024)", "DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving (OSDI 2024, arXiv:2401.09670)."),
        ("Lin et al. (2024); Frantar et al. (2023); Dettmers et al. (2022)", "AWQ (arXiv:2306.00978), GPTQ (arXiv:2210.17323) and LLM.int8() (arXiv:2208.07339) post-training weight quantisation."),
        ("Microscaling FP4 & NVFP4 Studies (2025–2026)", "Post-training MXFP4 and NVFP4 accuracy and block-scaling analyses (arXiv:2509.23202, ICLR 2026; arXiv:2603.08713)."),
        ("Leviathan et al. (2023); Li et al. (2025)", "Speculative Decoding (ICML 2023, arXiv:2211.17192) and EAGLE-3 feature-level speculative heads (arXiv:2503.01840)."),
        ("System-Aware KV-Cache Surveys (2026)", "Towards Efficient LLM Serving (ACL 2026 Findings, arXiv:2607.08057) and Distributed Memory Hierarchy Survey (arXiv:2607.02574)."),
        ("DeepSeek DeepEP", "All-to-all Mixture-of-Experts communication kernels over NVLink and RDMA (github.com/deepseek-ai/DeepEP)."),
    ]),
    ("Part IV · Fine-Tuning, Alignment & Routing (Ch 16–18)", [
        ("Hu et al. (2021); Dettmers et al. (2023)", "LoRA: Low-Rank Adaptation of Large Language Models (arXiv:2106.09685) and QLoRA 4-bit NormalFloat fine-tuning (arXiv:2305.14314)."),
        ("Rafailov et al. (2023); Hong et al. (2024)", "Direct Preference Optimization (DPO, arXiv:2305.18290) and Odds Ratio Preference Optimization (ORPO, arXiv:2403.07691)."),
        ("Shao et al. (2024); DeepSeek-AI (2025)", "DeepSeekMath / GRPO (arXiv:2402.03300) and DeepSeek-R1 Reinforcement Learning with Verifiable Rewards (arXiv:2501.12948)."),
        ("Signal-Driven Semantic Routing (2026)", "Multi-model semantic decision routing and Envoy ext-proc classification for heterogeneous LLM fleets (arXiv:2603.04444)."),
        ("Hugging Face TRL & PEFT", "Official fine-tuning, DPO/GRPO trainer and adapter lifecycle documentation (huggingface.co/docs/trl/)."),
    ]),
    ("Part V · Kubernetes, IaC, Gateways & Security (Ch 19–21)", [
        ("Kubernetes Gateway API Inference Extension (GAIE)", "Endpoint Picker Protocol (EPP) for KV-cache-aware and prefix-aware inference load balancing (kubernetes-sigs/gateway-api-inference-extension)."),
        ("llm-d Distributed Serving (CNCF Sandbox 1.0)", "Well-lit Kubernetes serving paths combining vLLM, GAIE, NIXL disaggregation and KEDA autoscaling (github.com/llm-d/llm-d)."),
        ("NVIDIA Dynamo 1.0, NIXL & Confidential Computing", "Disaggregated serving runtime, RDMA KV transfer, H100/B200 GPU TEE attestation and DCGM telemetry (github.com/ai-dynamo/dynamo)."),
        ("Safetensors & Sigstore Cosign", "Zero-pickle safe tensor serialisation (github.com/huggingface/safetensors) and keyless OCI/weight cryptographic signing (docs.sigstore.dev)."),
        ("OWASP Top 10 for LLM Applications & MITRE ATLAS", "Adversarial threat matrices for prompt injection, confused-deputy tool abuse, prefix-cache side channels and supply-chain compromise."),
    ]),
    ("Part VI · Evaluation, SRE, FinOps & Carbon (Ch 22–24)", [
        ("Johari, Koomen, Pekelis & Walsh (2022)", "Always Valid Inference: Continuous Monitoring of A/B Tests (mSPRT, Operations Research 70(3)). Foundation for continuous canary rollback gates."),
        ("OpenTelemetry GenAI Semantic Conventions", "Standardised span attributes, token-usage counters and prompt-stratified latency histograms for production LLM tracing."),
        ("Prometheus, DCGM & KEDA Autoscaling", "GPU utilisation/XID/thermal metrics, custom TTFT/TPOT histogram buckets and queue/KV-driven autoscaling with hysteresis (keda.sh/docs)."),
        ("Green Software & Carbon Accounting Standards", "GHG Protocol Scope 2/3 methodology, ASHRAE PUE/WUE data-centre metrics and Joules-per-token workload reporting."),
    ]),
    ("Part VII · Enterprise Reference Architectures & Capstones (Ch 25)", [
        ("Companion Repository (Rajesh Ranjan Mahapatra)", "Complete chapter-wise Python packages, 18 lab families (Lab A–R), 12 Decision Frameworks, 20 Reference Architectures and 2,584 automated tests: github.com/rajesh1008/self-hosted-llm-handbook."),
        ("Saffron Ledger, Nilgiri Labs & Aldermoor Case Ledgers", "Deterministic synthetic running-case telemetry and Year-End P&L reconciliation models shipped under chapters/ch01–ch25 in the companion repository."),
    ]),
]

REFERENCES_REG_STANDARDS = [
    ("EU AI Act & Digital Omnibus", "Regulation (EU) 2024/1689 as amended by Regulation (EU) 2026/1744 (in force 27 Jul 2026; GPAI & Art. 50 from 2 Aug 2026; Annex III Dec 2027; Annex I Aug 2028)."),
    ("EU GDPR & DORA", "Regulation (EU) 2016/679 (Chapter V cross-border transfers, data minimisation, erasure) and Regulation (EU) 2022/2554 (financial ICT concentration risk & exit drills)."),
    ("India DPDP Act 2023 & DPDP Rules 2025", "Digital Personal Data Protection Act 2023 and Rules notified 13 Nov 2025 (phased to May 2027); RBI/SEBI sectoral guidance and IndiaAI Mission compute pool."),
    ("US HIPAA Privacy & Security Rules", "45 CFR Parts 160 & 164 governing PHI isolation, encryption in transit/at rest/in use (GPU TEEs) and immutable audit trails."),
    ("ISO/IEC 42001:2023 & NIST AI RMF 1.0 / AI 600-1", "AI Management System certification standard (ISO 42001) and NIST Generative AI Risk Management Framework."),
    ("Primary Engine & Platform Docs", "vLLM (docs.vllm.ai), SGLang (docs.sglang.ai), Kubernetes DRA/NetworkPolicy (kubernetes.io/docs), OpenTofu (opentofu.org/docs), Hugging Face TGI Migration Notice."),
]

# Expanded 320+ high-signal domain terms for genuinely liberal, executive-scannable bolding
BOLD_TERMS = [
    # Core LLM & Transformer internals
    "Multi-Head Latent Attention", "Grouped-Query Attention", "Multi-Query Attention", "FlashAttention",
    "PagedAttention", "RadixAttention", "continuous batching", "chunked prefill", "automatic prefix caching",
    "prefix caching", "prefix cache", "prompt caching", "prompt cache", "speculative decoding",
    "disaggregated serving", "prefill/decode disaggregation", "prefill-decode disaggregation",
    "KV cache", "KV-cache", "key-value cache", "memory bandwidth", "memory-bandwidth-bound",
    "compute-bound", "launch-bound", "arithmetic intensity", "ridge point", "roofline model",
    "roofline", "Tensor Cores", "unified memory", "wired memory", "tensor parallelism",
    "pipeline parallelism", "expert parallelism", "context parallelism", "data parallelism",
    "Mixture-of-Experts", "sparse MoE", "all-reduce", "all-to-all", "collective communication",
    "NVLink", "NVSwitch", "InfiniBand", "RoCEv2", "RDMA", "NIXL", "CUDA graphs", "CUDA graph",
    "kernel fusion", "self-attention", "rotary positional embeddings", "RoPE", "RMSNorm", "SwiGLU",
    "autoregressive decode", "forward pass", "decode step", "prefill phase", "decode phase",
    "batch size", "context window", "active parameters", "total parameters", "hidden state",
    "byte-pair encoding", "BPE", "token inflation", "vocab size", "logit bias", "softmax",
    # Formats, compression & hardware
    "post-training quantisation", "quantisation-aware training", "KV-cache quantisation",
    "Quantisation Risk Card", "activation-aware weight quantisation", "block scaling",
    "MXFP4", "NVFP4", "FP8", "FP4", "INT4", "INT8", "BF16", "FP16", "AWQ", "GPTQ", "GGUF",
    "safetensors", "weight digest", "SHA-256", "memory footprint", "memory budget",
    "memory budget equation", "capacity envelope", "binary GiB", "VRAM", "HBM", "HBM3e", "SRAM",
    "PCIe", "NVIDIA H100", "NVIDIA H200", "NVIDIA B200", "NVIDIA GB200", "NVIDIA L40S",
    "AMD MI300X", "AMD Instinct", "Intel Gaudi", "Apple Silicon", "M5 Max", "M5 Pro",
    "RTX 4090", "RTX 5090", "Metal", "Nsight", "memory thrashing",
    # Local runtimes, generation control, multimodal, RAG & agents
    "vLLM", "SGLang", "TensorRT-LLM", "llama.cpp", "llama-server", "Ollama", "MLX", "mlx-lm",
    "llm-d", "NVIDIA Dynamo", "KServe", "Ray Serve", "LM Studio",
    "chat template", "chat-template drift", "structured outputs", "structured output",
    "grammar-constrained decoding", "constrained decoding", "JSON schema", "tool calling",
    "temperature", "top-p", "min-p", "top-k", "sampling", "deterministic seed",
    "word error rate", "WER", "diarisation", "vision-language", "OCR", "PDF ingestion",
    "hybrid retrieval", "cross-encoder reranker", "cross-encoder", "reranker", "reranking",
    "reciprocal rank fusion", "BM25", "dense embeddings", "vector index", "semantic cache",
    "semantic caching", "retrieval recall", "citation faithfulness", "retrieval poisoning",
    "chunking", "Model Context Protocol", "MCP", "Streamable HTTP", "stdio",
    "confused deputy", "privilege separation", "least-privilege sandbox", "least privilege",
    "git worktree", "approval gate", "human-in-the-loop", "session affinity",
    "sticky prefix routing", "step budget", "token budget", "tool output",
    # Specialisation, fine-tuning, alignment & routing
    "specialisation ladder", "supervised fine-tuning", "preference optimisation",
    "reinforcement fine-tuning", "verifiable rewards", "QLoRA", "LoRA", "DoRA",
    "DPO", "ORPO", "RLVR", "GRPO", "PPO", "distillation", "knowledge distillation",
    "reward hacking", "verbosity collapse", "catastrophic forgetting", "data deduplication",
    "data leakage", "dataset provenance", "adapter merging", "model registry",
    "confidence-gated cascade", "calibrated cascade", "semantic router", "model routing",
    "fail-closed egress", "fail-closed", "egress gate", "egress policy", "pseudonymisation",
    "PII redaction", "PII scanning", "counterfactual replay", "bootstrap confidence interval",
    # Economics, FinOps & Strategy
    "token bill", "hidden volume", "hidden reasoning", "reasoning tokens",
    "cost per correct answer", "cost per million tokens", "break-even utilisation", "break-even",
    "self-host decision ledger", "decision ledger", "sovereignty control map",
    "staged selection funnel", "selection funnel", "model size ladder", "goodput",
    "SLO-compliant goodput", "TTFT", "TPOT", "ITL", "inter-token latency",
    "time to first token", "time per output token", "tail latency", "head-of-line blocking",
    "queue depth", "KV pressure", "KV-cache utilisation", "diurnal load", "newsvendor",
    "chargeback", "showback", "GPU-seconds", "reserved capacity", "on-demand", "spot instances",
    "total cost of ownership", "TCO", "payback period", "payback", "NPV", "IRR", "P&L",
    "Scope 2", "Scope 3", "PUE", "WUE", "Joules per token", "carbon intensity",
    "open-weight", "open-source", "OSI-only", "commercial licence", "MAU threshold",
    "commercial API", "serverless API", "self-hosting", "self-hosted", "frontier fallback",
    # Kubernetes, IaC, Gateway, Security, SRE & Governance
    "Kubernetes", "Gateway API Inference Extension", "GAIE", "Endpoint Picker", "EPP",
    "LeaderWorkerSet", "StatefulSet", "GPU Operator", "Dynamic Resource Allocation", "DRA",
    "Multi-Instance GPU", "MIG", "KEDA", "hysteresis", "cold start", "cold-start",
    "OCI streaming", "NVMe cache", "weight logistics", "AI Gateway", "virtual keys",
    "OpenTofu", "Terraform", "immutable infrastructure", "immutable node image",
    "mTLS", "SPIFFE", "SPIRE", "zero trust", "NetworkPolicy", "external secrets",
    "timing side channel", "prefix-cache side channel", "tenant-salted prefix keying",
    "noisy neighbour", "noisy-neighbour", "multi-tenancy", "multi-tenant", "tenant isolation",
    "Confidential Computing", "Trusted Execution Environment", "GPU TEE", "remote attestation",
    "Intel TDX", "AMD SEV-SNP", "AI-BOM", "SBOM", "Sigstore Cosign", "Cosign",
    "pickle", "supply-chain", "prompt injection", "indirect prompt injection", "jailbreak",
    "red-teaming", "air-gapped", "air gap", "zero-egress", "data residency", "sovereignty",
    "operational autonomy", "audit trail", "audit log", "WORM", "HSM",
    "OpenTelemetry GenAI", "OpenTelemetry", "Prometheus", "DCGM", "XID",
    "error budget", "multi-burn-rate", "burn rate", "mSPRT", "shadow traffic",
    "canary rollout", "automatic rollback", "rollback trigger", "RPO", "RTO",
    "disaster recovery", "chaos engineering", "game day", "blameless postmortem",
    "golden set", "task golden set", "benchmark contamination", "LLM judge",
    "replayable request record", "drift detection", "Model Card", "lifecycle governance",
    "EU AI Act", "Digital Omnibus", "GDPR", "DPDP", "DORA", "HIPAA", "ISO/IEC 42001", "NIST AI RMF",
    "Decision Framework", "Reference Architecture", "Architecture Decision Record",
    # Running cases & core engineering nouns
    "Saffron Ledger", "Nilgiri Labs", "Aldermoor",
    "input tokens", "output tokens", "cached tokens", "image tokens", "usage records", "usage record",
    "price tier", "price tiers", "frontier-tier", "mid-tier", "small-tier", "platform engineer",
    "internal gateway", "rule of thumb", "word counts", "vision model", "retry rate",
    "schema-failure", "staging environment", "production traffic", "evaluation set",
    "field-level accuracy", "hardware decision", "configuration changes", "model update",
    "throughput", "latency", "quantisation", "fine-tuning", "tokeniser", "tokenisation",
    "embeddings", "guardrail", "guardrails", "sandbox", "sandboxing", "encryption",
    "observability", "runbook", "rollback", "canary", "autoscaling", "utilisation",
    "prefill", "decode", "attention", "weights", "SLI", "SLO", "SLA",
]

# Separate case-sensitive short acronyms vs case-insensitive multi-char terms
_CS_TERMS = [t for t in set(BOLD_TERMS) if len(t) <= 4 and any(c.isupper() for c in t)]
_CI_TERMS = [t for t in set(BOLD_TERMS) if t not in _CS_TERMS]

BOLD_REGEX_CS = re.compile(
    r"(?<![A-Za-z0-9_/-])(" + "|".join(re.escape(t) for t in sorted(_CS_TERMS, key=len, reverse=True)) + r")(?![A-Za-z0-9_/-])"
)
BOLD_REGEX_CI = re.compile(
    r"(?<![A-Za-z0-9_/-])(" + "|".join(re.escape(t) for t in sorted(_CI_TERMS, key=len, reverse=True)) + r")(?![A-Za-z0-9_/-])",
    re.I,
)

# Quantitative thresholds, budgets, currencies, SLOs, hardware & lab badges
QUANT_REGEX = re.compile(
    r"(?<![A-Za-z0-9_/-])("
    r"(?:USD|INR|EUR)\s+[\d,]+(?:\.\d+)?(?:/[A-Za-z0-9]+)?|"
    r"Rs\.?\s+[\d,]+(?:\.\d+)?\s*(?:lakh|crore)?|"
    r"\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%|GiB|GB/s|TB/s|TB per second|GB|MB|TFLOPS|TOPS|ms|milliseconds|seconds|tok/s|tokens per second|J/tok|kW|MW|Gbps|billion|million|lakh|x\b)|"
    r"p9[59]\s+(?:TTFT|TPOT|latency|ITL)|"
    r"Tier\s+T[0-5]|"
    r"Framework\s+(?:1[0-2]|[1-9])\b|"
    r"RA\s+(?:20|1\d|[1-9])\b|"
    r"Lab\s+[A-R](?:\.\d+)?"
    r")(?![A-Za-z0-9_/-])"
)

# Short, punchy takeaway / rule sentences (4-16 words containing strong insight markers)
TAKEAWAY_SIGNAL_RE = re.compile(
    r"\b(?:never|always|only|poor guide|beats|fails|dominates|determines|bottleneck|"
    r"ceiling|floor|rule is|wins only|matters most|cannot be assumed|must be|"
    r"is bounded by|is limited by|pays for itself|stand out|consequences affect|"
    r"not the most expensive|cheaper than|faster than|breaks down|is not a|"
    r"does not confer|is never|no single|the real cost|hard cap|fail closed)\b",
    re.I,
)

# Substantive definitional opener (explicitly rejecting weak pronouns & ordinals)
DEF_REGEX = re.compile(
    r"^((?:A|An|The)\s+[A-Za-z0-9][A-Za-z0-9\s-]{4,42}?)(?=\s+(?:is|are|means|measures|defines|determines|controls|governs|represents|sets|caps|requires|causes|prevents|separates|eliminates|protects)\b)"
)
WEAK_DEF_PREFIXES = (
    "the first", "the second", "the third", "the fourth", "the fifth", "the last", "the next",
    "the other", "the same", "the only", "the rest", "the result", "the answer", "the question",
    "the message", "the problem", "the point", "the difference", "the reason", "the trouble",
    "this ", "that ", "these ", "those ", "there ", "it ",
)

# Global lookup tables populated at assembly start from chapter_crosswalk.csv
UNIT_TO_CH_SEC: dict[int, tuple[int, int]] = {}
UNIT_FIG_TO_CH_FIG: dict[tuple[int, int], tuple[int, int]] = {}

EDITION_SCRUB_PATTERNS = [
    (re.compile(r"\s*[—–-]\s*Definitive Mastery Edition", re.I), ""),
    (re.compile(r"\bDefinitive Mastery Edition\b", re.I), "Complete Edition"),
    (re.compile(r"\s*[—–-]\s*Visual Edition", re.I), ""),
    (re.compile(r"\bVisual Edition\b", re.I), ""),
    (re.compile(r"\bPRIVATE\s*[—–-]\s*NONFINAL\s*[—–-]\s*PUBLICATION HOLD\.?\s*", re.I), ""),
    (re.compile(r"\bPRIVATE\s*[—–-]\s*NONFINAL\b", re.I), ""),
    (re.compile(r"\bPUBLICATION HOLD\b", re.I), ""),
    (re.compile(r"\bNONFINAL\b", re.I), ""),
    # Strip internal commission / author-brief labels leaked into visible prose
    (re.compile(r"\s*\(Blueprint\s*§\s*14\s*#\d+[^)]*\)"), ""),
    (re.compile(r"\bBlueprint\s*§\s*14\s*#\d+\b[:\s-]*"), ""),
    (re.compile(r"\s*\((?:Mandatory\s+(?:Mastery\s+)?)?Expansion\s+E5\.\d+\)", re.I), ""),
    (re.compile(r"\s*\(E5\.(?:1[0-8]|[1-9])\)"), ""),
    (re.compile(r"\bMandatory\s+(?:Mastery\s+)?Expansion\s+E5\.\d+\b[:\s-]*", re.I), ""),
    (re.compile(r"\bE5\.(?:1[0-8]|[1-9])\b\s*"), ""),
    (re.compile(r"\bMaster Execution Commission\b", re.I), "editorial specification"),
    (re.compile(r"\bOriginal Unit\s+\d+\b", re.I), "this section"),
    (re.compile(r"\binternal editorial units?\b", re.I), "sections"),
    # Percentage normalisation (keep "percentage points" intact!)
    (re.compile(r"(\d+(?:\.\d+)?)\s+(?:per cent|percent)\b", re.I), r"\1%"),
    (re.compile(r"\b(Seventy|Eighty|Ninety|Sixty|Fifty|Forty|Thirty|Twenty|Ten)\s+per cent\b"), lambda m: {"Seventy":"70%","Eighty":"80%","Ninety":"90%","Sixty":"60%","Fifty":"50%","Forty":"40%","Thirty":"30%","Twenty":"20%","Ten":"10%"}[m.group(1)]),
    (re.compile(r"\b(seventy|eighty|ninety|sixty|fifty|forty|thirty|twenty|ten)\s+per cent\b"), lambda m: {"seventy":"70%","eighty":"80%","ninety":"90%","sixty":"60%","fifty":"50%","forty":"40%","thirty":"30%","twenty":"20%","ten":"10%"}[m.group(1)]),
    (re.compile(r"\b(?:a few|several|some)\s+(?:per cent|percent)\b", re.I), lambda m: m.group(0).rsplit(" ", 2 if "per cent" in m.group(0).lower() else 1)[0] + " percentage points"),
    (re.compile(r"\b(?:per cent|percent)\b", re.I), "%"),
]

# AI-tell vocabulary replacements (case-aware, deterministic rotation)
AI_TELL_MAP: list[tuple[re.Pattern, list[str]]] = [
    (re.compile(r"\bcrucially\b", re.I), ["critically", "above all", "decisively"]),
    (re.compile(r"\bcrucial\b", re.I), ["essential", "central", "decisive"]),
    (re.compile(r"\bsilently\b", re.I), ["without warning", "unnoticed", "undetected"]),
    (re.compile(r"\bquietly\b", re.I), ["in the background", "unnoticed", "without warning"]),
    (re.compile(r"\bimportantly\b", re.I), ["fundamentally", "notably", "equally"]),
    (re.compile(r"\brobustness\b", re.I), ["resilience", "reliability"]),
    (re.compile(r"\brobustly\b", re.I), ["reliably", "dependably"]),
    (re.compile(r"\brobust\b", re.I), ["resilient", "dependable", "fault-tolerant"]),
    (re.compile(r"\bactionable\b", re.I), ["concrete", "specific", "direct"]),
    (re.compile(r"\blandscape\b", re.I), ["field", "ecosystem", "market"]),
    (re.compile(r"\bseamlessly\b", re.I), ["cleanly", "without disruption", "transparently"]),
    (re.compile(r"\bseamless\b", re.I), ["smooth", "transparent", "frictionless"]),
    (re.compile(r"\bhonestly\b", re.I), ["plainly", "candidly", "in practice"]),
    (re.compile(r"\bhonest\b", re.I), ["realistic", "full-cost", "unvarnished", "candid"]),
    (re.compile(r"\bparamount\b", re.I), ["primary", "essential"]),
    (re.compile(r"\bpivotal\b", re.I), ["central", "key"]),
    (re.compile(r"\bholistic\b", re.I), ["end-to-end", "complete"]),
    (re.compile(r"\bmultifaceted\b", re.I), ["multi-part", "layered"]),
    (re.compile(r"\bmyriad\b", re.I), ["many", "numerous"]),
    (re.compile(r"\bplethora\b", re.I), ["wide range", "large set"]),
    (re.compile(r"\btapestry\b", re.I), ["combination", "fabric"]),
    (re.compile(r"\bgame-changer\b", re.I), ["step change", "major shift"]),
    (re.compile(r"\bdelv(?:e|es|ed|ing)\b", re.I), ["examine", "inspect"]),
]

LABEL_PERIOD_RE = re.compile(r"^(Problem|Picture it|Solution|Check|Setup|Question|Answer|Rule|Q|A)\.$")

# Crisp small box icons (Unicode geometric glyphs that render identically in IBM Plex Sans / EPUB / Chrome)
BOX_ICONS = {
    "harbor": "◈ ",
    "tx": "◆ ",
    "model": "❖ ",
    "take": "★ ",
    "lab": "▸ ",
    "check": "✓ ",
}


def _match_case(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl.upper()
    if orig and orig[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def remap_legacy_references(s: str) -> str:
    """Remap ALL legacy 112-unit Chapter/Section/Figure/Table/Problem/Lab numbers (>25) to 25-chapter numbers."""
    if not UNIT_TO_CH_SEC:
        return s

    # 1. Ranges like "Chapters 71 to 82" or "Chapters 71–82"
    def repl_ch_range(m: re.Match) -> str:
        u1, sep, u2 = int(m.group(1)), m.group(2), int(m.group(3))
        if u1 <= 25 and u2 <= 25:
            return m.group(0)
        c1 = UNIT_TO_CH_SEC.get(u1, (u1, 1))[0]
        c2 = UNIT_TO_CH_SEC.get(u2, (u2, 1))[0]
        lo, hi = min(c1, c2), max(c1, c2)
        return f"Chapter {lo}" if lo == hi else f"Chapters {lo}{sep}{hi}"

    s = re.sub(r"\bChapters\s+(\d+)(\s+to\s+|–|-)(\d+)\b", repl_ch_range, s)

    # 2. Plural multi-chapter lists like "Chapters 37 and 86", "Chapters 29, 64 and 111"
    def repl_ch_plural(m: re.Match) -> str:
        raw_nums = [int(n) for n in re.findall(r"\d+", m.group(1))]
        if all(n <= 25 for n in raw_nums):
            return m.group(0)
        mapped = sorted({UNIT_TO_CH_SEC.get(n, (n, 1))[0] for n in raw_nums})
        if len(mapped) == 1:
            return f"Chapter {mapped[0]}"
        if len(mapped) == 2:
            return f"Chapters {mapped[0]} and {mapped[1]}"
        return "Chapters " + ", ".join(str(x) for x in mapped[:-1]) + f" and {mapped[-1]}"

    s = re.sub(r"\bChapters\s+((?:\d+\s*(?:,\s*and\s+|,\s*|\s+and\s+|\s*&\s*))+\d+)\b", repl_ch_plural, s)

    # 3. Single legacy Chapter 26..112
    def repl_ch_single(m: re.Match) -> str:
        u = int(m.group(1))
        if u <= 25:
            return m.group(0)
        c, _ = UNIT_TO_CH_SEC.get(u, (u, 1))
        return f"Chapter {c}"

    s = re.sub(r"\bChapter\s+(2[6-9]|[3-9]\d|10\d|11[0-2])\b", repl_ch_single, s)

    # 4. Legacy Figure 26.x[A-Z] .. 112.x[A-Z] -> exact consolidated Figure C.M[A-Z]
    def repl_fig(m: re.Match) -> str:
        lbl, u, fidx, panel = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4) or ""
        if u <= 25:
            return m.group(0)
        mapped = UNIT_FIG_TO_CH_FIG.get((u, fidx))
        if mapped:
            return f"{lbl} {mapped[0]}.{mapped[1]}{panel}"
        c, _ = UNIT_TO_CH_SEC.get(u, (u, 1))
        return f"{lbl} {c}.{fidx}{panel}"

    s = re.sub(r"\b(Figure|FIGURE)\s+(2[6-9]|[3-9]\d|10\d|11[0-2])\.(\d+)([A-Za-z]?)\b", repl_fig, s)

    # 5. Legacy Section / § 26.x .. 112.x -> Section C.k
    def repl_sec(m: re.Match) -> str:
        prefix, u = m.group(1), int(m.group(2))
        c, sec = UNIT_TO_CH_SEC.get(u, (u, 1))
        return f"{prefix}{c}.{sec}"

    s = re.sub(r"\b(Section\s+|§\s*)(2[6-9]|[3-9]\d|10\d|11[0-2])\.\d+\b", repl_sec, s)

    # 6. Legacy Table / Worked problem / Lab 26.x .. 112.x -> C.k.x
    def repl_obj(m: re.Match) -> str:
        lbl, u, sub = m.group(1), int(m.group(2)), m.group(3)
        c, sec = UNIT_TO_CH_SEC.get(u, (u, 1))
        return f"{lbl} {c}.{sec}.{sub}"

    s = re.sub(r"\b(Table|Worked problem|Worked Problem|WORKED PROBLEM|Lab|LAB)\s+(2[6-9]|[3-9]\d|10\d|11[0-2])\.(\d+)\b", repl_obj, s)
    return s


def scrub_em_dashes_contextually(s: str) -> str:
    """Replace em-dashes cleanly without creating ': yet' / ': and' / double-colon glitches."""
    if "—" not in s:
        return s
    s = re.sub(r"\s*—\s*([^—\n]{3,95}?)\s*—\s*", r" (\1) ", s)
    s = re.sub(
        r"\s*—\s*(and|but|yet|or|so|whereas|while|because|although|though|which|who|where|when|not|even|still|only|rather|instead|meaning|making|leaving|giving|turning|proving)\b",
        r", \1",
        s,
        flags=re.I,
    )
    out_parts = []
    segs = re.split(r"\s*—\s*", s)
    for idx, seg in enumerate(segs):
        if idx == 0:
            out_parts.append(seg)
            continue
        prev = out_parts[-1]
        last_sent = prev.rsplit(".", 1)[-1]
        sep = "; " if ":" in last_sent else ": "
        out_parts.append(sep + seg)
    s = "".join(out_parts)
    s = re.sub(r":\s*:", ":", s)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    return s


def scrub_ai_tells(s: str) -> str:
    h = sum(ord(ch) for ch in s[:48])
    for pat, choices in AI_TELL_MAP:
        if pat.search(s):
            def _rep(m: re.Match, _choices=choices, _h=h) -> str:
                pick = _choices[(_h + m.start()) % len(_choices)]
                return _match_case(m.group(0), pick)
            s = pat.sub(_rep, s)
    return s


def scrub_text(s: str | None) -> str | None:
    if not s:
        return s
    out = s
    for pat, repl in EDITION_SCRUB_PATTERNS:
        out = pat.sub(repl, out)
    out = scrub_em_dashes_contextually(out)
    out = remap_legacy_references(out)
    out = scrub_ai_tells(out)
    out = re.sub(r"  +", " ", out)
    return out


BASE_TOKENS_CSS = """/* Visual Design Tokens (visual-edition-book-design skill) */
:root {
  --navy: #022E8D;
  --navy2: #023298;
  --em: #0954CE;
  --gold: #FCAA05;
  --tint: #FECF73;
  --red: #9B2C2C;
  --ink: #1C1916;
  --muted: #5C584E;
  --line: #D6D3CD;
  --soft: #E9ECF1;
  --soft2: #DCE1EB;
  --paper: #F2F4F8;
  --cream: #FBF5E6;
  --sage: #6B8F71;
  --terra: #B85C38;
  --dark: #1C1C1E;
  --labbg: #0B1D3A;
  --labink: #D7E6FF;
  --body: 'Newsreader', Georgia, "Iowan Old Style", serif;
  --sans: 'IBM Plex Sans Condensed', 'Arial Narrow', 'Helvetica Neue', Arial, sans-serif;
  --head: 'Space Grotesk', 'Helvetica Neue', Arial, sans-serif;
  --mono: 'IBM Plex Mono', Menlo, Consolas, monospace;
}
"""

EPUB_CSS = BASE_TOKENS_CSS + """
/* EPUB 3 Reflowable Stylesheet — Full 6-Box Visual System, Zero Whitespace Bloat */
html { font-size: 100%; -webkit-text-size-adjust: 100%; }
body {
  font-family: var(--body);
  font-variant-numeric: oldstyle-nums;
  line-height: 1.5;
  color: var(--ink);
  background: #ffffff;
  margin: 0;
  padding: 0;
  text-align: justify;
  text-align-last: left;
  hyphens: auto;
  word-wrap: break-word;
  overflow-wrap: break-word;
}
h1, h2, h3, h4, h5 {
  font-family: var(--head);
  color: var(--navy);
  line-height: 1.22;
  text-align: left;
  page-break-after: avoid;
  break-after: avoid;
}
strong, b { font-weight: 700; }
.opener {
  background: var(--navy);
  color: #ffffff;
  padding: 0.9rem 1rem 0.85rem 1rem;
  border-bottom: 3px solid var(--gold);
  margin: 0 0 0.75rem 0;
}
.opener .kicker {
  font-family: var(--sans);
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--gold);
  margin: 0 0 0.25rem 0;
  text-align: left;
}
.opener h1 {
  color: #ffffff;
  font-size: 1.5rem;
  margin: 0;
  border: none;
  padding: 0;
}
.repo-bar {
  font-family: var(--sans);
  font-size: 0.84rem;
  background: var(--paper);
  border-left: 3px solid var(--em);
  padding: 0.4rem 0.65rem;
  margin: 0 0 0.65rem 0;
  text-align: left;
}
.repo-bar a, a { color: var(--em); text-decoration: underline; }
.outcomes-box {
  background: #ffffff;
  border: 1px solid var(--line);
  border-left: 4px solid var(--gold);
  padding: 0.6rem 0.8rem;
  margin: 0 0 0.75rem 0;
  font-family: var(--sans);
  font-size: 0.88rem;
  text-align: justify;
  text-align-last: left;
}
.outcomes-box .box-label {
  font-family: var(--head);
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--navy);
  margin: 0 0 0.35rem 0;
  text-align: left;
}
.outcomes-box ul { margin: 0.2rem 0 0 1.1rem; padding: 0; }
.outcomes-box li { margin-bottom: 0.22rem; }
nav ol, nav li, ol.toc-list, nav.chapter-map ol, nav.chapter-map li {
  list-style: none !important;
  list-style-type: none !important;
}
nav#toc ol { margin: 0.25rem 0 0.4rem 0; padding-left: 0; }
nav#toc ol ol { margin: 0.16rem 0 0.3rem 0; padding-left: 1.15rem; }
nav#toc ol ol ol { margin: 0.1rem 0 0.22rem 0; padding-left: 1.15rem; font-size: 0.92em; }
nav#toc > ol > li { margin-bottom: 0.34rem; }
nav#toc > ol > li > a { font-family: var(--head); font-weight: 700; color: var(--navy); text-decoration: none; }
nav#toc ol ol > li > a { font-family: var(--sans); font-weight: 600; color: var(--ink); text-decoration: none; }
nav#toc ol ol ol > li > a { font-family: var(--sans); font-weight: 400; color: var(--muted); text-decoration: none; }
nav#landmarks ol { margin: 0.2rem 0 0.4rem 0; padding-left: 0; }
nav.chapter-map {
  background: var(--paper);
  border: 1px solid var(--soft2);
  padding: 0.55rem 0.8rem;
  margin: 0 0 0.7rem 0;
  font-family: var(--sans);
  font-size: 0.86rem;
  text-align: left;
}
nav.chapter-map ol { margin: 0.25rem 0 0 0; padding: 0; }
nav.chapter-map li { margin-bottom: 0.16rem; }
h1 { font-size: 1.5rem; margin: 0.2rem 0 0.55rem 0; }
h2 { font-size: 1.22rem; margin: 1.15rem 0 0.4rem 0; border-bottom: 1.5px solid var(--soft2); padding-bottom: 0.18rem; }
h3 { font-size: 1.04rem; margin: 0.85rem 0 0.3rem 0; color: var(--navy2); }
h4 { font-size: 0.95rem; margin: 0.65rem 0 0.25rem 0; color: var(--em); }
p { margin: 0 0 0.58rem 0; }
ul, ol { margin: 0.2rem 0 0.6rem 1.2rem; padding: 0; }
li { margin-bottom: 0.22rem; }
.chapter-deck { font-style: italic; color: var(--muted); font-size: 0.95rem; margin-bottom: 0.65rem; }
.unit-badge {
  font-family: var(--sans);
  font-size: 0.76rem;
  color: var(--muted);
  background: var(--paper);
  border-left: 3px solid var(--gold);
  padding: 0.2rem 0.5rem;
  margin: 0 0 0.4rem 0;
  text-align: left;
}

/* === ALL 6 SKILL.MD §6 BOX TYPES (NO break-inside:avoid in EPUB so zero blank whitespace pages!) === */
/* 1. harbor: Running Case / Worked Problem / Field / ADR — sage #F3F6F2 + sage left border */
.harbor, .problem {
  background: #F3F6F2;
  border: 1px solid #D3DDD1;
  border-left: 4px solid var(--sage);
  padding: 0.65rem 0.8rem;
  margin: 0.75rem 0;
  font-family: var(--sans);
  font-size: 0.9rem;
  text-align: justify;
  text-align-last: left;
  hyphens: auto;
}
.harbor .label, .harbor .box-head, .problem .label, .problem .box-head { color: #2E5236; }

/* 2. tx: Thought Experiment / Pause & Predict — white, dashed blue border, solid blue top */
.tx, .thought {
  background: #ffffff;
  border: 1px dashed var(--em);
  border-top: 3.5px solid var(--em);
  padding: 0.65rem 0.8rem;
  margin: 0.75rem 0;
  font-family: var(--sans);
  font-size: 0.9rem;
  text-align: justify;
  text-align-last: left;
  hyphens: auto;
}
.tx .label, .tx .box-head, .thought .label, .thought .box-head { color: var(--em); }

/* 3. model: Where Experts Disagree / Recent Research — white, faint navy outline, terracotta top */
.model, .disagree {
  background: #ffffff;
  border: 1px solid var(--soft2);
  border-top: 3.5px solid var(--terra);
  padding: 0.65rem 0.8rem;
  margin: 0.75rem 0;
  font-family: var(--sans);
  font-size: 0.9rem;
  text-align: justify;
  text-align-last: left;
  hyphens: auto;
}
.model .label, .model .box-head, .disagree .label, .disagree .box-head { color: var(--terra); }

/* 4. take: For the Decision-Maker — gold #FCAA05 fill, ink text */
.take, .decision {
  background: var(--gold);
  color: var(--ink);
  border: 1px solid #E09600;
  padding: 0.65rem 0.85rem;
  margin: 0.75rem 0;
  font-family: var(--sans);
  font-size: 0.9rem;
  text-align: justify;
  text-align-last: left;
  hyphens: auto;
}
.take .label, .take .box-head, .decision .label, .decision .box-head { color: #022E8D; }
.take code, .decision code { background: rgba(255,255,255,0.45); color: var(--ink); }

/* 5. lab: Dark Navy #0B1D3A, light text #D7E6FF, gold top, yellow code chips, dark tables */
.lab {
  background: var(--labbg);
  color: var(--labink);
  border-top: 3.5px solid var(--gold);
  padding: 0.7rem 0.85rem;
  margin: 0.8rem 0;
  font-family: var(--sans);
  font-size: 0.9rem;
  text-align: justify;
  text-align-last: left;
  hyphens: auto;
}
.lab h2, .lab h3, .lab h4, .lab strong { color: #ffffff; }
.lab .label, .lab .box-head { color: var(--gold); }
.lab .listing-label { color: var(--tint); font-family: var(--mono); font-size: 0.78rem; margin: 0.4rem 0 0.15rem 0; text-align: left; }
.lab a { color: var(--tint); }
.lab code { background: #162E55; color: var(--tint); padding: 0.06rem 0.25rem; border-radius: 2px; }
.lab pre { background: #071326; color: #E9ECF1; border: 1px solid #23406E; }
.lab table { background: #0E2344; color: var(--labink); }
.lab th { background: #163360; color: var(--gold); border-color: #2A4B7C; }
.lab td { border-color: #23406E; }

/* 6. check: Key Ideas / Check / Questions / Claim Status — #FFF8E6 cream-gold, gold left border */
.check, .keyideas {
  background: #FFF8E6;
  border: 1px solid #EBD7A0;
  border-left: 4px solid var(--gold);
  padding: 0.65rem 0.8rem;
  margin: 0.75rem 0;
  font-family: var(--sans);
  font-size: 0.9rem;
  text-align: justify;
  text-align-last: left;
  hyphens: auto;
}
.check .label, .check .box-head, .keyideas .label, .keyideas .box-head { color: #8A5A00; }

/* Standalone math formulas */
p.formula, div.formula {
  background: #FFF8E6;
  border: 1px solid #EBD7A0;
  border-left: 4px solid var(--gold);
  padding: 0.5rem 0.75rem;
  margin: 0.65rem 0;
  font-family: var(--mono);
  font-size: 0.84rem;
  text-align: left;
}
.label, .box-head {
  font-family: var(--head);
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--navy);
  margin: 0 0 0.3rem 0;
  text-align: left;
}
.listing-label {
  font-family: var(--mono);
  font-size: 0.76rem;
  color: var(--muted);
  margin: 0.45rem 0 0.15rem 0;
  text-align: left;
}
.status {
  display: inline-block;
  font-family: var(--mono);
  font-size: 0.72em;
  font-weight: 700;
  padding: 0.04rem 0.28rem;
  border-radius: 2px;
  background: #163360;
  color: var(--gold);
}
pre {
  background: var(--dark);
  color: #E9ECF1;
  border: 1px solid #33353A;
  padding: 0.55rem 0.7rem;
  font-family: var(--mono);
  font-size: 0.78rem;
  line-height: 1.4;
  white-space: pre-wrap;
  word-break: break-word;
  overflow-x: auto;
  margin: 0.55rem 0;
  text-align: left;
}
code {
  font-family: var(--mono);
  font-size: 0.86em;
  background: var(--soft);
  color: var(--navy);
  padding: 0.05rem 0.22rem;
  border-radius: 2px;
}
pre code { background: transparent; color: inherit; padding: 0; font-size: 1em; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 0.7rem 0;
  font-family: var(--sans);
  font-size: 0.84rem;
  text-align: left;
}
th, td { border: 1px solid var(--line); padding: 0.32rem 0.42rem; vertical-align: top; }
th { background: var(--paper); color: var(--navy); font-weight: 700; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
caption { font-family: var(--sans); font-weight: 700; color: var(--navy); text-align: left; margin-bottom: 0.3rem; }

/* 5 Rotating Light Figure Frames (SKILL.md §7) */
figure { margin: 0.85rem 0; padding: 0.6rem 0.75rem; text-align: center; }
figure.fig-card { background: #ffffff; border: 1px solid var(--line); border-top: 3px solid var(--gold); }
figure.fig-paper { background: var(--cream); border: 1px solid #E5D9BD; }
figure.fig-ink { background: #EEF3FB; border: 1px solid #C8D7EE; border-left: 4px solid var(--navy); }
figure.fig-rule { background: #ffffff; border-top: 3px solid var(--navy); border-bottom: 1px solid var(--line); padding-left: 0.2rem; padding-right: 0.2rem; }
figure.fig-grid {
  background-color: #F7FAFF;
  background-image: linear-gradient(to right, rgba(9,84,206,0.06) 1px, transparent 1px),
                    linear-gradient(to bottom, rgba(9,84,206,0.06) 1px, transparent 1px);
  background-size: 14px 14px;
  border: 1px solid #C8D7EE;
}
figure img { max-width: 100%; max-height: 52vh; width: auto; height: auto; display: block; margin: 0 auto 0.4rem auto; }
figcaption { font-family: var(--sans); font-size: 0.82rem; color: var(--muted); text-align: left; line-height: 1.38; font-style: normal; }
figure.fig-paper .fig-kicker { text-align: center; font-variant: small-caps; }
.fig-kicker {
  display: block;
  font-family: var(--head);
  font-size: 0.74rem;
  font-weight: 700;
  color: var(--navy);
  letter-spacing: 0.06em;
  text-transform: uppercase;
  margin-bottom: 0.15rem;
}

/* Chapter notes (5pt small notes) */
section.notes {
  margin-top: 1.2rem;
  padding-top: 0.6rem;
  border-top: 1.5px solid var(--soft2);
  font-family: var(--sans);
  font-size: 0.8rem;
  color: var(--muted);
}
section.notes h2 { font-size: 0.9rem; border: none; margin: 0 0 0.3rem 0; }
section.notes ol { margin: 0 0 0 1.2rem; }

/* Q&A cards */
.qa { margin: 0.85rem 0; padding: 0.55rem 0.7rem; background: var(--paper); border-left: 3px solid var(--navy); }
.qa p.q { font-family: var(--head); font-weight: 700; color: var(--navy); margin-bottom: 0.25rem; text-align: left; }
.qa p.meta { font-family: var(--sans); font-size: 0.78rem; color: var(--muted); margin-bottom: 0.35rem; text-align: left; }
.qa p.weak { background: #FFF5F5; border-left: 3px solid var(--red); padding: 0.35rem 0.55rem; font-family: var(--sans); font-size: 0.86rem; }

/* Front Matter: Contents, Intro, Cheat Sheet, References, Back Cover */
.toc-part-hdr { font-family: var(--head); font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--gold); background: var(--navy); padding: 0.2rem 0.45rem; margin: 0.55rem 0 0.2rem 0; }
.toc-row { display: flex; justify-content: space-between; align-items: baseline; font-family: var(--sans); font-size: 0.84rem; padding: 0.12rem 0; border-bottom: 1px dotted var(--line); }
.toc-row a { color: var(--ink); text-decoration: none; }
.toc-pg { display: none; font-family: var(--head); font-weight: 700; color: var(--navy); margin-left: 0.5rem; }
.author-tile { background: var(--paper); border: 1px solid var(--soft2); border-left: 4px solid var(--navy); padding: 0.6rem 0.75rem; margin-top: 0.7rem; font-family: var(--sans); font-size: 0.82rem; }
.copyright-card { background: #ffffff; border: 1px solid var(--line); border-top: 3px solid var(--navy); padding: 0.7rem 0.85rem; margin: 0.65rem 0; font-family: var(--sans); font-size: 0.84rem; line-height: 1.44; }
.copyright-card p { margin: 0 0 0.45rem 0; }
.copyright-subtitle { font-family: var(--sans); font-size: 0.96rem; color: var(--navy); font-weight: 700; margin: 0 0 0.5rem 0; }
.contact-grid { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.4rem; font-size: 0.78rem; }
.contact-cell { flex: 1 1 30%; min-width: 140px; }
.cs-tile { background: var(--paper); border: 1px solid var(--soft2); border-left: 3px solid var(--navy); padding: 0.45rem 0.6rem; margin-bottom: 0.45rem; font-family: var(--sans); font-size: 0.82rem; }
.cs-badge { display: inline-block; background: var(--navy); color: var(--gold); font-family: var(--head); font-weight: 700; font-size: 0.72rem; padding: 0.05rem 0.35rem; margin-right: 0.3rem; }
.ref-tile { background: var(--paper); border: 1px solid var(--soft2); border-top: 2.5px solid var(--navy); padding: 0.5rem 0.65rem; margin-bottom: 0.55rem; font-family: var(--sans); font-size: 0.8rem; }
.ref-tile.reg-tile { background: #FFF8E6; border-top-color: var(--gold); border-color: #EBD7A0; }
.ref-tile h3 { font-size: 0.82rem; color: var(--navy); margin: 0 0 0.25rem 0; text-transform: uppercase; letter-spacing: 0.04em; }
.ref-tile ul { margin: 0.1rem 0 0 0.9rem; padding: 0; }
.ref-tile li { margin-bottom: 0.16rem; text-align: justify; text-align-last: left; }
.back-cover { background: var(--cream); min-height: 80vh; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; padding: 2rem; text-align: center; }
"""

# Headless Chrome A5 Two-Column Print Stylesheet (SKILL.md §3–§9, ZERO headers/footers)
PRINT_A5_CSS = """
/* === HEADLESS CHROME A5 TWO-COLUMN PRINT LAYOUT (148mm x 210mm, ZERO HEADERS/FOOTERS) === */
@page {
  size: 148mm 210mm;
  margin: 11mm 8.5mm 10.5mm 8.5mm;
}
@page cover {
  size: 148mm 210mm;
  margin: 0;
}
@page backcover {
  size: 148mm 210mm;
  margin: 0;
  background: #FBF5E6;
}
* { box-sizing: border-box; -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
html { font-size: 6.35pt !important; }
body {
  font-family: var(--body);
  font-size: 6.35pt !important;
  font-variant-numeric: oldstyle-nums;
  line-height: 1.32 !important;
  color: var(--ink);
  margin: 0 !important;
  padding: 0 !important;
  text-align: justify;
  text-align-last: left;
  hyphens: auto;
  -webkit-hyphens: auto;
}
.two-col-body {
  column-count: 2;
  column-gap: 4.6mm;
  column-fill: auto;
}
/* True Chrome column-span: all (because chapter children are direct children of .two-col-body!) */
.opener, .repo-bar, nav.chapter-map, .outcomes-box, figure, .lab, .ref-tile.reg-tile {
  column-span: all;
  -webkit-column-span: all;
}
.opener {
  background: var(--navy);
  color: #ffffff;
  padding: 3.4mm 4.4mm 3.0mm 4.4mm !important;
  border-bottom: 1.4mm solid var(--gold);
  margin: 0 0 2.4mm 0 !important;
  break-inside: avoid;
}
.opener .kicker {
  font-family: var(--sans);
  font-size: 5.5pt !important;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--gold);
  margin: 0 0 1.0mm 0 !important;
}
.opener h1 {
  font-family: var(--head);
  font-size: 15pt !important;
  line-height: 1.12 !important;
  color: #ffffff;
  margin: 0 !important;
  border: none;
  padding: 0 !important;
}
.repo-bar {
  font-family: var(--sans);
  font-size: 5.5pt !important;
  background: var(--paper);
  border-left: 1.2mm solid var(--em);
  padding: 1.1mm 2.3mm !important;
  margin: 0 0 1.9mm 0 !important;
  break-inside: avoid;
}
nav.chapter-map {
  background: var(--paper);
  border: 0.25mm solid var(--soft2);
  padding: 1.7mm 2.5mm !important;
  margin: 0 0 2.0mm 0 !important;
  font-family: var(--sans);
  font-size: 5.6pt !important;
  line-height: 1.24 !important;
  break-inside: avoid;
}
nav.chapter-map ol { list-style: none !important; list-style-type: none !important; column-count: 2; column-gap: 6.5mm; margin: 0.7mm 0 0 0 !important; padding: 0; }
nav.chapter-map li { margin-bottom: 0.4mm !important; }
.outcomes-box {
  background: #ffffff;
  border: 0.25mm solid var(--line);
  border-left: 1.5mm solid var(--gold);
  padding: 1.8mm 2.5mm !important;
  margin: 0 0 2.5mm 0 !important;
  font-family: var(--sans);
  font-size: 5.8pt !important;
  line-height: 1.25 !important;
  break-inside: avoid;
}
.outcomes-box .box-label { font-size: 5.6pt !important; margin-bottom: 0.7mm !important; }
.outcomes-box ul { column-count: 2; column-gap: 6.5mm; margin: 0.4mm 0 0 3.0mm !important; padding: 0; }
.outcomes-box li { margin-bottom: 0.55mm !important; }
.chapter-deck { font-size: 6.35pt !important; line-height: 1.3 !important; margin: 0 0 1.7mm 0 !important; }
h1 { font-size: 12pt !important; margin: 0 0 2mm 0 !important; }
h2 { font-size: 8.4pt !important; margin: 3.0mm 0 1.1mm 0 !important; padding-bottom: 0.45mm !important; border-bottom: 0.35mm solid var(--soft2); break-after: avoid; }
h3 { font-size: 7.2pt !important; margin: 2.2mm 0 0.85mm 0 !important; break-after: avoid; }
h4 { font-size: 6.6pt !important; margin: 1.7mm 0 0.65mm 0 !important; break-after: avoid; }
p { margin: 0 0 1.55mm 0 !important; orphans: 2; widows: 2; }
ul, ol { margin: 0.45mm 0 1.5mm 3.1mm !important; padding: 0; }
li { margin-bottom: 0.55mm !important; }
.unit-badge { font-size: 5.2pt !important; padding: 0.65mm 1.5mm !important; margin: 0 0 1.1mm 0 !important; border-left-width: 1.0mm !important; }
.label, .box-head { font-size: 5.6pt !important; margin: 0 0 0.75mm 0 !important; letter-spacing: 0.055em; }
.listing-label { font-size: 5.1pt !important; margin: 0.9mm 0 0.35mm 0 !important; }

/* === ALL 6 SKILL.MD §6 BOXES AT EXACT 6.15pt JUSTIFIED SANS-SERIF === */
.harbor, .problem {
  background: #F3F6F2;
  border: 0.22mm solid #D3DDD1;
  border-left: 1.6mm solid var(--sage);
  padding: 1.8mm 2.3mm !important;
  margin: 2.0mm 0 !important;
  font-family: var(--sans) !important;
  font-size: 6.15pt !important;
  line-height: 1.28 !important;
  text-align: justify;
  text-align-last: left;
  break-inside: auto;
}
.tx, .thought {
  background: #ffffff;
  border: 0.3mm dashed var(--em);
  border-top: 1.4mm solid var(--em);
  padding: 1.8mm 2.3mm !important;
  margin: 2.0mm 0 !important;
  font-family: var(--sans) !important;
  font-size: 6.15pt !important;
  line-height: 1.28 !important;
  text-align: justify;
  text-align-last: left;
  break-inside: avoid;
}
.model, .disagree {
  background: #ffffff;
  border: 0.22mm solid var(--soft2);
  border-top: 1.4mm solid var(--terra);
  padding: 1.8mm 2.3mm !important;
  margin: 2.0mm 0 !important;
  font-family: var(--sans) !important;
  font-size: 6.15pt !important;
  line-height: 1.28 !important;
  text-align: justify;
  text-align-last: left;
  break-inside: avoid;
}
.take, .decision {
  background: var(--gold);
  color: var(--ink);
  border: 0.22mm solid #E09600;
  padding: 1.9mm 2.4mm !important;
  margin: 2.0mm 0 !important;
  font-family: var(--sans) !important;
  font-size: 6.15pt !important;
  line-height: 1.28 !important;
  text-align: justify;
  text-align-last: left;
  break-inside: avoid;
}
.lab {
  background: var(--labbg);
  color: var(--labink);
  border-top: 1.4mm solid var(--gold);
  padding: 2.2mm 2.8mm !important;
  margin: 2.4mm 0 !important;
  font-family: var(--sans) !important;
  font-size: 6.1pt !important;
  line-height: 1.27 !important;
  text-align: justify;
  text-align-last: left;
  break-inside: auto;
}
.lab .label, .lab .box-head, .lab .listing-label, .lab > p:first-of-type { break-after: avoid; }
.lab pre { break-inside: auto; }
.check, .keyideas {
  background: #FFF8E6;
  border: 0.22mm solid #EBD7A0;
  border-left: 1.5mm solid var(--gold);
  padding: 1.8mm 2.3mm !important;
  margin: 2.0mm 0 !important;
  font-family: var(--sans) !important;
  font-size: 6.15pt !important;
  line-height: 1.28 !important;
  text-align: justify;
  text-align-last: left;
  break-inside: avoid;
}
.tall-box { break-inside: auto !important; }
p.formula, div.formula {
  background: #FFF8E6;
  border: 0.22mm solid #EBD7A0;
  border-left: 1.3mm solid var(--gold);
  padding: 1.4mm 2.0mm !important;
  margin: 1.6mm 0 !important;
  font-family: var(--mono) !important;
  font-size: 5.4pt !important;
  line-height: 1.26 !important;
  break-inside: avoid;
}
pre {
  background: var(--dark);
  color: #E9ECF1;
  padding: 1.6mm 2.1mm !important;
  font-family: var(--mono) !important;
  font-size: 5.25pt !important;
  line-height: 1.28 !important;
  margin: 1.4mm 0 !important;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.lab pre {
  font-size: 5.35pt !important;
  padding: 1.6mm 2.2mm !important;
}
code { font-family: var(--mono) !important; font-size: 5.45pt !important; padding: 0.1mm 0.45mm !important; }
table { width: 100%; border-collapse: collapse; margin: 1.6mm 0 !important; font-family: var(--sans) !important; font-size: 5.25pt !important; line-height: 1.22 !important; }
th, td { border: 0.2mm solid var(--line); padding: 0.85mm 1.05mm !important; }
thead { display: table-header-group; }

/* Full-width figures spanning both columns with 5 rotating light frames */
figure {
  margin: 2.3mm 0 !important;
  padding: 1.8mm 2.4mm !important;
  break-inside: avoid;
}
figure img { max-width: 100%; max-height: 78mm !important; width: auto; height: auto; margin: 0 auto 1.0mm auto !important; }
figcaption { font-family: var(--sans) !important; font-size: 5.5pt !important; line-height: 1.25 !important; font-style: normal !important; }
.fig-kicker { font-size: 5.3pt !important; margin-bottom: 0.4mm !important; }

/* Chapter notes (5pt) */
section.notes {
  column-span: all;
  -webkit-column-span: all;
  margin-top: 2.4mm !important;
  padding-top: 1.2mm !important;
  font-family: var(--sans) !important;
  font-size: 5.0pt !important;
  line-height: 1.22 !important;
}
section.notes ol { column-count: 2; column-gap: 4.2mm; margin: 0.6mm 0 0 3.0mm !important; }

/* Q&A cards */
.qa { margin: 1.8mm 0 !important; padding: 1.5mm 2.0mm !important; border-left-width: 1.1mm !important; break-inside: auto; }
.qa p.q { font-size: 6.35pt !important; margin-bottom: 0.65mm !important; break-after: avoid; }
.qa p.meta { font-size: 5.25pt !important; margin-bottom: 0.85mm !important; }
.qa p.weak { font-size: 5.75pt !important; padding: 1.0mm 1.5mm !important; line-height: 1.25 !important; }

/* Exact 1-page Title, Copyright & About the Author spread */
.copyright-page { column-count: 1; height: 187mm; overflow: hidden; }
.copyright-page .opener { padding: 3.0mm 4.0mm 2.6mm 4.0mm !important; margin-bottom: 2.6mm !important; }
.copyright-page .opener h1 { font-size: 13.5pt !important; }
.copyright-page .copyright-subtitle { font-size: 7.4pt; margin: 0 0 2.4mm 0; color: var(--navy); }
.copyright-page .copyright-card { padding: 2.8mm 3.4mm; margin: 0 0 2.8mm 0; font-size: 6.2pt; line-height: 1.38; }
.copyright-page .copyright-card p { margin: 0 0 1.6mm 0; text-align: justify; text-align-last: left; }
.copyright-page .author-tile { padding: 2.8mm 3.4mm; margin: 0; font-size: 6.2pt; line-height: 1.38; }
.copyright-page .author-tile p { margin: 0 0 1.4mm 0; text-align: justify; text-align-last: left; }
.copyright-page .contact-cell p { text-align: left !important; margin: 0 0 0.8mm 0; }
.copyright-page .contact-grid { margin-top: 1.6mm; font-size: 5.9pt; gap: 2mm; }

/* Exact 1-page Contents + About Author */
.contents-page { column-count: 1; height: 188mm; overflow: hidden; }
.contents-page .opener { padding: 2.6mm 3.8mm 2.2mm 3.8mm !important; margin-bottom: 2.0mm !important; }
.contents-page .opener h1 { font-size: 13pt !important; }
table.contents-tbl { width: 100%; border-collapse: collapse; margin: 0 !important; border: none !important; }
table.contents-tbl td.contents-col { width: 50%; vertical-align: top; border: none !important; padding: 0 2.0mm 0 0 !important; }
table.contents-tbl td.contents-col:last-child { padding: 0 0 0 2.0mm !important; }
.toc-part-hdr { font-size: 5.0pt !important; padding: 0.55mm 1.4mm !important; margin: 1.25mm 0 0.45mm 0 !important; }
.toc-row { display: flex; justify-content: space-between; font-size: 5.1pt !important; padding: 0.32mm 0 !important; line-height: 1.16 !important; }
.toc-pg { display: inline !important; font-size: 5.1pt !important; }
.author-tile { font-size: 5.2pt !important; line-height: 1.24 !important; padding: 1.6mm 2.2mm !important; margin-top: 2.2mm !important; }
.author-tile p { margin: 0 0 0.7mm 0 !important; }
.contact-grid { display: flex; gap: 2.0mm; font-size: 4.85pt !important; margin-top: 0.8mm !important; }
.contact-cell { flex: 1; min-width: 0; }

/* Exact 2-page Introduction (height: 187mm; overflow: hidden per SKILL.md §9) */
.intro-page { height: 187mm; overflow: hidden; break-after: page; position: relative; }
.intro-page .opener { padding: 2.6mm 3.8mm 2.2mm 3.8mm !important; margin-bottom: 1.8mm !important; }
.intro-page .opener h1 { font-size: 12.2pt !important; }
.intro-page figure { margin: 1.0mm 0 1.8mm 0 !important; padding: 1.2mm 1.6mm !important; }
.intro-page figure img { max-height: 49mm !important; }
.intro-grid { column-count: 2; column-gap: 3.4mm; }
.intro-tile { background: var(--paper); border: 0.22mm solid var(--soft2); border-left: 1.3mm solid var(--navy); padding: 1.6mm 2.1mm !important; margin-bottom: 1.8mm !important; font-family: var(--sans) !important; font-size: 5.65pt !important; line-height: 1.26 !important; break-inside: avoid; text-align: justify; text-align-last: left; }
.intro-tile h3 { font-size: 6.4pt !important; margin: 0 0 0.7mm 0 !important; }
.intro-footnote { position: absolute; bottom: 0; left: 0; right: 0; font-family: var(--sans) !important; font-size: 4.9pt !important; color: var(--muted); border-top: 0.25mm solid var(--line); padding-top: 0.9mm !important; margin: 0 !important; }

/* Exact 2-page Cheat Sheet (12 tiles p1, 13 tiles p2) */
.cs-page { height: 187mm; overflow: hidden; break-after: page; }
.cs-page .opener { padding: 2.2mm 3.5mm 1.9mm 3.5mm !important; margin-bottom: 1.6mm !important; }
.cs-page .opener h1 { font-size: 10.6pt !important; }
.cs-grid { column-count: 2; column-gap: 2.6mm; }
.cs-tile { break-inside: avoid; padding: 1.15mm 1.55mm !important; margin-bottom: 1.25mm !important; font-size: 5.1pt !important; line-height: 1.18 !important; text-align: justify; text-align-last: left; }
.cs-tile p { margin: 0 0 0.45mm 0 !important; }
.cs-badge { font-size: 4.95pt !important; padding: 0.15mm 0.9mm !important; }

/* Visual References Tiles (4.75pt compact fit, zero trailing overflow page) */
.refs-section { column-count: 2; column-gap: 3.6mm; column-fill: auto; height: 187mm; overflow: hidden; }
.refs-section .opener { padding: 2.0mm 3.4mm 1.7mm 3.4mm !important; margin-bottom: 1.5mm !important; }
.refs-section .opener h1 { font-size: 11.4pt !important; }
.ref-tile { padding: 1.25mm 1.8mm !important; margin-bottom: 1.35mm !important; font-size: 4.7pt !important; line-height: 1.19 !important; break-inside: avoid; }
.ref-tile h3 { font-size: 5.3pt !important; margin: 0 0 0.55mm 0 !important; }
.ref-tile ul { margin: 0.15mm 0 0 2.3mm !important; }
.ref-tile li { margin-bottom: 0.45mm !important; }
.ref-tile.reg-tile { margin-bottom: 0 !important; }
.ref-tile.reg-tile ul { column-count: 2; column-gap: 6.2mm; }

/* Clean 1-page Cream Back Cover (centred copyright line at bottom) */
.back-cover-page { page: backcover; height: 210mm !important; width: 148mm !important; padding: 0 !important; margin: 0 !important; position: relative; background: #FBF5E6; overflow: hidden; }
.back-cover-copy { position: absolute; bottom: 11mm; left: 0; right: 0; width: 100%; text-align: center !important; text-align-last: center !important; font-family: var(--sans) !important; font-size: 6.5pt !important; color: var(--muted); margin: 0 !important; }
"""


def local_tag(el: etree._Element) -> str:
    tag = el.tag
    if not isinstance(tag, str):
        return ""
    return tag.split("}", 1)[-1] if "}" in tag else tag


def sanitize_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw.strip()).strip("-") or "x"
    if not cleaned[0].isalpha():
        cleaned = "id-" + cleaned
    return cleaned


def _collect_non_overlapping(spans: list[tuple[int, int]], candidate: tuple[int, int], max_bolds: int, max_chars: int, cur_chars: int) -> tuple[bool, int]:
    s, e = candidate
    if e <= s:
        return False, cur_chars
    if any(not (e <= ps or s >= pe) for ps, pe in spans):
        return False, cur_chars
    seg_len = e - s
    if cur_chars + seg_len > max_chars and spans:
        return False, cur_chars
    spans.append((s, e))
    return True, cur_chars + seg_len


def bold_text_fragment(text: str, max_bolds: int, max_bold_chars: int, allow_takeaway: bool = True) -> list[tuple[bool, str]]:
    """Split plain text into [(is_bold, chunk)] applying liberal, high-signal executive bolding."""
    if not text or max_bolds <= 0 or max_bold_chars <= 0:
        return [(False, text)]
    spans: list[tuple[int, int]] = []
    cur_chars = 0

    # Tier 1: Punchy takeaway sentences (4–16 words containing strong insight markers)
    if allow_takeaway and len(text) >= 45:
        for sm in re.finditer(r"(?:^|(?<=[.!?]\s))([A-Z][^.!?]{16,115}[.!?])", text):
            sent = sm.group(1)
            wc = len(sent.split())
            if 4 <= wc <= 16 and TAKEAWAY_SIGNAL_RE.search(sent):
                added, cur_chars = _collect_non_overlapping(spans, sm.span(1), max_bolds, max_bold_chars, cur_chars)
                if added and len(spans) >= max_bolds:
                    break

    # Tier 2: Rich multi-word & acronym domain glossary (case-insensitive + case-sensitive)
    if len(spans) < max_bolds:
        matches: list[tuple[int, int, int]] = []
        for m in BOLD_REGEX_CI.finditer(text):
            matches.append((m.start(), m.end(), m.end() - m.start()))
        for m in BOLD_REGEX_CS.finditer(text):
            matches.append((m.start(), m.end(), m.end() - m.start()))
        # Prefer longer, higher-signal phrases first while keeping natural distribution
        seen_lower: set[str] = set()
        for s, e, _ in sorted(matches, key=lambda x: (-x[2], x[0])):
            tok_l = text[s:e].lower()
            if tok_l in seen_lower:
                continue
            added, cur_chars = _collect_non_overlapping(spans, (s, e), max_bolds, max_bold_chars, cur_chars)
            if added:
                seen_lower.add(tok_l)
                if len(spans) >= max_bolds:
                    break

    # Tier 3: Quantitative metrics, prices, SLOs, hardware & lab badges
    if len(spans) < max_bolds:
        for m in QUANT_REGEX.finditer(text):
            added, cur_chars = _collect_non_overlapping(spans, m.span(), max_bolds, max_bold_chars, cur_chars)
            if added and len(spans) >= max_bolds:
                break

    # Tier 4: Substantive definitional subject if still zero spans
    if not spans:
        dm = DEF_REGEX.match(text.lstrip())
        if dm:
            lead_ws = len(text) - len(text.lstrip())
            cand_txt = dm.group(1).strip().lower()
            if not any(cand_txt.startswith(wp) for wp in WEAK_DEF_PREFIXES) and len(cand_txt.split()) >= 2:
                s, e = dm.span(1)
                _collect_non_overlapping(spans, (s + lead_ws, e + lead_ws), max_bolds, max_bold_chars, cur_chars)

    # Tier 5: High-value closing/opening concise sentence fallback for long unbolded paragraphs (>= 140 chars)
    if not spans and allow_takeaway and len(text) >= 140:
        sents = list(re.finditer(r"(?:^|(?<=[.!?]\s))([A-Z][^.!?]{20,105}[.!?])", text))
        # Prefer the crispest concise sentence (5–16 words), favouring the closing takeaway sentence
        candidates = [sm for sm in sents if 5 <= len(sm.group(1).split()) <= 16]
        if candidates:
            pick = candidates[-1]
            _collect_non_overlapping(spans, pick.span(1), max_bolds, max_bold_chars, cur_chars)

    if not spans:
        return [(False, text)]
    spans.sort()
    parts: list[tuple[bool, str]] = []
    cur = 0
    for s, e in spans:
        if s > cur:
            parts.append((False, text[cur:s]))
        parts.append((True, text[s:e]))
        cur = e
    if cur < len(text):
        parts.append((False, text[cur:]))
    return parts


def apply_liberal_bolding(root_el: etree._Element) -> tuple[int, int]:
    """Liberally bold key takeaways, domain concepts, and quantitative thresholds across narrative <p> and <li>."""
    total_p = 0
    bold_p = 0
    skip_classes = {
        "label", "box-head", "listing-label", "meta", "weak", "chapter-number", "part-number",
        "unit-badge", "kicker", "box-label", "fig-kicker", "q", "toc-pg", "intro-footnote",
        "back-cover-copy", "formula", "equation",
    }

    for el in root_el.xpath(".//*[local-name()='p' or local-name()='li']"):
        cls_set = set((el.get("class") or "").split())
        if cls_set & skip_classes:
            continue
        if el.xpath(
            "ancestor::*[local-name()='nav' or local-name()='figcaption' or local-name()='pre' "
            "or local-name()='table' or @class='notes' or @class='repo-bar' or @class='toc-row' "
            "or @class='author-tile' or @class='ref-tile' or @class='outcomes-box']"
        ):
            continue
        full_txt = "".join(el.itertext()).strip()
        wcount = len(full_txt.split())
        is_p = local_tag(el) == "p"
        if is_p:
            total_p += 1

        existing_strong_els = el.xpath(".//*[local-name()='strong' or local-name()='b']")
        existing_strong = len(existing_strong_els)
        existing_bold_chars = sum(len("".join(s.itertext())) for s in existing_strong_els)

        # Liberal quota scaled to length (2–5 spans per substantive paragraph, capped at ~30% chars)
        if wcount < 10:
            target = 1 if existing_strong == 0 else existing_strong
        elif wcount < 40:
            target = 2
        elif wcount < 80:
            target = 3
        elif wcount < 140:
            target = 4
        else:
            target = 5

        max_bold_chars = max(35, int(len(full_txt) * 0.30)) - existing_bold_chars
        quota = max(0, target - existing_strong)
        if quota <= 0 or max_bold_chars < 12:
            if is_p and existing_strong > 0:
                bold_p += 1
            continue

        added = 0
        # 1. Bold inside el.text (before first child)
        if el.text and len(el.text.strip()) >= 8 and quota > 0 and max_bold_chars >= 12:
            segs = bold_text_fragment(el.text, quota, max_bold_chars, allow_takeaway=(existing_strong <= 1))
            if any(b for b, _ in segs):
                el.text = ""
                insert_pos = 0
                prev_node = None
                for is_b, chunk in segs:
                    if not chunk:
                        continue
                    if is_b:
                        st = etree.Element(f"{{{XHTML_NS}}}strong")
                        st.text = chunk
                        el.insert(insert_pos, st)
                        insert_pos += 1
                        prev_node = st
                        added += 1
                        quota -= 1
                        max_bold_chars -= len(chunk)
                    else:
                        if prev_node is None:
                            el.text = (el.text or "") + chunk
                        else:
                            prev_node.tail = (prev_node.tail or "") + chunk

        # 2. Bold inside child tails if still under quota
        if quota > 0 and max_bold_chars >= 12:
            i = 0
            while i < len(el) and quota > 0 and max_bold_chars >= 12:
                child = el[i]
                if child.tail and len(child.tail.strip()) >= 10:
                    segs = bold_text_fragment(child.tail, quota, max_bold_chars, allow_takeaway=(added == 0 and existing_strong == 0))
                    if any(b for b, _ in segs):
                        child.tail = ""
                        prev_node = child
                        ins = i + 1
                        for is_b, chunk in segs:
                            if not chunk:
                                continue
                            if is_b:
                                st = etree.Element(f"{{{XHTML_NS}}}strong")
                                st.text = chunk
                                el.insert(ins, st)
                                ins += 1
                                prev_node = st
                                quota -= 1
                                added += 1
                                max_bold_chars -= len(chunk)
                            else:
                                prev_node.tail = (prev_node.tail or "") + chunk
                        i = ins
                        continue
                i += 1

        if is_p and (existing_strong + added) > 0:
            bold_p += 1
    return total_p, bold_p


def normalize_box_element(div_el: etree._Element) -> None:
    """Map every manuscript callout div onto exact SKILL.md §6 classes and add its icon prefix."""
    cls_tokens = set((div_el.get("class") or "").split())
    if not cls_tokens or "opener" in cls_tokens or "repo-bar" in cls_tokens or "outcomes-box" in cls_tokens:
        return
    if "qa" in cls_tokens or "cs-tile" in cls_tokens or "intro-tile" in cls_tokens or "ref-tile" in cls_tokens or "author-tile" in cls_tokens:
        return

    mapped_kind = None
    if "lab" in cls_tokens:
        mapped_kind = "lab"
    elif "decision" in cls_tokens or "take" in cls_tokens:
        mapped_kind = "take"
    elif "disagree" in cls_tokens or "research" in cls_tokens or "model" in cls_tokens:
        mapped_kind = "model"
    elif "thought" in cls_tokens or "example" in cls_tokens or "tx" in cls_tokens:
        mapped_kind = "tx"
    elif "keyideas" in cls_tokens or "try" in cls_tokens or "claim" in cls_tokens or "warning" in cls_tokens or "summary" in cls_tokens or "check" in cls_tokens:
        mapped_kind = "check"
    elif "problem" in cls_tokens or "field" in cls_tokens or "harbor" in cls_tokens or cls_tokens == {"box"}:
        mapped_kind = "harbor"
    else:
        return

    # Allow very tall boxes (> 850 chars or holding a table/pre) to split across pages cleanly so Chrome never leaves huge blank halves
    text_len = len("".join(div_el.itertext()))
    has_tbl_or_pre = bool(div_el.xpath(".//*[local-name()='table' or local-name()='pre']"))
    extra = " tall-box" if (text_len > 850 or has_tbl_or_pre) else ""
    div_el.set("class", mapped_kind + extra)

    # Prepend clean geometric icon to first .label or .box-head inside this box
    icon = BOX_ICONS.get(mapped_kind, "")
    if icon:
        hdrs = div_el.xpath("./*[contains(@class,'label') or contains(@class,'box-head')]")
        if hdrs:
            h0 = hdrs[0]
            if h0.text and not h0.text.startswith(icon):
                h0.text = icon + h0.text


def strip_ns_and_rebuild(
    node: etree._Element,
    unit_prefix: str,
    id_map: dict[str, str],
    heading_shift: int = 0,
    used_ids: set[str] | None = None,
    in_code: bool = False,
) -> etree._Element | None:
    if not isinstance(node.tag, str):
        return None
    ltag = local_tag(node)
    if ltag in ("script", "style", "iframe", "object"):
        return None
    if heading_shift and ltag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        lvl = min(6, int(ltag[1]) + heading_shift)
        ltag = f"h{lvl}"

    now_code = in_code or ltag in ("pre", "code")
    new_el = etree.Element(f"{{{XHTML_NS}}}{ltag}")
    txt = node.text if now_code else scrub_text(node.text)
    if ltag == "strong" and txt:
        m_lbl = LABEL_PERIOD_RE.match(txt.strip())
        if m_lbl:
            txt = m_lbl.group(1) + ":"
    new_el.text = txt
    new_el.tail = node.tail if in_code else scrub_text(node.tail)

    for k, v in node.attrib.items():
        lk = k.split("}", 1)[-1] if "}" in k else k
        if k.startswith("{http://www.idpf.org/"):
            if lk == "type" and ltag in ("section", "nav", "aside", "ol", "a"):
                if v in ("chapter", "part", "appendix", "frontmatter", "bodymatter", "backmatter",
                         "preface", "toc", "landmarks", "footnote", "noteref", "endnotes"):
                    new_el.set(f"{{{EPUB_NS}}}type", v)
            continue
        if lk in ("xmlns", "xml:lang"):
            continue
        if lk == "id":
            nid = sanitize_id(f"{unit_prefix}-{v}") if unit_prefix else sanitize_id(v)
            if used_ids is not None:
                base = nid
                idx = 2
                while nid in used_ids:
                    nid = f"{base}-{idx}"
                    idx += 1
                used_ids.add(nid)
            id_map[v] = nid
            new_el.set("id", nid)
        elif lk == "src" and ltag == "img":
            base = os.path.basename(v)
            if base.endswith(".svg"):
                base = base[:-4] + ".png"
            new_el.set("src", f"images/{base}")
        elif lk == "href":
            if v.endswith(".svg") and "fig" in v:
                base = os.path.basename(v)[:-4] + ".png"
                new_el.set("href", f"images/{base}")
            else:
                new_el.set("href", v)
        elif lk in ("class", "alt", "title", "colspan", "rowspan", "scope", "headers",
                    "start", "reversed", "data-unit", "role", "aria-label", "lang"):
            new_el.set(lk, v if lk != "alt" else (scrub_text(v) or "Technical figure"))

    if ltag == "img" and "alt" not in new_el.attrib:
        new_el.set("alt", "Technical figure")

    if ltag == "td" and not list(node) and (new_el.text is None or new_el.text.strip() in ("", "-", "—", "–")):
        new_el.text = "n/a"

    for child in node:
        cloned = strip_ns_and_rebuild(child, unit_prefix, id_map, heading_shift, used_ids, now_code)
        if cloned is not None:
            new_el.append(cloned)

    if ltag == "div":
        normalize_box_element(new_el)
    return new_el


def rewrite_internal_links(root_el: etree._Element, id_map: dict[str, str], valid_ids: set[str]) -> None:
    for a in list(root_el.xpath(".//*[local-name()='a']")):
        href = (a.get("href") or "").strip()
        if not href:
            a.tag = f"{{{XHTML_NS}}}span"
            a.attrib.pop("href", None)
            continue
        if href.startswith("#"):
            target = href[1:]
            if target in id_map and id_map[target] in valid_ids:
                a.set("href", "#" + id_map[target])
            elif target in valid_ids:
                a.set("href", "#" + target)
            else:
                a.tag = f"{{{XHTML_NS}}}span"
                a.attrib.pop("href", None)
                a.attrib.pop(f"{{{EPUB_NS}}}type", None)
        elif (href.endswith(".xhtml") or ".xhtml#" in href) and not href.startswith("http"):
            if not re.match(r"^(front-|ch\d{2}|qa-|app-|refs|back-)", href):
                a.tag = f"{{{XHTML_NS}}}span"
                a.attrib.pop("href", None)


def make_xhtml_doc(
    title: str,
    body_children: list[etree._Element],
    css_hrefs: list[str] | None = None,
    body_class: str = "",
) -> bytes:
    html_el = etree.Element(f"{{{XHTML_NS}}}html", nsmap=NSMAP)
    html_el.set("lang", "en-GB")
    html_el.set(f"{{{XML_NS}}}lang", "en-GB")
    head = etree.SubElement(html_el, f"{{{XHTML_NS}}}head")
    etree.SubElement(head, f"{{{XHTML_NS}}}meta", charset="utf-8")
    etree.SubElement(head, f"{{{XHTML_NS}}}title").text = title
    for href in (css_hrefs or ["css/epub.css"]):
        etree.SubElement(head, f"{{{XHTML_NS}}}link", rel="stylesheet", type="text/css", href=href)
    body = etree.SubElement(html_el, f"{{{XHTML_NS}}}body")
    if body_class:
        body.set("class", body_class)
    for ch in body_children:
        body.append(ch)
    return etree.tostring(
        html_el, encoding="utf-8", xml_declaration=True, doctype="<!DOCTYPE html>", pretty_print=True
    )


def generate_clean_cover_png(out_path: Path) -> None:
    """Clean, timeless cream (#FBF5E6) + royal navy (#022E8D) + gold (#FCAA05) cover matching Back Cover cream.
    ZERO edition pills, ZERO draft watermarks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    fig = plt.figure(figsize=(7.4, 10.5), dpi=240)  # Exact A5 148:210 ratio (1776 x 2520)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 148)
    ax.set_ylim(0, 210)
    ax.axis("off")

    # Warm cream canvas matching Back Cover (#FBF5E6) + royal navy architectural title block
    ax.add_patch(Rectangle((0, 0), 148, 210, facecolor="#FBF5E6", edgecolor="none"))
    ax.add_patch(Rectangle((0, 0), 7.5, 210, facecolor="#022E8D", edgecolor="none"))
    ax.add_patch(Rectangle((7.5, 0), 2.2, 210, facecolor="#FCAA05", edgecolor="none"))

    # Upper royal navy masthead block
    ax.add_patch(Rectangle((16, 122), 122, 74, facecolor="#022E8D", edgecolor="none"))
    ax.add_patch(Rectangle((16, 120.2), 122, 2.2, facecolor="#FCAA05", edgecolor="none"))

    ax.text(23, 184, "FROM FIRST PRINCIPLES TO PRODUCTION-SCALE", color="#FCAA05", fontsize=10.5,
            fontweight="bold", family="DejaVu Sans")
    ax.text(23, 177.5, "MODEL INFRASTRUCTURE", color="#FECF73", fontsize=10.5,
            fontweight="bold", family="DejaVu Sans")

    ax.text(23, 157, "THE SELF-HOSTED", color="#FFFFFF", fontsize=29.5, fontweight="bold", family="DejaVu Sans")
    ax.text(23, 141, "LLM HANDBOOK", color="#FFFFFF", fontsize=29.5, fontweight="bold", family="DejaVu Sans")

    ax.text(23, 128.5, "Architecture, Local AI, GPUs, vLLM/SGLang, Kubernetes, Security & FinOps",
            color="#DCE1EB", fontsize=10.2, family="DejaVu Sans")

    # Crisp light architectural stack diagram in the cream middle panel
    ax.text(16, 111.5, "COMPLETE 25-CHAPTER PRODUCTION STACK", color="#022E8D", fontsize=9.8,
            fontweight="bold", family="DejaVu Sans")
    layers = [
        ("Governance · Sovereignty · GPU TEEs · FinOps & Carbon", "#FFF8E6", "#FCAA05", "#1C1916", 94),
        ("Kubernetes · GAIE · llm-d · Multi-Tenant AI Gateway", "#EEF3FB", "#022E8D", "#022E8D", 79),
        ("vLLM · SGLang · Disaggregated P/D · FP8 / FP4 · LoRA & RLVR", "#F3F6F2", "#6B8F71", "#1C1916", 64),
        ("Transformers · KV Cache · GPU Roofline · Local MLX & llama.cpp", "#FFFFFF", "#0954CE", "#022E8D", 49),
    ]
    for label, fill, edge, txtc, y in layers:
        ax.add_patch(FancyBboxPatch((17, y), 120, 10.5, boxstyle="round,pad=0.6",
                                    facecolor=fill, edgecolor=edge, linewidth=1.6))
        ax.text(77, y + 5.25, label, color=txtc, fontsize=10.5, fontweight="bold",
                ha="center", va="center", family="DejaVu Sans")

    # Clean bottom author signature strip
    ax.add_patch(Rectangle((16, 36.5), 122, 0.8, facecolor="#022E8D", edgecolor="none"))
    ax.text(16, 25.5, "Rajesh Ranjan Mahapatra", color="#022E8D", fontsize=20, fontweight="bold", family="DejaVu Sans")
    ax.text(16, 17.5, "25 Chapters · 18 Lab Families · 20 Reference Architectures · 1,540 Q&As",
            color="#5C584E", fontsize=9.5, family="DejaVu Sans")
    ax.text(16, 10.8, "Companion Code: github.com/rajesh1008/self-hosted-llm-handbook",
            color="#0954CE", fontsize=9.5, fontweight="bold", family="DejaVu Sans")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor="#FBF5E6")
    plt.close(fig)


def generate_intro_arch_png(out_path: Path) -> None:
    """Crisp light-background estate architecture figure for the 2-page Introduction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(8.6, 3.0), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    boxes = [
        (2, 23, 21, 10, "#EEF3FB", "#022E8D", "Tier T1-T2 Local", "Mac M5 / Desk-side 128 GB\nMLX · llama.cpp · MCP"),
        (27, 23, 22, 10, "#F3F6F2", "#6B8F71", "AI Gateway + Policy", "Virtual Keys · Quotas\nFail-Closed Egress Gate"),
        (53, 23, 22, 10, "#FFF8E6", "#FCAA05", "K8s Serving Fleet", "GAIE · llm-d · vLLM/SGLang\nMIG/DRA · P/D Disagg"),
        (79, 23, 19, 10, "#FBF5E6", "#B85C38", "Frontier Fallback", "Commercial APIs ONLY\nfor approved low-vol tasks"),
        (2, 4, 30, 12, "#F2F4F8", "#022E8D", "Data, RAG & Specialisation", "Hybrid BM25+Vector · Rerankers\nLoRA / QLoRA / DPO / RLVR"),
        (36, 4, 30, 12, "#F2F4F8", "#022E8D", "Observability & SRE", "OTel GenAI · Prometheus · DCGM\nShadow · mSPRT Canary · DR"),
        (70, 4, 28, 12, "#F2F4F8", "#022E8D", "Security, FinOps & Governance", "Zero-Egress · AI-BOM · GPU TEEs\nChargeback · Model Cards · EU/DPDP"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", facecolor=fc, edgecolor=ec, linewidth=1.3))
        ax.text(x + w / 2, y + h - 2.6, title, color="#022E8D", fontsize=8.4, fontweight="bold", ha="center", va="center")
        ax.text(x + w / 2, y + 3.8, body, color="#1C1916", fontsize=7.0, ha="center", va="center", linespacing=1.35)

    for x1, x2 in [(23.6, 26.4), (49.6, 52.4), (75.6, 78.4)]:
        ax.annotate("", xy=(x2, 28), xytext=(x1, 28), arrowprops=dict(arrowstyle="->", color="#022E8D", lw=1.4))
    for cx in [17, 51, 84]:
        ax.annotate("", xy=(cx, 22.3), xytext=(cx, 16.8), arrowprops=dict(arrowstyle="<->", color="#6B8F71", lw=1.1))

    plt.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def optimise_figure_png(src: Path, dst: Path, max_w: int = 1600) -> None:
    """Copy a figure PNG to consolidated/images/, downsampling oversized >1600px masters cleanly (~300 DPI at A5)."""
    with Image.open(src) as im:
        if im.width > max_w:
            new_h = max(1, int(im.height * (max_w / im.width)))
            im = im.resize((max_w, new_h), Image.Resampling.LANCZOS)
        # Flatten alpha onto pure white for smaller, lighter PNGs (all 375 figures are light-background)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[3])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        # Quantise diagrams cleanly to 256-colour adaptive palette for crisp charts at ~3x smaller size
        im_p = im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        im_p.save(dst, format="PNG", optimize=True)


def load_crosswalk() -> dict[int, list[dict[str, str]]]:
    chapters: dict[int, list[dict[str, str]]] = {c: [] for c in range(1, 26)}
    with open(PLAN / "chapter_crosswalk.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            chapters[int(row["new_chapter"])].append(row)

    def sec_key(r: dict[str, str]) -> tuple[int, int, int]:
        m = re.match(r"(\d+)\.(\d+)", r["new_section"].strip())
        u = int(r["original_unit_id"][1:])
        return (int(m.group(1)), int(m.group(2)), u) if m else (99, 99, u)

    for ch in chapters:
        chapters[ch].sort(key=sec_key)
    return chapters


def load_chapter_code_map() -> dict[str, Any]:
    p = CODE / "chapters" / "chapter_code_map.json"
    if not p.exists():
        subprocess.run([sys.executable, str(CODE / "tools" / "build_chapterwise_repo.py")], check=True)
    return json.loads(p.read_text(encoding="utf-8"))


def build_copyright_author_xhtml() -> bytes:
    """Dedicated 1-page Title, Copyright, Edition Imprint & About the Author spread."""
    root = etree.Element(f"{{{XHTML_NS}}}section", {"class": "copyright-page", "id": "copyright"})
    root.set(f"{{{EPUB_NS}}}type", "frontmatter")

    opener = etree.SubElement(root, f"{{{XHTML_NS}}}div", {"class": "opener"})
    etree.SubElement(opener, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = "Title, Copyright & About the Author"
    etree.SubElement(opener, f"{{{XHTML_NS}}}h1").text = "The Self-Hosted LLM Handbook"

    sub = etree.SubElement(root, f"{{{XHTML_NS}}}p", {"class": "copyright-subtitle"})
    sub.text = "From First Principles to Production-Scale Model Infrastructure · By Rajesh Ranjan Mahapatra"

    card = etree.SubElement(root, f"{{{XHTML_NS}}}div", {"class": "copyright-card"})
    etree.SubElement(card, f"{{{XHTML_NS}}}p", {"class": "label"}).text = "Copyright & Publication Notice"
    for html_p in [
        "<strong>Copyright © 2026 Rajesh Ranjan Mahapatra.</strong> All rights reserved.",
        "No part of this book — including its prose, mathematical derivations, reference tables, worked calculations, interview bank and bespoke architectural diagrams — may be reproduced, stored in a retrieval system or transmitted in any form or by any means, electronic, mechanical, photocopying, recording or otherwise, without the prior written permission of the author, except in the case of brief quotations embodied in critical reviews and academic citations.",
        f"<strong>Companion Source Code Licence:</strong> All runnable Python packages, Tier T0 CPU laboratory harnesses, configuration templates and automated test suites published in the companion repository (<a href='{REPO_URL}'>github.com/rajesh1008/self-hosted-llm-handbook</a>) are licensed separately under the <strong>Apache License 2.0</strong>.",
        "<strong>Fictional Case Studies &amp; Regulatory Disclaimer:</strong> <em>Saffron Ledger Services</em>, <em>Nilgiri Labs</em> and <em>Aldermoor Health Data GmbH</em> are fictional teaching composites constructed to demonstrate realistic engineering, financial and compliance trade-offs; all named personnel and invoices within them are synthetic. Discussions of the EU AI Act, GDPR, DORA, India DPDP Act 2023 / Rules 2025 and HIPAA provide engineering guidance and do not constitute legal advice. All product names, logos and trademarks are the property of their respective owners.",
        "<strong>Edition Imprint:</strong> First Edition (2026) · British English · 25 Chapters · 18 Laboratory Families (Lab A–R) · 12 Decision Frameworks · 20 Reference Architectures · 375 Technical Figures · 1,540 Technical Interview Questions &amp; Answers.",
    ]:
        card.append(etree.fromstring(f'<p xmlns="{XHTML_NS}">{html_p}</p>'))

    auth = etree.SubElement(root, f"{{{XHTML_NS}}}div", {"class": "author-tile", "id": "about-author"})
    etree.SubElement(auth, f"{{{XHTML_NS}}}p", {"class": "label"}).text = "About the Author"
    for html_p in [
        "<strong>Rajesh Ranjan Mahapatra</strong> is an engineering leader, systems architect and technical author focused on production AI infrastructure, large language model serving, evaluation engineering, cloud-native platforms and forward-deployed enterprise systems.",
        "He holds a <strong>B.Tech in Computer Science</strong> and an <strong>MBA from XLRI Jamshedpur</strong>. Across his handbooks, he pairs first-principles mathematics and honest total-cost-of-ownership economics with runnable, reproducible open-source engineering repositories.",
    ]:
        auth.append(etree.fromstring(f'<p xmlns="{XHTML_NS}">{html_p}</p>'))

    cg = etree.SubElement(auth, f"{{{XHTML_NS}}}div", {"class": "contact-grid"})
    for items in [
        [("Email: ", "mahapatra.rajeshranjan@gmail.com", "mailto:mahapatra.rajeshranjan@gmail.com"),
         ("Website: ", "rajeshrmahapatra.com", "https://rajeshrmahapatra.com")],
        [("LinkedIn: ", "linkedin.com/in/rajeshranjanmahapatra", "https://linkedin.com/in/rajeshranjanmahapatra"),
         ("Amazon Author Page: ", "amazon.com/stores/author/B0HQPJXTBD", "https://amazon.com/stores/author/B0HQPJXTBD")],
        [("Companion Repository (Ch 1–25): ", "github.com/rajesh1008/self-hosted-llm-handbook", REPO_URL)],
    ]:
        cell = etree.SubElement(cg, f"{{{XHTML_NS}}}div", {"class": "contact-cell"})
        for k, txt, url in items:
            p = etree.SubElement(cell, f"{{{XHTML_NS}}}p")
            etree.SubElement(p, f"{{{XHTML_NS}}}strong").text = k
            a = etree.SubElement(p, f"{{{XHTML_NS}}}a", href=url)
            a.text = txt

    return make_xhtml_doc("Copyright & About the Author", [root])


def build_contents_xhtml(chapters_map: dict[int, list[dict[str, str]]], page_nums: dict[str, int] | None = None) -> bytes:
    pnums = page_nums or {}
    root = etree.Element(f"{{{XHTML_NS}}}section", {"class": "contents-page", "id": "contents"})
    root.set(f"{{{EPUB_NS}}}type", "frontmatter")

    opener = etree.SubElement(root, f"{{{XHTML_NS}}}div", {"class": "opener"})
    etree.SubElement(opener, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = "The Self-Hosted LLM Handbook"
    etree.SubElement(opener, f"{{{XHTML_NS}}}h1").text = "Contents"

    tbl = etree.SubElement(root, f"{{{XHTML_NS}}}table", {"class": "contents-tbl"})
    tr = etree.SubElement(tbl, f"{{{XHTML_NS}}}tr")
    col_l = etree.SubElement(tr, f"{{{XHTML_NS}}}td", {"class": "contents-col"})
    col_r = etree.SubElement(tr, f"{{{XHTML_NS}}}td", {"class": "contents-col"})

    for pnum, plabel, ptitle, ch_nums in PART_META:
        target_col = col_l if pnum <= 3 else col_r
        hdr = etree.SubElement(target_col, f"{{{XHTML_NS}}}div", {"class": "toc-part-hdr"})
        hdr.text = f"{plabel}: {ptitle}"
        for cnum in ch_nums:
            ctitle = chapters_map[cnum][0]["new_chapter_title"]
            href = f"ch{cnum:02d}.xhtml"
            row = etree.SubElement(target_col, f"{{{XHTML_NS}}}div", {"class": "toc-row"})
            a = etree.SubElement(row, f"{{{XHTML_NS}}}a", href=href)
            a.text = f"{cnum}. {ctitle}"
            if href in pnums:
                sp = etree.SubElement(row, f"{{{XHTML_NS}}}span", {"class": "toc-pg"})
                sp.text = str(pnums[href])

    bm_hdr = etree.SubElement(col_r, f"{{{XHTML_NS}}}div", {"class": "toc-part-hdr"})
    bm_hdr.text = "Back Matter, Appendices & References"
    for label, href in [
        ("Consolidated Interview Q&A Bank (Ch 1–25)", "qa-ch01.xhtml"),
        ("Appendices A–I: Setup, K8s, Licences, Flags & Glossary", "app-a.xhtml"),
        ("References & Primary Sources by Part", "refs.xhtml"),
    ]:
        row = etree.SubElement(col_r, f"{{{XHTML_NS}}}div", {"class": "toc-row"})
        a = etree.SubElement(row, f"{{{XHTML_NS}}}a", href=href)
        a.text = label
        if href in pnums:
            etree.SubElement(row, f"{{{XHTML_NS}}}span", {"class": "toc-pg"}).text = str(pnums[href])

    # About the Author tile (SKILL.md §2)
    auth = etree.SubElement(root, f"{{{XHTML_NS}}}div", {"class": "author-tile"})
    etree.SubElement(auth, f"{{{XHTML_NS}}}p", {"class": "label"}).text = "About the Author"
    bio = etree.SubElement(auth, f"{{{XHTML_NS}}}p")
    bio.text = (
        "Rajesh Ranjan Mahapatra is an engineering leader, systems architect and author writing "
        "practical technical handbooks on enterprise AI infrastructure, evaluation and production engineering. "
        "He holds a "
    )
    s1 = etree.SubElement(bio, f"{{{XHTML_NS}}}strong")
    s1.text = "B.Tech in Computer Science"
    s1.tail = " and an "
    s2 = etree.SubElement(bio, f"{{{XHTML_NS}}}strong")
    s2.text = "MBA from XLRI Jamshedpur"
    s2.tail = ". Every chapter in this book pairs first-principles mathematics with runnable chapter-wise code in the public companion repository."

    cg = etree.SubElement(auth, f"{{{XHTML_NS}}}div", {"class": "contact-grid"})
    for items in [
        [("Email: ", "mahapatra.rajeshranjan@gmail.com", "mailto:mahapatra.rajeshranjan@gmail.com"),
         ("Web: ", "rajeshrmahapatra.com", "https://rajeshrmahapatra.com")],
        [("LinkedIn: ", "linkedin.com/in/rajeshranjanmahapatra", "https://linkedin.com/in/rajeshranjanmahapatra"),
         ("Author Page: ", "amazon.com/stores/author/B0HQPJXTBD", "https://amazon.com/stores/author/B0HQPJXTBD")],
        [("Companion Code (Ch 1–25): ", "github.com/rajesh1008/self-hosted-llm-handbook", REPO_URL)],
    ]:
        cell = etree.SubElement(cg, f"{{{XHTML_NS}}}div", {"class": "contact-cell"})
        for k, txt, url in items:
            p = etree.SubElement(cell, f"{{{XHTML_NS}}}p", style="margin:0 0 0.7mm 0;")
            etree.SubElement(p, f"{{{XHTML_NS}}}strong").text = k
            a = etree.SubElement(p, f"{{{XHTML_NS}}}a", href=url)
            a.text = txt

    return make_xhtml_doc("Contents", [root])


def build_intro_2page_xhtml() -> bytes:
    """2-page visual overview of the running cases, architecture diagram and reading routes (SKILL.md §2.3)."""
    p1 = etree.Element(f"{{{XHTML_NS}}}section", {"class": "intro-page", "id": "intro-p1"})
    p1.set(f"{{{EPUB_NS}}}type", "frontmatter")
    op1 = etree.SubElement(p1, f"{{{XHTML_NS}}}div", {"class": "opener"})
    etree.SubElement(op1, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = "Introduction · Running Cases & Architecture"
    etree.SubElement(op1, f"{{{XHTML_NS}}}h1").text = "Three Estates, One End-to-End Architecture"

    fig = etree.SubElement(p1, f"{{{XHTML_NS}}}figure", {"class": "fig-card"})
    etree.SubElement(fig, f"{{{XHTML_NS}}}img", src="images/fig-intro-arch.png", alt="Self-hosted LLM estate architecture across local, gateway, Kubernetes serving, data/RAG, observability and governance")
    cap = etree.SubElement(fig, f"{{{XHTML_NS}}}figcaption")
    etree.SubElement(cap, f"{{{XHTML_NS}}}span", {"class": "fig-kicker"}).text = "FIGURE 0.1 · ESTATE ARCHITECTURE"
    sp = etree.SubElement(cap, f"{{{XHTML_NS}}}span")
    sp.text = "End-to-end architecture connecting local workstations, a policy-enforcing AI Gateway, Kubernetes GPU pools, specialisation pipelines and selective commercial API fallback."

    g1 = etree.SubElement(p1, f"{{{XHTML_NS}}}div", {"class": "intro-grid"})
    for title, txt in [
        ("Saffron Ledger Services*", "A fictional accounting, tax and compliance firm of <strong>900 staff and 45 engineers</strong> across Pune and Bengaluru (<strong>INR 90/USD</strong>). Its October 2026 commercial API invoice of <strong>USD 68,376/month</strong> anchors the book's <strong>token-bill, routing, Kubernetes, FinOps and Year-End P&amp;L</strong> calculations."),
        ("Nilgiri Labs*", "A fictional <strong>6-person product startup</strong> in Coimbatore operating four <strong>MacBook Pro M5 Pro 24 GB</strong> laptops and one <strong>128 GB unified-memory desk-side box</strong> against a <strong>USD 1,900/month</strong> commercial API baseline."),
        ("Aldermoor Health Data GmbH*", "A fictional Leipzig EU health-records processor running an <strong>air-gapped 8x H100-class node</strong> under a strict <strong>OSI-only weight policy</strong>, <strong>GDPR Chapter V</strong> isolation and <strong>EU AI Act (Regulation (EU) 2026/1744)</strong> audit trails."),
        ("Companion Code Repository", f"Every chapter links directly to runnable chapter-wise Python packages, <strong>18 deterministic Tier T0 CPU lab families</strong> and <strong>2,584 passing tests</strong> at <a href='{REPO_URL}'>github.com/rajesh1008/self-hosted-llm-handbook</a>."),
    ]:
        t = etree.SubElement(g1, f"{{{XHTML_NS}}}div", {"class": "intro-tile"})
        etree.SubElement(t, f"{{{XHTML_NS}}}h3").text = title
        t.append(etree.fromstring(f'<p xmlns="{XHTML_NS}">{txt}</p>'))

    fn = etree.SubElement(p1, f"{{{XHTML_NS}}}p", {"class": "intro-footnote"})
    fn.text = "*Saffron Ledger Services, Nilgiri Labs and Aldermoor Health Data GmbH, together with their people, invoices and telemetry figures, are invented synthetic running cases generated deterministically by the companion code to teach real engineering arithmetic."

    p2 = etree.Element(f"{{{XHTML_NS}}}section", {"class": "intro-page", "id": "intro-p2"})
    p2.set(f"{{{EPUB_NS}}}type", "frontmatter")
    op2 = etree.SubElement(p2, f"{{{XHTML_NS}}}div", {"class": "opener"})
    etree.SubElement(op2, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = "Introduction · How to Read This Book"
    etree.SubElement(op2, f"{{{XHTML_NS}}}h1").text = "Five Reading Routes and Acceptance Tiers"

    g2 = etree.SubElement(p2, f"{{{XHTML_NS}}}div", {"class": "intro-grid"})
    for title, txt in [
        ("Route 1: Local AI & Developer Workstation", "Read <strong>Chapters 1, 2, 4, 5, 6, 7, 8, 9, 10</strong> and <strong>Chapter 25 (§25.1–25.2)</strong> to build offline Mac/GPU coding, voice, RAG and <strong>MCP agent stacks</strong>."),
        ("Route 2: GPU & Inference Performance Engineer", "Read <strong>Chapters 3, 4, 11, 12, 13, 14, 15</strong> and <strong>Chapter 22 (§22.4)</strong> to master <strong>KV-cache physics, CUDA kernels, quantisation, vLLM/SGLang, TP/PP/EP and P/D disaggregation</strong>."),
        ("Route 3: Fine-Tuning & Specialised Fleet Architect", "Read <strong>Chapters 2, 9, 16, 17, 18, 22</strong> and <strong>Chapter 25 (§25.5)</strong> to build <strong>golden sets, LoRA/QLoRA/DPO/RLVR/distillation pipelines and calibrated cascades</strong>."),
        ("Route 4: Kubernetes Platform, Security & SRE Lead", "Read <strong>Chapters 19, 20, 21, 22, 23</strong> and <strong>Chapter 25 (§25.4, §25.6–25.7)</strong> to run <strong>GAIE/llm-d, IaC, AI Gateways, GPU TEEs, mSPRT canaries and DR drills</strong>."),
        ("Route 5: CTO, Principal Architect & CFO Track", "Read <strong>Chapters 1, 2, 18, 21, 24</strong> and <strong>Chapter 25 (§25.3, §25.8–25.9)</strong> for <strong>build-vs-buy ledgers, shared-GPU chargeback, staffing economics and quarterly refresh governance</strong>."),
        ("Evidence Discipline (Tiers T0–T5)", "<strong>Tier T0 CPU</strong> reference harnesses and <strong>2,584 automated tests</strong> verify every derivation and workflow deterministically. Live physical hardware gates (<strong>T1–T5</strong>: Metal, CUDA, multi-node clusters, TEEs) are <strong>never fabricated</strong> and remain explicitly labelled when unexecuted."),
    ]:
        t = etree.SubElement(g2, f"{{{XHTML_NS}}}div", {"class": "intro-tile"})
        etree.SubElement(t, f"{{{XHTML_NS}}}h3").text = title
        t.append(etree.fromstring(f'<p xmlns="{XHTML_NS}">{txt}</p>'))

    return make_xhtml_doc("Introduction: Running Cases and Reading Routes", [p1, p2])


def build_cheatsheet_2page_xhtml() -> bytes:
    """2-page visual summary ("The Book on Two Pages") — 12 tiles on page 1, 13 tiles on page 2."""
    sections = []
    for pg_i, subset, sub_title in [
        (1, CHEATSHEET[:12], "Chapters 1–12: Foundations, Local AI, GPUs & Compression"),
        (2, CHEATSHEET[12:], "Chapters 13–25: Serving, Fine-Tuning, Kubernetes, Security, FinOps & Capstones"),
    ]:
        sec = etree.Element(f"{{{XHTML_NS}}}section", {"class": "cs-page", "id": f"cheatsheet-p{pg_i}"})
        sec.set(f"{{{EPUB_NS}}}type", "frontmatter")
        op = etree.SubElement(sec, f"{{{XHTML_NS}}}div", {"class": "opener"})
        etree.SubElement(op, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = f"The Book on Two Pages · Page {pg_i} of 2"
        etree.SubElement(op, f"{{{XHTML_NS}}}h1").text = sub_title
        grid = etree.SubElement(sec, f"{{{XHTML_NS}}}div", {"class": "cs-grid"})
        for cnum, ctitle, idea_html, rule_txt in subset:
            tile = etree.SubElement(grid, f"{{{XHTML_NS}}}div", {"class": "cs-tile"})
            hdr = etree.SubElement(tile, f"{{{XHTML_NS}}}p", style="margin-bottom:0.6mm;")
            etree.SubElement(hdr, f"{{{XHTML_NS}}}span", {"class": "cs-badge"}).text = f"{cnum:02d}"
            a = etree.SubElement(hdr, f"{{{XHTML_NS}}}a", href=f"ch{cnum:02d}.xhtml", style="font-weight:700;color:#022E8D;text-decoration:none;")
            a.text = ctitle
            tile.append(etree.fromstring(f'<p xmlns="{XHTML_NS}"><strong>Idea:</strong> {idea_html}</p>'))
            p_rule = etree.SubElement(tile, f"{{{XHTML_NS}}}p")
            r_lbl = etree.SubElement(p_rule, f"{{{XHTML_NS}}}strong")
            r_lbl.text = "Rule: "
            r_b = etree.SubElement(p_rule, f"{{{XHTML_NS}}}strong")
            r_b.text = rule_txt
        sections.append(sec)
    return make_xhtml_doc("The Book on Two Pages", sections)


def build_references_xhtml() -> bytes:
    """2-3 pages of compact small-type reference tiles grouped by Part + Regulation/Standards/Docs tile (SKILL.md §2.6)."""
    sec = etree.Element(f"{{{XHTML_NS}}}section", {"class": "refs-section", "id": "references"})
    sec.set(f"{{{EPUB_NS}}}type", "backmatter")

    op = etree.SubElement(sec, f"{{{XHTML_NS}}}div", {"class": "opener"})
    etree.SubElement(op, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = "Back Matter · Verified Primary Sources"
    etree.SubElement(op, f"{{{XHTML_NS}}}h1").text = "References by Part, Standards and Regulation"

    for part_title, entries in REFERENCES_BY_PART:
        tile = etree.SubElement(sec, f"{{{XHTML_NS}}}div", {"class": "ref-tile"})
        etree.SubElement(tile, f"{{{XHTML_NS}}}h3").text = part_title
        ul = etree.SubElement(tile, f"{{{XHTML_NS}}}ul")
        for author, desc in entries:
            li = etree.SubElement(ul, f"{{{XHTML_NS}}}li")
            st = etree.SubElement(li, f"{{{XHTML_NS}}}strong")
            st.text = author + ": "
            st.tail = desc

    # Final tile for Regulation, Standards and Tool Documentation spanning both columns
    reg_tile = etree.SubElement(sec, f"{{{XHTML_NS}}}div", {"class": "ref-tile reg-tile"})
    etree.SubElement(reg_tile, f"{{{XHTML_NS}}}h3").text = "Regulation, Standards and Official Tool Documentation"
    rul = etree.SubElement(reg_tile, f"{{{XHTML_NS}}}ul")
    for k, desc in REFERENCES_REG_STANDARDS:
        li = etree.SubElement(rul, f"{{{XHTML_NS}}}li")
        st = etree.SubElement(li, f"{{{XHTML_NS}}}strong")
        st.text = k + ": "
        st.tail = desc

    return make_xhtml_doc("References by Part, Standards and Regulation", [sec])


def build_back_cover_xhtml() -> bytes:
    sec = etree.Element(f"{{{XHTML_NS}}}section", {"class": "back-cover-page back-cover", "id": "back-cover"})
    sec.set(f"{{{EPUB_NS}}}type", "backmatter")
    p = etree.SubElement(sec, f"{{{XHTML_NS}}}p", {"class": "back-cover-copy"})
    p.text = "© Rajesh Ranjan Mahapatra"
    return make_xhtml_doc("Back Cover", [sec])


def build_embedded_fonts_css() -> str:
    """Embed all 12 local WOFF fonts as base64 data URIs so Chrome & single-file HTML never miss a glyph."""
    if not (FONTS / "fonts.css").exists():
        return ""
    raw = (FONTS / "fonts.css").read_text(encoding="utf-8")

    def _inline_font(m: re.Match) -> str:
        fname = os.path.basename(m.group(1))
        fp = FONTS / fname
        if not fp.exists():
            return m.group(0)
        b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
        return f"url('data:font/woff;base64,{b64}')"

    return re.sub(r"url\(['\"]([^'\"]+)['\"]\)", _inline_font, raw)


def assemble_consolidated() -> dict[str, Any]:
    if CONS.exists():
        shutil.rmtree(CONS)
    (CONS / "css").mkdir(parents=True)
    (CONS / "images").mkdir(parents=True)
    (CONS / "fonts").mkdir(parents=True)

    fonts_css_prefix = ""
    if (FONTS / "fonts.css").exists():
        for fp in FONTS.glob("*"):
            if fp.is_file() and fp.name != "fonts.css":
                shutil.copy2(fp, CONS / "fonts" / fp.name)
        fonts_css_prefix = (FONTS / "fonts.css").read_text(encoding="utf-8") + "\n"

    (CONS / "css" / "epub.css").write_text(EPUB_CSS, encoding="utf-8")
    (CONS / "css" / "print-a5.css").write_text(
        fonts_css_prefix + BASE_TOKENS_CSS + EPUB_CSS + "\n" + PRINT_A5_CSS, encoding="utf-8"
    )

    custom_cover = FIGS / "_custom" / "cover.png"
    custom_intro = FIGS / "_custom" / "fig-intro-arch.png"
    if custom_cover.exists():
        shutil.copy2(custom_cover, CONS / "images" / "cover.png")
    else:
        generate_clean_cover_png(CONS / "images" / "cover.png")
    if custom_intro.exists():
        shutil.copy2(custom_intro, CONS / "images" / "fig-intro-arch.png")
    else:
        generate_intro_arch_png(CONS / "images" / "fig-intro-arch.png")

    # Optimise all 375 figures in parallel for crisp A5 print + lightweight EPUB/PDF/HTML
    fig_jobs: list[tuple[Path, Path]] = []
    seen_figs: set[str] = set()
    for u in range(1, 113):
        fig_dir = FIGS / f"ch{u:02d}"
        if not fig_dir.exists():
            continue
        for png in sorted(fig_dir.glob("*.png")):
            if png.name in seen_figs:
                raise RuntimeError(f"Duplicate figure collision: {png.name}")
            seen_figs.add(png.name)
            fig_jobs.append((png, CONS / "images" / png.name))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda pair: optimise_figure_png(pair[0], pair[1]), fig_jobs))

    chapters_map = load_crosswalk()
    code_map = load_chapter_code_map()

    # Populate global UNIT_TO_CH_SEC and UNIT_FIG_TO_CH_FIG before any scrubbing
    UNIT_TO_CH_SEC.clear()
    UNIT_FIG_TO_CH_FIG.clear()
    for cnum in range(1, 26):
        ch_fig_n = 0
        for u_idx, urow in enumerate(chapters_map[cnum], start=1):
            uid = int(urow["original_unit_id"][1:])
            UNIT_TO_CH_SEC[uid] = (cnum, u_idx)
            udoc_pre = etree.parse(str(MS / f"ch{uid:02d}.xhtml"))
            for u_fig_idx, _ in enumerate(udoc_pre.xpath("//*[local-name()='figure']"), start=1):
                ch_fig_n += 1
                UNIT_FIG_TO_CH_FIG[(uid, u_fig_idx)] = (cnum, ch_fig_n)

    part_by_ch = {}
    for pnum, plabel, ptitle, chs in PART_META:
        for c in chs:
            part_by_ch[c] = (pnum, plabel, ptitle)

    spine_items: list[dict[str, str]] = []
    toc_entries: list[dict[str, Any]] = []

    # 1. Fixed-Budget Visual Front Matter (1-page Copyright & Author, 1-page Contents, 2-page Intro, 2-page Cheat Sheet)
    (CONS / "front-00a-copyright.xhtml").write_bytes(build_copyright_author_xhtml())
    spine_items.append({"id": "front-00a", "href": "front-00a-copyright.xhtml", "title": "Copyright & About the Author", "kind": "front"})
    toc_entries.append({"title": "Copyright & About the Author", "href": "front-00a-copyright.xhtml", "children": []})

    (CONS / "front-00-contents.xhtml").write_bytes(build_contents_xhtml(chapters_map))
    spine_items.append({"id": "front-00", "href": "front-00-contents.xhtml", "title": "Contents & About the Author", "kind": "front"})
    toc_entries.append({"href": "front-00-contents.xhtml", "title": "Contents & About the Author", "children": []})

    (CONS / "front-00b-intro.xhtml").write_bytes(build_intro_2page_xhtml())
    spine_items.append({"id": "front-00b", "href": "front-00b-intro.xhtml", "title": "Introduction: Running Cases & Reading Routes", "kind": "front"})
    toc_entries.append({"href": "front-00b-intro.xhtml", "title": "Introduction: Running Cases & Reading Routes", "children": []})

    (CONS / "front-00c-cheatsheet.xhtml").write_bytes(build_cheatsheet_2page_xhtml())
    spine_items.append({"id": "front-00c", "href": "front-00c-cheatsheet.xhtml", "title": "The Book on Two Pages (Cheat Sheet)", "kind": "front"})
    toc_entries.append({"href": "front-00c-cheatsheet.xhtml", "title": "The Book on Two Pages (Cheat Sheet)", "children": []})

    # 2. Full Unabridged Front Matter (Preface, How to Use, Running Cases)
    for fid, out_name, ftitle, src_name in [
        ("front-01", "front-01-preface.xhtml", "Preface and Engineering Philosophy", "fm01-preface.xhtml"),
        ("front-02", "front-02-how-to-use.xhtml", "Companion Repository, Frameworks and Laboratories", "fm02-how-to-use.xhtml"),
        ("front-03", "front-03-running-cases.xhtml", "Running Case Studies in Detail", "fm03-running-cases.xhtml"),
    ]:
        doc = etree.parse(str(MS / "frontmatter" / src_name))
        body = doc.xpath("//*[local-name()='body']")[0]
        id_map: dict[str, str] = {}
        used_ids: set[str] = {fid}
        wrapper = etree.Element(f"{{{XHTML_NS}}}section", {"id": fid, "class": "two-col-body"})
        wrapper.set(f"{{{EPUB_NS}}}type", "frontmatter")
        op = etree.SubElement(wrapper, f"{{{XHTML_NS}}}div", {"class": "opener"})
        etree.SubElement(op, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = "Front Matter"
        etree.SubElement(op, f"{{{XHTML_NS}}}h1").text = ftitle
        for ch in body:
            if local_tag(ch) == "h1":
                continue
            c = strip_ns_and_rebuild(ch, fid, id_map, 0, used_ids)
            if c is not None:
                wrapper.append(c)
        rewrite_internal_links(wrapper, id_map, used_ids)
        apply_liberal_bolding(wrapper)
        (CONS / out_name).write_bytes(make_xhtml_doc(ftitle, [wrapper]))
        spine_items.append({"id": fid, "href": out_name, "title": ftitle, "kind": "front"})
        toc_entries.append({"href": out_name, "title": ftitle, "children": []})

    # 3. 25 Consolidated Chapters — DIRECT children inside .chapter.two-col-body so Chrome column-span: all works 100%!
    fig_frame_cycle = ["fig-card", "fig-paper", "fig-ink", "fig-rule", "fig-grid"]
    fig_global = 0
    total_p_all = 0
    bold_p_all = 0
    part_toc_groups: dict[int, list[dict[str, Any]]] = {p[0]: [] for p in PART_META}

    for cnum in range(1, 26):
        unit_rows = chapters_map[cnum]
        ctitle = unit_rows[0]["new_chapter_title"]
        pnum, plabel, ptitle = part_by_ch[cnum]
        ch_href = f"ch{cnum:02d}.xhtml"
        ch_id = f"ch{cnum:02d}"
        c_code = code_map[str(cnum)]

        csec = etree.Element(f"{{{XHTML_NS}}}section", {"class": "chapter two-col-body", "id": ch_id})
        csec.set(f"{{{EPUB_NS}}}type", "chapter")

        op = etree.SubElement(csec, f"{{{XHTML_NS}}}div", {"class": "opener"})
        etree.SubElement(op, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = f"Chapter {cnum} · {plabel} · {ptitle}"
        etree.SubElement(op, f"{{{XHTML_NS}}}h1").text = ctitle

        rbar = etree.SubElement(csec, f"{{{XHTML_NS}}}div", {"class": "repo-bar"})
        etree.SubElement(rbar, f"{{{XHTML_NS}}}strong").text = f"Chapter {cnum} Companion Code: "
        ra1 = etree.SubElement(rbar, f"{{{XHTML_NS}}}a", href=c_code["chapter_url"])
        ra1.text = f"github.com/rajesh1008/self-hosted-llm-handbook/tree/main/chapters/ch{cnum:02d}"
        ra1.tail = " · "
        ra2 = etree.SubElement(rbar, f"{{{XHTML_NS}}}a", href=c_code["runner_url"])
        ra2.text = "Run all chapter labs (run_chapter.py)"

        cnav = etree.SubElement(csec, f"{{{XHTML_NS}}}nav", {"class": "chapter-map", "id": f"{ch_id}-map"})
        cnp = etree.SubElement(cnav, f"{{{XHTML_NS}}}p", style="margin:0 0 0.25rem 0;")
        etree.SubElement(cnp, f"{{{XHTML_NS}}}strong").text = "In this chapter"
        col = etree.SubElement(cnav, f"{{{XHTML_NS}}}ol", {"class": "toc-list", "style": "list-style-type:none; padding-left:0;"})

        outbox = etree.SubElement(csec, f"{{{XHTML_NS}}}div", {"class": "outcomes-box"})
        etree.SubElement(outbox, f"{{{XHTML_NS}}}p", {"class": "box-label"}).text = "After this chapter you can"
        oul = etree.SubElement(outbox, f"{{{XHTML_NS}}}ul")
        for bullet in CHAPTER_OUTCOMES[cnum]:
            etree.SubElement(oul, f"{{{XHTML_NS}}}li").text = bullet

        used_ids: set[str] = {ch_id, f"{ch_id}-map"}
        ch_fig_idx = 0
        ch_toc_subs = []
        unit_code_by_uid = {u["unit_num"]: u for u in c_code["units"]}
        chapter_id_map: dict[str, str] = {}

        for u_idx, urow in enumerate(unit_rows, start=1):
            uid = int(urow["original_unit_id"][1:])
            u_prefix = f"u{uid:03d}"
            u_title = scrub_text(urow["original_title"]) or urow["original_title"]
            sec_anchor = f"{u_prefix}-section"
            used_ids.add(sec_anchor)

            li = etree.SubElement(col, f"{{{XHTML_NS}}}li")
            a = etree.SubElement(li, f"{{{XHTML_NS}}}a", href=f"#{sec_anchor}")
            a.text = f"{cnum}.{u_idx} {u_title}"
            ch_toc_subs.append({"href": f"{ch_href}#{sec_anchor}", "title": f"{cnum}.{u_idx} {u_title}"})

            udoc = etree.parse(str(MS / f"ch{uid:02d}.xhtml"))
            ubody = udoc.xpath("//*[local-name()='body']")[0]
            top_nodes = list(ubody)
            inner_nodes = list(top_nodes[0]) if (len(top_nodes) == 1 and local_tag(top_nodes[0]) == "section") else top_nodes

            # Append directly to csec (NO wrapper <section class="unit-block">) so column-span: all works natively in Chrome!
            uh2 = etree.SubElement(csec, f"{{{XHTML_NS}}}h2", {"id": sec_anchor, "data-unit": urow["original_unit_id"]})
            uh2.text = f"{cnum}.{u_idx} {u_title}"

            uc = unit_code_by_uid.get(uid)
            if uc and (uc.get("pkg") or uc.get("lab_url")):
                ubadge = etree.SubElement(csec, f"{{{XHTML_NS}}}p", {"class": "unit-badge"})
                etree.SubElement(ubadge, f"{{{XHTML_NS}}}strong").text = f"Section {cnum}.{u_idx} Code: "
                links_added = False
                if uc.get("pkg"):
                    pa = etree.SubElement(ubadge, f"{{{XHTML_NS}}}a", href=uc["pkg_url"])
                    pa.text = f"shlh/{uc['pkg']}"
                    links_added = True
                if uc.get("lab_url"):
                    if links_added:
                        ubadge[-1].tail = " · "
                    la = etree.SubElement(ubadge, f"{{{XHTML_NS}}}a", href=uc["lab_url"])
                    la.text = f"Lab ({uc['lab_rel']})"
                    links_added = True
                if uc.get("test_urls"):
                    if links_added:
                        ubadge[-1].tail = " · "
                    ta = etree.SubElement(ubadge, f"{{{XHTML_NS}}}a", href=uc["test_urls"][0])
                    ta.text = "Tests"

            u_id_map: dict[str, str] = {}
            unit_new_nodes: list[etree._Element] = []
            for node in inner_nodes:
                lt = local_tag(node)
                cls = node.get("class", "")
                if lt == "p" and "chapter-number" in cls:
                    continue
                if lt == "h1":
                    continue
                if lt == "nav" and "chapter-map" in cls:
                    continue
                cloned = strip_ns_and_rebuild(node, u_prefix, u_id_map, heading_shift=1, used_ids=used_ids)
                if cloned is not None:
                    csec.append(cloned)
                    unit_new_nodes.append(cloned)

            # Renumber legacy internal unit headings ("82.4 Prefix-cache defences" -> "21.1.4 Prefix-cache defences")
            for n_el in unit_new_nodes:
                for h_el in ([n_el] if local_tag(n_el) in ("h3", "h4") else []) + n_el.xpath(".//*[local-name()='h3' or local-name()='h4']"):
                    if h_el.text:
                        h_el.text = re.sub(rf"^\s*{uid}\.(\d+)\s+", f"{cnum}.{u_idx}.\\1 ", h_el.text)
                for fig in ([n_el] if local_tag(n_el) == "figure" else []) + n_el.xpath(".//*[local-name()='figure']"):
                    ch_fig_idx += 1
                    fig_global += 1
                    frame_cls = fig_frame_cycle[(fig_global - 1) % len(fig_frame_cycle)]
                    fig.set("class", frame_cls)
                    caps = fig.xpath(".//*[local-name()='figcaption']")
                    if caps:
                        cap = caps[0]
                        if len(cap) > 0 and local_tag(cap[0]) in ("strong", "b"):
                            first_txt = "".join(cap[0].itertext()).strip()
                            if re.match(r"^Figure\s+\d+\.\d+[:.\s—–-]*$", first_txt, re.I):
                                tail_save = (cap[0].tail or "").lstrip(" .:-—–")
                                cap.remove(cap[0])
                                cap.text = ((cap.text or "") + " " + tail_save).strip()
                        raw_cap = (cap.text or "").strip()
                        raw_cap = re.sub(r"^Figure\s+\d+\.\d+[:.\s—–-]*", "", raw_cap, flags=re.I)
                        kicker = etree.Element(f"{{{XHTML_NS}}}span", {"class": "fig-kicker"})
                        kicker.text = f"FIGURE {cnum}.{ch_fig_idx}"
                        kicker.tail = raw_cap
                        cap.text = ""
                        cap.insert(0, kicker)

            for n_el in unit_new_nodes:
                rewrite_internal_links(n_el, u_id_map, used_ids)
            chapter_id_map.update(u_id_map)

        tp, bp = apply_liberal_bolding(csec)
        total_p_all += tp
        bold_p_all += bp

        (CONS / ch_href).write_bytes(make_xhtml_doc(f"Chapter {cnum}: {ctitle}", [csec]))
        spine_items.append({"id": ch_id, "href": ch_href, "title": f"Chapter {cnum}: {ctitle}", "kind": "chapter"})
        part_toc_groups[pnum].append({"href": ch_href, "title": f"Chapter {cnum}: {ctitle}", "children": ch_toc_subs})

    for pnum, plabel, ptitle, chs in PART_META:
        toc_entries.append({
            "href": f"ch{chs[0]:02d}.xhtml",
            "title": f"{plabel}: {ptitle}",
            "children": part_toc_groups[pnum],
        })

    # 4. Consolidated Back-Matter Interview Q&A Bank (Ch 1-25)
    total_qa = 0
    qa_toc_children = []
    for cnum in range(1, 26):
        unit_rows = chapters_map[cnum]
        ctitle = unit_rows[0]["new_chapter_title"]
        qh = f"qa-ch{cnum:02d}.xhtml"
        qid = f"qa-ch{cnum:02d}"
        qsec = etree.Element(f"{{{XHTML_NS}}}section", {"class": "qa-chapter two-col-body", "id": qid})
        qsec.set(f"{{{EPUB_NS}}}type", "backmatter")
        op = etree.SubElement(qsec, f"{{{XHTML_NS}}}div", {"class": "opener"})
        etree.SubElement(op, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = f"Back Matter · Interview Bank · Chapter {cnum}"
        etree.SubElement(op, f"{{{XHTML_NS}}}h1").text = f"Interview Questions: Chapter {cnum}: {ctitle}"
        used_ids = {qid}
        for u_idx, urow in enumerate(unit_rows, start=1):
            uid = int(urow["original_unit_id"][1:])
            u_prefix = f"qa-u{uid:03d}"
            qdoc = etree.parse(str(MS / "qa" / f"ch{uid:02d}.xhtml"))
            qbody = qdoc.xpath("//*[local-name()='body']")[0]
            top_nodes = list(qbody)
            inner_nodes = list(top_nodes[0]) if (len(top_nodes) == 1 and local_tag(top_nodes[0]) == "section") else top_nodes

            sec_id = f"{u_prefix}-sec"
            used_ids.add(sec_id)
            etree.SubElement(qsec, f"{{{XHTML_NS}}}h2", {"id": sec_id, "data-unit": urow["original_unit_id"]}).text = (
                f"Section {cnum}.{u_idx}: {scrub_text(urow['original_title'])}"
            )
            u_id_map: dict[str, str] = {}
            added_nodes = []
            for node in inner_nodes:
                if local_tag(node) == "h1":
                    continue
                cloned = strip_ns_and_rebuild(node, u_prefix, u_id_map, heading_shift=1, used_ids=used_ids)
                if cloned is not None:
                    qsec.append(cloned)
                    added_nodes.append(cloned)
                    if cloned.get("class") == "qa":
                        total_qa += 1
                    else:
                        total_qa += len(cloned.xpath(".//*[@class='qa']"))
            for n_el in added_nodes:
                rewrite_internal_links(n_el, u_id_map, used_ids)

        apply_liberal_bolding(qsec)
        (CONS / qh).write_bytes(make_xhtml_doc(f"Interview Questions: Chapter {cnum}", [qsec]))
        spine_items.append({"id": qid, "href": qh, "title": f"Q&A Chapter {cnum}: {ctitle}", "kind": "qa"})
        qa_toc_children.append({"href": qh, "title": f"Chapter {cnum} Q&A: {ctitle}", "children": []})

    toc_entries.append({"href": "qa-ch01.xhtml", "title": "Back Matter: Interview Q&A Bank (Chapters 1–25)", "children": qa_toc_children})

    # 5. Appendices A–I
    app_toc_children = []
    for aid, alabel, atitle, src_name in APPENDICES:
        out_name = f"{aid}.xhtml"
        adoc = etree.parse(str(MS / "appendices" / src_name))
        abody = adoc.xpath("//*[local-name()='body']")[0]
        id_map = {}
        used_ids = {aid}
        asec = etree.Element(f"{{{XHTML_NS}}}section", {"class": "appendix two-col-body", "id": aid})
        asec.set(f"{{{EPUB_NS}}}type", "appendix")
        op = etree.SubElement(asec, f"{{{XHTML_NS}}}div", {"class": "opener"})
        etree.SubElement(op, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = alabel
        etree.SubElement(op, f"{{{XHTML_NS}}}h1").text = atitle
        for ch in abody:
            if local_tag(ch) == "h1":
                continue
            c = strip_ns_and_rebuild(ch, aid, id_map, 0, used_ids)
            if c is not None:
                asec.append(c)
        rewrite_internal_links(asec, id_map, used_ids)
        apply_liberal_bolding(asec)
        (CONS / out_name).write_bytes(make_xhtml_doc(f"{alabel}: {atitle}", [asec]))
        spine_items.append({"id": aid, "href": out_name, "title": f"{alabel}: {atitle}", "kind": "appendix"})
        app_toc_children.append({"href": out_name, "title": f"{alabel}: {atitle}", "children": []})

    toc_entries.append({"href": "app-a.xhtml", "title": "Appendices A–I", "children": app_toc_children})

    # 6. Dedicated 2-3 Page Visual References Tiles (SKILL.md §2.6)
    (CONS / "refs.xhtml").write_bytes(build_references_xhtml())
    spine_items.append({"id": "refs", "href": "refs.xhtml", "title": "References & Primary Sources by Part", "kind": "refs"})
    toc_entries.append({"href": "refs.xhtml", "title": "References & Primary Sources by Part", "children": []})

    # 7. Clean Cream Back Cover (ONLY "© Rajesh Ranjan Mahapatra")
    (CONS / "back-cover.xhtml").write_bytes(build_back_cover_xhtml())
    spine_items.append({"id": "back-cover", "href": "back-cover.xhtml", "title": "Back Cover", "kind": "backcover"})

    return {
        "spine": spine_items,
        "toc": toc_entries,
        "chapters_map": chapters_map,
        "total_figures": fig_global,
        "total_qa": total_qa,
        "bold_stats": {"total_p": total_p_all, "bold_p": bold_p_all, "pct": round(100.0 * bold_p_all / max(1, total_p_all), 1)},
    }


def build_nav_xhtml(toc_entries: list[dict[str, Any]]) -> bytes:
    nav = etree.Element(f"{{{XHTML_NS}}}nav", {"id": "toc"})
    nav.set(f"{{{EPUB_NS}}}type", "toc")
    etree.SubElement(nav, f"{{{XHTML_NS}}}h1").text = "Table of Contents"

    def add_ol(parent: etree._Element, items: list[dict[str, Any]], depth: int = 0) -> None:
        ol_style = "list-style-type:none; padding-left:0;" if depth == 0 else "list-style-type:none;"
        ol = etree.SubElement(parent, f"{{{XHTML_NS}}}ol", {"class": "toc-list", "style": ol_style})
        for item in items:
            li = etree.SubElement(ol, f"{{{XHTML_NS}}}li")
            a = etree.SubElement(li, f"{{{XHTML_NS}}}a", href=item["href"])
            a.text = item["title"]
            if item.get("children"):
                add_ol(li, item["children"], depth + 1)

    add_ol(nav, toc_entries, 0)

    land = etree.Element(f"{{{XHTML_NS}}}nav", {"id": "landmarks"})
    land.set(f"{{{EPUB_NS}}}type", "landmarks")
    etree.SubElement(land, f"{{{XHTML_NS}}}h2").text = "Landmarks"
    lol = etree.SubElement(land, f"{{{XHTML_NS}}}ol", {"class": "toc-list", "style": "list-style-type:none; padding-left:0;"})
    for ltype, href, text in [
        ("frontmatter", "front-00a-copyright.xhtml", "Copyright & About the Author"),
        ("toc", "front-00-contents.xhtml", "Table of Contents"),
        ("bodymatter", "front-00b-intro.xhtml", "Start of Handbook"),
        ("backmatter", "qa-ch01.xhtml", "Interview Q&A Bank"),
        ("bibliography", "refs.xhtml", "References"),
    ]:
        li = etree.SubElement(lol, f"{{{XHTML_NS}}}li")
        a = etree.SubElement(li, f"{{{XHTML_NS}}}a", href=href)
        a.set(f"{{{EPUB_NS}}}type", ltype)
        a.text = text

    return make_xhtml_doc("Table of Contents", [nav, land])


def build_toc_ncx(book_uid: str, toc_entries: list[dict[str, Any]]) -> bytes:
    ncx_ns = "http://www.daisy.org/z3986/2005/ncx/"
    ncx = etree.Element(f"{{{ncx_ns}}}ncx", nsmap={None: ncx_ns}, version="2005-1")
    head = etree.SubElement(ncx, f"{{{ncx_ns}}}head")
    etree.SubElement(head, f"{{{ncx_ns}}}meta", name="dtb:uid", content=book_uid)
    etree.SubElement(head, f"{{{ncx_ns}}}meta", name="dtb:depth", content="3")
    etree.SubElement(head, f"{{{ncx_ns}}}meta", name="dtb:totalPageCount", content="0")
    etree.SubElement(head, f"{{{ncx_ns}}}meta", name="dtb:maxPageNumber", content="0")
    dt_el = etree.SubElement(ncx, f"{{{ncx_ns}}}docTitle")
    etree.SubElement(dt_el, f"{{{ncx_ns}}}text").text = "The Self-Hosted LLM Handbook"
    nav_map = etree.SubElement(ncx, f"{{{ncx_ns}}}navMap")
    order = [0]
    href_order: dict[str, int] = {}
    uid_cnt = [0]

    def add_points(parent: etree._Element, items: list[dict[str, Any]]) -> None:
        for item in items:
            uid_cnt[0] += 1
            href = item["href"]
            if href in href_order:
                po = href_order[href]
            else:
                order[0] += 1
                po = order[0]
                href_order[href] = po
            np = etree.SubElement(parent, f"{{{ncx_ns}}}navPoint", id=f"np-{uid_cnt[0]}", playOrder=str(po))
            nl = etree.SubElement(np, f"{{{ncx_ns}}}navLabel")
            etree.SubElement(nl, f"{{{ncx_ns}}}text").text = item["title"]
            etree.SubElement(np, f"{{{ncx_ns}}}content", src=href)
            if item.get("children"):
                add_points(np, item["children"])

    add_points(nav_map, toc_entries)
    return etree.tostring(ncx, encoding="utf-8", xml_declaration=True, pretty_print=True)


def build_epub(meta: dict[str, Any]) -> Path:
    DELIV.mkdir(parents=True, exist_ok=True)
    epub_path = DELIV / "Self_Hosted_LLM_Handbook.epub"
    book_uid = "urn:uuid:7c3a8e5f-2026-4d8e-b701-51a4b25c9003"
    modified = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    nav_bytes = build_nav_xhtml(meta["toc"])
    (CONS / "nav.xhtml").write_bytes(nav_bytes)
    ncx_bytes = build_toc_ncx(book_uid, meta["toc"])
    (CONS / "toc.ncx").write_bytes(ncx_bytes)

    opf_ns = "http://www.idpf.org/2007/opf"
    dc_ns = "http://purl.org/dc/elements/1.1/"
    pkg = etree.Element(f"{{{opf_ns}}}package", nsmap={None: opf_ns, "dc": dc_ns},
                        version="3.0", **{"unique-identifier": "bookid"})
    pkg.set(f"{{{XML_NS}}}lang", "en-GB")
    md = etree.SubElement(pkg, f"{{{opf_ns}}}metadata")
    dc_id = etree.SubElement(md, f"{{{dc_ns}}}identifier", id="bookid")
    dc_id.text = book_uid
    etree.SubElement(md, f"{{{dc_ns}}}title").text = "The Self-Hosted LLM Handbook: From First Principles to Production-Scale Model Infrastructure"
    etree.SubElement(md, f"{{{dc_ns}}}creator").text = "Rajesh Ranjan Mahapatra"
    etree.SubElement(md, f"{{{dc_ns}}}language").text = "en-GB"
    etree.SubElement(md, f"{{{dc_ns}}}rights").text = "© Rajesh Ranjan Mahapatra"
    etree.SubElement(md, f"{{{dc_ns}}}description").text = (
        "Complete 25-chapter technical handbook covering self-hosted LLM architecture, local AI engineering, "
        "GPU performance, quantisation, vLLM/SGLang, fine-tuning, Kubernetes, security, SRE, FinOps and enterprise capstones."
    )
    etree.SubElement(md, f"{{{opf_ns}}}meta", property="dcterms:modified").text = modified
    etree.SubElement(md, f"{{{opf_ns}}}meta", name="cover", content="cover-image")

    manifest = etree.SubElement(pkg, f"{{{opf_ns}}}manifest")
    etree.SubElement(manifest, f"{{{opf_ns}}}item", id="nav", href="nav.xhtml",
                     **{"media-type": "application/xhtml+xml", "properties": "nav"})
    etree.SubElement(manifest, f"{{{opf_ns}}}item", id="ncx", href="toc.ncx",
                     **{"media-type": "application/x-dtbncx+xml"})
    etree.SubElement(manifest, f"{{{opf_ns}}}item", id="css-epub", href="css/epub.css",
                     **{"media-type": "text/css"})
    etree.SubElement(manifest, f"{{{opf_ns}}}item", id="cover-image", href="images/cover.png",
                     **{"media-type": "image/png", "properties": "cover-image"})

    for item in meta["spine"]:
        etree.SubElement(manifest, f"{{{opf_ns}}}item", id=item["id"], href=item["href"],
                         **{"media-type": "application/xhtml+xml"})

    for idx, img_p in enumerate(sorted((CONS / "images").glob("*.png")), start=1):
        if img_p.name == "cover.png":
            continue
        etree.SubElement(manifest, f"{{{opf_ns}}}item", id=f"img-{idx:04d}", href=f"images/{img_p.name}",
                         **{"media-type": "image/png"})

    spine = etree.SubElement(pkg, f"{{{opf_ns}}}spine", toc="ncx")
    for item in meta["spine"]:
        etree.SubElement(spine, f"{{{opf_ns}}}itemref", idref=item["id"])

    opf_bytes = etree.tostring(pkg, encoding="utf-8", xml_declaration=True, pretty_print=True)
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        '  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>\n'
        '</container>\n'
    ).encode("utf-8")

    with zipfile.ZipFile(epub_path, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", opf_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/nav.xhtml", nav_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/toc.ncx", ncx_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.write(CONS / "css" / "epub.css", "OEBPS/css/epub.css", compress_type=zipfile.ZIP_DEFLATED)
        for item in meta["spine"]:
            zf.write(CONS / item["href"], f"OEBPS/{item['href']}", compress_type=zipfile.ZIP_DEFLATED)
        for img_p in sorted((CONS / "images").glob("*.png")):
            zf.write(img_p, f"OEBPS/images/{img_p.name}", compress_type=zipfile.ZIP_DEFLATED)

    return epub_path


def build_single_file_html(meta: dict[str, Any]) -> Path:
    """Build ONE self-contained HTML file with embedded base64 WOFF webfonts + embedded WebP images
    and an interactive 'One column / Two columns' screen-reading toggle (SKILL.md §1)."""
    out_html = DELIV / "Self_Hosted_LLM_Handbook.html"
    embedded_fonts_css = build_embedded_fonts_css()

    # Encode all images as compact crisp lossless/high-quality WebP base64 data URIs
    img_data_uris: dict[str, str] = {}
    for img_p in sorted((CONS / "images").glob("*.png")):
        buf = io.BytesIO()
        with Image.open(img_p) as im:
            im.convert("RGB").save(buf, format="WEBP", quality=90, method=4)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        img_data_uris[f"images/{img_p.name}"] = f"data:image/webp;base64,{b64}"

    href_to_anchor = {item["href"]: f"doc-{item['id']}" for item in meta["spine"]}
    jump_opts = []
    body_blocks = [
        f'<section class="cover-screen" id="doc-cover"><img src="{img_data_uris["images/cover.png"]}" alt="The Self-Hosted LLM Handbook Cover"/></section>'
    ]

    for item in meta["spine"]:
        doc_anchor = href_to_anchor[item["href"]]
        jump_opts.append(f'<option value="#{doc_anchor}">{html.escape(item["title"])}</option>')
        xdoc = etree.parse(str(CONS / item["href"]))
        b_el = xdoc.xpath("//*[local-name()='body']")[0]

        # Rewrite internal cross-file hrefs -> single-file #doc-... anchors, and inline images
        for a in b_el.xpath(".//*[local-name()='a']"):
            href = a.get("href") or ""
            if href in href_to_anchor:
                a.set("href", "#" + href_to_anchor[href])
            elif ".xhtml#" in href and not href.startswith("http"):
                fpart, frag = href.split("#", 1)
                if fpart in href_to_anchor:
                    a.set("href", "#" + frag)
        for img in b_el.xpath(".//*[local-name()='img']"):
            src = img.get("src") or ""
            if src in img_data_uris:
                img.set("src", img_data_uris[src])

        inner_html = "".join(etree.tostring(ch, encoding="unicode", method="html") for ch in b_el)
        body_blocks.append(f'<div class="spine-doc" id="{doc_anchor}">\n{inner_html}\n</div>')

    screen_css = """
/* Interactive single-file screen reading shell (default two-column A5-inspired card, toggleable to One column) */
body.screen-shell {
  background: #EAECEF;
  margin: 0;
  padding: 52px 16px 40px 16px;
}
.topbar {
  position: fixed; top: 0; left: 0; right: 0; z-index: 999;
  background: #022E8D; color: #ffffff; border-bottom: 3px solid #FCAA05;
  display: flex; align-items: center; gap: 10px; padding: 8px 16px;
  font-family: var(--sans); font-size: 13px;
}
.topbar strong { color: #FCAA05; font-family: var(--head); letter-spacing: 0.02em; }
.topbar select {
  flex: 1; max-width: 440px; padding: 4px 8px; border-radius: 3px;
  border: 1px solid #3060C0; background: #0B1D3A; color: #ffffff; font-size: 12.5px;
}
.topbar button {
  background: #FCAA05; color: #022E8D; border: none; border-radius: 3px;
  padding: 5px 12px; font-weight: 700; cursor: pointer; font-family: var(--head); font-size: 12px;
}
.book-stage {
  max-width: 1060px; margin: 0 auto;
}
body.one-col .book-stage { max-width: 760px; }
.spine-doc, .cover-screen {
  background: #ffffff; box-shadow: 0 2px 12px rgba(0,0,0,0.08);
  padding: 28px 34px; margin-bottom: 22px; border-radius: 3px;
}
.cover-screen { background: #FBF5E6; text-align: center; padding: 16px; }
.cover-screen img { max-height: 82vh; width: auto; max-width: 100%; border-radius: 2px; }
body:not(.one-col) .two-col-body { column-count: 2; column-gap: 28px; column-fill: auto; }
body:not(.one-col) .opener, body:not(.one-col) .repo-bar, body:not(.one-col) nav.chapter-map,
body:not(.one-col) .outcomes-box, body:not(.one-col) figure, body:not(.one-col) .lab,
body:not(.one-col) section.notes, body:not(.one-col) .ref-tile.reg-tile { column-span: all; }
body.one-col .two-col-body { column-count: 1 !important; }
@media (max-width: 820px) { body:not(.one-col) .two-col-body { column-count: 1; } }
@media print {
  .topbar { display: none !important; }
  body.screen-shell { background: #fff !important; padding: 0 !important; }
  .spine-doc { box-shadow: none !important; padding: 0 !important; margin: 0 !important; break-after: page; }
}
"""

    full_html = (
        "<!DOCTYPE html>\n<html lang=\"en-GB\">\n<head>\n<meta charset=\"utf-8\"/>\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>\n"
        "<title>The Self-Hosted LLM Handbook — Rajesh Ranjan Mahapatra</title>\n"
        "<style>\n"
        + embedded_fonts_css + "\n"
        + EPUB_CSS + "\n"
        + screen_css + "\n"
        + "@media print {\n" + PRINT_A5_CSS + "\n}\n"
        + "</style>\n</head>\n<body class=\"screen-shell\">\n"
        + '<div class="topbar">'
        + '<strong>The Self-Hosted LLM Handbook</strong>'
        + '<select id="jumpSel" aria-label="Jump to section">'
        + '<option value="#doc-cover">Cover</option>' + "".join(jump_opts)
        + '</select>'
        + '<button id="colToggle" type="button">One column</button>'
        + '</div>\n'
        + '<main class="book-stage">\n'
        + "\n".join(body_blocks)
        + '\n</main>\n'
        + "<script>\n"
        + "const btn = document.getElementById('colToggle');\n"
        + "btn.addEventListener('click', () => {\n"
        + "  const one = document.body.classList.toggle('one-col');\n"
        + "  btn.textContent = one ? 'Two columns' : 'One column';\n"
        + "});\n"
        + "document.getElementById('jumpSel').addEventListener('change', (e) => {\n"
        + "  const target = document.querySelector(e.target.value);\n"
        + "  if (target) target.scrollIntoView({behavior:'smooth'});\n"
        + "});\n"
        + "</script>\n</body>\n</html>\n"
    )
    out_html.write_text(full_html, encoding="utf-8")
    return out_html


def build_html_edition_dir(meta: dict[str, Any]) -> Path:
    html_dir = DELIV / "Self_Hosted_LLM_Handbook_HTML"
    if html_dir.exists():
        shutil.rmtree(html_dir)
    shutil.copytree(CONS, html_dir)

    nav_links = []
    for item in meta["spine"]:
        badge = item["kind"].upper()
        nav_links.append(
            f'<li><a href="{html.escape(item["href"])}" target="reader">'
            f'<span class="tag">{badge}</span> {html.escape(item["title"])}</a></li>'
        )
    index_html = f"""<!DOCTYPE html>
<html lang="en-GB">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>The Self-Hosted LLM Handbook</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: 'IBM Plex Sans Condensed', -apple-system, sans-serif; display: flex; height: 100vh; color: #1C1916; }}
  aside {{ width: 330px; min-width: 260px; background: #022E8D; color: #E9ECF1; display: flex; flex-direction: column; border-right: 3px solid #FCAA05; }}
  aside header {{ padding: 0.9rem 1rem; border-bottom: 1px solid #1547A8; }}
  aside h1 {{ font-size: 1.05rem; margin: 0 0 0.2rem 0; color: #ffffff; }}
  aside p {{ font-size: 0.78rem; margin: 0; color: #FECF73; }}
  .controls {{ display: flex; gap: 0.4rem; margin-top: 0.55rem; }}
  aside input {{ flex: 1; padding: 0.38rem 0.55rem; border-radius: 3px; border: 1px solid #3060C0; background: #0B1D3A; color: #ffffff; font-size: 0.82rem; }}
  .col-btn {{ padding: 0.38rem 0.6rem; border-radius: 3px; border: 1px solid #FCAA05; background: #FCAA05; color: #022E8D; font-weight: 700; font-size: 0.76rem; cursor: pointer; white-space: nowrap; }}
  aside ul {{ list-style: none; margin: 0; padding: 0.4rem 0; overflow-y: auto; flex: 1; }}
  aside li a {{ display: block; padding: 0.36rem 0.9rem; color: #DCE1EB; text-decoration: none; font-size: 0.82rem; line-height: 1.3; border-left: 3px solid transparent; }}
  aside li a:hover, aside li a.active {{ background: #0954CE; border-left-color: #FCAA05; color: #ffffff; }}
  .tag {{ display: inline-block; font-size: 0.62rem; font-weight: 700; padding: 0.04rem 0.28rem; border-radius: 2px; background: #FCAA05; color: #022E8D; margin-right: 0.3rem; }}
  main {{ flex: 1; display: flex; flex-direction: column; }}
  iframe {{ border: none; width: 100%; height: 100%; background: #ffffff; }}
</style>
</head>
<body>
<aside>
  <header>
    <h1>The Self-Hosted LLM Handbook</h1>
    <p>25 Chapters · Companion Code Linked</p>
    <div class="controls">
      <input id="filter" type="search" placeholder="Filter chapters, Q&amp;As..."/>
      <button id="toggleCol" class="col-btn" type="button">One column</button>
    </div>
  </header>
  <ul id="toc-list">{"".join(nav_links)}</ul>
</aside>
<main>
  <iframe id="reader" name="reader" src="front-00-contents.xhtml"></iframe>
</main>
<script>
let twoCol = true;
const frame = document.getElementById('reader');
const btn = document.getElementById('toggleCol');
function applyCols() {{
  try {{
    const doc = frame.contentDocument;
    if (!doc) return;
    doc.body.style.maxWidth = twoCol ? '1060px' : '760px';
    doc.body.style.margin = '1.2rem auto';
    doc.body.style.padding = '0 1.4rem';
    const secs = doc.querySelectorAll('.two-col-body');
    secs.forEach(s => {{
      s.style.columnCount = twoCol ? '2' : '1';
      s.style.columnGap = twoCol ? '2.2rem' : '0';
    }});
    doc.querySelectorAll('.opener,.repo-bar,nav.chapter-map,.outcomes-box,figure,.lab,section.notes').forEach(el => {{
      el.style.columnSpan = twoCol ? 'all' : 'none';
    }});
  }} catch (e) {{}}
}}
frame.addEventListener('load', applyCols);
btn.addEventListener('click', () => {{
  twoCol = !twoCol;
  btn.textContent = twoCol ? 'One column' : 'Two columns';
  applyCols();
}});
const inp = document.getElementById('filter');
const items = Array.from(document.querySelectorAll('#toc-list li'));
inp.addEventListener('input', () => {{
  const q = inp.value.trim().toLowerCase();
  items.forEach(li => {{ li.style.display = li.textContent.toLowerCase().includes(q) ? '' : 'none'; }});
}});
items.forEach(li => li.querySelector('a').addEventListener('click', e => {{
  items.forEach(x => x.querySelector('a').classList.remove('active'));
  e.currentTarget.classList.add('active');
}}));
</script>
</body>
</html>
"""
    (html_dir / "index.html").write_text(index_html, encoding="utf-8")
    return html_dir


def _render_a5_chrome_pdf(args: tuple[int, str, str, str]) -> tuple[int, str]:
    """Render one XHTML spine document to exact A5 two-column PDF using Headless Chrome 158."""
    import fitz
    import time
    idx, html_path, out_pdf, user_data_dir = args
    out_p = Path(out_pdf)
    last_err = ""
    for attempt in range(1, 5):
        prof = Path(f"{user_data_dir}_a{attempt}")
        prof.mkdir(parents=True, exist_ok=True)
        if out_p.exists():
            out_p.unlink()
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--disable-background-networking",
            "--no-first-run",
            "--no-pdf-header-footer",
            f"--user-data-dir={prof}",
            f"--print-to-pdf={out_pdf}",
            Path(html_path).as_uri(),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            # Validate PDF structure with PyMuPDF (Chrome 158 on macOS occasionally exits non-zero on
            # teardown AFTER writing a 100% complete, valid PDF).
            if out_p.exists() and out_p.stat().st_size > 1000:
                try:
                    with fitz.open(str(out_p)) as d:
                        if d.page_count >= 1:
                            shutil.rmtree(prof, ignore_errors=True)
                            return idx, out_pdf
                except Exception:
                    pass
            last_err = f"rc={res.returncode} | {res.stderr[:500]}"
        except subprocess.TimeoutExpired as exc:
            last_err = f"timeout: {exc}"
        finally:
            shutil.rmtree(prof, ignore_errors=True)
        time.sleep(1.5 * attempt)
    raise RuntimeError(f"Headless Chrome failed after 4 attempts on {html_path}: {last_err}")


def _wrap_for_chrome_print(xhtml_path: Path, out_html_path: Path) -> None:
    """Create a print-ready HTML wrapper in CONS/ linking print-a5.css for Headless Chrome."""
    raw = xhtml_path.read_text(encoding="utf-8")
    # Strip XML declaration and inject print-a5.css instead of epub.css
    raw = re.sub(r"^<\?xml[^?]*\?>\s*", "", raw)
    raw = raw.replace('href="css/epub.css"', 'href="css/print-a5.css"')
    out_html_path.write_text(raw, encoding="utf-8")


def build_a5_two_col_pdf(meta: dict[str, Any]) -> dict[str, Any]:
    """Two-pass Headless Chrome A5 two-column PDF: true column-span: all, ZERO headers/footers,
    exact converged Contents page numbers & clickable GoTo links."""
    import fitz

    pdf_parts_dir = DELIV / "_pdf_a5_chrome_parts"
    resume_pdf = "--resume-pdf" in sys.argv
    if pdf_parts_dir.exists() and not resume_pdf:
        shutil.rmtree(pdf_parts_dir)
    pdf_parts_dir.mkdir(parents=True, exist_ok=True)

    # Create print HTML wrappers inside CONS so relative images/ and fonts/ resolve cleanly
    print_html_dir = CONS / "_print_html"
    if print_html_dir.exists():
        shutil.rmtree(print_html_dir)
    print_html_dir.mkdir(parents=True)

    # Full-bleed cream-matched cover HTML
    cover_html = CONS / "_print_cover.html"
    cover_html.write_text(
        '<!DOCTYPE html><html lang="en-GB"><head><meta charset="utf-8"/>'
        '<style>@page{size:148mm 210mm;margin:0;} html,body{margin:0;padding:0;width:148mm;height:210mm;background:#FBF5E6;overflow:hidden;} '
        'img{width:148mm;height:210mm;object-fit:contain;display:block;}</style>'
        '</head><body><img src="images/cover.png" alt="Cover"/></body></html>',
        encoding="utf-8",
    )

    jobs: list[tuple[int, str, str, str]] = []
    # Use a dedicated temporary profile dir per worker index to avoid Chrome profile lock contention
    tmp_profiles_root = Path(tempfile.mkdtemp(prefix="shlh_chrome_"))

    def make_prof(k: int) -> str:
        d = tmp_profiles_root / f"p{k:03d}"
        d.mkdir(exist_ok=True)
        return str(d)

    jobs.append((0, str(cover_html), str(pdf_parts_dir / "000_cover.pdf"), make_prof(0)))
    for i, item in enumerate(meta["spine"], start=1):
        # Put wrapped HTML right next to CONS root (prefix _p_) so relative css/, images/, fonts/ paths stay valid!
        wrapped = CONS / f"_p_{item['id']}.html"
        _wrap_for_chrome_print(CONS / item["href"], wrapped)
        jobs.append((i, str(wrapped), str(pdf_parts_dir / f"{i:03d}_{item['id']}.pdf"), make_prof(i)))

    # Pass 1: Render all spine documents sequentially with zero macOS Chrome launch contention
    rendered: dict[int, str] = {}
    for job in jobs:
        idx, _, out_pdf, _ = job
        if resume_pdf and Path(out_pdf).exists() and Path(out_pdf).stat().st_size > 1000:
            try:
                with fitz.open(out_pdf) as d:
                    if d.page_count >= 1:
                        rendered[idx] = out_pdf
                        continue
            except Exception:
                pass
        idx, out_pdf = _render_a5_chrome_pdf(job)
        rendered[idx] = out_pdf

    # Two-pass convergence loop until pages.json stops changing (SKILL.md §9)
    prev_pages: dict[str, int] = {}
    href_to_page: dict[str, int] = {}
    contents_pages = 1
    for _pass in range(3):
        href_to_page = {}
        cur_pg = 1
        with fitz.open(rendered[0]) as d:
            cur_pg += d.page_count
        for i, item in enumerate(meta["spine"], start=1):
            href_to_page[item["href"]] = cur_pg
            with fitz.open(rendered[i]) as d:
                cur_pg += d.page_count
        if href_to_page == prev_pages:
            break
        prev_pages = dict(href_to_page)
        # Rebuild Contents XHTML with real page numbers & re-render ONLY Contents PDF
        contents_idx = next(i for i, it in enumerate(meta["spine"], start=1) if it["href"] == "front-00-contents.xhtml")
        (CONS / "front-00-contents.xhtml").write_bytes(build_contents_xhtml(meta["chapters_map"], href_to_page))
        wrapped_c = CONS / "_p_front-00.html"
        _wrap_for_chrome_print(CONS / "front-00-contents.xhtml", wrapped_c)
        _render_a5_chrome_pdf((contents_idx, str(wrapped_c), rendered[contents_idx], make_prof(900 + _pass)))
        with fitz.open(rendered[contents_idx]) as d:
            contents_pages = d.page_count

    # Measure front-matter & references exact page counts for verification
    def _pg_cnt(href: str) -> int:
        idx_map = {item["href"]: i for i, item in enumerate(meta["spine"], start=1)}
        with fitz.open(rendered[idx_map[href]]) as d:
            return d.page_count

    copyright_pages = _pg_cnt("front-00a-copyright.xhtml")
    intro_pages = _pg_cnt("front-00b-intro.xhtml")
    cs_pages = _pg_cnt("front-00c-cheatsheet.xhtml")
    refs_pages = _pg_cnt("refs.xhtml")
    back_pages = _pg_cnt("back-cover.xhtml")

    (DELIV / "pages.json").write_text(json.dumps(href_to_page, indent=2), encoding="utf-8")

    # Merge final A5 PDF + wire clickable internal links on Contents & Cheat Sheet
    final_pdf = DELIV / "Self_Hosted_LLM_Handbook.pdf"
    merged = fitz.open()
    toc_bookmarks: list[list[Any]] = []
    with fitz.open(rendered[0]) as cov_doc:
        merged.insert_pdf(cov_doc)
    toc_bookmarks.append([1, "Cover", 1])

    for i, item in enumerate(meta["spine"], start=1):
        start_pg = merged.page_count + 1
        with fitz.open(rendered[i]) as part_doc:
            merged.insert_pdf(part_doc)
        lvl = 1 if item["kind"] in ("front", "chapter", "refs", "backcover") else 2
        toc_bookmarks.append([lvl, item["title"], start_pg])

    # Wire clickable PDF GoTo links on Contents (page 2) and Cheat Sheet (pages 5-6)
    if merged.page_count > 6:
        contents_pg = merged[href_to_page["front-00-contents.xhtml"] - 1]
        for cnum in range(1, 26):
            href = f"ch{cnum:02d}.xhtml"
            target_pg = href_to_page[href] - 1
            for r in contents_pg.search_for(f"{cnum}. "):
                if 75 < r.y0 < 360:
                    contents_pg.insert_link({
                        "kind": fitz.LINK_GOTO,
                        "from": fitz.Rect(r.x0, r.y0 - 1, r.x0 + 182, r.y1 + 1),
                        "page": target_pg,
                        "to": fitz.Point(0, 0),
                    })
                    break
        for lbl, href in [
            ("Consolidated Interview Q&A Bank", "qa-ch01.xhtml"),
            ("Appendices A–I:", "app-a.xhtml"),
            ("References & Primary Sources", "refs.xhtml"),
        ]:
            rects = contents_pg.search_for(lbl)
            if rects:
                r = rects[0]
                contents_pg.insert_link({
                    "kind": fitz.LINK_GOTO,
                    "from": fitz.Rect(r.x0, r.y0 - 1, r.x0 + 182, r.y1 + 1),
                    "page": href_to_page[href] - 1,
                    "to": fitz.Point(0, 0),
                })
        cs_start = href_to_page["front-00c-cheatsheet.xhtml"] - 1
        for pg_idx in (cs_start, cs_start + 1):
            if pg_idx < merged.page_count:
                pg = merged[pg_idx]
                for cnum in range(1, 26):
                    for r in pg.search_for(f"{cnum:02d}"):
                        if r.y0 > 55:
                            pg.insert_link({
                                "kind": fitz.LINK_GOTO,
                                "from": fitz.Rect(r.x0, r.y0 - 1, r.x0 + 175, r.y1 + 2),
                                "page": href_to_page[f"ch{cnum:02d}.xhtml"] - 1,
                                "to": fitz.Point(0, 0),
                            })
                            break

    merged.set_toc(toc_bookmarks)
    merged.set_metadata({
        "title": "The Self-Hosted LLM Handbook",
        "author": "Rajesh Ranjan Mahapatra",
        "subject": "From First Principles to Production-Scale Model Infrastructure",
    })
    merged.save(str(final_pdf), garbage=4, deflate=True)
    total_pages = merged.page_count

    # Render PNG visual inspection contact sheet across every single box type & section (SKILL.md §10)
    sample_dir = DELIV / "visual_check_pages"
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True)

    # Locate actual pages containing each box type inside Chapter 1 & Chapter 21
    ch1_start = href_to_page["ch01.xhtml"]
    ch1_end = href_to_page["ch02.xhtml"] - 1
    box_pages: dict[str, int] = {}
    for pno in range(ch1_start, min(ch1_end + 1, ch1_start + 25)):
        txt = merged[pno - 1].get_text()
        if "lab" not in box_pages and "LAB 1.1" in txt.upper():
            box_pages["ch01_lab"] = pno
        if "tx" not in box_pages and "PAUSE AND PREDICT" in txt.upper():
            box_pages["ch01_tx"] = pno
        if "take" not in box_pages and "FOR THE DECISION-MAKER" in txt.upper():
            box_pages["ch01_take"] = pno
        if "model" not in box_pages and "WHERE EXPERTS DISAGREE" in txt.upper():
            box_pages["ch01_model"] = pno
        if "check" not in box_pages and "KEY IDEAS" in txt.upper():
            box_pages["ch01_check"] = pno

    inspect_targets = {
        "01_cover": 1,
        "01b_copyright_author": href_to_page["front-00a-copyright.xhtml"],
        "02_contents": href_to_page["front-00-contents.xhtml"],
        "03_intro_p1": href_to_page["front-00b-intro.xhtml"],
        "04_intro_p2": href_to_page["front-00b-intro.xhtml"] + 1,
        "05_cheatsheet_p1": href_to_page["front-00c-cheatsheet.xhtml"],
        "06_cheatsheet_p2": href_to_page["front-00c-cheatsheet.xhtml"] + 1,
        "07_ch01_opener": ch1_start,
        "08_ch01_lab": box_pages.get("ch01_lab", ch1_start + 3),
        "09_ch01_decision_disagree": box_pages.get("ch01_take", box_pages.get("ch01_model", ch1_start + 6)),
        "10_ch01_keyideas": box_pages.get("ch01_check", ch1_start + 7),
        "11_ch21_fig_problem": min(total_pages, href_to_page["ch21.xhtml"] + 4),
        "12_refs_p1": href_to_page["refs.xhtml"],
        "13_back_cover": total_pages,
    }
    sample_files = {}
    for label, pg in inspect_targets.items():
        if 1 <= pg <= total_pages:
            pix = merged[pg - 1].get_pixmap(dpi=160)
            sp = sample_dir / f"{label}_p{pg:04d}.png"
            pix.save(str(sp))
            sample_files[label] = str(sp)
    merged.close()

    # Clean up temporary print wrappers and Chrome profile dirs
    for tmpf in CONS.glob("_p_*.html"):
        tmpf.unlink()
    if cover_html.exists():
        cover_html.unlink()
    if print_html_dir.exists():
        shutil.rmtree(print_html_dir)
    shutil.rmtree(pdf_parts_dir, ignore_errors=True)
    shutil.rmtree(tmp_profiles_root, ignore_errors=True)

    return {
        "pdf_path": str(final_pdf),
        "pdf_bytes": final_pdf.stat().st_size,
        "pdf_sha256": hashlib.sha256(final_pdf.read_bytes()).hexdigest(),
        "pdf_pages": total_pages,
        "page_budgets": {
            "copyright_author": copyright_pages,
            "contents": contents_pages,
            "intro": intro_pages,
            "cheatsheet": cs_pages,
            "refs": refs_pages,
            "back_cover": back_pages,
        },
        "bookmarks": len(toc_bookmarks),
        "sample_pages": sample_files,
    }


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    meta = assemble_consolidated()
    summary: dict[str, Any] = {
        "consolidated_chapters": 25,
        "total_spine_docs": len(meta["spine"]),
        "total_figures": meta["total_figures"],
        "total_qa_items": meta["total_qa"],
        "bold_stats": meta["bold_stats"],
    }
    if mode in ("all", "pdf"):
        pdf_info = build_a5_two_col_pdf(meta)
        summary.update(pdf_info)
    if mode in ("all", "epub", "html"):
        epub_path = build_epub(meta)
        summary["epub_path"] = str(epub_path)
        summary["epub_bytes"] = epub_path.stat().st_size
        summary["epub_sha256"] = hashlib.sha256(epub_path.read_bytes()).hexdigest()
        single_html = build_single_file_html(meta)
        summary["single_html_path"] = str(single_html)
        summary["single_html_bytes"] = single_html.stat().st_size
        summary["single_html_sha256"] = hashlib.sha256(single_html.read_bytes()).hexdigest()
        html_dir = build_html_edition_dir(meta)
        summary["html_dir"] = str(html_dir)
    (DELIV / "visual_edition_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
