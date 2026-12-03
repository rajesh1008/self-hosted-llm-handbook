#!/usr/bin/env python3
"""Build The Self-Hosted LLM Handbook (FULL UNABRIDGED 25-Chapter / 112-Unit Edition)
formatted in the royal-navy / gold / sage / dark-lab visual design system:

Outputs in workspace/06-deliverables/:
1. Self_Hosted_LLM_Handbook.epub  — Kindle/Apple-Books-ready EPUB 3 (zero whitespace bloat,
   EPUBCheck 3.3 clean, single-column reflowable, no edition markers, liberal bolding,
   chapter-wise GitHub links).
2. Self_Hosted_LLM_Handbook.pdf   — A5 (148 x 210 mm) two-column full-colour print PDF
   (zero running headers/footers, two-pass exact clickable 1-page Contents + About the Author,
   2-page Introduction, 2-page 25-Chapter Cheat Sheet, full unabridged 25 chapters + 1,540 Q&As
   + Appendices A-I + clean cream Back Cover).
3. Self_Hosted_LLM_Handbook_HTML/ — Complete standalone HTML edition with an interactive
   "One column / Two columns" screen-reading toggle and searchable sidebar.

Zero summarisation: every single unit (U001-U112), figure (375/375), Q&A (1,540), and appendix
is preserved losslessly.
"""
from __future__ import annotations

import concurrent.futures
import csv
import datetime as dt
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

from lxml import etree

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

# 25-chapter Cheat Sheet ("The Book on Two Pages") — crisp plain Ideas + bold capitalised Rules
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
    24: ["Profile workload token distributions and compute honest fully-loaded cost per million tokens.", "Evaluate buy, rent, colocate, sovereign cloud and commercial API options rigorously.", "Allocate shared GPU cluster costs fairly by GPU-seconds and reserved share rather than tokens.", "Optimise reserved/on-demand/spot portfolios and report J/tok, PUE and Scope 2/3 carbon honestly."],
    25: ["Assemble complete offline developer workstations and small-team desk-side AI servers.", "Launch production cloud and Kubernetes multi-tenant AI endpoints with CFO-grade proof.", "Operate specialised fleets and air-gapped sovereign estates meeting EU and national regulations.", "Run Day-2 outages, upgrades, audits, year-end P&L reviews and quarterly architecture refreshes."],
}

# Clean high-signal domain terms for tasteful liberal bolding (longest first, case-sensitive or smart boundary)
BOLD_TERMS = [
    # Core LLM & serving architecture
    "Multi-Head Latent Attention", "Grouped-Query Attention", "FlashAttention", "PagedAttention",
    "continuous batching", "chunked prefill", "automatic prefix caching", "prefix caching",
    "RadixAttention", "speculative decoding", "disaggregated serving", "prefill/decode disaggregation",
    "KV cache", "KV-cache", "memory bandwidth", "memory-bandwidth-bound", "compute-bound",
    "arithmetic intensity", "ridge point", "roofline model", "Tensor Cores", "unified memory",
    "wired memory", "tensor parallelism", "pipeline parallelism", "expert parallelism",
    "context parallelism", "data parallelism", "Mixture-of-Experts", "all-reduce", "all-to-all",
    "NVLink", "InfiniBand", "RoCEv2", "NIXL", "CUDA graphs", "CUDA graph",
    # Formats & compression
    "post-training quantisation", "KV-cache quantisation", "Quantisation Risk Card",
    "MXFP4", "FP8", "INT4", "INT8", "BF16", "FP16", "AWQ", "GPTQ", "GGUF", "safetensors",
    # Specialisation & RAG & Agents
    "specialisation ladder", "supervised fine-tuning", "preference optimisation", "QLoRA", "LoRA",
    "DPO", "RLVR", "GRPO", "distillation", "hybrid retrieval", "cross-encoder reranker",
    "reciprocal rank fusion", "BM25", "Model Context Protocol", "confused deputy",
    "privilege separation", "structured outputs", "grammar-constrained decoding",
    # Economics, routing & FinOps
    "token bill", "hidden volume", "reasoning tokens", "cost per correct answer",
    "break-even utilisation", "self-host decision ledger", "sovereignty control map",
    "selection funnel", "model size ladder", "capacity envelope", "memory budget equation",
    "confidence-gated cascade", "fail-closed egress", "egress gate", "egress policy",
    "goodput", "TTFT", "TPOT", "ITL", "newsvendor", "chargeback", "showback",
    "Scope 2", "Scope 3", "PUE", "WUE", "Joules per token",
    # Kubernetes, IaC, Security, SRE & Governance
    "Gateway API Inference Extension", "Endpoint Picker", "LeaderWorkerSet", "GPU Operator",
    "Dynamic Resource Allocation", "Multi-Instance GPU", "KEDA", "hysteresis",
    "AI Gateway", "OpenTofu", "Terraform", "immutable infrastructure", "mTLS", "SPIFFE", "SPIRE",
    "timing side channel", "prefix-cache side channel", "noisy neighbour", "noisy-neighbour",
    "Confidential Computing", "Trusted Execution Environment", "remote attestation",
    "Intel TDX", "AMD SEV-SNP", "AI-BOM", "SBOM", "Sigstore Cosign", "Cosign",
    "prompt injection", "indirect prompt injection", "red-teaming", "air-gapped", "zero-egress",
    "OpenTelemetry GenAI", "DCGM", "error budget", "multi-burn-rate", "mSPRT",
    "shadow traffic", "canary rollout", "automatic rollback", "RPO", "RTO", "chaos engineering",
    "blameless postmortem", "golden set", "replayable request record", "Model Card",
    "EU AI Act", "Digital Omnibus", "GDPR", "DPDP", "Decision Framework", "Reference Architecture",
    # Runtimes & cases & foundational terms
    "vLLM", "SGLang", "TensorRT-LLM", "llama.cpp", "Ollama", "MLX", "llm-d", "NVIDIA Dynamo",
    "KServe", "Ray Serve", "Saffron Ledger", "Nilgiri Labs", "Aldermoor",
    "NVIDIA H100", "NVIDIA H200", "NVIDIA B200", "NVIDIA GB200", "AMD MI300X", "Apple Silicon",
    "key-value cache", "forward pass", "decode step", "batch size", "context window",
    "memory footprint", "throughput", "latency", "quantisation", "fine-tuning",
    "tokeniser", "tokenisation", "structured output", "JSON schema", "chat template",
    "prompt cache", "prefix cache", "multi-tenancy", "audit trail", "data residency",
    "sovereignty", "residency", "guardrail", "sandbox", "encryption", "observability",
    "runbook", "rollback", "canary", "autoscaling", "utilisation", "break-even", "payback",
    "total cost of ownership", "TCO", "NPV", "IRR", "SLI", "SLO", "VRAM", "HBM", "SRAM",
    "prefill", "decode", "attention", "weights", "embeddings", "reranker", "Kubernetes",
    "commercial API", "open-weight", "open-source", "self-hosting", "self-hosted",
]
# Compile single fast regex sorted longest-first
BOLD_REGEX = re.compile(
    r"(?<![A-Za-z0-9_/-])(" + "|".join(re.escape(t) for t in sorted(set(BOLD_TERMS), key=len, reverse=True)) + r")(?![A-Za-z0-9_/-])"
)
# Secondary pattern for crisp quantitative metrics / decision rules when no domain term hits
QUANT_REGEX = re.compile(
    r"(?<![A-Za-z0-9_/-])("
    r"USD\s[\d,]+(?:\.\d+)?(?:/\w+)?|"
    r"INR\s[\d,]+(?:\.\d+)?|"
    r"\d+(?:\.\d+)?\s*(?:%|GiB|GB/s|TB/s|TB per second|GB|MB|TFLOPS|TOPS|ms|milliseconds|tok/s|tokens per second|J/tok|kW|MW|billion|million|x\b)|"
    r"p9[59]\s+(?:TTFT|TPOT|latency|ITL)|"
    r"Tier\s+T[0-5]|"
    r"Lab\s+[A-R](?:\.\d+)?"
    r")(?![A-Za-z0-9_/-])"
)
# Definitional opener pattern ("A/An/The <short noun phrase> is/means/defines/controls")
DEF_REGEX = re.compile(
    r"^((?:A|An|The)\s+[A-Za-z0-9][A-Za-z0-9\s-]{3,38}?)(?=\s+(?:is|are|means|measures|defines|determines|controls|governs|represents|sets|caps)\b)"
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

# AI-tell vocabulary replacements (case-aware, deterministic rotation for natural cadence)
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

LABEL_PERIOD_RE = re.compile(r"^(Problem|Picture it|Solution|Check|Setup|Question|Answer|Rule)\.$")


def _match_case(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl.upper()
    if orig and orig[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def remap_legacy_references(s: str) -> str:
    """Remap legacy 112-unit Chapter/Section/Figure/Table/Problem/Lab numbers (>25) to consolidated 25-chapter numbers."""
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

    # 2. Single legacy Chapter 26..112
    def repl_ch_single(m: re.Match) -> str:
        u = int(m.group(1))
        if u <= 25:
            return m.group(0)
        c, sec = UNIT_TO_CH_SEC.get(u, (u, 1))
        return f"Chapter {c}"

    s = re.sub(r"\bChapter\s+(2[6-9]|[3-9]\d|10\d|11[0-2])\b", repl_ch_single, s)

    # 3. Legacy Figure 26.x .. 112.x -> exact consolidated Figure C.M
    def repl_fig(m: re.Match) -> str:
        lbl, u, fidx = m.group(1), int(m.group(2)), int(m.group(3))
        if u <= 25:
            return m.group(0)
        mapped = UNIT_FIG_TO_CH_FIG.get((u, fidx))
        if mapped:
            return f"{lbl} {mapped[0]}.{mapped[1]}"
        c, sec = UNIT_TO_CH_SEC.get(u, (u, 1))
        return f"{lbl} {c}.{fidx}"

    s = re.sub(r"\b(Figure|FIGURE)\s+(2[6-9]|[3-9]\d|10\d|11[0-2])\.(\d+)\b", repl_fig, s)

    # 4. Legacy Section / § 26.x .. 112.x -> Section C.k
    def repl_sec(m: re.Match) -> str:
        prefix, u = m.group(1), int(m.group(2))
        c, sec = UNIT_TO_CH_SEC.get(u, (u, 1))
        return f"{prefix}{c}.{sec}"

    s = re.sub(r"\b(Section\s+|§\s*)(2[6-9]|[3-9]\d|10\d|11[0-2])\.\d+\b", repl_sec, s)

    # 5. Legacy Table / Worked problem / Lab 26.x .. 112.x -> C.k.x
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
    # 1. Paired parenthetical em-dashes: "X — parenthetical — Y" -> "X (parenthetical) Y"
    s = re.sub(r"\s*—\s*([^—\n]{3,95}?)\s*—\s*", r" (\1) ", s)
    # 2. Em-dash before coordinating/subordinating conjunction -> natural comma
    s = re.sub(
        r"\s*—\s*(and|but|yet|or|so|whereas|while|because|although|though|which|who|where|when|not|even|still|only|rather|instead|meaning|making|leaving|giving|turning|proving)\b",
        r", \1",
        s,
        flags=re.I,
    )
    # 3. Remaining em-dashes: use semicolon if colon already precedes in the same sentence, else colon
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
    # Fix any rare residual double punctuation
    s = re.sub(r":\s*:", ":", s)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    return s


def scrub_ai_tells(s: str) -> str:
    """Thin out AI-tell vocabulary with deterministic, natural, context-clean replacements."""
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

BASE_TOKENS_CSS = """/* Visual Style System — Royal Navy, Gold, Sage, Dark Labs */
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
  --sans: 'IBM Plex Sans Condensed', 'IBM Plex Sans', 'Helvetica Neue', Arial, sans-serif;
  --head: 'Space Grotesk', 'Helvetica Neue', Arial, sans-serif;
  --mono: 'IBM Plex Mono', Menlo, Consolas, monospace;
}
"""

EPUB_CSS = BASE_TOKENS_CSS + """
/* EPUB 3 Reflowable Stylesheet — Zero Whitespace Bloat */
html { font-size: 100%; -webkit-text-size-adjust: 100%; }
body {
  font-family: var(--body);
  line-height: 1.5;
  color: var(--ink);
  background: #ffffff;
  margin: 0;
  padding: 0;
  text-align: justify;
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
  font-size: 1.55rem;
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
nav.chapter-map {
  background: var(--paper);
  border: 1px solid var(--soft2);
  padding: 0.55rem 0.8rem;
  margin: 0 0 0.7rem 0;
  font-family: var(--sans);
  font-size: 0.86rem;
  text-align: left;
}
nav.chapter-map ol { margin: 0.25rem 0 0 1.2rem; padding: 0; }
nav.chapter-map li { margin-bottom: 0.16rem; }
h1 { font-size: 1.55rem; margin: 0.2rem 0 0.55rem 0; }
h2 { font-size: 1.24rem; margin: 1.15rem 0 0.4rem 0; border-bottom: 1.5px solid var(--soft2); padding-bottom: 0.18rem; }
h3 { font-size: 1.05rem; margin: 0.85rem 0 0.3rem 0; color: var(--navy2); }
h4 { font-size: 0.96rem; margin: 0.65rem 0 0.25rem 0; color: var(--em); }
p { margin: 0 0 0.58rem 0; }
ul, ol { margin: 0.2rem 0 0.6rem 1.2rem; padding: 0; }
li { margin-bottom: 0.22rem; }
.chapter-deck { font-style: italic; color: var(--muted); font-size: 0.96rem; margin-bottom: 0.65rem; }
.unit-block { margin-top: 1rem; }
.unit-badge {
  font-family: var(--sans);
  font-size: 0.76rem;
  color: var(--muted);
  background: var(--paper);
  border-left: 3px solid var(--gold);
  padding: 0.2rem 0.5rem;
  margin: 0 0 0.3rem 0;
  text-align: left;
}
/* Callouts — NO break-inside:avoid in EPUB to eliminate blank whitespace pages! */
.problem, .harbor {
  background: #F3F6F2;
  border: 1px solid #D3DDD1;
  border-left: 4px solid var(--sage);
  padding: 0.65rem 0.8rem;
  margin: 0.75rem 0;
  font-family: var(--sans);
  font-size: 0.9rem;
  text-align: justify;
}
.lab {
  background: var(--labbg);
  color: var(--labink);
  border-top: 3px solid var(--gold);
  padding: 0.7rem 0.85rem;
  margin: 0.8rem 0;
  font-family: var(--sans);
  font-size: 0.9rem;
  text-align: justify;
}
.lab h2, .lab h3, .lab h4, .lab strong { color: #ffffff; }
.lab .label { color: var(--gold); }
.lab a { color: var(--tint); }
.lab code { background: #162E55; color: var(--tint); padding: 0.05rem 0.25rem; border-radius: 2px; }
.lab pre { background: #071326; color: #E9ECF1; border: 1px solid #23406E; }
.lab table { background: #0E2344; color: var(--labink); }
.lab th { background: #163360; color: var(--gold); border-color: #2A4B7C; }
.lab td { border-color: #23406E; }
.formula, .check {
  background: #FFF8E6;
  border: 1px solid #EBD7A0;
  border-left: 4px solid var(--gold);
  padding: 0.55rem 0.75rem;
  margin: 0.65rem 0;
  font-family: var(--mono);
  font-size: 0.85rem;
  text-align: left;
}
.tx {
  background: #ffffff;
  border: 1px dashed var(--em);
  border-top: 3px solid var(--em);
  padding: 0.6rem 0.75rem;
  margin: 0.7rem 0;
  font-family: var(--sans);
  font-size: 0.9rem;
}
.take {
  background: var(--gold);
  color: var(--ink);
  padding: 0.6rem 0.8rem;
  margin: 0.7rem 0;
  font-family: var(--sans);
  font-size: 0.9rem;
}
.label {
  font-family: var(--head);
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--navy);
  margin-bottom: 0.3rem;
  text-align: left;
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
  margin: 0.6rem 0;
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
  line-height: 1.35;
}
th, td { border: 1px solid var(--line); padding: 0.35rem 0.45rem; text-align: left; vertical-align: top; }
th { background: var(--soft); color: var(--navy); font-weight: 700; }
/* Five rotating light figure frames */
figure {
  margin: 0.75rem 0;
  padding: 0.5rem 0.6rem;
  text-align: center;
}
figure.fig-card { background: #ffffff; border: 1px solid var(--line); border-top: 3px solid var(--gold); }
figure.fig-paper { background: var(--cream); border: 1px solid #E5D9B8; }
figure.fig-ink { background: #EEF3FB; border-left: 4px solid var(--navy); }
figure.fig-rule { background: #ffffff; border-top: 3px solid var(--navy); border-bottom: 1px solid var(--line); }
figure.fig-grid { background: #F4F7FC; border: 1px solid #C8D6EE; }
figure img {
  max-width: 100%;
  max-height: 52vh;
  width: auto;
  height: auto;
  display: block;
  margin: 0 auto 0.4rem auto;
  background: #ffffff;
}
figcaption {
  font-family: var(--sans);
  font-size: 0.82rem;
  color: var(--muted);
  text-align: left;
  line-height: 1.38;
}
.fig-kicker {
  font-family: var(--head);
  font-size: 0.74rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--navy);
  display: block;
  margin-bottom: 0.15rem;
}
section.notes {
  border-top: 1.5px solid var(--line);
  margin-top: 1rem;
  padding-top: 0.55rem;
  font-family: var(--sans);
  font-size: 0.8rem;
  color: var(--muted);
}
.qa { border-top: 1px solid var(--soft2); padding-top: 0.65rem; margin-top: 0.75rem; }
.qa p.q { font-family: var(--head); font-weight: 700; color: var(--navy); margin-bottom: 0.25rem; text-align: left; }
.qa p.meta { font-family: var(--sans); font-size: 0.78rem; color: var(--em); margin-bottom: 0.4rem; text-align: left; }
.qa p.weak { background: #FFF5F5; border-left: 3px solid var(--red); padding: 0.4rem 0.6rem; font-family: var(--sans); font-size: 0.86rem; color: #5C1914; }
/* Special Front Matter Tiles */
table.contents-tbl { border: none; margin: 0; }
table.contents-tbl td.contents-col { border: none; padding: 0 0.5rem 0 0; vertical-align: top; }
.toc-part-hdr { font-family: var(--head); font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; color: var(--gold); background: var(--navy); padding: 0.2rem 0.45rem; margin: 0.55rem 0 0.2rem 0; text-align: left; }
.toc-row { display: flex; justify-content: space-between; font-family: var(--sans); font-size: 0.84rem; padding: 0.12rem 0; border-bottom: 1px dotted var(--soft2); text-align: left; }
.toc-row a { text-decoration: none; color: var(--ink); }
.toc-pg { font-weight: 700; color: var(--navy); margin-left: 0.5rem; }
.author-tile { background: var(--paper); border: 1px solid var(--soft2); border-left: 4px solid var(--navy); padding: 0.65rem 0.8rem; margin-top: 0.8rem; font-family: var(--sans); font-size: 0.82rem; }
.contact-grid { display: table; width: 100%; margin-top: 0.4rem; font-size: 0.78rem; }
.contact-cell { display: table-cell; width: 33.3%; padding-right: 0.4rem; vertical-align: top; }
.cs-tile { background: var(--paper); border: 1px solid var(--soft2); border-left: 3px solid var(--navy); padding: 0.45rem 0.55rem; margin-bottom: 0.45rem; font-family: var(--sans); font-size: 0.82rem; }
.cs-badge { display: inline-block; background: var(--navy); color: var(--gold); font-family: var(--head); font-weight: 700; font-size: 0.74rem; padding: 0.05rem 0.35rem; margin-right: 0.35rem; }
.back-cover { background: var(--cream); text-align: center; padding: 3rem 1rem; font-family: var(--sans); font-size: 0.85rem; color: var(--muted); }
"""

PRINT_A5_CSS = """/* A5 Two-Column Full-Colour Print Stylesheet — ZERO Running Headers & Footers */
@page {
  size: 148mm 210mm;
  margin: 10mm 8.5mm 10mm 8.5mm;
  @top-left { content: none; }
  @top-center { content: none; }
  @top-right { content: none; }
  @bottom-left { content: none; }
  @bottom-center { content: none; }
  @bottom-right { content: none; }
}
@page cover {
  size: 148mm 210mm;
  margin: 0;
  @top-left { content: none; }
  @top-right { content: none; }
  @bottom-left { content: none; }
  @bottom-right { content: none; }
}
@page backcover {
  size: 148mm 210mm;
  margin: 0;
  background: #FBF5E6;
}
html { font-size: 6.35pt !important; }
body {
  font-family: var(--body) !important;
  font-size: 6.35pt !important;
  line-height: 1.32 !important;
  color: var(--ink);
  text-align: justify;
  text-align-last: left;
  hyphens: auto;
  margin: 0 !important;
  padding: 0 !important;
}
/* Two-column chapters & Q&A */
.two-col-body {
  column-count: 2;
  column-gap: 4.6mm;
  column-fill: auto;
}
.opener, .repo-bar, .outcomes-box, nav.chapter-map, .lab, figure, .full-span {
  column-span: all;
}
.opener {
  background: var(--navy);
  color: #ffffff;
  padding: 3.6mm 4.6mm 3.2mm 4.6mm !important;
  border-bottom: 1.2mm solid var(--gold);
  margin: 0 0 2.2mm 0 !important;
}
.opener .kicker {
  font-family: var(--sans);
  font-size: 5.4pt !important;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--gold);
  margin: 0 0 0.8mm 0 !important;
}
.opener h1 {
  font-family: var(--head);
  font-size: 13.5pt !important;
  line-height: 1.15 !important;
  color: #ffffff;
  margin: 0 !important;
  border: none;
  padding: 0 !important;
}
.repo-bar {
  font-family: var(--sans);
  font-size: 5.6pt !important;
  background: var(--paper);
  border-left: 1.2mm solid var(--em);
  padding: 1.2mm 2.4mm !important;
  margin: 0 0 2mm 0 !important;
}
nav.chapter-map {
  background: var(--paper);
  border: 0.25mm solid var(--soft2);
  padding: 1.8mm 2.6mm !important;
  margin: 0 0 2.2mm 0 !important;
  font-family: var(--sans);
  font-size: 5.7pt !important;
  line-height: 1.25 !important;
}
nav.chapter-map ol { column-count: 2; column-gap: 3.8mm; margin: 0.8mm 0 0 3.2mm !important; padding: 0; }
nav.chapter-map li { margin-bottom: 0.45mm !important; }
.outcomes-box {
  background: #ffffff;
  border: 0.25mm solid var(--line);
  border-left: 1.4mm solid var(--gold);
  padding: 1.8mm 2.6mm !important;
  margin: 0 0 2.6mm 0 !important;
  font-family: var(--sans);
  font-size: 5.8pt !important;
  line-height: 1.25 !important;
}
.outcomes-box .box-label { font-size: 5.7pt !important; margin-bottom: 0.8mm !important; }
.outcomes-box ul { column-count: 2; column-gap: 3.8mm; margin: 0.4mm 0 0 3.2mm !important; padding: 0; }
.outcomes-box li { margin-bottom: 0.6mm !important; }
.chapter-deck { font-size: 6.4pt !important; line-height: 1.32 !important; margin: 0 0 1.8mm 0 !important; }
h1 { font-size: 12pt !important; margin: 0 0 2mm 0 !important; }
h2 { font-size: 8.4pt !important; margin: 3.2mm 0 1.2mm 0 !important; padding-bottom: 0.5mm !important; border-bottom: 0.35mm solid var(--soft2); break-after: avoid; }
h3 { font-size: 7.2pt !important; margin: 2.4mm 0 0.9mm 0 !important; break-after: avoid; }
h4 { font-size: 6.6pt !important; margin: 1.8mm 0 0.7mm 0 !important; break-after: avoid; }
p { margin: 0 0 1.6mm 0 !important; }
ul, ol { margin: 0.5mm 0 1.6mm 3.2mm !important; padding: 0; }
li { margin-bottom: 0.6mm !important; }
.unit-block { margin-top: 2.2mm !important; }
.unit-badge { font-size: 5.3pt !important; padding: 0.7mm 1.6mm !important; margin-bottom: 1mm !important; }
.label { font-size: 5.6pt !important; margin-bottom: 0.8mm !important; }
.problem, .harbor {
  background: #F3F6F2;
  border: 0.2mm solid #D3DDD1;
  border-left: 1.5mm solid var(--sage);
  padding: 1.8mm 2.3mm !important;
  margin: 2mm 0 !important;
  font-family: var(--sans) !important;
  font-size: 6.0pt !important;
  line-height: 1.28 !important;
  text-align: justify;
  text-align-last: left;
  break-inside: auto;
}
.lab {
  background: var(--labbg);
  color: var(--labink);
  border-top: 1.3mm solid var(--gold);
  padding: 2.2mm 2.8mm !important;
  margin: 2.4mm 0 !important;
  font-family: var(--sans) !important;
  font-size: 6.0pt !important;
  line-height: 1.28 !important;
  text-align: justify;
  text-align-last: left;
  column-span: all;
}
.formula, .check {
  background: #FFF8E6;
  border: 0.2mm solid #EBD7A0;
  border-left: 1.3mm solid var(--gold);
  padding: 1.6mm 2.2mm !important;
  margin: 1.8mm 0 !important;
  font-family: var(--mono) !important;
  font-size: 5.5pt !important;
  line-height: 1.26 !important;
}
pre {
  background: var(--dark);
  color: #E9ECF1;
  padding: 1.6mm 2mm !important;
  font-family: var(--mono) !important;
  font-size: 5.2pt !important;
  line-height: 1.26 !important;
  margin: 1.6mm 0 !important;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
code { font-family: var(--mono) !important; font-size: 5.4pt !important; padding: 0.1mm 0.5mm !important; }
table { width: 100%; border-collapse: collapse; margin: 1.8mm 0 !important; font-family: var(--sans) !important; font-size: 5.3pt !important; line-height: 1.22 !important; }
th, td { border: 0.2mm solid var(--line); padding: 0.9mm 1.1mm !important; }
thead { display: table-header-group; }
figure {
  column-span: all;
  margin: 2.4mm 0 !important;
  padding: 1.8mm 2.2mm !important;
  break-inside: avoid;
}
figure img { max-width: 100%; max-height: 76mm !important; width: auto; height: auto; margin: 0 auto 1mm auto !important; }
figcaption { font-family: var(--sans) !important; font-size: 5.5pt !important; line-height: 1.24 !important; }
.fig-kicker { font-size: 5.3pt !important; }
section.notes { margin-top: 2.6mm !important; padding-top: 1.2mm !important; font-family: var(--sans) !important; font-size: 5.0pt !important; line-height: 1.24 !important; }
.qa { margin-top: 1.8mm !important; padding-top: 1.4mm !important; }
.qa p.q { font-size: 6.4pt !important; margin-bottom: 0.7mm !important; }
.qa p.meta { font-size: 5.3pt !important; margin-bottom: 0.9mm !important; }
.qa p.weak { font-size: 5.7pt !important; padding: 1.1mm 1.6mm !important; line-height: 1.26 !important; }

/* Exact 1-page Contents + About Author (borderless 2-col table so it NEVER spills!) */
.contents-page { column-count: 1; }
table.contents-tbl { width: 100%; border-collapse: collapse; margin: 0 !important; border: none !important; }
table.contents-tbl td.contents-col { width: 50%; vertical-align: top; border: none !important; padding: 0 2mm 0 0 !important; }
table.contents-tbl td.contents-col:last-child { padding: 0 0 0 2mm !important; }
.toc-part-hdr { font-size: 5.1pt !important; padding: 0.5mm 1.4mm !important; margin: 1.3mm 0 0.45mm 0 !important; }
.toc-row { display: flex; justify-content: space-between; font-size: 5.15pt !important; padding: 0.3mm 0 !important; line-height: 1.15 !important; }
.toc-pg { font-size: 5.15pt !important; }
.author-tile { font-size: 5.2pt !important; line-height: 1.22 !important; padding: 1.6mm 2.2mm !important; margin-top: 2mm !important; }
.author-tile p { margin: 0 0 0.7mm 0 !important; }
.contact-grid { font-size: 4.9pt !important; margin-top: 0.8mm !important; }

/* Exact 2-page Cheat Sheet (12 tiles p1, 13 tiles p2) */
.cs-page { break-after: page; }
.cs-page .opener { padding: 2.2mm 3.5mm 2mm 3.5mm !important; margin-bottom: 1.6mm !important; }
.cs-page .opener h1 { font-size: 10.5pt !important; }
.cs-grid { column-count: 2; column-gap: 2.6mm; }
.cs-tile { break-inside: avoid; padding: 1.1mm 1.5mm !important; margin-bottom: 1.2mm !important; font-size: 5.05pt !important; line-height: 1.17 !important; }
.cs-tile p { margin: 0 0 0.45mm 0 !important; }
.cs-badge { font-size: 4.9pt !important; padding: 0.15mm 0.9mm !important; }

/* Exact 2-page Introduction */
.intro-page { height: 188mm; overflow: hidden; break-after: page; }
.intro-page .opener { padding: 2.8mm 4mm 2.4mm 4mm !important; margin-bottom: 1.8mm !important; }
.intro-page .opener h1 { font-size: 12pt !important; }
.intro-page figure { margin: 1.2mm 0 1.8mm 0 !important; padding: 1.2mm 1.6mm !important; }
.intro-page figure img { max-height: 46mm !important; }
.intro-grid { column-count: 2; column-gap: 3.5mm; }
.intro-tile { background: var(--paper); border: 0.2mm solid var(--soft2); border-left: 1.3mm solid var(--navy); padding: 1.6mm 2.1mm !important; margin-bottom: 1.8mm !important; font-family: var(--sans) !important; font-size: 5.5pt !important; line-height: 1.24 !important; break-inside: avoid; }
.intro-tile h3 { font-size: 6.4pt !important; margin: 0 0 0.7mm 0 !important; }
.intro-footnote { font-family: var(--sans) !important; font-size: 4.9pt !important; color: var(--muted); border-top: 0.25mm solid var(--line); padding-top: 0.8mm !important; margin-top: 1.2mm !important; }

/* Clean 1-page Cream Back Cover */
.back-cover-page { page: backcover; height: 208mm !important; width: 148mm !important; padding: 0 !important; margin: 0 !important; position: relative; background: #FBF5E6; overflow: hidden; }
.back-cover-copy { position: absolute; bottom: 11mm; left: 0; right: 0; text-align: center !important; font-family: var(--sans) !important; font-size: 6.5pt !important; color: var(--muted); margin: 0 !important; }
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


def bold_text_fragment(text: str, max_bolds: int) -> list[tuple[bool, str]]:
    """Split plain text into [(is_bold, chunk)] applying up to max_bolds tasteful spans."""
    if not text or max_bolds <= 0:
        return [(False, text)]
    spans: list[tuple[int, int]] = []
    # 1. Try domain glossary terms first
    for m in BOLD_REGEX.finditer(text):
        s, e = m.span()
        if any(not (e <= ps or s >= pe) for ps, pe in spans):
            continue
        spans.append((s, e))
        if len(spans) >= max_bolds:
            break
    # 2. If still room, try quantitative metric/rule patterns
    if len(spans) < max_bolds:
        for m in QUANT_REGEX.finditer(text):
            s, e = m.span()
            if any(not (e <= ps or s >= pe) for ps, pe in spans):
                continue
            spans.append((s, e))
            if len(spans) >= max_bolds:
                break
    # 3. If still 0 spans and starts with crisp definitional phrase, bold the subject
    if not spans:
        dm = DEF_REGEX.match(text)
        if dm:
            spans.append(dm.span(1))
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
    """Liberally bold high-signal technical concepts & rules across narrative <p> and <li>."""
    total_p = 0
    bold_p = 0
    skip_classes = {"label", "meta", "weak", "chapter-number", "part-number", "unit-badge",
                    "kicker", "box-label", "fig-kicker", "q", "toc-pg", "intro-footnote", "back-cover-copy"}

    for el in root_el.xpath(".//*[local-name()='p' or local-name()='li']"):
        cls_set = set((el.get("class") or "").split())
        if cls_set & skip_classes:
            continue
        # Skip inside notes, nav, figcaption, pre, code, table, toc
        if el.xpath("ancestor::*[local-name()='nav' or local-name()='figcaption' or local-name()='pre' or local-name()='table' or @class='notes' or @class='repo-bar' or @class='toc-row' or @class='author-tile']"):
            continue
        full_txt = "".join(el.itertext()).strip()
        wcount = len(full_txt.split())
        if local_tag(el) == "p":
            total_p += 1
        existing_strong = len(el.xpath(".//*[local-name()='strong' or local-name()='b']"))
        if existing_strong >= 2 or (existing_strong >= 1 and wcount < 75):
            if local_tag(el) == "p":
                bold_p += 1
            continue
        if wcount < 14:
            if existing_strong and local_tag(el) == "p":
                bold_p += 1
            continue

        quota = 2 if wcount >= 65 else 1
        quota = max(0, quota - existing_strong)
        added = 0

        # Bold inside el.text (before first child)
        if el.text and quota > 0:
            segs = bold_text_fragment(el.text, quota)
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
                    else:
                        if prev_node is None:
                            el.text = (el.text or "") + chunk
                        else:
                            prev_node.tail = (prev_node.tail or "") + chunk
                quota -= added

        # Bold inside child tails if still under quota
        if quota > 0:
            i = 0
            while i < len(el) and quota > 0:
                child = el[i]
                if child.tail and len(child.tail.strip()) > 12:
                    segs = bold_text_fragment(child.tail, quota)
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
                            else:
                                prev_node.tail = (prev_node.tail or "") + chunk
                        i = ins
                        continue
                i += 1

        if local_tag(el) == "p" and (existing_strong + added) > 0:
            bold_p += 1
    return total_p, bold_p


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

    # Replace empty table cells with n/a per writing rules
    if ltag == "td" and not list(node) and (new_el.text is None or new_el.text.strip() in ("", "-", "—", "–")):
        new_el.text = "n/a"

    for child in node:
        cloned = strip_ns_and_rebuild(child, unit_prefix, id_map, heading_shift, used_ids, now_code)
        if cloned is not None:
            new_el.append(cloned)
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
            if not re.match(r"^(front-|ch\d{2}|qa-|app-|back-)", href):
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
    """Clean, timeless royal-navy + gold cover — ZERO edition pills, ZERO draft watermarks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(7.4, 10.5), dpi=240)  # Exact A5 148:210 ratio (1776 x 2520)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 148)
    ax.set_ylim(0, 210)
    ax.axis("off")

    # Background cream-paper top + royal navy architectural panel
    ax.add_patch(Rectangle((0, 0), 148, 210, facecolor="#022E8D", edgecolor="none"))
    ax.add_patch(Rectangle((0, 0), 8.5, 210, facecolor="#FCAA05", edgecolor="none"))
    ax.add_patch(Rectangle((8.5, 174), 139.5, 1.4, facecolor="#FCAA05", edgecolor="none"))
    ax.add_patch(Rectangle((8.5, 32), 139.5, 1.0, facecolor="#FECF73", edgecolor="none", alpha=0.8))

    # Subtle architectural grid
    for x in range(18, 142, 10):
        ax.plot([x, x], [44, 96], color="#0954CE", linewidth=0.8, alpha=0.5)
    for y in range(44, 98, 10):
        ax.plot([18, 138], [y, y], color="#0954CE", linewidth=0.8, alpha=0.5)

    layers = [
        ("Governance · Sovereignty · Security · FinOps", "#0B1D3A", "#FCAA05", 83),
        ("Kubernetes · GAIE · llm-d · Multi-Tenant Gateway", "#0954CE", "#FECF73", 71),
        ("vLLM · SGLang · Disaggregated P/D · FP8 / FP4", "#1547A8", "#DCE1EB", 59),
        ("Transformers · KV Cache · GPU Roofline · Local MLX", "#1E58C2", "#DCE1EB", 47),
    ]
    for label, fill, edge, y in layers:
        ax.add_patch(Rectangle((18, y), 116, 8.8, facecolor=fill, edgecolor=edge, linewidth=1.2))
        ax.text(76, y + 4.4, label, color="#FFFFFF", fontsize=11.5, fontweight="bold",
                ha="center", va="center", family="DejaVu Sans")

    ax.text(18, 186, "FROM FIRST PRINCIPLES TO PRODUCTION-SCALE", color="#FECF73", fontsize=11,
            fontweight="bold", family="DejaVu Sans")
    ax.text(18, 179.5, "MODEL INFRASTRUCTURE", color="#FECF73", fontsize=11,
            fontweight="bold", family="DejaVu Sans")

    ax.text(18, 154, "THE SELF-HOSTED", color="#FFFFFF", fontsize=33, fontweight="bold", family="DejaVu Sans")
    ax.text(18, 136, "LLM HANDBOOK", color="#FFFFFF", fontsize=33, fontweight="bold", family="DejaVu Sans")

    ax.text(18, 117, "Architecture, Local Engineering, High-Performance", color="#DCE1EB", fontsize=14.5, family="DejaVu Serif")
    ax.text(18, 108.5, "Inference, Kubernetes, Security and FinOps", color="#DCE1EB", fontsize=14.5, family="DejaVu Serif")

    ax.text(18, 19.5, "Rajesh Ranjan Mahapatra", color="#FFFFFF", fontsize=19, fontweight="bold", family="DejaVu Sans")
    ax.text(18, 11.5, "Companion Code: github.com/rajesh1008/self-hosted-llm-handbook", color="#FECF73", fontsize=9.8,
            family="DejaVu Sans")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def generate_intro_arch_png(out_path: Path) -> None:
    """Crisp light-background estate architecture figure for the 2-page Introduction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(8.6, 3.0), dpi=240)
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
    fig.savefig(out_path, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)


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

    # Back Matter & Appendices compact rows at bottom of right column
    bm_hdr = etree.SubElement(col_r, f"{{{XHTML_NS}}}div", {"class": "toc-part-hdr"})
    bm_hdr.text = "Back Matter & Appendices"
    for label, href in [
        ("Consolidated Interview Q&A Bank (Ch 1-25)", "qa-ch01.xhtml"),
        ("Appendices A-I: Setup, K8s, Licences, Flags & Glossary", "app-a.xhtml"),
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
    bio.text = "Rajesh Ranjan Mahapatra is an engineering leader, systems architect and author writing practical technical handbooks on enterprise AI infrastructure, evaluation and production engineering. He holds a "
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
        [("Companion Code (Ch 1-25): ", "github.com/rajesh1008/self-hosted-llm-handbook", REPO_URL)],
    ]:
        cell = etree.SubElement(cg, f"{{{XHTML_NS}}}div", {"class": "contact-cell"})
        for k, txt, url in items:
            p = etree.SubElement(cell, f"{{{XHTML_NS}}}p", style="margin:0 0 0.8mm 0;")
            etree.SubElement(p, f"{{{XHTML_NS}}}strong").text = k
            a = etree.SubElement(p, f"{{{XHTML_NS}}}a", href=url)
            a.text = txt

    return make_xhtml_doc("Contents", [root])


def build_intro_2page_xhtml() -> bytes:
    """2-page visual overview of the running cases, architecture diagram and reading routes."""
    p1 = etree.Element(f"{{{XHTML_NS}}}section", {"class": "intro-page", "id": "intro-p1"})
    p1.set(f"{{{EPUB_NS}}}type", "frontmatter")
    op1 = etree.SubElement(p1, f"{{{XHTML_NS}}}div", {"class": "opener"})
    etree.SubElement(op1, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = "Introduction · Running Cases & Architecture"
    etree.SubElement(op1, f"{{{XHTML_NS}}}h1").text = "Three Estates, One End-to-End Architecture"

    fig = etree.SubElement(p1, f"{{{XHTML_NS}}}figure", {"class": "fig-card"})
    etree.SubElement(fig, f"{{{XHTML_NS}}}img", src="images/fig-intro-arch.png", alt="Self-hosted LLM estate architecture across local, gateway, Kubernetes serving, data/RAG, observability and governance")
    cap = etree.SubElement(fig, f"{{{XHTML_NS}}}figcaption")
    etree.SubElement(cap, f"{{{XHTML_NS}}}span", {"class": "fig-kicker"}).text = "FIGURE 0.1 · ESTATE ARCHITECTURE"
    cap.tail = None
    sp = etree.SubElement(cap, f"{{{XHTML_NS}}}span")
    sp.text = "End-to-end architecture connecting local workstations, a policy-enforcing AI Gateway, Kubernetes GPU pools, specialisation pipelines and selective commercial API fallback."

    g1 = etree.SubElement(p1, f"{{{XHTML_NS}}}div", {"class": "intro-grid"})
    for title, txt in [
        ("Saffron Ledger Services*", "A fictional accounting, tax and compliance firm of <strong>900 staff and 45 engineers</strong> across Pune and Bengaluru (INR 90/USD). Its October 2026 commercial API invoice of <strong>USD 68,376/month</strong> anchors the book's token-bill, routing, Kubernetes, FinOps and Year-End P&amp;L calculations."),
        ("Nilgiri Labs*", "A fictional <strong>6-person product startup</strong> in Coimbatore operating four MacBook Pro M5 Pro 24 GB laptops and one <strong>128 GB unified-memory desk-side box</strong> against a USD 1,900/month API baseline."),
        ("Aldermoor Health Data GmbH*", "A fictional Leipzig EU health-records processor running an <strong>air-gapped 8x H100-class node</strong> under a strict <strong>OSI-only weight policy</strong>, GDPR Chapter V isolation and EU AI Act (Regulation (EU) 2026/1744) audit trails."),
        ("Companion Code Repository", f"Every chapter links directly to runnable chapter-wise Python packages, deterministic Tier T0 CPU labs and <strong>2,584 passing tests</strong> at <a href='{REPO_URL}'>github.com/rajesh1008/self-hosted-llm-handbook</a>."),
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
        ("Route 1: Local AI & Developer Workstation", "Read <strong>Chapters 1, 2, 4, 5, 6, 7, 8, 9, 10</strong> and <strong>Chapter 25 (§25.1-25.2)</strong> to build offline Mac/GPU coding, voice, RAG and MCP agent stacks."),
        ("Route 2: GPU & Inference Performance Engineer", "Read <strong>Chapters 3, 4, 11, 12, 13, 14, 15</strong> and <strong>Chapter 22 (§22.4)</strong> to master KV-cache physics, CUDA kernels, quantisation, vLLM/SGLang, TP/PP/EP and P/D disaggregation."),
        ("Route 3: Fine-Tuning & Specialised Fleet Architect", "Read <strong>Chapters 2, 9, 16, 17, 18, 22</strong> and <strong>Chapter 25 (§25.5)</strong> to build golden sets, LoRA/QLoRA/DPO/RLVR/distillation pipelines and calibrated cascades."),
        ("Route 4: Kubernetes Platform, Security & SRE Lead", "Read <strong>Chapters 19, 20, 21, 22, 23</strong> and <strong>Chapter 25 (§25.4, §25.6-25.7)</strong> to run GAIE/llm-d, IaC, AI Gateways, GPU TEEs, mSPRT canaries and DR drills."),
        ("Route 5: CTO, Principal Architect & CFO Track", "Read <strong>Chapters 1, 2, 18, 21, 24</strong> and <strong>Chapter 25 (§25.3, §25.8-25.9)</strong> for build-vs-buy ledgers, shared-GPU chargeback, staffing economics and quarterly refresh governance."),
        ("Evidence Discipline (Tiers T0-T5)", "<strong>Tier T0 CPU</strong> reference harnesses and <strong>2,584 automated tests</strong> verify every derivation and workflow deterministically. Live physical hardware gates (<strong>T1-T5</strong>: Metal, CUDA, multi-node clusters, TEEs) are never fabricated and remain explicitly labelled when unexecuted."),
    ]:
        t = etree.SubElement(g2, f"{{{XHTML_NS}}}div", {"class": "intro-tile"})
        etree.SubElement(t, f"{{{XHTML_NS}}}h3").text = title
        t.append(etree.fromstring(f'<p xmlns="{XHTML_NS}">{txt}</p>'))

    return make_xhtml_doc("Introduction: Running Cases and Reading Routes", [p1, p2])


def build_cheatsheet_2page_xhtml() -> bytes:
    """2-page visual summary ("The Book on Two Pages") — 12 tiles on page 1, 13 tiles on page 2."""
    sections = []
    for pg_i, subset, sub_title in [
        (1, CHEATSHEET[:12], "Chapters 1-12: Foundations, Local AI, GPUs & Compression"),
        (2, CHEATSHEET[12:], "Chapters 13-25: Serving, Fine-Tuning, Kubernetes, Security, FinOps & Capstones"),
    ]:
        sec = etree.Element(f"{{{XHTML_NS}}}section", {"class": "cs-page", "id": f"cheatsheet-p{pg_i}"})
        sec.set(f"{{{EPUB_NS}}}type", "frontmatter")
        op = etree.SubElement(sec, f"{{{XHTML_NS}}}div", {"class": "opener"})
        etree.SubElement(op, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = f"The Book on Two Pages · Page {pg_i} of 2"
        etree.SubElement(op, f"{{{XHTML_NS}}}h1").text = sub_title
        grid = etree.SubElement(sec, f"{{{XHTML_NS}}}div", {"class": "cs-grid"})
        for cnum, ctitle, idea_html, rule_txt in subset:
            tile = etree.SubElement(grid, f"{{{XHTML_NS}}}div", {"class": "cs-tile"})
            hdr = etree.SubElement(tile, f"{{{XHTML_NS}}}p", style="margin-bottom:0.8mm;")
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


def build_back_cover_xhtml() -> bytes:
    sec = etree.Element(f"{{{XHTML_NS}}}section", {"class": "back-cover-page back-cover", "id": "back-cover"})
    sec.set(f"{{{EPUB_NS}}}type", "backmatter")
    p = etree.SubElement(sec, f"{{{XHTML_NS}}}p", {"class": "back-cover-copy"})
    p.text = "© Rajesh Ranjan Mahapatra"
    return make_xhtml_doc("Back Cover", [sec])


def assemble_consolidated() -> dict[str, Any]:
    if CONS.exists():
        shutil.rmtree(CONS)
    (CONS / "css").mkdir(parents=True)
    (CONS / "images").mkdir(parents=True)
    (CONS / "fonts").mkdir(parents=True)

    # Copy downloaded fonts if present
    fonts_css_prefix = ""
    if (FONTS / "fonts.css").exists():
        for fp in FONTS.glob("*"):
            if fp.is_file() and fp.name != "fonts.css":
                shutil.copy2(fp, CONS / "fonts" / fp.name)
        fonts_css_prefix = (FONTS / "fonts.css").read_text(encoding="utf-8") + "\n"

    (CONS / "css" / "epub.css").write_text(EPUB_CSS, encoding="utf-8")
    (CONS / "css" / "print-a5.css").write_text(fonts_css_prefix + BASE_TOKENS_CSS + EPUB_CSS + "\n" + PRINT_A5_CSS, encoding="utf-8")

    generate_clean_cover_png(CONS / "images" / "cover.png")
    generate_intro_arch_png(CONS / "images" / "fig-intro-arch.png")

    copied_figs: dict[str, Path] = {}
    for u in range(1, 113):
        fig_dir = FIGS / f"ch{u:02d}"
        if not fig_dir.exists():
            continue
        for png in sorted(fig_dir.glob("*.png")):
            if png.name in copied_figs:
                raise RuntimeError(f"Duplicate figure collision: {png.name}")
            shutil.copy2(png, CONS / "images" / png.name)
            copied_figs[png.name] = png

    chapters_map = load_crosswalk()
    code_map = load_chapter_code_map()

    # Populate global UNIT_TO_CH_SEC and UNIT_FIG_TO_CH_FIG before any chapter/frontmatter/appendix scrubbing!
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

    # 1. Visual Front Matter (Contents + 2-page Intro + 2-page Cheat Sheet)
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

    # 3. All 25 Consolidated Chapters (FULL UNABRIDGED TEXT OF ALL 112 UNITS!)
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

        # Navy Opener spanning both columns
        op = etree.SubElement(csec, f"{{{XHTML_NS}}}div", {"class": "opener"})
        etree.SubElement(op, f"{{{XHTML_NS}}}p", {"class": "kicker"}).text = f"Chapter {cnum} · {plabel} · {ptitle}"
        etree.SubElement(op, f"{{{XHTML_NS}}}h1").text = ctitle

        # Direct clickable chapter-wise GitHub Companion Code Bar
        rbar = etree.SubElement(csec, f"{{{XHTML_NS}}}div", {"class": "repo-bar"})
        etree.SubElement(rbar, f"{{{XHTML_NS}}}strong").text = f"Chapter {cnum} Companion Code: "
        ra1 = etree.SubElement(rbar, f"{{{XHTML_NS}}}a", href=c_code["chapter_url"])
        ra1.text = f"github.com/rajesh1008/self-hosted-llm-handbook/tree/main/chapters/ch{cnum:02d}"
        ra1.tail = " · "
        ra2 = etree.SubElement(rbar, f"{{{XHTML_NS}}}a", href=c_code["runner_url"])
        ra2.text = "Run all chapter labs (run_chapter.py)"

        # "In this chapter" box
        cnav = etree.SubElement(csec, f"{{{XHTML_NS}}}nav", {"class": "chapter-map", "id": f"{ch_id}-map"})
        cnp = etree.SubElement(cnav, f"{{{XHTML_NS}}}p", style="margin:0 0 0.25rem 0;")
        etree.SubElement(cnp, f"{{{XHTML_NS}}}strong").text = "In this chapter"
        col = etree.SubElement(cnav, f"{{{XHTML_NS}}}ol")

        # "After this chapter you can" outcomes box (SKILL.md §5)
        outbox = etree.SubElement(csec, f"{{{XHTML_NS}}}div", {"class": "outcomes-box"})
        etree.SubElement(outbox, f"{{{XHTML_NS}}}p", {"class": "box-label"}).text = "After this chapter you can"
        oul = etree.SubElement(outbox, f"{{{XHTML_NS}}}ul")
        for bullet in CHAPTER_OUTCOMES[cnum]:
            etree.SubElement(oul, f"{{{XHTML_NS}}}li").text = bullet

        used_ids: set[str] = {ch_id, f"{ch_id}-map"}
        ch_fig_idx = 0
        ch_toc_subs = []
        unit_code_by_uid = {u["unit_num"]: u for u in c_code["units"]}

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

            ublock = etree.SubElement(csec, f"{{{XHTML_NS}}}section", {
                "class": "unit-block",
                "id": sec_anchor,
                "data-unit": urow["original_unit_id"],
            })

            # Section header with direct clickable code links!
            uh2 = etree.SubElement(ublock, f"{{{XHTML_NS}}}h2")
            uh2.text = f"{cnum}.{u_idx} {u_title}"

            uc = unit_code_by_uid.get(uid)
            if uc and (uc.get("pkg") or uc.get("lab_url")):
                ubadge = etree.SubElement(ublock, f"{{{XHTML_NS}}}p", {"class": "unit-badge"})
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
                    ublock.append(cloned)

            # Renumber legacy internal unit headings (e.g. "82.4 Prefix-cache defences" -> "21.1.4 Prefix-cache defences")
            for h_el in ublock.xpath(".//*[local-name()='h3' or local-name()='h4']"):
                if h_el.text:
                    h_el.text = re.sub(
                        rf"^\s*{uid}\.(\d+)\s+",
                        f"{cnum}.{u_idx}.\\1 ",
                        h_el.text,
                    )

            # Apply rotating 5 light figure frames + clean uppercase sans FIGURE N.M kickers (strip duplicate child <strong>Figure XX.Y</strong>!)
            for fig in ublock.xpath(".//*[local-name()='figure']"):
                ch_fig_idx += 1
                fig_global += 1
                frame_cls = fig_frame_cycle[(fig_global - 1) % len(fig_frame_cycle)]
                fig.set("class", frame_cls)
                caps = fig.xpath(".//*[local-name()='figcaption']")
                if caps:
                    cap = caps[0]
                    # Strip legacy leading <strong>Figure XX.Y</strong> or <b>Figure XX.Y</b> child element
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

            rewrite_internal_links(ublock, u_id_map, used_ids)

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

    # 4. Consolidated Back-Matter Interview Q&A Bank (Ch 1-25, NO sparse intro blank page!)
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

            sub = etree.SubElement(qsec, f"{{{XHTML_NS}}}section", {"id": f"{u_prefix}-sec", "data-unit": urow["original_unit_id"]})
            used_ids.add(f"{u_prefix}-sec")
            etree.SubElement(sub, f"{{{XHTML_NS}}}h2").text = f"Section {cnum}.{u_idx}: {scrub_text(urow['original_title'])}"
            u_id_map: dict[str, str] = {}
            for node in inner_nodes:
                if local_tag(node) == "h1":
                    continue
                cloned = strip_ns_and_rebuild(node, u_prefix, u_id_map, heading_shift=1, used_ids=used_ids)
                if cloned is not None:
                    sub.append(cloned)
            total_qa += len(sub.xpath(".//*[@class='qa']"))
            rewrite_internal_links(sub, u_id_map, used_ids)

        apply_liberal_bolding(qsec)
        (CONS / qh).write_bytes(make_xhtml_doc(f"Interview Questions: Chapter {cnum}", [qsec]))
        spine_items.append({"id": qid, "href": qh, "title": f"Q&A Chapter {cnum}: {ctitle}", "kind": "qa"})
        qa_toc_children.append({"href": qh, "title": f"Chapter {cnum} Q&A: {ctitle}", "children": []})

    toc_entries.append({"href": "qa-ch01.xhtml", "title": "Back Matter: Interview Q&A Bank (Chapters 1-25)", "children": qa_toc_children})

    # 5. Appendices A-I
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

    toc_entries.append({"href": "app-a.xhtml", "title": "Appendices A-I", "children": app_toc_children})

    # 6. Clean Cream Back Cover (ONLY "© Rajesh Ranjan Mahapatra")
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

    def add_ol(parent: etree._Element, items: list[dict[str, Any]]) -> None:
        ol = etree.SubElement(parent, f"{{{XHTML_NS}}}ol")
        for item in items:
            li = etree.SubElement(ol, f"{{{XHTML_NS}}}li")
            a = etree.SubElement(li, f"{{{XHTML_NS}}}a", href=item["href"])
            a.text = item["title"]
            if item.get("children"):
                add_ol(li, item["children"])

    add_ol(nav, toc_entries)

    land = etree.Element(f"{{{XHTML_NS}}}nav", {"id": "landmarks"})
    land.set(f"{{{EPUB_NS}}}type", "landmarks")
    etree.SubElement(land, f"{{{XHTML_NS}}}h2").text = "Landmarks"
    lol = etree.SubElement(land, f"{{{XHTML_NS}}}ol")
    for ltype, href, text in [
        ("frontmatter", "front-00-contents.xhtml", "Contents"),
        ("bodymatter", "ch01.xhtml", "Start of Handbook"),
        ("backmatter", "qa-ch01.xhtml", "Interview Q&A Bank"),
    ]:
        li = etree.SubElement(lol, f"{{{XHTML_NS}}}li")
        a = etree.SubElement(li, f"{{{XHTML_NS}}}a", href=href)
        a.set(f"{{{EPUB_NS}}}type", ltype)
        a.text = text

    return make_xhtml_doc("Table of Contents", [nav, land])


def build_toc_ncx(book_uid: str, toc_entries: list[dict[str, Any]]) -> bytes:
    """NCX with deduplicated playOrder whenever a parent Part shares the href of its first chapter."""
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
    book_uid = "urn:uuid:7c3a8e5f-2026-4d8e-b701-51a4b25c9002"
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


def build_html_edition(meta: dict[str, Any]) -> Path:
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
      <button id="toggleCol" class="col-btn" type="button">Two columns</button>
    </div>
  </header>
  <ul id="toc-list">{"".join(nav_links)}</ul>
</aside>
<main>
  <iframe id="reader" name="reader" src="front-00-contents.xhtml"></iframe>
</main>
<script>
let twoCol = false;
const frame = document.getElementById('reader');
const btn = document.getElementById('toggleCol');
function applyCols() {{
  try {{
    const doc = frame.contentDocument;
    if (!doc) return;
    doc.body.style.maxWidth = twoCol ? '1100px' : '780px';
    doc.body.style.margin = '1.2rem auto';
    doc.body.style.padding = '0 1.4rem';
    const secs = doc.querySelectorAll('.two-col-body');
    secs.forEach(s => {{
      s.style.columnCount = twoCol ? '2' : '1';
      s.style.columnGap = twoCol ? '2.2rem' : '0';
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


def _render_a5_pdf(args: tuple[int, str, str]) -> tuple[int, str]:
    idx, xhtml_path, out_pdf = args
    cmd = [
        "/opt/homebrew/bin/weasyprint",
        xhtml_path,
        out_pdf,
        "--stylesheet", str(CONS / "css" / "print-a5.css"),
        "--quiet",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"WeasyPrint failed on {xhtml_path}: {res.stderr[:500]}")
    return idx, out_pdf


def build_a5_two_col_pdf(meta: dict[str, Any]) -> dict[str, Any]:
    """Two-pass A5 two-column PDF with ZERO headers/footers, exact real Contents page numbers & clickable links."""
    import fitz

    pdf_parts_dir = DELIV / "_pdf_a5_parts"
    if pdf_parts_dir.exists():
        shutil.rmtree(pdf_parts_dir)
    pdf_parts_dir.mkdir(parents=True)

    # Cover A5 full-bleed
    cover_xhtml = pdf_parts_dir / "cover.xhtml"
    cover_xhtml.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="en-GB"><head><meta charset="utf-8"/>'
        '<style>@page{size:148mm 210mm;margin:0;} body{margin:0;padding:0;background:#022E8D;} '
        'img{width:148mm;height:210mm;object-fit:contain;display:block;}</style>'
        f'</head><body><img src="file://{CONS / "images" / "cover.png"}" alt="Cover"/></body></html>',
        encoding="utf-8",
    )

    jobs: list[tuple[int, str, str]] = [(0, str(cover_xhtml), str(pdf_parts_dir / "000_cover.pdf"))]
    for i, item in enumerate(meta["spine"], start=1):
        jobs.append((i, str(CONS / item["href"]), str(pdf_parts_dir / f"{i:03d}_{item['id']}.pdf")))

    # Pass 1: render all spine docs in parallel across 6 cores
    rendered: dict[int, str] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for idx, out_pdf in ex.map(_render_a5_pdf, jobs):
            rendered[idx] = out_pdf

    # Compute exact 1-based PDF page numbers for every spine document
    href_to_page: dict[str, int] = {}
    cur_pg = 1
    with fitz.open(rendered[0]) as d:
        cur_pg += d.page_count
    for i, item in enumerate(meta["spine"], start=1):
        href_to_page[item["href"]] = cur_pg
        with fitz.open(rendered[i]) as d:
            cur_pg += d.page_count

    # Pass 2: rebuild front-00-contents.xhtml with exact real page numbers & re-render ONLY contents PDF!
    (CONS / "front-00-contents.xhtml").write_bytes(build_contents_xhtml(meta["chapters_map"], href_to_page))
    _render_a5_pdf((1, str(CONS / "front-00-contents.xhtml"), rendered[1]))
    # Verify contents page count didn't shift (should stay 1 page!)
    with fitz.open(rendered[1]) as d:
        contents_pages = d.page_count
    if contents_pages != (href_to_page["front-00b-intro.xhtml"] - href_to_page["front-00-contents.xhtml"]):
        # Recalculate once if contents page count changed
        cur_pg = 2
        for i, item in enumerate(meta["spine"], start=1):
            href_to_page[item["href"]] = cur_pg
            with fitz.open(rendered[i]) as d:
                cur_pg += d.page_count
        (CONS / "front-00-contents.xhtml").write_bytes(build_contents_xhtml(meta["chapters_map"], href_to_page))
        _render_a5_pdf((1, str(CONS / "front-00-contents.xhtml"), rendered[1]))

    (DELIV / "pages.json").write_text(json.dumps(href_to_page, indent=2), encoding="utf-8")

    # Merge final A5 PDF (ZERO running headers/footers!) + wire clickable internal links on Contents & Cheat Sheet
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
        lvl = 1 if item["kind"] in ("front", "chapter", "backcover") else 2
        toc_bookmarks.append([lvl, item["title"], start_pg])

    # Wire clickable PDF GoTo links on the 1-page Contents (page 2) and 2-page Cheat Sheet (pages 5-6)
    if merged.page_count > 6:
        contents_pg = merged[href_to_page["front-00-contents.xhtml"] - 1]
        for cnum in range(1, 26):
            href = f"ch{cnum:02d}.xhtml"
            target_pg = href_to_page[href] - 1
            for r in contents_pg.search_for(f"{cnum}. "):
                if 80 < r.y0 < 270:
                    contents_pg.insert_link({
                        "kind": fitz.LINK_GOTO,
                        "from": fitz.Rect(r.x0, r.y0 - 1, r.x0 + 185, r.y1 + 1),
                        "page": target_pg,
                        "to": fitz.Point(0, 0),
                    })
                    break
        for lbl, href in [("Consolidated Interview Q&A Bank", "qa-ch01.xhtml"), ("Appendices A-I:", "app-a.xhtml")]:
            rects = contents_pg.search_for(lbl)
            if rects:
                r = rects[0]
                contents_pg.insert_link({
                    "kind": fitz.LINK_GOTO,
                    "from": fitz.Rect(r.x0, r.y0 - 1, r.x0 + 185, r.y1 + 1),
                    "page": href_to_page[href] - 1,
                    "to": fitz.Point(0, 0),
                })
        cs_start = href_to_page["front-00c-cheatsheet.xhtml"] - 1
        for pg_idx in (cs_start, cs_start + 1):
            if pg_idx < merged.page_count:
                pg = merged[pg_idx]
                for cnum in range(1, 26):
                    for r in pg.search_for(f"{cnum:02d}"):
                        if r.y0 > 65:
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

    # Render PNG contact-sheet inspection pages (Cover, Contents, Intro p1/p2, Cheat Sheet p1/p2, Ch1 opener, Ch1 body/lab/fig, Ch19/21, Back Cover)
    sample_dir = DELIV / "visual_check_pages"
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True)
    inspect_targets = {
        "01_cover": 1,
        "02_contents": href_to_page["front-00-contents.xhtml"],
        "03_intro_p1": href_to_page["front-00b-intro.xhtml"],
        "04_intro_p2": href_to_page["front-00b-intro.xhtml"] + 1,
        "05_cheatsheet_p1": href_to_page["front-00c-cheatsheet.xhtml"],
        "06_cheatsheet_p2": href_to_page["front-00c-cheatsheet.xhtml"] + 1,
        "07_ch01_opener": href_to_page["ch01.xhtml"],
        "08_ch01_body": min(total_pages, href_to_page["ch01.xhtml"] + 3),
        "09_ch13_opener": href_to_page["ch13.xhtml"],
        "10_ch21_body": min(total_pages, href_to_page["ch21.xhtml"] + 5),
        "11_qa_ch01": href_to_page["qa-ch01.xhtml"],
        "12_back_cover": total_pages,
    }
    sample_files = {}
    for label, pg in inspect_targets.items():
        if 1 <= pg <= total_pages:
            pix = merged[pg - 1].get_pixmap(dpi=160)
            sp = sample_dir / f"{label}_p{pg:04d}.png"
            pix.save(str(sp))
            sample_files[label] = str(sp)
    merged.close()
    shutil.rmtree(pdf_parts_dir)
    return {
        "pdf_path": str(final_pdf),
        "pdf_bytes": final_pdf.stat().st_size,
        "pdf_sha256": hashlib.sha256(final_pdf.read_bytes()).hexdigest(),
        "pdf_pages": total_pages,
        "contents_pages": contents_pages,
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
    if mode in ("all", "epub", "html"):
        epub_path = build_epub(meta)
        summary["epub_path"] = str(epub_path)
        summary["epub_bytes"] = epub_path.stat().st_size
        summary["epub_sha256"] = hashlib.sha256(epub_path.read_bytes()).hexdigest()
        html_dir = build_html_edition(meta)
        summary["html_dir"] = str(html_dir)
    if mode in ("all", "pdf"):
        pdf_info = build_a5_two_col_pdf(meta)
        summary.update(pdf_info)
    (DELIV / "visual_edition_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
