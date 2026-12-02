# Lab status

| Chapter | Lab | Tier | Status | Date | Environment |
|---|---|---|---|---|---|
| 1 | Token-bill decomposition (`labs/ch01/run_ch01.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3, NumPy; 12 tests pass |
| 2 | Control matrix, plaintext exposure, serverless vs dedicated break-even, availability (`labs/ch02/run_ch02.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3; 25 tests pass |
| 3 | Decision ledger, three workloads at three volumes, tolerable gap and rule of three, team opportunity cost, ADR-0001 generation (`labs/ch03/run_ch03.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3; 35 tests pass |
| 4 | Lab 4.1: sovereignty control map, compulsion sets, weakest-link evidence, exit pricing, TPP arithmetic (`labs/ch04/run_ch04.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3; 45 tests pass |
| 4 | Lab 4.2A: sha256 manifest check and hashing throughput (`labs/ch04/verify_manifest.py`) | T0 | EXECUTED | 2026-11-28 | Linux container; throughput varies by run (about 1,052 MiB/s on the recorded run) |
| 4 | Lab 4.2B: egress proof for an offline inference engine (`labs/ch04/egress_proof.sh`) | T3 | NOT EXECUTED | | needs a Linux host with an NVIDIA GPU, Docker and tcpdump |
| 5 | Lab 5.1: tracker snapshot, weight memory per format, MoE split and reads, decode ceilings, KV per token, gap arithmetic, candidate slots, origin gates (`labs/ch05/run_ch05.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3; 54 tests pass |
| 5 | Lab 5.2A: config.json inspection (`labs/ch05/inspect_config.py`) | T0 | EXECUTED on synthetic configurations | 2026-11-28 | Linux container; real configs need a download |
| 5 | Lab 5.2B: MoE against dense under rising concurrency (`labs/ch05/moe_batch_bench.py`) | T2 | NOT EXECUTED | | needs one 80 GB GPU with vLLM and network access to the hub |
| 6 | Lab 6.1: licence register, tracker licence refresh, clause checker over 7 licences x 8 uses, rolling-threshold, counsel-cost and evidence arithmetic, licence fingerprints (`labs/ch06/run_ch06.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3; 63 tests pass |
| 7 | Lab 7.1: pre-tokenisation, hand BPE, two toy vocabularies, merge sweep, streaming decode, chat templates (Jinja2), tiny NumPy model, softmax and truncation by hand, vocabulary arithmetic, fertility costing (`labs/ch07/run_ch07.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3, NumPy, Jinja2; 73 tests pass |
| 7 | Lab 7.2A: real tokenizer counts (`labs/ch07/real_tokens.py counts`) | T0 + network | NOT EXECUTED | | needs network and the transformers package |
| 7 | Lab 7.2B: step-by-step logits on a Mac (`labs/ch07/real_tokens.py step`) | T1 | NOT EXECUTED | | needs Apple silicon and mlx-lm |
| 8 | Lab 8.1: hand-worked attention, cached vs uncached decoding, work and CPU timing, KV bytes from five configs with two published checks, 32 x 16k totals, roofline intensities, decode/prefill bounds, concurrency caps, case sizing (`labs/ch08/run_ch08.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, x86_64, Python 3.13, NumPy 2.5; 80 tests pass; section C timings vary by run |
| 8 | Lab 8.2: TTFT and decode time against prompt and context length on a Mac (`labs/ch08/mac_ttft.py`) | T1 | NOT EXECUTED | | needs Apple silicon and mlx-lm |
| 9 | Lab 9.1: Mac capacity calculator over the 2026 line-up; validation against Apple's MLX peak memory; achieved bandwidth and prompt compute from the llama.cpp community table; fit grid, decode ceilings, TTFT bounds; 70B belief test; Saffron, Nilgiri, Aldermoor sizing (`labs/ch09/run_ch09.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3; 87 tests pass; arithmetic on published figures, nothing run on a Mac |
| 9 | Lab 9.2: working-set limit, copy bandwidth, decode share by context, achieved prompt compute, 20-minute sustained run with powermetrics (`labs/ch09/mac_probe.py`) | T1 | NOT EXECUTED | | needs Apple silicon, mlx and mlx-lm |
| 10 | Lab 10.1: drift arithmetic, venv inspection, this container's environment record and lock check (found shadowed PyYAML and Jinja2 copies), uv offline behaviour, synthetic Saffron records and group-size arithmetic, cache scanner and three-stage duplicate finder on a synthetic tree, sha256 throughput, full-size inventory, vm_stat parsing on fixtures (`labs/ch10/run_ch10.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3.13.18, uv 0.11.32, no network; 94 tests pass; sha256 rate varies by run |
| 10 | Lab 10.2: clean bootstrap (`env/bootstrap.sh`), lock on a second Mac, model pinning (`env/pin_models.py`), one-layer-at-a-time decode runs under `env/memwatch.py`, weekly cache report | T1 | NOT EXECUTED | | needs Apple silicon, macOS 26, Homebrew and network |
| 11 | Lab 11.1: name parsing, synthetic content-addressed store (sharing, tag move, corruption), persona Modelfiles round trip and lint, response timing arithmetic, default-context and parallel memory, keep-alive closed forms, loaded models, parallel decode ceilings, MLX claim bound, Nilgiri and Aldermoor cases (`labs/ch11/run_ch11.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3; 102 tests pass; response JSON values synthetic |
| 11 | Lab 11.2: store and pins (`local/ollama/pin_ollama.py`), memory and load by num_ctx x parallel under memwatch, defaults and unknown-parameter and over-length checks, scripted comparison of three personas (`labs/ch11/compare_models.py`), prefix reuse GGUF vs MLX, parallel slots | T1 | NOT EXECUTED | | needs Apple silicon, Ollama and network for pulls |
| 12 | Lab 12.1: GGUF written from the spec and read back with byte-level dequantisation check and three digests; bits per weight from block structs; bit-exact Q4_0/Q8_0 block by hand; preset mixes reproduced against llama.cpp's published table (7 presets, 4 decimals); copied KLD and speed tables worked; KL ~ 0.5 Var check; synthetic outlier layer and tiny trained model with and without importance matrices; KV pool, ubatch crossover, constrained decoding and schema lint (`labs/ch12/run_ch12.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3, NumPy; 111 tests pass; k-quant/i-quant errors from the book's re-implementation (indicative) |
| 12 | Lab 12.2: convert and inventory, quantisation sweep with and without imatrix (KLD, llama-bench, golden-set accuracy and schema validity via llama-server; `labs/ch12/sweep.py`), memory of -c/-np vs Ollama under memwatch, calibration mismatch, -ub sweep, LM Studio estimate vs measured | T1 | NOT EXECUTED | | needs Apple silicon, llama.cpp build, network for weights |
| 13 | Lab 13.1: MLX affine/mxfp4/nvfp4 re-implementations vs GGUF on Chapter 12's layer and tiny model, lazy-evaluation toy and load peak, mixed recipes, step-time arithmetic for the MLX vs llama.cpp belief, coder sizing, two-Mac communication, long-context cache arithmetic (`labs/ch13/run_ch13.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3.13.18, NumPy 2.5.3; section B timings vary by run; nothing ran MLX |
| 13 | Lab 13.2: convert, quantise and benchmark one model in MLX and llama.cpp; optional two-Mac all-reduce latency (`labs/ch13/convert_and_bench.sh`, `labs/ch13/mlx_speed.py`) | T1 | NOT EXECUTED | | needs Apple silicon, mlx, mlx-lm and a pinned llama.cpp build |
| 14 | Lab 14.1: documented defaults on one logit vector, stage order, penalties (shift test, copy flip, 400-draft simulation), logit bias, seeded draws under bf16 noise, greedy divergence under four reduction orders on a bf16 toy RNN (per-step flips, ties, survival model, loops), batch-invariance cost arithmetic, template digests and reasoning in history, context budget, constrained decoding (distortion, lost mass, prompt/schema mismatch), reasoning cost, profiles lint and replay (`labs/ch14/run_ch14.py`) | T0 | EXECUTED | 2026-11-28 | Linux container, Python 3, NumPy; 130 tests pass; section F time varies by run |
| 14 | Lab 14.2: effective defaults per engine, same request across Ollama, llama-server and mlx_lm.server, repeat alone vs concurrent (and cache_prompt off), temperature x top-p sweep with evaluator incl. confidence-zero share, reasoning tokens by think level (`labs/ch14/engine_sweep.py`) | T1 | NOT EXECUTED | | needs Apple silicon, three engines, gpt-oss-20b weights and a notices file |

## Chapter 15
- Lab 15.1 (T0): sections D to I EXECUTED 2026-11-28 (Linux container, Python 3.13, standard library + Python-Markdown; parsers on recorded synthetic streams, core over HTTP to the stub server on 127.0.0.1, rendering timings, SQLite store, rerun harness); sections A to C and K SIMULATED (token-level simulator, Chapter 9 planning bounds); J lint. Sections F and G timings vary by run; the chapter quotes the saved run.
- Lab 15.2 (T1): NOT EXECUTED (needs Apple silicon, Ollama, a model). `labs/ch15/prototype_check.py`: parts A (reuse per turn), B (time stamp), C (raw stream bytes, re-parse), D (cancellation), E (listening address with lsof).
- Front ends `apps/ask_policy/streamlit_app.py` and `fastapi_app.py`: NOT EXECUTED (packages not installed); `cli.py` runs against the stub.


## Chapter 16 — 2 December 2026 R000 partial checkpoint

- Lab 16.1: **EXECUTED, CPU-only synthetic waveforms**, NumPy signal processing. Deterministic resampling/alias, RMS/ZCR VAD, 30 s overlapping windows and latency arithmetic; exact result in `runs/ch16/metrics.json`.
- `tests/test_ch16.py`: 6/6 passed on the available Python environment; original baseline 137 tests and combined 143 tests passed in this run.
- `labs/ch16/run_ch16.py`: **EXECUTED**, no microphone, real audio, ASR, TTS, Mac or GPU.
- Real MLX Whisper, whisper.cpp, Silero VAD, diarisation, streaming audio, end-to-end Mac latency: **NOT EXECUTED**; research references and planned procedures in Chapter 16.

### R001 extension — 2 December 2026
- `labs/ch16/run_contracts.py`: EXECUTED synthetic CPU fixture. 3 word edits / 7 reference words, including a silence insertion; anonymous attribution S0 / UNKNOWN / S1 / UNKNOWN; stale generation rejected. These are evaluation and state-machine contracts, not real recognition measurements.
- `tests/test_ch16_contracts.py`: six new tests passed; cumulative suite 149 passed.
- `labs/ch16/mac_asr.py`: T1 NOT EXECUTED, actual Apple Silicon and pre-staged local MLX Whisper model required. File-level ASR only; real diarisation, live capture, TTS, playback latency and egress proof remain pending.

### R002 (2 December 2026)
- Chapter 16: added staged meeting-note application using the Chapter 15 ChatSession, exact review binding, structured evidence validation, separate approval for file synthesis; CPU HTTP fixture only.
- Stateful causal 48-to-16 kHz FIR decimator and bounded Boolean endpoint detector; no actual microphone or ASR measurements.
- 165 CPU tests pass; T1 Mac ASR and file TTS scripts syntax checked only. Mac dependencies/model/voice lock, diarisation integration, and real playback/evidence tests remain unexecuted.

### R003 (2 December 2026)
- Ch4 control-map evaluation now fails closed to unknown on absent location/jurisdiction/exit inventories; three new CPU regression tests. Existing synthetic case verdicts reproduced unchanged.
- Ch16 overlap-aware timestamp join, exact reviewed export and staged model hash/version comparison. `run_alignment.py` executed on invented intervals; no speech inference. Eleven new alignment tests; cumulative suite 179 passed.
- `mac_align.py` and `make_alignment_lock.py`: native Mac procedure not executed; full resolved dependency lock, real model hashes, ASR/diarisation/TTS and live audio/effective offline proof remain pending.

### R004 — 2 December 2026
- Chapter 5 Lab 5.1 re-executed on CPU; model-memory and routing calculations conditional, not GPU measurements. Nine new tests. No actual model weights or GPU loaded.
- Chapter 16 §16.18; eleven new CPU tests for strict planned-attempt accounting, calibrated evidence and bounded generation-fenced queue. Synthetic fixture deliberately yields 0/4 qualified, p95 null. Native Mac capture/ASR/diarisation/TTS/playback and egress proof NOT EXECUTED.
- One full regression run found a legacy flaky Ch11 corruption test (writing zero could leave a random byte unchanged); fixed by XOR 1. Two subsequent full runs each 199 passed.

### R004 — 2 December 2026
- Chapter 5 Lab 5.1 re-executed on CPU; model-memory and routing calculations conditional, not GPU measurements. Nine new tests. No actual model weights or GPU loaded.
- Chapter 16 §16.18; eleven new CPU tests for strict planned-attempt accounting, calibrated evidence and bounded generation-fenced queue. Synthetic fixture deliberately yields 0/4 qualified, p95 null. Native Mac capture/ASR/diarisation/TTS/playback and egress proof NOT EXECUTED.
- One full regression run found a legacy flaky Ch11 corruption test (writing zero could leave a random byte unchanged); fixed by XOR 1. Two subsequent full runs each 199 passed.

### R005 — 2 December 2026
- Ch6 scoped licence-register audit, reran synthetic Lab 6, four new tests. Legal clearance is not inferred from code.
- Ch16 staged alignment-to-notes and approved file playback bridge, reviewed capture evidence and conservative timing uncertainty. Seventeen new tests; CPU loopback and invented timing only. Native T1 and GPU NOT EXECUTED.
- Full CPU suite: 220 passed. Ch16 editorially complete; target device acceptance open.

### R006 — 2 December 2026
- Ch7 scoped source/code audit; paragraph and figure caption corrections on token interfaces, illustrative transformer block and numerical greedy determinism. Full CPU suite includes ch07 tests, but real matched model-tokeniser comparison NOT EXECUTED.
- Ch17 initial CPU RAG baseline: Unicode word spans; exact original-source passages; BM25 and signed 64D hash-vector reference; RRF; pre-ranking tenant/role filtering; monotonically revisioned documents, stale-hit rejection, tombstones, citation rechecks, abstention. This is not a real semantic embedding or production ACL system.
- 17 new pytest cases executed and PASS; Lab17.1 synthetic 3-query source-only Recall@3=1.0 and MRR@3=1.0, not real retrieval performance. Source figures, research and 10 new worked Q&A stored.
- Full suite 237 PASS; real model, ChromaDB/LanceDB/sqlite-vec integration, Mac and GPU NOT EXECUTED. Ch17 DRAFTING; Ch16 remains editorially complete with unexecuted physical device gate.
