#!/bin/sh
# Saffron Ledger's triage persona on llama-server (Chapter 12). Every setting that changes memory, speed or
# output is written here rather than left to a default. Flags as documented in tools/server/README.md (read
# 28 Nov 2026). Run from the repository root; MODEL points at a GGUF file pinned in env/models.lock.json.
set -eu
MODEL="${MODEL:?set MODEL to a pinned .gguf file}"
PORT="${PORT:-9931}"                    # the README's default; written so a guide that assumes another port fails loudly
KEY="${LLAMA_API_KEY:?set LLAMA_API_KEY (a local secret, not committed)}"
python3 local/llamacpp/gguf_inventory.py "$MODEL" --no-file-hash >/dev/null   # refuses a file that is not GGUF
exec llama-server \
  -m "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --api-key "$KEY" \
  -c 16384 -np 2 \
  -b 2048 -ub 512 \
  -fa on -ctk f16 -ctv f16 \
  -ngl all \
  --jinja \
  --reasoning-budget 512 \
  --metrics \
  --fit off
# Notes: -c is the whole KV pool; with -np 2 the two slots share it (Section 12.6).
# --fit off: refuse to start rather than silently shrink an unset setting to fit memory.
# Structured output is requested per call with response_format json_schema (v1 schema in runs/ch12/triage_schemas.json).
