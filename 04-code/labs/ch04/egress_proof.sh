#!/usr/bin/env bash
# Lab 4.2, part B (tier T3: one Linux host with an NVIDIA GPU, Docker, tcpdump and a local copy of a model).
# STATUS: NOT EXECUTED in the book's environment (no GPU, no network). Expected checks are written below;
# no output is claimed. Run as root on a host you control, never on a shared machine.
#
# Purpose: produce "verified" evidence for the runtime and data layers of the control map: the engine starts
# and serves with no network path, and nothing leaves the host while it does.
set -euo pipefail

MODEL_DIR=${MODEL_DIR:-/srv/models/Qwen3-8B}       # a local directory with weights, tokenizer and config
IMAGE=${IMAGE:-vllm/vllm-openai:latest}             # pin a digest in real use: vllm/vllm-openai@sha256:...
IFACE=${IFACE:-eth0}
OUT=${OUT:-./egress-proof-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"

# 1. Record the image digest and the manifest of the weights you are about to serve.
docker image inspect --format '{{index .RepoDigests 0}}' "$IMAGE" | tee "$OUT/image-digest.txt"
python3 labs/ch04/verify_manifest.py >/dev/null   # mechanism check; for real weights, run your manifest tool on $MODEL_DIR

# 2. Capture every packet on the host's external interface for the whole test.
tcpdump -i "$IFACE" -w "$OUT/host.pcap" not port 22 &
TCPDUMP=$!
sleep 2

# 3. First attempt, deliberately naive: no offline flags, model given by hub name, container without network.
#    Expected check: start-up fails while trying to resolve the hub (DNS or connection error in the log).
docker run --rm --gpus all --network none "$IMAGE" --model Qwen/Qwen3-8B > "$OUT/naive.log" 2>&1 || true

# 4. Correct start: local path, offline flags, usage statistics off, still no network.
docker run -d --name egress-proof --gpus all --network none \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -v "$MODEL_DIR":/model:ro "$IMAGE" --model /model --served-model-name local > "$OUT/container-id.txt"

# 5. With --network none there is no port to call from outside, so send requests from inside the container
#    (the image ships Python; curl may not be installed).
for i in $(seq 1 30); do
  docker exec egress-proof python3 -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')" && break || sleep 10
done
for i in $(seq 1 100); do
  docker exec egress-proof python3 -c "import json, urllib.request as u; r = u.Request('http://localhost:8000/v1/completions', json.dumps({'model': 'local', 'prompt': 'Classify: notice of demand under section 156', 'max_tokens': 8}).encode(), {'Content-Type': 'application/json'}); print(u.urlopen(r).read().decode())" >> "$OUT/answers.jsonl"
done
docker logs egress-proof > "$OUT/server.log" 2>&1
docker rm -f egress-proof

# 6. Stop the capture and count packets that are not to or from the management network you allowed.
kill "$TCPDUMP"; sleep 1
tcpdump -nn -r "$OUT/host.pcap" | wc -l | tee "$OUT/packet-count.txt"
# Expected checks:
#   naive.log shows a failed attempt to reach the hub, and the server never became healthy.
#   answers.jsonl holds 100 completions.
#   packet-count.txt is 0 apart from traffic you can attribute to the host itself (NTP, your monitoring);
#   any packet from the container's time window to an unknown address is a finding.
#   server.log contains no download, update or telemetry lines.
# Record the run in 04-code/docs/STATUS.md with date, host, GPU, image digest and the packet count.
