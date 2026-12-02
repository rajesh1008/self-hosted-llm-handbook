"""Lab 4.2, part A (tier T0): a signed-manifest check for model weights, and what it costs in time.

Run from 04-code/:  python3 labs/ch04/verify_manifest.py
Builds a synthetic "weights" directory of random shards in a temporary folder, writes a sha256 manifest,
verifies it, flips one byte in one shard and verifies again, then measures this machine's sha256
throughput to estimate how long a full check takes for real weight sizes. Output: runs/ch04/manifest.txt.
Signing the manifest itself (for example with an offline key) is described in Chapter 89; here the manifest
is trusted because it was produced on the import station.
"""
import hashlib, json, os, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(CODE, "runs", "ch04"); os.makedirs(OUT, exist_ok=True)


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_manifest(folder):
    entries = {name: {"bytes": os.path.getsize(os.path.join(folder, name)), "sha256": sha256_file(os.path.join(folder, name))}
               for name in sorted(os.listdir(folder)) if name != "manifest.json"}
    json.dump({"files": entries}, open(os.path.join(folder, "manifest.json"), "w"), indent=1)
    return entries


def verify(folder):
    m = json.load(open(os.path.join(folder, "manifest.json")))["files"]
    bad = []
    on_disk = sorted(n for n in os.listdir(folder) if n != "manifest.json")
    for name in on_disk:
        if name not in m:
            bad.append((name, "not in manifest"))
        elif sha256_file(os.path.join(folder, name)) != m[name]["sha256"]:
            bad.append((name, "hash mismatch"))
    for name in m:
        if name not in on_disk:
            bad.append((name, "missing"))
    return bad


lines = []
rng_seed = 20261128
with tempfile.TemporaryDirectory() as tmp:
    import random
    r = random.Random(rng_seed)
    for i in range(4):  # four shards of 16 MiB of seeded pseudo-random bytes
        with open(os.path.join(tmp, f"model-0000{i+1}-of-00004.safetensors"), "wb") as f:
            f.write(r.randbytes(16 << 20))
    write_manifest(tmp)
    lines.append(f"clean import: problems = {verify(tmp)}")
    p = os.path.join(tmp, "model-00003-of-00004.safetensors")
    with open(p, "r+b") as f:
        f.seek(5_000_000); b = f.read(1); f.seek(5_000_000); f.write(bytes([b[0] ^ 0x01]))
    lines.append(f"after flipping one bit at byte 5,000,000 of shard 3: problems = {verify(tmp)}")
    open(os.path.join(tmp, "extra.bin"), "wb").write(b"x")
    lines.append(f"after adding an unlisted file: problems = {verify(tmp)}")

    # throughput on this machine
    big = os.path.join(tmp, "throughput.bin")
    with open(big, "wb") as f:
        f.write(r.randbytes(256 << 20))
    t0 = time.perf_counter(); sha256_file(big); dt = time.perf_counter() - t0
mbps = 256 / dt
lines.append("")
lines.append(f"sha256 throughput on this container (one core, 256 MiB, page cache warm): {mbps:,.0f} MiB/s")
for label, gb in [("8B model at 16 bits (16 GB)", 16), ("70B model at 16 bits (140 GB)", 140),
                  ("gpt-oss-120b at about 4 bits (58.5 GB, Chapter 3)", 58.5)]:
    secs = gb * 1e9 / (mbps * 2**20)
    lines.append(f"  {label:48s} {secs/60:5.1f} minutes on one core")
lines.append("Disk read speed, not hashing, may set the real time; hashing shards in parallel divides the CPU time by the core count.")
open(os.path.join(OUT, "manifest.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
