#!/usr/bin/env python3
"""Inventory a GGUF file without loading its weights: header, key metadata, per-type tensor counts and
bytes, average bits per weight, and separate digests (whole file, metadata, tensor infos, tensor payload).

    python3 local/llamacpp/gguf_inventory.py model.gguf [--lock models.lock.json] [--no-file-hash]

--lock writes a separate GGUF inventory JSON list keyed by file name; not the Chapter 10 lock schema.
Reads the bounded header region for inventory; hashes stream bytes in 8 MiB pieces.
Standard library plus this repository's shlh.gguf.format (no numpy needed for the inventory).
"""
import argparse, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shlh.gguf import format as G

KEYS = ["general.architecture", "general.name", "general.quantized_by", "general.file_type", "general.alignment",
        "general.quantization_version"]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_info_digest(g):
    h = hashlib.sha256()
    for t in g.tensors:
        h.update(f"{t.name}|{t.dims}|{t.type_name}|{t.offset}\n".encode())
    return h.hexdigest()


def tensor_payload_digest(path, g):
    """Hash a canonical name-ordered sequence of descriptor-framed payloads.
    Offsets and inter-tensor padding are deliberately excluded. This is a book-specific
    digest, not the GGUF specification or a signature. Use a stationary snapshot.
    """
    h = hashlib.sha256(b"SHLH tensor payload v1\0")
    with open(path, "rb") as f:
        for t in sorted(g.tensors, key=lambda x:x.name):
            descriptor = json.dumps([t.name, list(t.dims), t.type_id, t.nbytes], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            h.update(len(descriptor).to_bytes(8,"little")); h.update(descriptor)
            f.seek(g.header_bytes + t.offset); remaining=t.nbytes
            while remaining:
                b=f.read(min(remaining,8*2**20))
                if not b: raise ValueError("tensor payload truncated during hashing")
                h.update(b); remaining-=len(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path"); ap.add_argument("--lock"); ap.add_argument("--no-file-hash", action="store_true")
    ap.add_argument("--max-header-mib", type=int, default=256)
    a = ap.parse_args(argv)
    if a.lock and a.no_file_hash: ap.error("a lock requires full file and tensor payload hashes")
    g = G.read(a.path, with_data=False, max_header=a.max_header_mib * 2 ** 20)
    arch = g.get("general.architecture", "?")
    print(f"{a.path}: GGUF v{g.version}, {len(g.tensors)} tensors, {len(g.metadata)} metadata keys, header {g.header_bytes:,} bytes")
    for k in KEYS + [f"{arch}.context_length", f"{arch}.block_count", f"{arch}.embedding_length"]:
        if k in g.metadata:
            print(f"  {k} = {g.get(k)}")
    tmpl = g.get("tokenizer.chat_template")
    if tmpl is not None:
        print(f"  tokenizer.chat_template: {len(tmpl)} chars, sha256 {hashlib.sha256(tmpl.encode()).hexdigest()[:16]}")
    rows, bpw = G.inventory(g)
    for t, (n, w, b) in sorted(rows.items(), key=lambda kv: -kv[1][2]):
        print(f"  {t:8} {n:5} tensors {w:15,} weights {b / 2 ** 30:9.3f} GiB")
    print(f"  tensor data {sum(r[2] for r in rows.values()):,} bytes; average {bpw:.4f} bits per weight")
    entry = {"file": os.path.basename(a.path), "size": os.path.getsize(a.path), "architecture": arch,
             "types": {t: r[0] for t, r in rows.items()}, "bits_per_weight": round(bpw, 4),
             "metadata_sha256": G.metadata_digest(g), "tensor_info_sha256": tensor_info_digest(g),
             "chat_template_sha256": hashlib.sha256(tmpl.encode()).hexdigest() if tmpl else None}
    if not a.no_file_hash:
        entry["file_sha256"] = file_sha256(a.path)
        entry["tensor_payload_sha256_v1"] = tensor_payload_digest(a.path,g)
    print(json.dumps(entry, indent=1))
    if a.lock:
        lock = json.load(open(a.lock)) if os.path.exists(a.lock) else []
        if not isinstance(lock, list):
            raise ValueError("use a separate GGUF inventory list, not the Chapter 10 model lock")
        lock = [e for e in lock if e.get("file") != entry["file"]] + [entry]
        # Exclusive temporary file and atomic replace; caller owns a single-writer lock.
        import tempfile
        fd,tmp=tempfile.mkstemp(prefix=".gguf-",dir=os.path.dirname(os.path.abspath(a.lock)))
        try:
            with os.fdopen(fd,"w") as f:
                json.dump(lock,f,indent=1);f.flush();os.fsync(f.fileno())
            os.replace(tmp,a.lock)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
        print(f"lock updated: {a.lock}")


if __name__ == "__main__":
    main()
