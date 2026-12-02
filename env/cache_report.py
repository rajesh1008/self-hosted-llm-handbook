"""Report model caches: size per store, duplicates across stores, what pruning would free (Chapter 10).

  python3 env/cache_report.py                       # default locations on macOS
  python3 env/cache_report.py --hf DIR --ollama DIR --lmstudio DIR

Read-only: it deletes nothing. Use `hf cache prune` / `hf cache rm` for the hub cache, `ollama rm` for
Ollama, and LM Studio's own model manager, so that each tool's index stays consistent with its files.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.env import cache as C

H = os.path.expanduser


def default_hf():
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    return os.path.join(os.environ.get("HF_HOME", H("~/.cache/huggingface")), "hub")


def locked_commits(lock_path):
    """Commits pinned by env/models.lock.json; `hf cache prune` would delete them if no branch names them."""
    if not lock_path or not os.path.exists(lock_path):
        return set()
    return {m.get("revision", "") for m in json.load(open(lock_path)).get("models", []) if len(m.get("revision", "")) == 40}


def report(hf, ollama, lmstudio, out=print, locked=frozenset()):
    t0 = time.perf_counter()
    r_hf, e_hf = C.scan_hf(hf)
    r_ol, e_ol = C.scan_flat(os.path.join(ollama, "blobs"), "ollama")
    r_lm, e_lm = C.scan_flat(lmstudio, "lmstudio", ".gguf")
    GiB = 2 ** 30
    for r in (r_hf, r_ol, r_lm):
        out(f"{r.store:12} files {r.files:5}  logical {r.logical_bytes / GiB:9.3f} GiB  on disk {r.physical_bytes / GiB:9.3f} GiB"
            f"  incomplete {r.incomplete_bytes / GiB:7.3f}  unreferenced {r.unreferenced_bytes / GiB:7.3f}")
    if r_hf.detached_revisions:
        lk = [d for d in r_hf.detached_revisions if any(c.startswith(d.split("@")[1]) for c in locked)]
        out(f"hub revisions no branch names (hf cache prune would delete): {', '.join(r_hf.detached_revisions)}")
        if lk:
            out(f"  LOCKED by models.lock.json, keep (do not run hf cache prune; use hf cache rm on the others): {', '.join(lk)}")
        out(f"  bytes only unlocked detached revisions hold: {C.detached_only_bytes(hf, keep_commits=locked) / GiB:.3f} GiB")
    d = C.find_duplicates(e_hf + e_ol + e_lm, min_size=1 << 20)
    for sha, size, es in d.groups:
        out(f"duplicate {size / GiB:.3f} GiB x {len(es)} sha256 {sha[:12]}: " + "; ".join(f"{e.store}:{os.path.relpath(e.path, os.path.commonpath([hf, ollama, lmstudio]))}" for e in es))
    out(f"reclaimable by keeping one copy of each: {d.reclaimable_bytes / GiB:.3f} GiB")
    out(f"hashed {d.bytes_hashed / GiB:.3f} GiB (stage 2 {d.bytes_stage2 / GiB:.3f}, stage 3 {d.bytes_stage3 / GiB:.3f}) "
        f"of {C.naive_hash_bytes(e_hf + e_ol + e_lm) / GiB:.3f} GiB a full hash of every file would read; {time.perf_counter() - t0:.2f} s")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default=default_hf())
    ap.add_argument("--ollama", default=os.environ.get("OLLAMA_MODELS", H("~/.ollama/models")))
    ap.add_argument("--lmstudio", default=H("~/.lmstudio/models"))
    ap.add_argument("--lock", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.lock.json"))
    a = ap.parse_args()
    report(a.hf, a.ollama, a.lmstudio, locked=locked_commits(a.lock))
