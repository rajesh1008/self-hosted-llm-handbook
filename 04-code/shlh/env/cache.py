"""Model-cache hygiene (Chapter 10): what is on disk, what is duplicated, and what can go.

Three stores are common on a developer's Mac, each with its own layout:

  Hugging Face hub cache  ~/.cache/huggingface/hub (or $HF_HUB_CACHE, or $HF_HOME/hub)
      models--<org>--<name>/blobs/<hash>          the bytes, stored once per content hash
      models--<org>--<name>/snapshots/<commit>/f  symlinks into blobs/, one folder per revision
      models--<org>--<name>/refs/<branch>         text file holding a commit hash
      *.incomplete in blobs/                      interrupted downloads
  Ollama                  ~/.ollama/models (or $OLLAMA_MODELS): blobs/sha256-<hex> plus manifests/
  LM Studio               ~/.lmstudio/models/<publisher>/<model>/<file>.gguf

The hub cache already deduplicates *within* a repository (an unchanged file across two revisions is one
blob). Nothing deduplicates *across* stores: the same GGUF file pulled by Ollama, downloaded from the hub
and imported into LM Studio occupies the disk three times.

The duplicate finder works in three stages so that it hashes as little as possible:
  1. group files by size (free: one stat call each);
  2. within a size group, hash the first and last 1 MiB (cheap, separates most files of equal size);
  3. within a partial-hash group, hash the whole file (the only expensive step).
It reports how many bytes each stage read, which is what decides its run time on a real cache.
"""
from __future__ import annotations
import hashlib, os
from collections import defaultdict
from dataclasses import dataclass, field

CHUNK = 1 << 20  # 1 MiB


@dataclass
class FileEntry:
    path: str
    store: str
    size: int
    real: str            # resolved path (symlinks followed)
    note: str = ""


@dataclass
class StoreReport:
    store: str
    logical_bytes: int = 0      # sum of sizes as a user browsing the tree would add them up
    physical_bytes: int = 0     # bytes actually on disk (each real file once)
    files: int = 0
    incomplete_bytes: int = 0
    unreferenced_bytes: int = 0  # hub blobs no snapshot points to, or snapshots no ref names
    detached_revisions: list = field(default_factory=list)


def _walk_files(root):
    for base, dirs, files in os.walk(root):
        for f in files:
            yield os.path.join(base, f)


def scan_hf(root: str) -> tuple[StoreReport, list[FileEntry]]:
    rep = StoreReport("huggingface"); entries = []; seen_real = set()
    if not os.path.isdir(root):
        return rep, entries
    for repo in sorted(os.listdir(root)):
        rdir = os.path.join(root, repo)
        if not os.path.isdir(rdir) or "--" not in repo:
            continue
        refs = set()
        if os.path.isdir(os.path.join(rdir, "refs")):
            for p in _walk_files(os.path.join(rdir, "refs")):
                refs.add(open(p).read().strip())
        referenced = set()
        snaps = os.path.join(rdir, "snapshots")
        for commit in sorted(os.listdir(snaps)) if os.path.isdir(snaps) else []:
            if commit not in refs:
                rep.detached_revisions.append(f"{repo}@{commit[:8]}")
            for p in _walk_files(os.path.join(snaps, commit)):
                real = os.path.realpath(p)
                size = os.path.getsize(real)
                rep.logical_bytes += size; rep.files += 1
                referenced.add(real)
                if commit in refs and real not in seen_real:
                    entries.append(FileEntry(p, "huggingface", size, real, f"{repo}@{commit[:8]}"))
                if real not in seen_real:
                    seen_real.add(real); rep.physical_bytes += size
        blobs = os.path.join(rdir, "blobs")
        for p in _walk_files(blobs) if os.path.isdir(blobs) else []:
            real = os.path.realpath(p); size = os.path.getsize(real)
            if p.endswith(".incomplete"):
                rep.incomplete_bytes += size; rep.physical_bytes += size
            elif real not in referenced:
                rep.unreferenced_bytes += size; rep.physical_bytes += size
    # bytes held only by detached revisions
    return rep, entries


def detached_only_bytes(root: str, keep_commits=()) -> int:
    """Bytes that `hf cache prune` would free: blobs referenced only by snapshots that no ref names.
    Commits in `keep_commits` (for example those a models lock pins) are treated as kept."""
    keep, drop = set(), {}
    for repo in os.listdir(root):
        rdir = os.path.join(root, repo)
        if "--" not in repo or not os.path.isdir(os.path.join(rdir, "snapshots")):
            continue
        refs = {open(p).read().strip() for p in _walk_files(os.path.join(rdir, "refs"))}
        for commit in os.listdir(os.path.join(rdir, "snapshots")):
            for p in _walk_files(os.path.join(rdir, "snapshots", commit)):
                real = os.path.realpath(p)
                if commit in refs or commit in keep_commits:
                    keep.add(real)
                else:
                    drop[real] = os.path.getsize(real)
    return sum(s for r, s in drop.items() if r not in keep)


def scan_flat(root: str, store: str, suffix: str = "") -> tuple[StoreReport, list[FileEntry]]:
    """Ollama blobs/ or an LM Studio models tree: regular files, no symlinks expected."""
    rep = StoreReport(store); entries = []
    if not os.path.isdir(root):
        return rep, entries
    for p in sorted(_walk_files(root)):
        if suffix and not p.endswith(suffix):
            continue
        if store == "ollama" and "/manifests/" in p:
            continue
        size = os.path.getsize(p)
        rep.logical_bytes += size; rep.physical_bytes += size; rep.files += 1
        entries.append(FileEntry(p, store, size, os.path.realpath(p)))
    return rep, entries


def _partial_hash(path, size):
    h = hashlib.sha256(); read = 0
    with open(path, "rb") as f:
        head = f.read(CHUNK); h.update(head); read += len(head)
        if size > 2 * CHUNK:
            f.seek(size - CHUNK); tail = f.read(CHUNK); h.update(tail); read += len(tail)
        elif size > CHUNK:
            rest = f.read(); h.update(rest); read += len(rest)
    return h.hexdigest(), read


def full_hash(path):
    h = hashlib.sha256(); read = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * CHUNK)
            if not b:
                break
            h.update(b); read += len(b)
    return h.hexdigest(), read


@dataclass
class DupReport:
    groups: list                 # list of (sha256, size, [FileEntry...])
    reclaimable_bytes: int
    bytes_stage2: int
    bytes_stage3: int
    files_considered: int
    size_groups: int
    partial_groups: int

    @property
    def bytes_hashed(self):
        return self.bytes_stage2 + self.bytes_stage3


def find_duplicates(entries: list[FileEntry], min_size: int = 1) -> DupReport:
    by_real = {}
    for e in entries:                      # the same real file reached twice is not a duplicate
        by_real.setdefault(e.real, e)
    uniq = [e for e in by_real.values() if e.size >= min_size]
    by_size = defaultdict(list)
    for e in uniq:
        by_size[e.size].append(e)
    s2 = s3 = 0; groups = []; n_size = n_part = 0
    for size, es in by_size.items():
        if len(es) < 2:
            continue
        n_size += 1
        by_part = defaultdict(list)
        for e in es:
            ph, r = _partial_hash(e.real, size); s2 += r; by_part[ph].append(e)
        for es2 in by_part.values():
            if len(es2) < 2:
                continue
            n_part += 1
            by_full = defaultdict(list)
            for e in es2:
                fh, r = full_hash(e.real); s3 += r; by_full[fh].append(e)
            for fh, es3 in by_full.items():
                if len(es3) > 1:
                    groups.append((fh, size, sorted(es3, key=lambda x: x.path)))
    reclaim = sum(size * (len(es) - 1) for _, size, es in groups)
    return DupReport(sorted(groups, key=lambda g: -g[1]), reclaim, s2, s3, len(uniq), n_size, n_part)


def naive_hash_bytes(entries: list[FileEntry]) -> int:
    """What hashing every file in full would read."""
    return sum({e.real: e.size for e in entries}.values())


def hash_seconds(nbytes: float, mib_per_s: float) -> float:
    return nbytes / (mib_per_s * 2 ** 20)
