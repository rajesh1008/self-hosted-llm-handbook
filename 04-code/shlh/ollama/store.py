"""Ollama model names, manifests and the content-addressed blob store (Chapter 11).

What is documented and what is read from secondary sources (06-research/source-register.md):

* Manifest structure and media types: Ollama's own Go package documentation (S-0149): a manifest is JSON with
  a "layers" list, each layer {digest, mediaType, size}; layers are "stored in the cache as files with the name
  of the digest of the layer"; media types under the reserved prefix application/vnd.ollama.image.
  (model, template, system, params, license, ...). Published manifests use the Docker v2 schema (S-0150).
* Directory layout (S-0151, secondary): <models>/manifests/<host>/<namespace>/<model>/<tag> holds the manifest;
  <models>/blobs/sha256-<hex> holds each layer, the colon of the digest replaced by a hyphen.
* Name defaults (host registry.ollama.ai, namespace library, tag latest): as the layout shows; the parser
  below follows them and Lab 11.2 Part A checks them against a real store.

Nothing here talks to a server. This teaching reader verifies a stationary local store, not runtime identity,
registry authenticity or proof of air-gapped execution. Do not run the teaching writer against a live daemon.
"""
from __future__ import annotations
import hashlib, json, os, re, tempfile
from dataclasses import dataclass

DEFAULT_HOST, DEFAULT_NS, DEFAULT_TAG = "registry.ollama.ai", "library", "latest"
MT = "application/vnd.ollama.image."
MANIFEST_MT = "application/vnd.docker.distribution.manifest.v2+json"
CONFIG_MT = "application/vnd.docker.container.image.v1+json"


@dataclass(frozen=True)
class Name:
    host: str
    namespace: str
    model: str
    tag: str

    def __post_init__(self):
        # Deliberately conservative subset of registry syntax, not an Ollama parser clone.
        for value in (self.host, self.namespace, self.model, self.tag):
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]*", value):
                raise ValueError("invalid registry component")
        if any(":" in value for value in (self.namespace, self.model, self.tag)):
            raise ValueError("unexpected colon in name component")

    def __str__(self):
        return f"{self.host}/{self.namespace}/{self.model}:{self.tag}"

    @property
    def short(self):
        base = self.model if (self.host, self.namespace) == (DEFAULT_HOST, DEFAULT_NS) else \
            f"{self.namespace}/{self.model}" if self.host == DEFAULT_HOST else f"{self.host}/{self.namespace}/{self.model}"
        return f"{base}:{self.tag}"


def parse_name(s: str) -> Name:
    """'gemma4' -> registry.ollama.ai/library/gemma4:latest; 'me/triage:v1' -> registry.ollama.ai/me/triage:v1;
    'host.example/ns/m:t' -> host.example/ns/m:t. A first part counts as a host only if it contains a dot or a
    colon-port and there are three parts."""
    tag = DEFAULT_TAG
    path = s
    last = s.rsplit("/", 1)[-1]
    if ":" in last:
        path, tag = s[: len(s) - len(last)] + last.split(":", 1)[0], last.split(":", 1)[1]
    parts = path.split("/")
    if len(parts) == 1:
        return Name(DEFAULT_HOST, DEFAULT_NS, parts[0], tag)
    if len(parts) == 2:
        return Name(DEFAULT_HOST, parts[0], parts[1], tag)
    if len(parts) == 3 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        return Name(parts[0], parts[1], parts[2], tag)
    raise ValueError(f"cannot parse model name {s!r}")


def _inside(root, *parts):
    base = os.path.realpath(root)
    p = os.path.join(base, *parts)
    if os.path.commonpath([base, os.path.realpath(p)]) != base or os.path.realpath(p) != p:
        raise ValueError("store path escapes root or uses a symlink")
    return p


def blob_path(root: str, digest: str) -> str:
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("invalid SHA-256 layer digest")
    return _inside(root, "blobs", digest.replace(":", "-"))


def manifest_path(root: str, name: Name) -> str:
    return _inside(root, "manifests", name.host, name.namespace, name.model, name.tag)


def sha256_bytes(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return "sha256:" + h.hexdigest()


def _atomic_write(path, data):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def put_blob(root: str, data: bytes) -> dict:
    d = sha256_bytes(data)
    p = blob_path(root, d)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        if not os.path.isfile(p) or os.path.getsize(p) != len(data) or sha256_file(p) != d:
            raise ValueError("existing content-addressed blob is corrupt")
    else:
        _atomic_write(p, data)
    return {"digest": d, "size": len(data)}


def write_manifest(root: str, name: Name, layers: list[tuple[str, bytes]], config: bytes = b"{}") -> str:
    """Store each layer as a blob and write the manifest; returns the manifest's own digest (sha256 of its
    bytes), which is the identity a model lock should pin: a tag can be moved, a digest cannot."""
    cfg = put_blob(root, config)
    man = {"schemaVersion": 2, "mediaType": MANIFEST_MT,
           "config": {"mediaType": CONFIG_MT, **cfg},
           "layers": [{"mediaType": MT + kind, **put_blob(root, data)} for kind, data in layers]}
    raw = json.dumps(man, indent=2, sort_keys=True).encode()
    p = manifest_path(root, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    _atomic_write(p, raw)
    return sha256_bytes(raw)


def read_manifest(root: str, name: Name) -> tuple[dict, str]:
    with open(manifest_path(root, name), "rb") as f:
        raw = f.read()
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result: raise ValueError("duplicate manifest field")
            result[key] = value
        return result
    man = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(man, dict) or man.get("schemaVersion") != 2 or not isinstance(man.get("layers"), list) or not man["layers"]:
        raise ValueError("unsupported or empty teaching manifest")
    for layer in [man.get("config"), *man["layers"]]:
        if not isinstance(layer, dict) or type(layer.get("size")) is not int or layer["size"] < 0 or not isinstance(layer.get("mediaType"), str):
            raise ValueError("invalid manifest layer")
        blob_path(root, layer.get("digest"))
    return man, sha256_bytes(raw)


def list_models(root: str) -> list[Name]:
    out = []
    base = os.path.join(root, "manifests")
    for host in sorted(os.listdir(base)):
        for ns in sorted(os.listdir(os.path.join(base, host))):
            for model in sorted(os.listdir(os.path.join(base, host, ns))):
                for tag in sorted(os.listdir(os.path.join(base, host, ns, model))):
                    out.append(Name(host, ns, model, tag))
    return out


@dataclass
class Verify:
    name: Name
    manifest_digest: str
    layers: int
    bytes: int
    missing: list
    corrupt: list

    @property
    def ok(self):
        return not self.missing and not self.corrupt


def verify(root: str, name: Name) -> Verify:
    """Recompute every layer's sha256 and compare with the digest the manifest names (and the file name)."""
    man, md = read_manifest(root, name)
    missing, corrupt, total = [], [], 0
    for layer in [man["config"]] + man["layers"]:
        p = blob_path(root, layer["digest"])
        if not os.path.exists(p):
            missing.append(layer["digest"]); continue
        total += os.path.getsize(p)
        if sha256_file(p) != layer["digest"] or os.path.getsize(p) != layer["size"]:
            corrupt.append(layer["digest"])
    return Verify(name, md, len(man["layers"]), total, missing, corrupt)


def store_accounting(root: str) -> dict:
    """Bytes the tags appear to use (sum over manifests) against bytes on disk (unique blobs).
    Derived models made with a Modelfile reuse the base model's weights blob, so the first number can be
    several times the second; deleting one tag frees only the blobs no other manifest references."""
    refs: dict[str, set] = {}
    apparent = 0
    for n in list_models(root):
        man, _ = read_manifest(root, n)
        for layer in [man["config"]] + man["layers"]:
            refs.setdefault(layer["digest"], set()).add(str(n))
            apparent += layer["size"]
    blobs_dir = os.path.join(root, "blobs")
    on_disk = sum(os.path.getsize(os.path.join(blobs_dir, b)) for b in os.listdir(blobs_dir))
    orphans = [b for b in os.listdir(blobs_dir) if b.replace("-", ":", 1) not in refs]
    return {"apparent": apparent, "on_disk": on_disk, "refs": refs, "orphans": orphans}


def freed_by_removing(root: str, name: Name) -> int:
    acct = store_accounting(root)
    man, _ = read_manifest(root, name)
    unique = {l["digest"]: l["size"] for l in [man["config"]] + man["layers"]}
    return sum(size for d, size in unique.items() if acct["refs"].get(d) == {str(name)})
