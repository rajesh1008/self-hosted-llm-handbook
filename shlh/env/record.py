"""Environment records and the lock check (Chapter 10).

An *environment record* is a JSON document written next to every measurement. It says what each layer of
the stack (shlh.env.layers) was when the number was taken. A *lock* says what each layer must be. The check
compares the two, layer by layer, and classifies every difference:

  drift      a pinned item differs from the lock          the measurement is not comparable; fix the machine
  unpinned   an item the lock records but does not pin    comparable only if the reader accepts the change
  missing    an item the lock pins is absent              the environment is incomplete
  extra      installed but not in the lock                harmless unless it shadows a locked package
  shadowed   more than one copy of a locked package is on sys.path; import uses the first, so the result
             depends on path order (blocks strict comparability)

collect() reads what it can on the current machine with the standard library only. On a Mac it also runs
sw_vers, sysctl, brew, ollama and llama-server if present; in a Linux container those calls are skipped and
marked "not available", never invented.
"""
from __future__ import annotations
import importlib.metadata as md
import json, os, platform, shutil, subprocess, sys, time

ENV_VARS = ["HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "OLLAMA_MODELS", "OLLAMA_KEEP_ALIVE",
            "OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_CONTEXT_LENGTH",
            "OLLAMA_MAX_QUEUE", "OLLAMA_KV_CACHE_TYPE", "OLLAMA_FLASH_ATTENTION", "OLLAMA_NO_CLOUD",  # Chapter 11
            "UV_PYTHON", "PYTHONHASHSEED", "OMP_NUM_THREADS"]


def _run(cmd):
    if not shutil.which(cmd[0]):
        return "not available"
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            return "not available"
        return r.stdout.strip().splitlines()[0] if r.stdout.strip() else "not available"
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}"


def wheel_tag(dist) -> str:
    """The platform tag of an installed wheel, read from its WHEEL metadata file."""
    try:
        txt = dist.read_text("WHEEL") or ""
    except Exception:  # noqa: BLE001
        return ""
    tags = [l.split(":", 1)[1].strip() for l in txt.splitlines() if l.startswith("Tag:")]
    return ",".join(tags)


def collect(packages: list[str] | None = None, models: dict | None = None) -> dict:
    dists = {}
    # Distribution metadata order is not proof of import resolution.
    # Multiple metadata copies are an ambiguity that blocks strict comparison.
    for d in md.distributions():
        name = (d.metadata["Name"] or "").lower().replace("_", "-")
        if name and (packages is None or name in packages):
            if name in dists:
                dists[name]["shadowed"].append(f"{d.version} at {getattr(d, '_path', '?')}")
            else:
                dists[name] = {"version": d.version, "wheel": wheel_tag(d), "shadowed": []}
    rec = {
        "schema": "shlh.env.record/1",
        "taken_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {"machine": platform.machine(), "model": _run(["sysctl", "-n", "hw.model"]),
                     "memsize": _run(["sysctl", "-n", "hw.memsize"]), "cpu_count": os.cpu_count()},
        "operating system": {"platform": platform.platform(), "sw_vers": _run(["sw_vers", "-productVersion"])},
        "system tools": {"brew": _run(["brew", "--version"]), "git": _run(["git", "--version"]),
                         "uv": _run(["uv", "--version"])},
        "Python interpreter": {"version": platform.python_version(), "implementation": platform.python_implementation(),
                               "executable": sys.executable, "prefix": sys.prefix, "base_prefix": sys.base_prefix,
                               "in_venv": sys.prefix != sys.base_prefix},
        "Python packages": dists,
        "engines": {"ollama": _run(["ollama", "--version"]), "llama-server": _run(["llama-server", "--version"])},
        "model artefacts": models or {},
        "runtime settings": {k: os.environ.get(k, "") for k in ENV_VARS},
    }
    return rec


def load_lock(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _get(have: dict, item: str):
    """Look up `item`, or `item#field` for one field of a dict-valued entry (for example a model's group_size
    or a package's wheel tag). A dict without a named field yields its version, revision or sha256."""
    name, _, field = item.partition("#")
    got = have.get(name)
    if isinstance(got, dict):
        got = got.get(field) if field else (got.get("version") or got.get("revision") or got.get("sha256"))
    return got


def check(lock: dict, rec: dict) -> list[dict]:
    """Compare a record with a lock. Lock format:
    {"pins": {layer: {item: value}}, "records": {layer: [item, ...]}, "recorded_values": {...},
     "speed_blockers": ["layer/item", ...]}
    An item may name one field of a dict entry as "name#field". Returns one row per difference."""
    rows = []
    if not any(lock.get("pins", {}).values()):
        return [{"layer":"lock", "item":"pins", "lock":"non-empty", "found":"absent", "class":"missing"}]
    for layer, items in lock.get("pins", {}).items():
        have = rec.get(layer, {})
        for item, want in items.items():
            got = _get(have, item)
            if got in (None, "", "not available"):
                rows.append({"layer": layer, "item": item, "lock": want, "found": got or "absent", "class": "missing"})
            elif str(got).strip() != str(want).strip():
                rows.append({"layer": layer, "item": item, "lock": want, "found": got, "class": "drift"})
    for layer, items in lock.get("records", {}).items():
        have = rec.get(layer, {})
        base = lock.get("recorded_values", {}).get(layer, {})
        for item in items:
            got = _get(have, item)
            want = base.get(item)
            if want is not None and str(got) != str(want):
                rows.append({"layer": layer, "item": item, "lock": want, "found": got, "class": "unpinned"})
    for name, d in rec.get("Python packages", {}).items():
        if isinstance(d, dict) and d.get("shadowed"):
            rows.append({"layer": "Python packages", "item": name, "lock": d["version"],
                         "found": "; ".join(d["shadowed"]), "class": "shadowed"})
    pinned_pk = set(lock.get("pins", {}).get("Python packages", {}))
    allowed = set(lock.get("allow_extra", []))
    for name in rec.get("Python packages", {}):
        if pinned_pk and name not in pinned_pk and name not in allowed:
            rows.append({"layer": "Python packages", "item": name, "lock": "-",
                         "found": rec["Python packages"][name]["version"], "class": "extra"})
    return rows


def comparable(rows: list[dict], speed_blockers=()) -> bool:
    """A measurement taken in `rec` may be compared with one taken under the lock only if nothing drifted
    and nothing pinned is missing. For speed results, recorded items named in `speed_blockers`
    ("layer/item", for example the power source or the macOS release) also block when they differ."""
    for r in rows:
        if r["class"] in ("drift", "missing", "shadowed"):
            return False
        if r["class"] == "unpinned" and f"{r['layer']}/{r['item']}" in speed_blockers:
            return False
    return True
