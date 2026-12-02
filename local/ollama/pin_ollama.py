"""Pin or check Ollama models by digest (Chapter 11).

  python3 local/ollama/pin_ollama.py --models ~/.ollama/models --pin gpt-oss:20b gemma4:26b > ollama.lock.json
  python3 local/ollama/pin_ollama.py --models ~/.ollama/models --check ollama.lock.json

A tag such as gemma4:26b can be re-published; the manifest digest (sha256 of the manifest file) and the
weights layer digest cannot. --pin writes both for each name; --check recomputes them, verifies every blob's
sha256, and exits non-zero on any difference. Reads the store directly, so it works with the server stopped
and inside an air gap. Layout as described in shlh/ollama/store.py (secondary source for the directory names;
Lab 11.2 Part A confirms them on a real store).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shlh.ollama import store as S


def entry(root, name):
    man, md = S.read_manifest(root, S.parse_name(name))
    verified = S.verify(root, S.parse_name(name))
    if not verified.ok or verified.manifest_digest != md:
        raise ValueError("unverified or changed manifest/blob set")
    w = [l for l in man["layers"] if l["mediaType"].startswith(S.MT + "model") or ".tensor" in l["mediaType"]]
    if not w:
        raise ValueError("no supported weights layer in teaching manifest")
    return {"name": str(S.parse_name(name)), "manifest_digest": md,
            "weights": [{"digest": l["digest"], "size": l["size"]} for l in w]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.environ.get("OLLAMA_MODELS", os.path.expanduser("~/.ollama/models")))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pin", nargs="+"); g.add_argument("--check")
    a = ap.parse_args()
    try:
        if a.pin:
            models = [entry(a.models, n) for n in a.pin]
            if len({m["name"] for m in models}) != len(models):
                raise ValueError("duplicate pinned names")
            print(json.dumps({"schema": "shlh.ollama.lock/1", "models": models}, indent=1))
            return 0
        with open(a.check) as f: lock = json.load(f)
        if lock.get("schema") != "shlh.ollama.lock/1" or not isinstance(lock.get("models"), list) or not lock["models"]:
            raise ValueError("unsupported or empty lock")
        names = [m["name"] for m in lock["models"]]
        if len(set(names)) != len(names): raise ValueError("duplicate lock names")
        bad = 0
        for m in lock["models"]:
            try:
                now = entry(a.models, m["name"])
                moved = now != m
                print(f"{'MOVED   ' if moved else 'OK      '} {m['name']}")
                bad += moved
            except (ValueError, OSError, KeyError, TypeError):
                print(f"CORRUPT OR MISSING {m['name']}"); bad += 1
        return 1 if bad else 0
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as e:
        print(f"INVALID LOCK: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
