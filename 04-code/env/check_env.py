"""Write an environment record and compare it with the lock (Chapter 10).

  python3 env/check_env.py --record runs/env/<host>-<date>.json --lock env/env.lock.json
  python3 env/check_env.py --compare a.json b.json          # what differs between two records

Exit status 0 if the record is comparable with the lock (nothing pinned drifted or is missing), 1 otherwise.
Standard library only, so it runs before any package is installed.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.env import record as R


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + " / "))
        else:
            out[key] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record"); ap.add_argument("--lock"); ap.add_argument("--compare", nargs=2)
    ap.add_argument("--speed", action="store_true", help="apply declared speed blockers")
    ap.add_argument("--packages", help="comma-separated distribution names to record (default: all)")
    a = ap.parse_args()
    if a.compare:
        x, y = (flat(json.load(open(p))) for p in a.compare)
        skip = ("taken_utc",)
        for k in sorted(set(x) | set(y)):
            if k.endswith(skip):
                continue
            if x.get(k) != y.get(k):
                print(f"{k}: {x.get(k)!r} -> {y.get(k)!r}")
        return 0
    pk = [p.strip().lower() for p in a.packages.split(",")] if a.packages else None
    rec = R.collect(pk)
    if a.record:
        os.makedirs(os.path.dirname(os.path.abspath(a.record)), exist_ok=True)
        json.dump(rec, open(a.record, "w"), indent=1, sort_keys=True)
    if a.lock:
        lock = R.load_lock(a.lock)
        rows = R.check(lock, rec)
        for r in rows:
            print(f"{r['class']:9} {r['layer']} / {r['item']}: lock {r['lock']} found {r['found']}")
        ok = R.comparable(rows, lock.get("speed_blockers", ()) if a.speed else ())
        print("comparable with the lock" if ok else "NOT comparable with the lock")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
