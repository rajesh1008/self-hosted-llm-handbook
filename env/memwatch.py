"""Sample macOS memory counters while a command runs (Chapter 10, Lab 10.2).

  python3 env/memwatch.py --every 1 -- uv run python labs/ch09/mac_probe.py

Writes runs/env/memwatch-<UTC>.csv with one row per sample: wired, compressor, free, reclaimable (GB),
cumulative swapouts and the memory_pressure free percentage, and prints the peak of each at the end.
Status: NOT EXECUTED here (needs macOS; vm_stat, memory_pressure and sysctl are macOS tools). The parsing is
tested at T0 on recorded-format fixtures in tests/test_ch10.py.
"""
import argparse, csv, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.env.vmstat import parse_vm_stat

FREE = re.compile(r"System-wide memory free percentage:\s*(\d+)%")


def sample():
    vm = parse_vm_stat(subprocess.run(["vm_stat"], capture_output=True, text=True).stdout).summary
    mp = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = FREE.search(mp)
    vm["free_pct"] = int(m.group(1)) if m else -1
    return vm


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(); cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    os.makedirs("runs/env", exist_ok=True)
    path = f"runs/env/memwatch-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.csv"
    keys = ["t", "wired_gb", "compressor_gb", "free_gb", "reclaimable_gb", "swapouts_gb", "free_pct"]
    proc = subprocess.Popen(cmd); t0 = time.time(); rows = []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader()
        while proc.poll() is None:
            s = sample(); s["t"] = round(time.time() - t0, 1)
            row = {k: s[k] for k in keys}; w.writerow(row); rows.append(row); time.sleep(a.every)
    for k in keys[1:]:
        print(f"peak {k}: {max(r[k] for r in rows) if rows else 'no samples'}")
    print(f"written {path}; command exit {proc.returncode}")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
