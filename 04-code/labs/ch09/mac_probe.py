"""Lab 9.2 (tier T1, Apple silicon): what this Mac actually gives an inference engine.

NOT EXECUTED in the book's build environment (no Apple silicon, no package installs, no network).
Run on a Mac (macOS 26.2 or later for the M5 Neural Accelerators in MLX):
    install the approved hash-locked MLX / mlx-lm environment (Chapter 10)
    python3 labs/ch09/mac_probe.py --model /approved/local/model --apple-bandwidth-gbs 307 --max-context 4096 --minutes 0
Record runs/ch09/mac/<date>-<chip>-<memory>.json with the Mac model, chip, memory, macOS, mlx and mlx-lm versions,
power mode (Low Power, Automatic, High Power) and whether the machine was on battery.

Part A  memory limits: reads mx.metal.device_info() (or mx.device_info() in newer MLX) and prints memory_size
        and max_recommended_working_set_size, their ratio (the book's f, planned at 0.75), and `sysctl
        iogpu.wired_limit_mb` (0 means the system default).
Part B  bounded materialised arithmetic read/write proxy; retain all trials, not physical traffic counters.
Part C  raw decode iterations at nonzero contexts, bounded by the supplied context limit. Unknown cache bytes remain null.
Part D  model prefill plus first greedy argmax, not end-to-end visible TTFT; record exact lengths.
Part E  optional sustained run after the short run passes. Record system memory pressure and power externally.
Leave the wired-memory setting unchanged. Stop at memory pressure; model eligibility and manifest approval are external prerequisites.
"""
import argparse, json, os, platform, subprocess, sys, time, statistics
from pathlib import Path
from importlib.metadata import version


def device_info(mx):
    for fn in (getattr(mx, "device_info", None), getattr(getattr(mx, "metal", None), "device_info", None)):
        if fn:
            return fn()
    return {}


def copy_bandwidth(mx, gib=0.25, repeats=10):
    # An addition is a read/write proxy, not proof of physical DRAM traffic.
    n = int(gib * 2 ** 30 / 4)
    a = mx.ones((n,), dtype=mx.float32); mx.eval(a)
    b = a + 1; mx.eval(b)
    trials=[]
    for _ in range(repeats):
        t = time.perf_counter(); b = a + 1; mx.eval(b)
        trials.append(2*n*4/(time.perf_counter()-t)/1e9)
    return trials


def main():
    import mlx.core as mx
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    ap.add_argument("--apple-bandwidth-gbs", type=float, required=True); ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--max-context",type=int,default=4096)
    ap.add_argument("--copy-gib",type=float,default=.25)
    ap.add_argument("--power-mode",default="unrecorded")
    a = ap.parse_args()
    if not Path(a.model).is_dir():ap.error("approved local model directory required")
    if a.apple_bandwidth_gbs<=0 or a.max_context<1024 or not 0<a.copy_gib<=4 or a.minutes<0:ap.error("invalid target bounds")
    info = device_info(mx)
    rec = {"platform": platform.platform(), "mlx": version("mlx"), "mlx_lm": version("mlx-lm"), "power_mode": a.power_mode, "model_path_name": Path(a.model).name, "device_info": {k: str(v) for k, v in info.items()}}
    mem, lim = info.get("memory_size"), info.get("max_recommended_working_set_size")
    if mem and lim:
        rec["f"] = lim / mem
    try:
        rec["iogpu.wired_limit_mb"] = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True).stdout.strip()
    except Exception as e:  # noqa
        rec["iogpu.wired_limit_mb"] = f"unreadable: {e}"
    if not mem or not lim or 3*a.copy_gib*2**30>min(mem,lim)/4:raise RuntimeError("copy allocation budget not established")
    trials = copy_bandwidth(mx,a.copy_gib)
    rec["read_write_proxy_gbs"] = trials; rec["proxy_median_gbs"] = statistics.median(trials)

    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    from mlx.utils import tree_flatten
    model, tok = load(a.model)
    wbytes = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    # Do not infer logical parameter count from packed quantised arrays.
    rec["weight_bytes"] = wbytes
    ids = tok.encode("The assessing officer has issued this notice under the relevant section. " * 4000)

    def prefill(P):
        if P>len(ids) or P>a.max_context:raise ValueError("prompt exceeds staged limit")
        cache = make_prompt_cache(model)
        t = time.perf_counter(); y = model(mx.array([ids[:P]]), cache=cache); nxt=mx.argmax(y[0,-1]); mx.eval(nxt)
        return time.perf_counter() - t, cache, nxt

    def decode(cache, nxt, steps=128):
        t = time.perf_counter()
        for _ in range(steps):
            y = model(nxt.reshape(1, 1), cache=cache); nxt = mx.argmax(y[0, -1]); mx.eval(nxt)
        return steps / (time.perf_counter() - t)

    prefill(512)  # warm-up, discarded
    rec["prefill_s"] = {P: prefill(P)[0] for P in (512, 4096, 16384) if P<=min(a.max_context,len(ids))}
    rec["decode_tps"] = {}
    for ctx in (16, 4096, 16384, 32768):
        if ctx > len(ids) or ctx+128>a.max_context:
            break
        _, cache, nxt = prefill(ctx)
        sizes=[getattr(c,"nbytes",None) for c in cache]
        kvb=sum(sizes) if all(type(x) is int for x in sizes) else None
        tps = decode(cache, nxt)
        rec["decode_tps"][ctx] = {"tps": tps, "reported_cache_bytes_before_decode": kvb, "decode_steps":128}
    cycles, t_end = [], time.time() + a.minutes * 60
    while time.time() < t_end:
        P=min(4096,a.max_context-256,len(ids)); tp, cache, nxt = prefill(P); cycles.append({"t": time.time(), "prefill_tps": P / tp, "decode_tps": decode(cache, nxt, 256)})
    rec["sustained"] = cycles
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs", "ch09", "mac")
    os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, time.strftime("%Y-%m-%dT%H%M%S") + "-probe.json")
    json.dump(rec, open(fn, "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "sustained"}, indent=1))
    print("wrote", fn)


if __name__ == "__main__":
    main()
