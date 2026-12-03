"""Lab 10.1 (tier T0): a professional local environment, checked in a Linux container.

Run from 04-code/:  python3 labs/ch10/run_ch10.py
Outputs: runs/ch10/{derived.txt, layers.csv, drift.csv, container_record.json, container_check.txt,
         venv.txt, case_check.txt, cache_report.txt, inventory.csv, vmstat.txt, summary.json}

What is EXECUTED here: the venv inspection, the container's own environment record and lock check, the uv
commands (if uv is installed), the cache scanner and duplicate finder on a synthetic cache tree built in a
temporary directory, sha256 throughput, and the parsers on vm_stat text in the documented format.
What is synthetic: the two Saffron engineers' environment records, the developer cache inventory, the vm_stat
counter values and every case figure. Nothing here ran on a Mac.
"""
import csv, hashlib, json, math, os, random, shutil, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.env import layers as LY, cache as C, vmstat as V, record as R
from shlh.mac import capacity as M
from shlh.synth import mac_data as D

OUT = os.environ.get("SHLH_CH10_OUT", os.path.join(CODE, "runs", "ch10")); os.makedirs(OUT, exist_ok=True)
L = []; say = L.append
GB, GiB, MiB = 1e9, 2 ** 30, 2 ** 20
summary = {}

# ---------------------------------------------------------------- A. layers and drift
say("A. THE STACK UNDER A MEASUREMENT, AND HOW FAST IT DRIFTS (rates: one observed, the rest case assumptions)")
with open(os.path.join(OUT, "layers.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["layer", "examples", "pinned_by", "recorded_by", "rate_per_month", "rate_source"])
    for l in LY.LAYERS:
        w.writerow([l.name, l.examples, l.pinned_by or "(record only)", l.recorded_by, l.rate_per_month, l.rate_source])
        say(f"  {l.name:22} {l.rate_per_month:4.1f}/month  pinned by: {l.pinned_by or '(record only)'}")
pk = next(l for l in LY.LAYERS if l.name == "Python packages")
uv_rate = 4 / (27 / 30.44)   # releases 0.13.5 (21 Oct) to 0.13.9 (17 Nov 2026): five releases, four intervals in 27 days
say(f"  observed: uv 0.13.5 (21 Oct) to 0.13.9 (17 Nov 2026): four intervals in 27 days = {uv_rate:.2f} releases per month (layer uses 4.5)")
N_PK = 40
say(f"  packages layer for a project of {N_PK} distributions (direct + transitive), each releasing r times a month:")
rows = []
for r in (0.1, 0.25, 0.5, 1.0):
    p1w = LY.packages_unchanged(N_PK, r, 7 / 30.44); p1m = LY.packages_unchanged(N_PK, r, 1)
    hl = math.log(2) / (N_PK * r) * 30.44
    say(f"    r = {r:4.2f}: P(no package changed) after 1 week {p1w:.4f}, after 1 month {p1m:.2e}; half-life {hl:5.2f} days")
    rows.append(["packages only", r, round(p1w, 6), p1m, round(hl, 3)])
# whole stack: packages layer as 40 x 0.25 (assumption) plus the other layers
other = [l.rate_per_month for l in LY.LAYERS if l.name != "Python packages"]
unpinned = other + [N_PK * 0.25]
pinned_names = {"Python interpreter", "Python packages", "model artefacts", "runtime settings"}
noup = {"system tools"}   # Brewfile --no-upgrade and HOMEBREW_NO_AUTO_UPDATE: changes only when someone upgrades
residual = [l.rate_per_month for l in LY.LAYERS if l.name not in pinned_names | noup]
s_un, s_res = sum(unpinned), sum(residual)
say(f"  whole stack unpinned (packages 40 x 0.25 = 10.0/month): total rate {s_un:.1f}/month")
for t, lab in ((1 / 30.44, "1 day"), (7 / 30.44, "1 week"), (1, "1 month"), (3, "3 months")):
    say(f"    P(unchanged) after {lab:8}: unpinned {LY.p_unchanged(unpinned, t):.4f}   after pinning {LY.p_unchanged(residual, t):.4f}")
    rows.append(["stack", lab, LY.p_unchanged(unpinned, t), LY.p_unchanged(residual, t), ""])
hl_un = LY.half_life_months(unpinned) * 30.44; hl_res = LY.half_life_months(residual) * 30.44
say(f"  half-life: unpinned {hl_un:.2f} days; pinned (residual OS + native + engines = {s_res:.1f}/month) {hl_res:.1f} days")
say(f"  hand check: ln 2 / {s_un:.1f} = {math.log(2) / s_un:.4f} months = {math.log(2) / s_un * 30.44:.2f} days")
eng = next(l for l in LY.LAYERS if l.name == "engines").rate_per_month
res2 = [x for x in residual]; res2.remove(eng)
say(f"  if engines are also installed at fixed versions: residual {sum(res2):.1f}/month, half-life {LY.half_life_months(res2) * 30.44:.1f} days; "
    f"P(unchanged) after 1 month {LY.p_unchanged(res2, 1):.3f}")
with open(os.path.join(OUT, "drift.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["case", "r_or_time", "p_a", "p_b", "half_life_days"]); w.writerows(rows)
# sensitivity of the whole unpinned stack to the per-package rate
for r in (0.1, 0.25, 0.5, 1.0):
    tot = sum(other) + N_PK * r
    say(f"  sensitivity: per-package rate {r:4.2f} -> stack {tot:5.1f}/month, half-life {math.log(2) / tot * 30.44:5.2f} days")
# correlation: native wheels follow the OS, so treat them as one clock
osr = next(l for l in LY.LAYERS if l.name == "operating system").rate_per_month
gold_c, teal_c = s_res - osr, sum(res2) - osr
say(f"  OS and wheels as one clock: pinned case {gold_c:.1f}/month, half-life {math.log(2) / gold_c * 30.44:.1f} days, P(1 week) {math.exp(-gold_c * 7 / 30.44):.3f}; "
    f"engines fixed {teal_c:.1f}/month, half-life {math.log(2) / teal_c * 30.44:.1f} days, P(1 month) {math.exp(-teal_c):.3f}")
sysr = next(l for l in LY.LAYERS if l.name == "system tools").rate_per_month
gap = s_res + sysr
say(f"  two machines set up a month apart: --no-upgrade does not align their bottles, so system tools stay at {sysr:.1f}/month: "
    f"{gap:.1f}/month, half-life {math.log(2) / gap * 30.44:.2f} days; P(same system tools after a one-month gap) {math.exp(-sysr):.3f}")
summary.update(stack_rate_unpinned=s_un, half_life_unpinned_days=round(hl_un, 2), half_life_pinned_days=round(hl_res, 1),
               residual_without_engines=sum(res2))

# ---------------------------------------------------------------- B. what a venv is
say("\nB. WHAT A VIRTUAL ENVIRONMENT CONTAINS (EXECUTED in this container)")
vt = []
tmp = tempfile.mkdtemp(prefix="shlh-venv-")
try:
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", os.path.join(tmp, "v")], check=True)
    cfg = open(os.path.join(tmp, "v", "pyvenv.cfg")).read().strip()
    py = os.path.join(tmp, "v", "bin", "python")
    link = os.readlink(py) if os.path.islink(py) else "(copy)"
    real = os.path.realpath(py)
    size = sum(os.path.getsize(os.path.join(b, f)) for b, _, fs in os.walk(os.path.join(tmp, "v")) for f in fs
               if not os.path.islink(os.path.join(b, f)))
    vt += ["pyvenv.cfg:", *("  " + l for l in cfg.splitlines()),
           f"bin/python -> {link}", f"resolves to {real}",
           f"regular-file bytes inside the venv: {size:,} (the interpreter itself is not copied)"]
    out = subprocess.run([py, "-c", "import sys;print(sys.version.split()[0], sys.prefix != sys.base_prefix)"],
                         capture_output=True, text=True).stdout.strip()
    vt.append(f"python inside the venv reports: version, in_venv = {out}")
finally:
    shutil.rmtree(tmp)
for l in vt:
    say("  " + l)
open(os.path.join(OUT, "venv.txt"), "w").write("\n".join(vt) + "\n")

# ---------------------------------------------------------------- C. this container's record and lock check
say("\nC. THIS CONTAINER'S ENVIRONMENT RECORD AND LOCK CHECK (EXECUTED)")
lock = R.load_lock(os.path.join(CODE, "env", "env.lock.json"))
pins = list(lock["pins"]["Python packages"])
rec = R.collect(pins)
rec["taken_utc"] = rec["taken_utc"]  # retain actual run timestamp
json.dump(rec, open(os.path.join(OUT, "container_record.json"), "w"), indent=1, sort_keys=True)
rows = R.check(lock, rec)
ct = [f"interpreter {rec['Python interpreter']['version']} at {rec['Python interpreter']['executable']}; in_venv {rec['Python interpreter']['in_venv']}",
      f"platform {rec['operating system']['platform']}", f"uv: {rec['system tools']['uv']}",
      f"sw_vers: {rec['operating system']['sw_vers']}; brew: {rec['system tools']['brew']}; ollama: {rec['engines']['ollama']}"]
for n in pins:
    d = rec["Python packages"].get(n, {})
    ct.append(f"  {n:11} {d.get('version', 'absent'):8} wheel {d.get('wheel') or '(no WHEEL file: not installed from a wheel)'}")
    for sh in d.get("shadowed", []):
        ct.append(f"  {'':11} shadowed copy {sh}")
ct.append(f"lock check: {len(rows)} differences; comparable = {R.comparable(rows)}")
for r in rows:
    ct.append(f"  {r['class']} {r['layer']} / {r['item']}: lock {r['lock']} found {r['found']}")
uv = shutil.which("uv")
if uv:
    t2 = tempfile.mkdtemp(prefix="shlh-uv-")
    for f in ("pyproject.toml", ".python-version"):
        shutil.copy(os.path.join(CODE, "env", f), t2)
    env = dict(os.environ); env.pop("UV_NATIVE_TLS", None)
    for cmd in (["uv", "lock", "--offline"], ["uv", "sync", "--locked", "--offline"]):
        p = subprocess.run(cmd, cwd=t2, capture_output=True, text=True, env=env, timeout=120)
        msg = [l for l in (p.stderr + p.stdout).splitlines() if l.strip() and "UV_NATIVE_TLS" not in l]
        ct.append(f"$ {' '.join(cmd)}   (exit {p.returncode})")
        ct += ["    " + l.strip() for l in msg[:4]]
    shutil.rmtree(t2)
ct.append("latest uv in the changelog read on 28 Nov 2026: 0.13.9 (17 Nov 2026)")
for l in ct:
    say("  " + l)
open(os.path.join(OUT, "container_check.txt"), "w").write("\n".join(ct) + "\n")
summary["container_comparable"] = R.comparable(rows)

# ---------------------------------------------------------------- D. the case: two records, one model name
say("\nD. SAFFRON: TWO ENGINEERS, ONE MODEL NAME, DIFFERENT NUMBERS (synthetic records; calculator from Chapter 9)")
M.MAC_FORMATS.setdefault("MLX 4-bit (g32)", 4 + 32 / 32)    # 5.0 bits per weight: scale and bias per 32 weights
m26 = {m.name: m for m in D.MODELS}["Gemma 4 26B-A4B"]
SHARE = 0.791
base = {"hardware": {"machine": "arm64", "model": "MacBookPro (M5 Pro, 48 GB)", "power": "mains, High Power"},
        "operating system": {"sw_vers": "26.1"},
        "Python interpreter": {"version": "3.13.18"},
        "Python packages": {"mlx": {"version": "0.32.5", "wheel": "cp313-cp313-macosx_26_0_arm64"}},
        "model artefacts": {"gemma-4-26b-a4b-mlx-4bit": {"revision": "synthetic-commit-7e1c", "group_size": 64}}}
kav = json.loads(json.dumps(base))
kav["hardware"]["power"] = "battery, Automatic"
kav["operating system"]["sw_vers"] = "15.7"
kav["Python packages"]["mlx"]["wheel"] = "cp313-cp313-macosx_15_0_arm64"
kav["model artefacts"]["gemma-4-26b-a4b-mlx-4bit"] = {"revision": "synthetic-commit-c03a", "group_size": 32}
old_lock = {"pins": {"Python interpreter": {"version": "3.13.18"}, "Python packages": {"mlx": "0.32.5"},
                     "model artefacts": {"gemma-4-26b-a4b-mlx-4bit": "synthetic-commit-7e1c"}},
            "records": {"operating system": ["sw_vers"], "hardware": ["power"]},
            "recorded_values": {"operating system": {"sw_vers": "26.1"}, "hardware": {"power": "mains, High Power"}}}
case_lock = json.loads(json.dumps(old_lock))
case_lock["pins"]["model artefacts"]["gemma-4-26b-a4b-mlx-4bit#group_size"] = 64
case_lock["records"]["Python packages"] = ["mlx#wheel"]
case_lock["recorded_values"]["Python packages"] = {"mlx#wheel": "cp313-cp313-macosx_26_0_arm64"}
SPEED = ("operating system/sw_vers", "hardware/power", "Python packages/mlx#wheel")
cc = []
for label, lk in (("first lock (commit only)", old_lock), ("Meera's revised lock (group size pinned, wheel recorded, speed blockers)", case_lock)):
    cc.append(label + ":")
    for who, r in (("Meera", base), ("Kavya", kav)):
        rr = R.check(lk, r)
        cc.append(f"  {who}: comparable = {R.comparable(rr)}; comparable for speed = {R.comparable(rr, SPEED)}")
        cc += [f"     {x['class']:8} {x['layer']} / {x['item']}: lock {x['lock']} found {x['found']}" for x in rr]
cc.append("with the first lock, a Kavya record on the right commit would have passed: the wheel and power differences did not block")
for ctx in (0, 12000, 30000):
    a = M.decode_ceiling(m26, "MLX 4-bit (g64)", 307, ctx); b = M.decode_ceiling(m26, "MLX 4-bit (g32)", 307, ctx)
    cc.append(f"context {ctx:6,}: ceiling g64 {a[0]:6.1f} tok/s (planning {a[0] * SHARE:5.1f}), g32 {b[0]:6.1f} (planning {b[0] * SHARE:5.1f}); "
              f"ratio {b[0] / a[0]:.3f} -> {100 * (1 - b[0] / a[0]):.1f}% slower")
r30 = M.decode_ceiling(m26, "MLX 4-bit (g32)", 307, 30000)[0] / M.decode_ceiling(m26, "MLX 4-bit (g64)", 307, 30000)[0]
w64, w32 = m26.weight_bytes("MLX 4-bit (g64)") / GB, m26.weight_bytes("MLX 4-bit (g32)") / GB
rd64, rd32 = m26.read_bytes("MLX 4-bit (g64)") / GB, m26.read_bytes("MLX 4-bit (g32)") / GB
cache30 = M.cache_bytes(m26, 30000) / GB
cc.append(f"hand check: bits per weight 4 + 32/64 = 4.5 and 4 + 32/32 = 5.0; weights {w64:.3f} vs {w32:.3f} GB on disk; "
          f"read per step {rd64:.4f} vs {rd32:.4f} GB; cache at 30k {cache30:.4f} GB")
cc.append(f"  step bytes at 30k: {rd64 + cache30:.4f} vs {rd32 + cache30:.4f} GB; ratio {(rd64 + cache30) / (rd32 + cache30):.4f}")
GAP = 0.14    # case event: Kavya's mean decode at about 30k was 14% below Meera's
unexpl = (1 - GAP) / r30
cc.append(f"observed gap (case event) {GAP:.0%}: speed ratio {1 - GAP:.2f}; group size explains {r30:.3f}; "
          f"unexplained factor {unexpl:.3f} ({100 * (1 - unexpl):.1f}% still to account for: power mode, macOS 15 vs 26, wheel build)")
cc.append(f"Notebookcheck GPU stress stability on battery-like Automatic mode {0.7499:.1%} vs High Power {0.926:.1%} "
          f"(graphics load, S-0120): a ratio of {0.7499 / 0.926:.3f}; a plausible cause, not a measurement of decode")
# the 64 vs 32 effect is weight-share dependent; derive the general form
share_w = rd64 / (rd64 + cache30)
cc.append(f"general form: slowdown = 1 - 1/(1 + s x (5.0/4.5 - 1)) with s = weight share of step bytes; s = {share_w:.4f} -> "
          f"{100 * (1 - 1 / (1 + share_w * (5.0 / 4.5 - 1))):.1f}%; at s = 1 (empty context) {100 * (1 - 4.5 / 5.0):.1f}%")
p_m = M.decode_ceiling(m26, "MLX 4-bit (g64)", 307, 30000)[0] * SHARE
k_meas = p_m * (1 - GAP); k_g32 = M.decode_ceiling(m26, "MLX 4-bit (g32)", 307, 30000)[0] * SHARE
cc.append(f"in speeds: Meera planning {p_m:.1f} tok/s; Kavya at 0.86 = {k_meas:.1f}; group size alone predicts {k_g32:.1f}; residue {k_meas / k_g32:.3f}")
cc.append(f"factors multiply: {r30:.3f} x {unexpl:.3f} = {r30 * unexpl:.3f}; on a log scale group size is ln {r30:.3f} / ln 0.86 = "
          f"{math.log(r30):.4f} / {math.log(0.86):.4f} = {math.log(r30) / math.log(0.86):.0%} of the gap")
cc.append(f"bound: had decode fallen by the full graphics ratio 0.810, Kavya would read {k_g32 * 0.810:.1f} tok/s, a gap of "
          f"{1 - r30 * 0.810:.1%}; she measured 14%, so power mode, macOS and wheel together cost at most {1 - unexpl:.1%}")
for l in cc:
    say("  " + l)
open(os.path.join(OUT, "case_check.txt"), "w").write("\n".join(cc) + "\n")
summary.update(groupsize_ratio_30k=round(r30, 4), unexplained_factor=round(unexpl, 4))

# ---------------------------------------------------------------- E. a synthetic cache tree, scanned for real
say("\nE. CACHE HYGIENE ON A SYNTHETIC TREE (EXECUTED; files are small and random, names synthetic)")
rng = random.Random(20261128)
root = tempfile.mkdtemp(prefix="shlh-cache-")
hf, ol, lm = (os.path.join(root, d) for d in ("hf/hub", "ollama/models", "lmstudio/models"))


def blob(n):
    return rng.randbytes(n)


def put_hf(repo, revs, ref_commit, incomplete=0):
    rdir = os.path.join(hf, repo)
    for d in ("blobs", "refs", "snapshots"):
        os.makedirs(os.path.join(rdir, d), exist_ok=True)
    open(os.path.join(rdir, "refs", "main"), "w").write(ref_commit)
    for commit, files in revs.items():
        sd = os.path.join(rdir, "snapshots", commit); os.makedirs(sd, exist_ok=True)
        for name, data in files.items():
            h = hashlib.sha256(data).hexdigest()
            bp = os.path.join(rdir, "blobs", h)
            if not os.path.exists(bp):
                open(bp, "wb").write(data)
            os.symlink(os.path.relpath(bp, sd), os.path.join(sd, name))
    if incomplete:
        open(os.path.join(rdir, "blobs", "f" * 64 + ".incomplete"), "wb").write(blob(incomplete))


sh1, sh2a, sh2b = blob(6 * MiB), blob(5 * MiB), blob(5 * MiB)
tok, cfg64, cfg32 = blob(300 * 1024), b'{"quantization": {"group_size": 64, "bits": 4}}', b'{"quantization": {"group_size": 32, "bits": 4}}'
c_old, c_new = "7e1c" + "0" * 36, "c03a" + "0" * 36
put_hf("models--synthetic--coder-26b-mlx-4bit",
       {c_old: {"model-00001.safetensors": sh1, "model-00002.safetensors": sh2a, "tokenizer.json": tok, "config.json": cfg64},
        c_new: {"model-00001.safetensors": sh1, "model-00002.safetensors": sh2b, "tokenizer.json": tok, "config.json": cfg32}},
       c_new, incomplete=int(1.5 * MiB))
gguf = blob(8 * MiB)
put_hf("models--synthetic--coder-31b-gguf", {"a" * 40: {"coder-31b-q4.gguf": gguf}}, "a" * 40)
put_hf("models--synthetic--embed-small", {"b" * 40: {"model.safetensors": blob(2 * MiB), "tokenizer.json": tok}}, "b" * 40)
os.makedirs(os.path.join(ol, "blobs")); os.makedirs(os.path.join(ol, "manifests", "registry.example", "library", "coder31b"))
open(os.path.join(ol, "blobs", "sha256-" + hashlib.sha256(gguf).hexdigest()), "wb").write(gguf)
other = blob(3 * MiB)
open(os.path.join(ol, "blobs", "sha256-" + hashlib.sha256(other).hexdigest()), "wb").write(other)
open(os.path.join(ol, "manifests", "registry.example", "library", "coder31b", "latest"), "w").write("{}")
os.makedirs(os.path.join(lm, "synthetic", "coder-31b-gguf")); os.makedirs(os.path.join(lm, "synthetic", "decoy"))
shutil.copy(os.path.join(ol, "blobs", "sha256-" + hashlib.sha256(gguf).hexdigest()), os.path.join(lm, "synthetic", "coder-31b-gguf", "coder-31b-q4.gguf"))
open(os.path.join(lm, "synthetic", "decoy", "same-size-other-head.gguf"), "wb").write(blob(8 * MiB))
near = bytearray(gguf); near[4 * MiB] ^= 0xFF      # same size, same first and last MiB, one byte differs in the middle
open(os.path.join(lm, "synthetic", "decoy", "same-head-and-tail.gguf"), "wb").write(bytes(near))
lines = []
sys.path.insert(0, os.path.join(CODE, "env"))
import cache_report as CR  # noqa: E402
dup = CR.report(hf, ol, lm, out=lines.append, locked={c_old})
lines[-1] = lines[-1].rsplit(";", 1)[0]          # drop the elapsed time so the file is stable between runs
r_hf, e_hf = C.scan_hf(hf)
lines.append(f"size groups with two or more files: {dup.size_groups}; partial-hash groups: {dup.partial_groups}; "
             f"duplicate groups confirmed by full hash: {len(dup.groups)}")
lines.append(f"hub cache: logical {r_hf.logical_bytes / MiB:.2f} MiB counts tokenizer and shard 1 twice; on disk {r_hf.physical_bytes / MiB:.2f} MiB")
for l in lines:
    say("  " + l)
open(os.path.join(OUT, "cache_report.txt"), "w").write("\n".join(lines) + "\n")
buf = os.urandom(256 * MiB); t0 = time.perf_counter(); hashlib.sha256(buf).hexdigest(); rate = 256 / (time.perf_counter() - t0)
shutil.rmtree(root)
say(f"  sha256 throughput in this container: {rate:,.0f} MiB/s (varies by run; Chapter 4 recorded about 1,052)")
summary.update(tree_reclaimable_mib=round(dup.reclaimable_bytes / MiB, 2), tree_hashed_mib=round(dup.bytes_hashed / MiB, 2))

# ---------------------------------------------------------------- F. a developer's cache at full size (arithmetic)
say("\nF. A DEVELOPER CACHE AT FULL SIZE (synthetic inventory; sizes from Chapter 9's weight arithmetic)")
w31 = {m.name: m for m in D.MODELS}["Gemma 4 31B"].weight_bytes("MLX 4-bit (g64)")
inv = [  # store, item, bytes, copies_of (key for duplicates), note
    ("huggingface", "Gemma 4 26B-A4B MLX 4-bit, g64 revision no branch names (pinned by the lock)", w64 * GB, "g26-64", "keep"),
    ("huggingface", "Gemma 4 26B-A4B MLX 4-bit, main (g32, not in the lock)", w32 * GB, "g26-32", "remove"),
    ("huggingface", "Gemma 4 31B, 4-bit GGUF (assumed 4.5 bits/weight)", w31, "g31-gguf", "keep"),
    ("ollama", "same GGUF, imported", w31, "g31-gguf", "duplicate"),
    ("lmstudio", "same GGUF, imported", w31, "g31-gguf", "duplicate"),
    ("huggingface", "interrupted download (.incomplete)", 6.0 * GB, "inc", "prune"),
    ("huggingface", "small models, tokenizers, embeddings", 3.2 * GB, "small", "keep"),
]
tot = sum(x[2] for x in inv)
reclaim = sum(x[2] for x in inv if x[4] in ("prune", "duplicate", "remove"))
with open(os.path.join(OUT, "inventory.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["store", "item", "gb", "status"])
    for s, it, b, k, st in inv:
        w.writerow([s, it, round(b / GB, 3), st]); say(f"  {s:11} {b / GB:7.2f} GB  {st:9} {it}")
say(f"  total {tot / GB:.2f} GB; reclaimable {reclaim / GB:.2f} GB ({reclaim / tot:.1%})")
same_size = [x for x in inv if x[3] == "g31-gguf"]
staged = 2 * MiB * len(same_size) + sum(x[2] for x in same_size)
say(f"  full hash of every file: {tot / GB:.1f} GB -> {C.hash_seconds(tot, rate):.0f} s at {rate:,.0f} MiB/s "
    f"(hashing-bound; a slower disk makes both figures larger in the same proportion)")
say(f"  staged: only the three equal-size GGUF copies reach stage 3: {staged / GB:.2f} GB -> {C.hash_seconds(staged, rate):.0f} s "
    f"({staged / tot:.1%} of the bytes)")
say(f"  hand check: 3 x {w31 / GB:.3f} GB = {3 * w31 / GB:.2f} GB of identical files; keeping one frees {2 * w31 / GB:.2f} GB")
say(f"  hf cache prune would delete the locked g64 revision ({w64:.3f} GB); re-fetching and re-hashing it takes "
    f"{C.hash_seconds(w64 * GB, rate):.0f} s of hashing alone at {rate:,.0f} MiB/s, plus the download")
say(f"  naive tidy-up (prune detached + drop duplicates + incomplete, keep main): {(w64 + 2 * w31 / GB + 6.0):.2f} GB freed, but the locked revision is gone")
summary.update(inventory_total_gb=round(tot / GB, 2), inventory_reclaimable_gb=round(reclaim / GB, 2))

# ---------------------------------------------------------------- G. vm_stat
say("\nG. READING MEMORY ON A MAC (parsers EXECUTED on vm_stat-format text; counter values synthetic)")
FIX = os.path.join(CODE, "tests", "fixtures")
vt = open(os.path.join(FIX, "vm_stat_m5pro48_loaded.txt")).read()
vm = V.parse_vm_stat(vt); s = vm.summary
gl = [f"page size read from header: {vm.page_size} bytes"]
for k in ("free_gb", "speculative_gb", "inactive_gb", "purgeable_gb", "active_gb", "wired_gb", "compressor_gb",
          "stored_in_compressor_gb", "file_backed_gb", "anonymous_gb", "reclaimable_gb"):
    gl.append(f"  {k:24} {s[k]:7.2f} GB")
gl.append(f"  compression ratio stored/occupied {s['compression_ratio']:.2f}")
bug = V.parse_vm_stat(vt, assume_page_size=4096).summary
gl.append(f"same text read with 4 KiB pages: free {bug['free_gb']:.2f} GB, reclaimable {bug['reclaimable_gb']:.2f} GB "
          f"(x{s['reclaimable_gb'] / bug['reclaimable_gb']:.0f} too small)")
fp = vm.pages["Pages free"]
gl.append(f"hand check: {fp:,} pages x 16,384 B = {fp * 16384:,} B = {fp * 16384 / GB:.2f} GB")
second = M.fit(m26, "MLX 4-bit (g64)", 48, 30000).need_gb
TOT48 = 48 * 2 ** 30 / GB   # Apple's "48 GB" is 48 GiB of DRAM
h = V.headroom_for_model(vm, TOT48, second, 6)
gl.append(f"a second model needing {second:.2f} GB (Gemma 4 26B-A4B at 30k, Chapter 9): reclaimable {h['reclaimable_gb']:.2f} GB, "
          f"left {h['left_gb']:.2f} GB -> {h['verdict']}; wired {s['wired_gb']:.2f} GB = {s['wired_gb'] * GB / 2 ** 30:.2f} GiB, {h['wired_share']:.1%} of 48 GiB")
vp = V.parse_vm_stat(open(os.path.join(FIX, "vm_stat_m5pro24_pressure.txt")).read()).summary
gl.append(f"Nilgiri 24 GB laptop under pressure (fixture): free {vp['free_gb']:.2f} GB, compressor {vp['compressor_gb']:.2f} GB, "
          f"swapouts since boot {vp['swapouts_gb']:.2f} GB, reclaimable {vp['reclaimable_gb']:.2f} GB")
left24 = vp["reclaimable_gb"] - second
gl.append(f"  the same {second:.2f} GB model on it exceeds reclaimable memory by {-left24:.2f} GB; its weights alone ({w64:.3f} GB) by {w64 - vp['reclaimable_gb']:.2f} GB; "
          f"model share of 24 GiB ({24 * 2 ** 30 / GB:.2f} GB) {second / (24 * 2 ** 30 / GB):.0%}")
sw = V.parse_swapusage("vm.swapusage: total = 4096.00M  used = 2871.25M  free = 1224.75M  (encrypted)")
gl.append(f"sysctl vm.swapusage fixture: used {sw['used_mib']:.2f} MiB = {sw['used_mib'] * MiB / GB:.2f} GB of {sw['total_mib'] * MiB / GB:.2f} GB ({sw['used_mib'] / sw['total_mib']:.0%})")
bugg = 12.86 - 3.22
gl.append(f"4 KiB error on the 48 GB fixture: {s['reclaimable_gb']:.2f} - {bug['reclaimable_gb']:.2f} = {s['reclaimable_gb'] - bug['reclaimable_gb']:.2f} GB understated")
for l in gl:
    say("  " + l)
open(os.path.join(OUT, "vmstat.txt"), "w").write("\n".join(gl) + "\n")
summary.update(fixture_reclaimable_gb=round(s["reclaimable_gb"], 2), second_model_need_gb=round(second, 2))

# ---------------------------------------------------------------- H. second settings
say("\nH. NILGIRI AND ALDERMOOR (synthetic)")
ssd, keep_free = 512, 0.15
models_gb = 3 * w31 / GB + w64 + w32
say(f"  Nilgiri: 512 GB SSD laptops (assumption), 15% kept free for macOS updates and swap = {ssd * keep_free:.1f} GB; "
    f"one developer's model stores {models_gb:.1f} GB (same GGUF in three tools plus two Gemma 26B revisions)")
say(f"    after keeping one GGUF copy and the main revision: {w31 / GB + w32:.1f} GB; saved {models_gb - (w31 / GB + w32):.1f} GB")
# Aldermoor: transfer volume of a wheelhouse = installed size of the pinned packages, measured in this container
import importlib.metadata as md
inst = 0; missing = []
for n in pins:
    try:
        dist = md.distribution(n)
    except md.PackageNotFoundError:
        missing.append(n); continue
    for f in dist.files or []:
        p = dist.locate_file(f)
        try:
            inst += os.path.getsize(p)
        except OSError:
            pass
say(f"  Aldermoor: observed installed-file logical sum for available distributions {inst / MiB:.1f} MiB; missing {missing}. This is not wheelhouse transfer size or an upper bound.")
summary.update(aldermoor_installed_mib=round(inst / MiB, 1) if not missing else None,
               observed_partial_installed_mib=round(inst / MiB, 1), missing_distributions=missing)

open(os.path.join(OUT, "derived.txt"), "w").write("\n".join(L) + "\n")
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("\n".join(L))
