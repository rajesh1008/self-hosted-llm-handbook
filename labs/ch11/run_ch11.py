"""Lab 11.1 (tier T0): Ollama's store, Modelfiles, timings and memory arithmetic, checked in a Linux container.

Run from 04-code/:  python3 labs/ch11/run_ch11.py
Outputs: runs/ch11/{derived.txt, names.csv, store.txt, lint.txt, timings.csv, memory.csv, keepalive.csv,
         concurrency.csv, summary.json}

EXECUTED here: name parsing; a synthetic content-addressed store built, listed, verified, re-tagged and
corrupted on purpose; the three persona Modelfiles written, parsed back and linted; the timing arithmetic on
response JSON in the documented field format; memory, keep-alive, concurrency and ceiling arithmetic with the
Chapter 9 calculator. SYNTHETIC: the response JSON values (constructed to illustrate the arithmetic, not
recorded from a server), the weights blobs (small stand-ins), every Saffron, Nilgiri and Aldermoor figure.
Nothing here ran Ollama or touched a Mac.
"""
import csv, json, math, os, random, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.ollama import store as S, modelfile as MF, serve as SV
from shlh.mac import capacity as M
from shlh.synth import mac_data as D

OUT = os.path.join(CODE, "runs", "ch11"); os.makedirs(OUT, exist_ok=True)
MFDIR = os.path.join(CODE, "local", "ollama", "modelfiles"); os.makedirs(MFDIR, exist_ok=True)
L = []; say = L.append
GB, GiB = 1e9, 2 ** 30
summary = {}
MODELS = {m.name: m for m in D.MODELS}
G20, G26, G31, Q36 = MODELS["gpt-oss-20b"], MODELS["Gemma 4 26B-A4B"], MODELS["Gemma 4 31B"], MODELS["Qwen3.6-35B-A3B"]
FMT = {"gpt-oss-20b": "MXFP4 (g32)", "Gemma 4 26B-A4B": "MLX 4-bit (g64)", "Gemma 4 31B": "MLX 4-bit (g64)",
       "Qwen3.6-35B-A3B": "MLX 4-bit (g64)"}

# ---------------------------------------------------------------- A. names
say("A. MODEL NAMES AND WHERE THEY LIVE ON DISK (defaults: registry.ollama.ai / library / latest)")
names = ["gemma4", "gemma4:26b", "saffron/triage:v1", "mirror.aldermoor.example/eval/gemma4:31b-q4", "qwen3.6:35b-a3b"]
with open(os.path.join(OUT, "names.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["typed", "full", "manifest path (relative to the models directory)"])
    for n in names:
        p = S.parse_name(n)
        rel = os.path.relpath(S.manifest_path("models", p), "models")
        w.writerow([n, str(p), rel]); say(f"  {n:46} -> {str(p):56} manifests/{rel.split('manifests/')[-1]}")
assert str(S.parse_name("gemma4")) == "registry.ollama.ai/library/gemma4:latest"

# ---------------------------------------------------------------- B. the store
say("")
say("B. A SYNTHETIC STORE: THREE BASES, THREE PERSONAS, ONE RE-PUBLISHED TAG, ONE CORRUPTED BLOB")
tmp = tempfile.mkdtemp(prefix="ollama-store-")
root = os.path.join(tmp, "models")
rng = random.Random(20261128)
KiB = 1024
def fake(n_kib):  # stand-in weights: random bytes, so every blob digest is distinct
    return bytes(rng.getrandbits(8) for _ in range(n_kib * KiB))
bases = {"gpt-oss:20b": fake(130), "gemma4:26b": fake(160), "qwen3.6:35b-a3b": fake(200)}
base_digest = {}
for tag, w in bases.items():
    base_digest[tag] = S.write_manifest(root, S.parse_name(tag), [("model", w), ("license", b"licence text " + tag.encode()),
                                                                  ("template", b"{{ .Prompt }}")])
persona_src = {}
PERSONAS = {
    "saffron/triage:v1": ("gpt-oss:20b", "triage"),
    "saffron/drafter:v1": ("gemma4:26b", "drafter"),
    "saffron/coder:v1": ("qwen3.6:35b-a3b", "coder"),
}
for pname, (base, kind) in PERSONAS.items():
    man, _ = S.read_manifest(root, S.parse_name(base))
    wdig = next(l["digest"] for l in man["layers"] if l["mediaType"].endswith("model"))
    with open(S.blob_path(root, wdig), "rb") as fh:
        weights = fh.read()
    S.write_manifest(root, S.parse_name(pname), [("model", weights), ("system", f"persona {kind}".encode()),
                                                 ("params", json.dumps({"num_ctx": 8192}).encode())])
acct = S.store_accounting(root)
say(f"  tags in store: {len(S.list_models(root))}; apparent bytes {acct['apparent']:,}; on disk {acct['on_disk']:,}; "
    f"ratio {acct['apparent'] / acct['on_disk']:.2f}")
freed = S.freed_by_removing(root, S.parse_name("saffron/coder:v1"))
say(f"  removing saffron/coder:v1 frees {freed:,} bytes (its system and params layers; the weights blob is shared)")
# real-size version of the same accounting
real = {"gpt-oss-20b": G20.weight_bytes(FMT["gpt-oss-20b"]) / GB, "Gemma 4 26B-A4B": G26.weight_bytes(FMT["Gemma 4 26B-A4B"]) / GB,
        "Qwen3.6-35B-A3B": Q36.weight_bytes(FMT["Qwen3.6-35B-A3B"]) / GB}
app_real, disk_real = 2 * sum(real.values()), sum(real.values())
say(f"  at real sizes (planning formats): bases {', '.join(f'{k} {v:.2f} GB' for k, v in real.items())}")
say(f"  'ollama list' style sum over six tags {app_real:.2f} GB; unique blobs on disk {disk_real:.2f} GB")
summary["store_real_apparent_gb"] = round(app_real, 2); summary["store_real_disk_gb"] = round(disk_real, 2)
# tag moves
old = base_digest["gemma4:26b"]
new = S.write_manifest(root, S.parse_name("gemma4:26b"), [("model", fake(160)), ("license", b"licence text gemma4:26b"),
                                                          ("template", b"{{ .Prompt }}")])
say(f"  gemma4:26b re-published under the same tag: manifest digest {old[:19]}... -> {new[:19]}...; "
    f"a lock that pinned the digest fails, a lock that pinned the tag passes silently")
acct2 = S.store_accounting(root)
old_w = next(l["digest"] for l in S.read_manifest(root, S.parse_name("saffron/drafter:v1"))[0]["layers"] if l["mediaType"].endswith("model"))
new_w = next(l["digest"] for l in S.read_manifest(root, S.parse_name("gemma4:26b"))[0]["layers"] if l["mediaType"].endswith("model"))
say(f"  after the re-publish: saffron/drafter:v1 still references the old weights blob ({old_w != new_w}); "
    f"referenced only by the persona now: {sorted(acct2['refs'][old_w]) == ['registry.ollama.ai/saffron/drafter:v1']}; "
    f"orphaned blobs {len(acct2['orphans'])}; on disk {acct2['on_disk']:,} bytes (was {acct['on_disk']:,})")
# verification and corruption
v_ok = S.verify(root, S.parse_name("saffron/triage:v1"))
man, _ = S.read_manifest(root, S.parse_name("saffron/triage:v1"))
wdig = next(l["digest"] for l in man["layers"] if l["mediaType"].endswith("model"))
bp = S.blob_path(root, wdig)
with open(bp, "r+b") as fh:
    fh.seek(4096); b = fh.read(1); fh.seek(4096); fh.write(bytes([b[0] ^ 1]))
v_bad = S.verify(root, S.parse_name("saffron/triage:v1"))
v_base = S.verify(root, S.parse_name("gpt-oss:20b"))
say(f"  verify saffron/triage:v1 before: ok={v_ok.ok}; after flipping one bit: ok={v_bad.ok}, corrupt layers {len(v_bad.corrupt)}; "
    f"gpt-oss:20b, which shares the blob, also ok={v_base.ok}")
with open(os.path.join(OUT, "store.txt"), "w") as fh:
    for n in S.list_models(root):
        vv = S.verify(root, n)
        fh.write(f"{n.short:24} manifest {vv.manifest_digest[:23]}... layers {vv.layers} ok={vv.ok}\n")
shutil.rmtree(tmp)
summary["store_ratio_synthetic"] = round(acct["apparent"] / acct["on_disk"], 2)

# ---------------------------------------------------------------- C. Modelfiles
say("")
say("C. THREE PERSONA MODELFILES (the chapter's artefact), ROUND TRIP AND LINT")
TRIAGE_SYS = ("You route Indian tax notices for Saffron Ledger. Read the notice and reply with JSON only: "
              "{\"queue\": one of [\"gst\", \"income_tax\", \"tds\", \"other\"], \"deadline\": \"YYYY-MM-DD\" or null, "
              "\"confidence\": number between 0 and 1}. Never add text outside the JSON.")
DRAFT_SYS = ("You draft client emails for Saffron Ledger staff. Write in plain British English, under 180 words, "
             "with no promises about outcomes or dates the staff member has not given you. End with the staff member's name.")
CODE_SYS = ("You help Saffron Ledger engineers with Python and shell in the platform repository. Prefer the standard "
            "library and the packages already pinned in pyproject.toml. Show diffs, not whole files.")
files = {
    "triage.Modelfile": MF.Modelfile(from_=["gpt-oss:20b"], requires="0.40.17",
        parameters=[("num_ctx", 8192), ("num_predict", 384), ("temperature", 0.0), ("seed", 7)],
        system=TRIAGE_SYS, comments=["Saffron Ledger persona: tax-notice triage (synthetic case). Development stand-in",
                                     "for the serverless gpt-oss-120b of ADR-0001: same tokenizer family and template.",
                                     "Pin the base manifest digest in env/models.lock.json; FROM names the tag only."]),
    "drafter.Modelfile": MF.Modelfile(from_=["gemma4:26b"], requires="0.40.17",
        parameters=[("num_ctx", 8192), ("num_predict", 400), ("temperature", 0.6), ("top_p", 0.9), ("seed", 11)],
        system=DRAFT_SYS, comments=["Saffron Ledger persona: client email drafting (synthetic case). Internal use only:",
                                    "the Gemma licence clears internal pipelines under Leena Kapoor's rule (Chapter 6)."]),
    "coder.Modelfile": MF.Modelfile(from_=["qwen3.6:35b-a3b"], requires="0.40.17",
        parameters=[("num_ctx", 32768), ("num_predict", 1024), ("temperature", 0.2), ("seed", 3), ("top_k", 20)],
        system=CODE_SYS, comments=["Saffron Ledger persona: coding helper for the 48 GB standard laptop (synthetic case)."]),
}
with open(os.path.join(OUT, "lint.txt"), "w") as fh:
    for fn, mf in files.items():
        text = MF.write(mf)
        with open(os.path.join(MFDIR, fn), "w") as g:
            g.write(text)
        back = MF.parse(text)
        same = (back.params() == mf.params() and back.system == mf.system and back.from_ == mf.from_)
        hits = MF.lint(back)
        say(f"  {fn:18} round trip identical: {same}; lint findings: {len(hits)}")
        fh.write(f"{fn}: {len(hits)} findings\n")
naive = MF.parse('FROM gemma4\nPARAMETER temperature 0.7\nPARAMETER num_tokens 300\nSYSTEM """Draft emails."""\n')
hits = MF.lint(naive)
with open(os.path.join(OUT, "lint.txt"), "a") as fh:
    fh.write("naive (FROM gemma4; temperature 0.7; num_tokens 300):\n")
    for code, msg in hits:
        fh.write(f"  {code} {msg}\n"); say(f"  naive Modelfile {code}: {msg}")
summary["naive_lint_findings"] = len(hits)

# ---------------------------------------------------------------- D. timings
say("")
say("D. WHAT THE DURATIONS IN A RESPONSE MEAN (response JSON constructed in the documented format: SYNTHETIC)")
cold = {"total_duration": 9_312_000_000, "load_duration": 7_480_000_000, "prompt_eval_count": 1850,
        "prompt_eval_duration": 1_210_000_000, "eval_count": 46, "eval_duration": 580_000_000}
warm = {"total_duration": 1_884_000_000, "load_duration": 21_000_000, "prompt_eval_count": 1850,
        "prompt_eval_duration": 1_240_000_000, "eval_count": 46, "eval_duration": 575_000_000}
cached = {"total_duration": 812_000_000, "load_duration": 19_000_000, "prompt_eval_count": 1850,
          "prompt_eval_duration": 168_000_000, "eval_count": 46, "eval_duration": 579_000_000}
rows = []
for label, r, cached_tok in (("cold", cold, 0), ("warm", warm, 0), ("warm, 1,600-token prefix cached", cached, 1600)):
    t = SV.timing(r)
    naive_rate = t.prompt_tokens / t.prompt_s
    rows.append([label, round(t.load_s, 3), round(t.prompt_s, 3), round(t.decode_s, 3), round(t.other_s, 3),
                 round(t.ttft_s, 3), round(t.decode_tok_s, 1), round(naive_rate), round(t.prompt_tok_s(cached_tok))])
    say(f"  {label:34} load {t.load_s:5.2f} s  prompt {t.prompt_s:5.3f} s  decode {t.decode_s:5.3f} s  other {t.other_s:5.3f} s  "
        f"TTFT {t.ttft_s:5.2f} s  decode {t.decode_tok_s:5.1f} tok/s  prompt rate naive {naive_rate:7,.0f}  true {t.prompt_tok_s(cached_tok):6,.0f} tok/s")
with open(os.path.join(OUT, "timings.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["case", "load_s", "prompt_s", "decode_s", "other_s", "ttft_s", "decode_tok_s",
                                    "prompt_tok_s_naive", "prompt_tok_s_uncached"]); w.writerows(rows)
t = SV.timing(warm)
say(f"  hand check (warm): 1,850 / 1.240 = {1850 / 1.240:,.0f} tok/s prompt; 46 / 0.575 = {46 / 0.575:.1f} tok/s decode; "
    f"other = 1.884 - 0.021 - 1.240 - 0.575 = {t.other_s:.3f} s")
say(f"  cached case: naive 1,850 / 0.168 = {1850 / 0.168:,.0f} tok/s overstates the true 250 / 0.168 = {250 / 0.168:,.0f} tok/s "
    f"by {1850 / 250:.1f}x")
summary["naive_prompt_rate_overstatement"] = round(1850 / 250, 2)

# ---------------------------------------------------------------- E. memory
say("")
say("E. DEFAULT CONTEXT, PARALLEL SLOTS AND MEMORY (cache BF16; weights in planning formats; reserves as Chapter 9)")
say("  default num_ctx: Modelfile reference 2,048; FAQ 4,096; context-length page by memory tier (4k/32k/256k)")
for gib in (24, 36, 48, 96, 128):
    say(f"    tier rule at {gib:3} GiB -> {SV.default_ctx('tier', gib):,}")
with open(os.path.join(OUT, "memory.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["model", "num_ctx", "parallel", "weights_gb", "cache_gb", "need_gb",
                                    "fits_48GB", "fits_128GB", "fits_24GB"])
    for m in (G20, G26, G31, Q36):
        wgb = m.weight_bytes(FMT[m.name]) / GB
        for ctx in (4096, 8192, 32768, 262144):
            for par in (1, 2, 4):
                c = SV.reserved_cache_bytes(m.attn, ctx, par) / GB
                need = wgb + c + 1.0
                fits = {mem: M.fit(m, FMT[m.name], mem, ctx * par // par, par).verdict == "fits" for mem in (24, 48, 128)}
                w.writerow([m.name, ctx, par, round(wgb, 2), round(c, 2), round(need, 2), fits[48], fits[128], fits[24]])
for m in (G20, G26, G31, Q36):
    wgb = m.weight_bytes(FMT[m.name]) / GB
    c1 = SV.reserved_cache_bytes(m.attn, 262144, 1) / GB; c4 = SV.reserved_cache_bytes(m.attn, 262144, 4) / GB
    c8k = SV.reserved_cache_bytes(m.attn, 8192, 1) / GB
    say(f"  {m.name:17} weights {wgb:5.2f} GB | cache at 8k x1 {c8k:5.2f} GB | 256k x1 {c1:6.2f} GB | 256k x4 {c4:6.2f} GB")
# Kavya's pilot machine (case event): drafter and coder loaded at the 256k tier default, parallel 2 each
k_par = 2
kav = []
for m in (G26, Q36):
    wgb = m.weight_bytes(FMT[m.name]) / GB
    c = SV.reserved_cache_bytes(m.attn, 262144, k_par) / GB
    kav.append((m.name, wgb, c))
tot = sum(w_ + c_ for _, w_, c_ in kav) + 2 * 1.0
lim = M.gpu_limit_gb(128)
say(f"  128 GB pilot machine (synthetic planning check): drafter + coder at num_ctx 262,144 x parallel {k_par}: "
    + "; ".join(f"{n} {w_:.2f} + {c_:.2f} GB" for n, w_, c_ in kav) + f"; total with 1 GB overhead each {tot:.2f} GB vs "
    f"GPU limit {lim:.0f} GB at f = 0.75 and {128 - 13:.0f} GB left after the 13 GB of planning reserves")
kav_fixed = sum(m.weight_bytes(FMT[m.name]) / GB + SV.reserved_cache_bytes(m.attn, ctx, 1) / GB + 1.0
                for m, ctx in ((G26, 8192), (Q36, 32768)))
say(f"  same two personas at their Modelfile num_ctx (8,192 and 32,768) x parallel 1: {kav_fixed:.2f} GB")
summary["pilot128_default_gb"] = round(tot, 2); summary["pilot128_fixed_gb"] = round(kav_fixed, 2)
# Saffron standard laptop, coder persona alone
for par in (1, 2, 4):
    fz = M.fit(Q36, FMT[Q36.name], 48, 32768, par)
    say(f"  48 GB standard laptop, coder at 32,768 x {par}: need {fz.need_gb:.2f} GB, system left {fz.system_left_gb:.2f} GB -> {fz.verdict}")
say("  Rohan Desai's 48 GB standard laptop (synthetic event): Gemma 4 31B under each reading of the default, OLLAMA_NUM_PARALLEL=2")
for label, ctx in (("Modelfile reference", 2048), ("FAQ", 4096), ("tier rule (36 GB = 33.53 GiB)", 32768),
                   ("counterfactual reported capacity >=48 GiB", 262144)):
    for par in (1, 2):
        fz = M.fit(G31, FMT[G31.name], 48, ctx, par)
        say(f"    {label:42} num_ctx {ctx:7,} x {par}: cache {fz.cache_gb:6.2f} GB, need {fz.need_gb:6.2f} GB, "
            f"GPU spare {fz.spare_gb:6.2f} GB, system left {fz.system_left_gb:6.2f} GB -> {fz.verdict}")
        summary[f"rohan_{ctx}_{par}_need_gb"] = round(fz.need_gb, 2)

# ---------------------------------------------------------------- F. keep-alive
say("")
say("F. KEEP-ALIVE: RELOADS AGAINST RESIDENT MEMORY (Poisson arrivals; cold load = weights / drive rate)")
READ_GBS = 5.0   # case assumption: sustained internal SSD read for a large file; Lab 11.2 Part B measures it
with open(os.path.join(OUT, "keepalive.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["requests_per_hour", "keep_alive_min", "reloads_per_hour", "resident_share",
                                    "drafter_load_s_lower_bound", "reload_seconds_per_hour"])
    wd = G26.weight_bytes(FMT[G26.name]) / GB
    ld = SV.load_seconds(wd, READ_GBS)
    for rph in (2, 6, 12, 30, 60):
        for k in (5, 30, 120):
            rl = SV.reloads_per_hour(rph, k); sh = SV.resident_share(rph, k)
            w.writerow([rph, k, round(rl, 3), round(sh, 3), round(ld, 2), round(rl * ld, 2)])
            if k in (5, 30):
                say(f"  {rph:3} req/h  keep-alive {k:3} min: reloads {rl:5.2f}/h, resident {sh:5.1%} of the hour, "
                    f"reload time {rl * ld:5.2f} s/h (drafter cold load >= {ld:.2f} s)")
lam = 6 / 60
say(f"  hand check at 6 req/h, 5 min: lam = 0.1/min, e^(-0.5) = {math.exp(-0.5):.4f}, reloads = 6 x {math.exp(-0.5):.4f} = {6 * math.exp(-0.5):.2f}/h")
summary["reloads_6ph_5min"] = round(SV.reloads_per_hour(6, 5), 2)

# ---------------------------------------------------------------- G. three loaded models
say("")
say("G. OLLAMA_MAX_LOADED_MODELS (default 3 per GPU) ON THE 48 GB STANDARD LAPTOP, EACH PERSONA AT ITS OWN num_ctx")
need3 = 0
for m, ctx in ((G20, 8192), (G26, 8192), (Q36, 32768)):
    n = SV.resident_need_gb(m.weight_bytes(FMT[m.name]) / GB, m.attn, ctx, 1)
    need3 += n; say(f"  {m.name:17} at {ctx:6,}: {n:5.2f} GB")
left3 = 48 - need3 - 12
say(f"  all three resident: {need3:.2f} GB; with 12 GB of macOS and application reserves the machine has {left3:.2f} GB left "
    f"({'fits' if left3 >= 0 else 'does not fit'}); GPU limit at f = 0.75 is {M.gpu_limit_gb(48):.0f} GB")
summary["three_resident_gb"] = round(need3, 2)

# ---------------------------------------------------------------- H. concurrency
say("")
say("H. PARALLEL REQUESTS ON ONE MAC: PER-REQUEST AND AGGREGATE DECODE CEILINGS (planning share 0.791, M5 Pro 307 GB/s)")
with open(os.path.join(OUT, "concurrency.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["model", "context", "parallel", "per_request_tok_s", "aggregate_tok_s", "step_ms"])
    for m in (G26, G31):
        for par in (1, 2, 4, 8):
            per, agg, step = SV.aggregate_decode(m, FMT[m.name], 307, 8192, par, 0.791)
            w.writerow([m.name, 8192, par, round(per, 1), round(agg, 1), round(step, 2)])
            say(f"  {m.name:17} 8k context, {par} parallel: {per:6.1f} tok/s each, {agg:6.1f} aggregate, step {step:5.2f} ms")
p1 = SV.aggregate_decode(G31, FMT[G31.name], 307, 8192, 1, 0.791); p4 = SV.aggregate_decode(G31, FMT[G31.name], 307, 8192, 4, 0.791)
say(f"  dense Gemma 4 31B: four parallel requests give {p4[1] / p1[1]:.2f}x the aggregate at {p4[0] / p1[0]:.0%} of the single-request speed")
q1 = SV.aggregate_decode(G26, FMT[G26.name], 307, 8192, 1, 0.791); q4 = SV.aggregate_decode(G26, FMT[G26.name], 307, 8192, 4, 0.791)
say(f"  MoE Gemma 4 26B-A4B: four parallel give {q4[1] / q1[1]:.2f}x aggregate at {q4[0] / q1[0]:.0%} of single speed "
    f"(each extra sequence touches other experts)")
summary["g31_par4_aggregate_x"] = round(p4[1] / p1[1], 2); summary["g26_par4_aggregate_x"] = round(q4[1] / q1[1], 2)
# queue
t1 = SV.aggregate_decode(G20, FMT[G20.name], 307, 2048, 1, 0.791)
svc = 46 / t1[0] + 1850 / 1492   # one triage request: 46 tokens at the gpt-oss-20b ceiling plus 1,850 prompt tokens at section D's warm rate
say(f"  OLLAMA_MAX_QUEUE 512: triage requests one at a time on gpt-oss-20b take about {svc:.2f} s each (46 tokens at the "
    f"{t1[0]:.0f} tok/s ceiling + 1,850 prompt tokens at 1,492 tok/s); a full queue takes {512 * svc / 60:.1f} min to drain")
summary["queue_drain_min"] = round(512 * svc / 60, 1)

# ---------------------------------------------------------------- I. the MLX claim
say("")
say("I. OLLAMA 0.19 MLX CLAIM AGAINST THE BANDWIDTH CEILING (vendor figures S-0148; model shape: Qwen3.6-35B-A3B as a proxy)")
bw = 546  # M4 Max as listed in the llama.cpp community table (S-0118); Alan West's reproduction used an M4 Max 64 GB (S-0152)
for bits_label, fmt in (("NVFP4 or 4-bit affine, 4.5 bits", "MLX 4-bit (g64)"),):
    rb = Q36.read_bytes(fmt, 1) / GB
    ceil = 1 / ((Q36.read_bytes(fmt, 1) + M.cache_bytes(Q36, 2048, 1)) / (bw * GB))
    say(f"  bytes read per token at batch 1 ({bits_label}): {rb:.2f} GB; ceiling at {bw} GB/s and 2k context: {ceil:.0f} tok/s")
    for label, v in (("0.18 (Q4_K_M, llama.cpp engine)", 58), ("0.19 (NVFP4, MLX engine)", 112), ("0.19 int4 (MLX)", 134)):
        say(f"    {label:34} {v:4} tok/s = {v / ceil:5.1%} of the ceiling")
    summary["mlx_ceiling_tok_s"] = round(ceil)
for qbits in (4.5, 4.85, 5.0):
    say(f"  if Q4_K_M cost {qbits} bits per weight, bytes alone explain a speed ratio of {qbits / 4.5:.2f}x; the reported ratio is {112 / 58:.2f}x")
say(f"  so at least {112 / 58 / (5.0 / 4.5):.2f}x of the 1.93x comes from the engine, not the format (bound uses 5.0 bits)")

# ---------------------------------------------------------------- J. Nilgiri
say("")
say("J. NILGIRI LABS: DIFF SUMMARIES AGAINST A 4,096-TOKEN DEFAULT (synthetic diff sizes, lognormal, seed 1106)")
r2 = random.Random(1106)
diffs = [int(math.exp(r2.gauss(math.log(2600), 0.7))) for _ in range(2000)]
inst = 350; out_tok = 200
over = sum(1 for d in diffs if d + inst + out_tok > 4096)
over32 = sum(1 for d in diffs if d + inst + out_tok > 32768)
p95 = sorted(diffs)[int(0.95 * len(diffs))]
say(f"  2,000 diffs: median {sorted(diffs)[1000]:,} tokens, 95th percentile {p95:,}; with {inst} instruction and {out_tok} output tokens, "
    f"{over} ({over / len(diffs):.1%}) exceed 4,096; {over32} exceed 32,768")
mu, sg = math.log(2600), 0.7
z = (math.log(4096 - inst - out_tok) - mu) / sg
say(f"  closed form: P(D > {4096 - inst - out_tok}) = 1 - Phi(({math.log(4096 - inst - out_tok):.3f} - {mu:.3f}) / {sg}) = "
    f"1 - Phi({z:.3f}) = {0.5 * math.erfc(z / math.sqrt(2)):.1%}")
need_ctx = 1
while need_ctx < p95 + inst + out_tok:
    need_ctx *= 2
say(f"  a num_ctx covering the 95th percentile with instructions and output: {p95 + inst + out_tok:,} -> next power of two {need_ctx:,}")
summary["nilgiri_over_4k_share"] = round(over / len(diffs), 3)
say("  default on Nilgiri's 24 GB laptops: FAQ 4,096; tier rule 4,096 for decimal 18 GB or 24 GB, "
    "32,768 counterfactually at reported 24 GiB")
D8 = MODELS["8B-class dense"]
for ctx in (4096, 8192, 16384):
    fz = M.fit(D8, "MLX 4-bit (g64)", 24, ctx, 1)
    rule = fz.need_gb <= 24 - 12
    say(f"  8B-class dense at 4.5 bits, num_ctx {ctx:6,}: need {fz.need_gb:5.2f} GB; Nilgiri rule (<= 24 - 12 = 12 GB) {'met' if rule else 'broken'}")
g20 = M.fit(G20, FMT[G20.name], 24, 4096, 1)
say(f"  gpt-oss-20b even at 4,096 needs {g20.need_gb:.2f} GB, over the 12 GB rule: diff summaries stay on the 8B class or move to the box")

# ---------------------------------------------------------------- K. Aldermoor
say("")
say("K. ALDERMOOR: IMPORTING INTO AN AIR-GAPPED STORE WITHOUT A REGISTRY (synthetic files)")
tmp = tempfile.mkdtemp(prefix="ollama-airgap-")
root = os.path.join(tmp, "models")
weights = bytes(rng.getrandbits(8) for _ in range(96 * KiB))
signed = {"weights.gguf": S.sha256_bytes(weights)}            # the signed transfer manifest (Chapter 4) lists file hashes
md = S.write_manifest(root, S.parse_name("mirror.aldermoor.example/eval/gemma4:31b-q4"),
                      [("model", weights), ("license", b"Apache-2.0 text as mirrored")])
man, _ = S.read_manifest(root, S.parse_name("mirror.aldermoor.example/eval/gemma4:31b-q4"))
wd = next(l["digest"] for l in man["layers"] if l["mediaType"].endswith("model"))
say(f"  weights blob digest equals the signed manifest's sha256 of the transferred file: {wd == signed['weights.gguf']}")
say(f"  so the change board's existing hash list identifies the blob without trusting the tool that imported it")
shutil.rmtree(tmp)

with open(os.path.join(OUT, "derived.txt"), "w") as fh:
    fh.write("\n".join(L) + "\n")
with open(os.path.join(OUT, "summary.json"), "w") as fh:
    json.dump(summary, fh, indent=1)
print("\n".join(L))
