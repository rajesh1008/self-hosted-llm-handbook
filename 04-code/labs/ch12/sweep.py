"""Lab 12.2 (tier T1, NOT EXECUTED in the writing environment): a quantisation-level sweep on a Mac.

For one model, from one 16-bit GGUF, build several quantisations with and without an importance matrix,
then measure for each: file size and bits per weight (gguf_inventory.py), mean KLD and same-top-1 against the
16-bit model (llama-perplexity), prompt and generation speed (llama-bench), peak memory (Chapter 10's
memwatch.py, run alongside), and quality on the mini golden set (40 synthetic notices, structured output
through llama-server with the v1 triage schema).

    python3 labs/ch12/sweep.py --bf16 model-bf16.gguf --calib calib.txt --eval eval.txt --out runs/ch12-mac

Needs llama.cpp binaries on PATH (llama-quantize, llama-imatrix, llama-perplexity, llama-bench, llama-server)
at one recorded build, and about 3x the 16-bit file's size free on disk for the KLD base file and outputs.
"""
import argparse, json, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CODE)
from shlh.gguf import format as G, grammar as GR

TYPES = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q4_0", "Q3_K_M", "IQ3_XXS"]   # IQ3_XXS requires an imatrix
SCHEMA = json.load(open(os.path.join(CODE, "runs", "ch12", "triage_schemas.json")))["v1"]


def run(cmd, log):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    open(log, "w").write(" ".join(cmd) + "\n\n" + p.stdout + "\n" + p.stderr)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} failed; see {log}")
    return p.stdout + p.stderr, time.time() - t


def parse_kld(text):
    out = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("Mean    KLD:") or s.startswith("Mean KLD:"):
            out["mean_kld"] = float(s.split(":")[1].split("±")[0])
        if s.startswith("Same top p:"):
            out["same_top_p"] = s.split(":")[1].strip()
    return out


def golden(port, key, notices):
    ok = valid = 0
    for n in notices:
        body = {"messages": [{"role": "system", "content": "Classify the tax notice. Queues: gst_refund, gst_demand, "
                              "tds_mismatch, income_tax, other. Reply in JSON with queue, urgent, confidence_pct."},
                             {"role": "user", "content": n["text"]}],
                "temperature": 0, "max_tokens": 128,
                "response_format": {"type": "json_schema", "json_schema": {"name": "triage", "schema": SCHEMA}}}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        txt = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"]
        try:
            obj = json.loads(txt); errs = GR.validate(obj, SCHEMA)
        except ValueError:
            obj, errs = {}, ["not JSON"]
        valid += not errs
        ok += (not errs) and obj.get("queue") == n["queue"]
    return {"accuracy": ok / len(notices), "schema_valid": valid / len(notices)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", required=True); ap.add_argument("--calib", required=True); ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--port", type=int, default=9931)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    key = os.environ.get("LLAMA_API_KEY", "lab-12-2-local")
    notices = [json.loads(l) for l in open(os.path.join(HERE, "notices.jsonl"))]
    res = {"bf16": a.bf16, "build": subprocess.run(["llama-server", "--version"], capture_output=True, text=True).stderr.strip()}
    imat = os.path.join(a.out, "imatrix.gguf")
    run(["llama-imatrix", "-m", a.bf16, "-f", a.calib, "-o", imat, "-ngl", "99"], os.path.join(a.out, "imatrix.log"))
    base = os.path.join(a.out, "base.kld")
    run(["llama-perplexity", "-m", a.bf16, "-f", a.eval, "--kl-divergence-base", base, "-ngl", "99"], os.path.join(a.out, "base.log"))
    for t in TYPES:
        for use in (False, True):
            if t == "IQ3_XXS" and not use:
                continue                                  # llama-quantize refuses it without an imatrix
            tag = f"{t}{'-imat' if use else ''}"
            f = os.path.join(a.out, f"m-{tag}.gguf")
            cmd = ["llama-quantize"] + (["--imatrix", imat] if use else []) + [a.bf16, f, t]
            _, secs = run(cmd, os.path.join(a.out, f"quant-{tag}.log"))
            g = G.read(f, with_data=False); _, bpw = G.inventory(g)
            r = {"size": os.path.getsize(f), "bpw": bpw, "quant_seconds": secs}
            txt, _ = run(["llama-perplexity", "-m", f, "-f", a.eval, "--kl-divergence-base", base, "--kl-divergence", "-ngl", "99"],
                         os.path.join(a.out, f"kld-{tag}.log"))
            r.update(parse_kld(txt))
            txt, _ = run(["llama-bench", "-m", f, "-p", "512", "-n", "128", "-r", "5", "-o", "json"], os.path.join(a.out, f"bench-{tag}.log"))
            r["bench"] = txt[txt.index("["):] if "[" in txt else txt
            srv = subprocess.Popen(["llama-server", "-m", f, "--host", "127.0.0.1", "--port", str(a.port), "--api-key", key,
                                    "-c", "8192", "-np", "1", "-ngl", "all", "-fa", "on", "--fit", "off"],
                                   stdout=subprocess.DEVNULL, stderr=open(os.path.join(a.out, f"server-{tag}.log"), "w"))
            try:
                for _ in range(120):
                    try:
                        urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2); break
                    except OSError:
                        time.sleep(1)
                r.update(golden(a.port, key, notices))
            finally:
                srv.terminate(); srv.wait()
            res[tag] = r
            json.dump(res, open(os.path.join(a.out, "sweep.json"), "w"), indent=1)
            print(tag, {k: v for k, v in r.items() if k != "bench"})


if __name__ == "__main__":
    main()
