import math, os, tempfile, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.ollama import store as S, modelfile as MF, serve as SV
from shlh.synth import mac_data as D


def test_parse_name_defaults():
    assert str(S.parse_name("gemma4")) == "registry.ollama.ai/library/gemma4:latest"
    assert str(S.parse_name("me/x:v2")) == "registry.ollama.ai/me/x:v2"
    assert str(S.parse_name("h.example/ns/m:t")) == "h.example/ns/m:t"
    assert S.parse_name("gemma4:26b").short == "gemma4:26b"


def test_store_dedup_verify_and_tag_move():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "models")
        w = os.urandom(4096)
        m1 = S.write_manifest(root, S.parse_name("base:1"), [("model", w)])
        S.write_manifest(root, S.parse_name("p/persona:1"), [("model", w), ("system", b"hi")])
        a = S.store_accounting(root)
        assert a["apparent"] > a["on_disk"]
        assert S.verify(root, S.parse_name("p/persona:1")).ok
        assert S.freed_by_removing(root, S.parse_name("p/persona:1")) == 2   # only the system layer
        m2 = S.write_manifest(root, S.parse_name("base:1"), [("model", os.urandom(4096))])
        assert m1 != m2
        # corrupt the shared blob: every tag that references it fails
        man, _ = S.read_manifest(root, S.parse_name("p/persona:1"))
        p = S.blob_path(root, man["layers"][0]["digest"])
        with open(p, "r+b") as f:
            first = f.read(1)
            f.seek(0)
            f.write(bytes([first[0] ^ 1]))
        assert not S.verify(root, S.parse_name("p/persona:1")).ok


def test_blob_name_is_sha256_of_content():
    with tempfile.TemporaryDirectory() as d:
        info = S.put_blob(d, b"abc")
        assert info["digest"] == "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        assert os.path.basename(S.blob_path(d, info["digest"])).startswith("sha256-")


def test_modelfile_round_trip_and_lint():
    text = 'FROM qwen3.6:35b-a3b\nREQUIRES 0.40.17\nPARAMETER num_ctx 32768\nPARAMETER num_predict 1024\n' \
           'PARAMETER temperature 0.2\nPARAMETER seed 3\nPARAMETER stop "<|im_end|>"\nPARAMETER stop "</s>"\n' \
           'SYSTEM """line one\nline two"""\n'
    mf = MF.parse(text)
    assert mf.params()["stop"] == ["<|im_end|>", "</s>"]
    assert mf.system == "line one\nline two"
    assert MF.parse(MF.write(mf)).params() == mf.params()
    assert MF.lint(mf) == []
    bad = MF.parse("from gemma4\nparameter temperature 0.7\nparameter num_tokens 9\n")
    codes = {c for c, _ in MF.lint(bad)}
    assert codes == {"L1", "L2", "L3", "L4", "L5", "L6"}


def test_timing_and_cached_prompt_trap():
    r = {"total_duration": 1_884_000_000, "load_duration": 21_000_000, "prompt_eval_count": 1850,
         "prompt_eval_duration": 1_240_000_000, "eval_count": 46, "eval_duration": 575_000_000}
    t = SV.timing(r)
    assert abs(t.decode_tok_s - 80.0) < 0.1
    assert abs(t.other_s - 0.048) < 1e-9
    c = SV.timing({**r, "prompt_eval_duration": 168_000_000})
    assert c.prompt_tok_s(1600) * 7 < c.prompt_tok_s(0)


def test_default_ctx_and_parallel_rule():
    assert SV.default_ctx("tier", 23.9) == 4096 and SV.default_ctx("tier", 36) == 32768 and SV.default_ctx("tier", 48) == 262144
    g31 = next(m for m in D.MODELS if m.name == "Gemma 4 31B")
    one = SV.reserved_cache_bytes(g31.attn, 262144, 1)
    assert abs(SV.reserved_cache_bytes(g31.attn, 262144, 2) - 2 * one) < 1


def test_keepalive_closed_forms():
    assert abs(SV.reloads_per_hour(6, 5) - 6 * math.exp(-0.5)) < 1e-12
    assert abs(SV.resident_share(12, 5) - (1 - math.exp(-1))) < 1e-12
    # reloads peak where lam k = 1 (d/dlam of lam e^{-lam k} = 0)
    assert SV.reloads_per_hour(12, 5) > SV.reloads_per_hour(6, 5) and SV.reloads_per_hour(12, 5) > SV.reloads_per_hour(30, 5)


def test_pin_ollama_detects_move():
    import json, subprocess
    tool = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "local", "ollama", "pin_ollama.py")
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "models")
        S.write_manifest(root, S.parse_name("gemma4:26b"), [("model", os.urandom(2048))])
        out = subprocess.run([sys.executable, tool, "--models", root, "--pin", "gemma4:26b"], capture_output=True, text=True, check=True).stdout
        lock = os.path.join(d, "lock.json"); open(lock, "w").write(out)
        assert subprocess.run([sys.executable, tool, "--models", root, "--check", lock]).returncode == 0
        S.write_manifest(root, S.parse_name("gemma4:26b"), [("model", os.urandom(2048))])
        r = subprocess.run([sys.executable, tool, "--models", root, "--check", lock], capture_output=True, text=True)
        assert r.returncode == 1 and "MOVED" in r.stdout
