import hashlib, math, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.env import layers as LY, vmstat as V, record as R, cache as C

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def test_drift_rates_add():
    assert math.isclose(LY.p_unchanged([1.0, 2.0], 0.5), math.exp(-1.5))
    assert math.isclose(LY.half_life_months([10.0]), math.log(2) / 10)
    assert LY.half_life_months([0.0]) == math.inf
    assert math.isclose(LY.packages_unchanged(40, 0.25, 1), math.exp(-10))


def test_vm_stat_page_size_from_header():
    vm = V.parse_vm_stat(open(os.path.join(FIX, "vm_stat_m5pro48_loaded.txt")).read())
    assert vm.page_size == 16384
    assert vm.pages["Pages free"] == 210000
    assert vm.pages["Translation faults"] == 912345678       # quoted labels parse too
    assert math.isclose(vm.summary["free_gb"], 210000 * 16384 / 1e9)
    bug = V.parse_vm_stat(open(os.path.join(FIX, "vm_stat_m5pro48_loaded.txt")).read(), assume_page_size=4096)
    assert math.isclose(vm.summary["reclaimable_gb"] / bug.summary["reclaimable_gb"], 4.0)


def test_swapusage():
    s = V.parse_swapusage("vm.swapusage: total = 2048.00M  used = 256.00M  free = 1792.00M  (encrypted)")
    assert s == {"total_mib": 2048.0, "used_mib": 256.0, "free_mib": 1792.0}


def test_lock_check_classes():
    lock = {"pins": {"Python interpreter": {"version": "3.13.18"}, "Python packages": {"numpy": "2.5.3", "mlx": "0.32.5"}},
            "records": {"operating system": ["sw_vers"]}, "recorded_values": {"operating system": {"sw_vers": "26.1"}}}
    rec = {"Python interpreter": {"version": "3.13.17"}, "operating system": {"sw_vers": "15.7"},
           "Python packages": {"numpy": {"version": "2.5.3", "shadowed": ["2.4.0 at /x"]}, "rich": {"version": "1"}}}
    rows = R.check(lock, rec)
    cls = {(r["item"], r["class"]) for r in rows}
    assert ("version", "drift") in cls and ("mlx", "missing") in cls and ("sw_vers", "unpinned") in cls
    assert ("numpy", "shadowed") in cls and ("rich", "extra") in cls
    assert not R.comparable(rows)
    ok = R.check({"pins": {"Python packages": {"numpy": "2.5.3"}}}, {"Python packages": {"numpy": {"version": "2.5.3"}}})
    assert R.comparable(ok) and ok == []


def test_duplicates_three_stage():
    root = tempfile.mkdtemp()
    a = os.urandom(3 << 20)
    near = bytearray(a); near[(3 << 20) // 2] ^= 1                 # same size, head and tail; differs in the middle
    other = os.urandom(3 << 20)                                     # same size, different head
    paths = []
    for i, data in enumerate([a, a, bytes(near), other, os.urandom(1 << 20)]):
        p = os.path.join(root, f"f{i}"); open(p, "wb").write(data); paths.append(p)
    es = [C.FileEntry(p, "t", os.path.getsize(p), p) for p in paths]
    d = C.find_duplicates(es)
    assert len(d.groups) == 1 and len(d.groups[0][2]) == 2
    assert d.reclaimable_bytes == 3 << 20
    assert d.bytes_stage2 == 4 * (2 << 20)                          # 4 equal-size files, 2 MiB each
    assert d.bytes_stage3 == 3 * (3 << 20)                          # a, a, near share head and tail
    # here staging reads more than hashing everything once (17 MiB vs 13 MiB): the partial hashes are wasted
    # when most equal-size files really are copies; the overhead is at most 2 MiB per file considered
    assert d.bytes_hashed - C.naive_hash_bytes(es) <= d.files_considered * (2 << 20)


def test_hf_scan_dedupes_and_finds_detached():
    root = tempfile.mkdtemp(); rdir = os.path.join(root, "models--x--y")
    for d in ("blobs", "refs", "snapshots/c1", "snapshots/c2"):
        os.makedirs(os.path.join(rdir, d))
    open(os.path.join(rdir, "refs", "main"), "w").write("c2")
    shared, old = b"s" * 1000, b"o" * 500
    for data in (shared, old):
        open(os.path.join(rdir, "blobs", hashlib.sha256(data).hexdigest()), "wb").write(data)
    for c, files in (("c1", {"a": shared, "b": old}), ("c2", {"a": shared})):
        for n, data in files.items():
            os.symlink(os.path.join("..", "..", "blobs", hashlib.sha256(data).hexdigest()), os.path.join(rdir, "snapshots", c, n))
    rep, entries = C.scan_hf(root)
    assert rep.logical_bytes == 2500 and rep.physical_bytes == 1500
    assert rep.detached_revisions == ["models--x--y@c1"]
    assert C.detached_only_bytes(root) == 500


def test_group_size_slowdown():
    from shlh.mac import capacity as M
    from shlh.synth import mac_data as D
    M.MAC_FORMATS.setdefault("MLX 4-bit (g32)", 5.0)
    m = {x.name: x for x in D.MODELS}["Gemma 4 26B-A4B"]
    r0 = M.decode_ceiling(m, "MLX 4-bit (g32)", 307, 0)[0] / M.decode_ceiling(m, "MLX 4-bit (g64)", 307, 0)[0]
    assert math.isclose(r0, 4.5 / 5.0)
