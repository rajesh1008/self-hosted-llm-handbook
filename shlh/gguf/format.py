"""A GGUF reader and writer written from the specification (ggml docs/gguf.md, version 3; S-0160).

Layout of a file, in order:
    magic 'GGUF' (4 bytes) | version uint32 | tensor_count uint64 | metadata_kv_count uint64
    metadata key/value pairs | tensor infos | padding to ALIGNMENT | tensor data (each tensor aligned)
Strings are uint64 length + UTF-8 bytes (no terminator). Arrays are element type uint32 + uint64 count +
elements. Tensor info: name (string, <= 64 bytes), n_dims uint32 (<= 4), dims uint64[n_dims],
ggml type uint32, offset uint64 relative to the start of tensor data, a multiple of ALIGNMENT.
ALIGNMENT is general.alignment if present (a multiple of 8), else 32. Little-endian throughout.

This module handles the listed little-endian v3 layouts only. Unknown types fail closed.
Header-only inventory checks physical file bounds without loading weights; it is not a full engine parser.
"""
import hashlib, struct, os
from dataclasses import dataclass, field

MAGIC = b"GGUF"
VERSION = 3
DEFAULT_ALIGNMENT = 32

# metadata value types (spec enum)
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
_SCALAR = {UINT8: "<B", INT8: "<b", UINT16: "<H", INT16: "<h", UINT32: "<I", INT32: "<i", FLOAT32: "<f",
           BOOL: "<?", UINT64: "<Q", INT64: "<q", FLOAT64: "<d"}
TYPE_NAMES = {UINT8: "uint8", INT8: "int8", UINT16: "uint16", INT16: "int16", UINT32: "uint32", INT32: "int32",
              FLOAT32: "float32", BOOL: "bool", STRING: "string", ARRAY: "array", UINT64: "uint64",
              INT64: "int64", FLOAT64: "float64"}

# ggml tensor types (spec enum, S-0160) with block size and bytes per block (ggml-common.h, S-0161)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}
TYPE_ID = {v[0]: k for k, v in GGML_TYPES.items()}


def align_offset(offset: int, alignment: int) -> int:
    """The spec's rule: offset + (ALIGNMENT - offset % ALIGNMENT) % ALIGNMENT."""
    if type(alignment) is not int or alignment <= 0 or alignment % 8 or offset < 0:
        raise ValueError("invalid alignment or offset")
    return offset + (alignment - (offset % alignment)) % alignment


def tensor_nbytes(type_id: int, dims) -> int:
    if type_id not in GGML_TYPES:
        raise ValueError(f"unsupported tensor type {type_id}")
    if not 1 <= len(dims) <= 4 or any(type(d) is not int or d <= 0 for d in dims):
        raise ValueError("invalid tensor dimensions")
    name, blk, bpb = GGML_TYPES[type_id]
    n = 1
    for d in dims:
        n *= int(d)
    if dims[0] % blk:
        raise ValueError(f"{name}: row length {dims[0]} is not a multiple of the block size {blk}")
    return n // blk * bpb


@dataclass
class TensorInfo:
    name: str
    dims: tuple          # ne[0] first: ne[0] is the row length (the contiguous dimension)
    type_id: int
    offset: int = 0      # relative to the start of tensor data
    data: bytes = b""

    @property
    def type_name(self):
        return GGML_TYPES[self.type_id][0]

    @property
    def n_elements(self):
        n = 1
        for d in self.dims:
            n *= int(d)
        return n

    @property
    def nbytes(self):
        return tensor_nbytes(self.type_id, self.dims)


@dataclass
class GGUFFile:
    version: int = VERSION
    metadata: dict = field(default_factory=dict)      # key -> (value_type, value[, element_type])
    tensors: list = field(default_factory=list)
    header_bytes: int = 0       # bytes before tensor data, including padding
    data_bytes: int = 0
    padding_bytes: int = 0

    @property
    def alignment(self):
        v = self.metadata.get("general.alignment")
        return int(v[1]) if v else DEFAULT_ALIGNMENT

    def get(self, key, default=None):
        v = self.metadata.get(key)
        return v[1] if v else default


# ------------------------------------------------------------------ writing
def _w_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _w_value(vtype: int, value, etype=None) -> bytes:
    if vtype == STRING:
        return _w_string(value)
    if vtype == ARRAY:
        out = struct.pack("<IQ", etype, len(value))
        for v in value:
            out += _w_value(etype, v)
        return out
    return struct.pack(_SCALAR[vtype], value)


def infer_type(value):
    if isinstance(value, bool):
        return BOOL, value, None
    if isinstance(value, int):
        return (UINT32 if 0 <= value < 2 ** 32 else INT64), value, None
    if isinstance(value, float):
        return FLOAT32, value, None
    if isinstance(value, str):
        return STRING, value, None
    if isinstance(value, (list, tuple)):
        et = infer_type(value[0])[0] if value else UINT8
        return ARRAY, list(value), et
    raise TypeError(type(value))


def write(path: str, metadata: dict, tensors: list) -> GGUFFile:
    """metadata: key -> python value, or key -> (vtype, value) / (ARRAY, list, etype). tensors: TensorInfo
    with .data already in ggml block layout. Offsets and padding are computed here."""
    md = {}
    for k, v in metadata.items():
        if isinstance(v, tuple):
            md[k] = v if len(v) == 3 else (v[0], v[1], None)
        else:
            md[k] = infer_type(v)
    alignment = int(md["general.alignment"][1]) if "general.alignment" in md else DEFAULT_ALIGNMENT
    if alignment <= 0 or alignment % 8 or ("general.alignment" in md and md["general.alignment"][0] != UINT32):
        raise ValueError("general.alignment must be a positive uint32 multiple of 8")
    if len({t.name for t in tensors}) != len(tensors) or any(not t.name for t in tensors):
        raise ValueError("empty or duplicate tensor name")
    head = MAGIC + struct.pack("<IQQ", VERSION, len(tensors), len(md))
    for k, (vt, v, et) in md.items():
        kb = k.encode("ascii")
        if len(kb) >= 2 ** 16:
            raise ValueError("key too long")
        head += _w_string(k) + struct.pack("<I", vt) + _w_value(vt, v, et)
    off = 0
    for t in tensors:
        if len(t.name.encode()) > 64:
            raise ValueError(f"tensor name over 64 bytes: {t.name}")
        if len(t.data) != t.nbytes:
            raise ValueError(f"{t.name}: {len(t.data)} bytes of data, layout needs {t.nbytes}")
        t.offset = align_offset(off, alignment)
        off = t.offset + len(t.data)
        head += _w_string(t.name) + struct.pack("<I", len(t.dims)) + b"".join(struct.pack("<Q", d) for d in t.dims)
        head += struct.pack("<IQ", t.type_id, t.offset)
    pad = align_offset(len(head), alignment) - len(head)
    body = bytearray()
    for t in tensors:
        body += b"\x00" * (t.offset - len(body))
        body += t.data
    with open(path, "wb") as f:
        f.write(head + b"\x00" * pad + bytes(body))
    gaps = len(body) - sum(len(t.data) for t in tensors)
    g = GGUFFile(metadata=md, tensors=tensors, header_bytes=len(head) + pad, data_bytes=len(body),
                 padding_bytes=pad + gaps)
    return g


# ------------------------------------------------------------------ reading
class _R:
    def __init__(self, buf):
        self.b, self.p = buf, 0

    def take(self, n):
        out = self.b[self.p:self.p + n]
        if len(out) != n:
            raise ValueError("truncated GGUF file")
        self.p += n
        return out

    def u(self, fmt):
        n = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(n))[0]

    def string(self):
        n = self.u("<Q")
        return self.take(n).decode("utf-8")

    def value(self, vt):
        if vt == STRING:
            return self.string()
        if vt == ARRAY:
            et, n = self.u("<I"), self.u("<Q")
            if et not in _SCALAR and et != STRING:
                raise ValueError("unsupported array element type")
            unit = 8 if et == STRING else struct.calcsize(_SCALAR[et])
            if n > (len(self.b) - self.p) // unit:
                raise ValueError("array count exceeds remaining header")
            return [self.value(et) for _ in range(n)], et
        if vt not in _SCALAR:
            raise ValueError("unsupported metadata type")
        if vt == BOOL:
            v = self.u("<B")
            if v not in (0, 1):
                raise ValueError("invalid boolean")
            return bool(v)
        return self.u(_SCALAR[vt])


def read(path: str, with_data: bool = True, max_header: int = 64 * 2 ** 20) -> GGUFFile:
    if type(max_header) is not int or max_header < 24:
        raise ValueError("invalid header limit")
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        buf = f.read(max_header)
        r = _R(buf)
        if r.take(4) != MAGIC:
            raise ValueError("not a supported little-endian GGUF file")
        version = r.u("<I")
        if version != VERSION:
            raise ValueError("unsupported GGUF version")
        n_t, n_kv = r.u("<Q"), r.u("<Q")
        # Each entry has at least its length prefix and a type. This bounds loops
        # before any attacker-controlled count is used.
        if n_t + n_kv > (len(buf) - 24) // 12:
            raise ValueError("entry counts exceed header limit")
        md = {}
        for _ in range(n_kv):
            k = r.string(); vt = r.u("<I"); v = r.value(vt)
            if not k or k in md or not k.isascii():
                raise ValueError("invalid or duplicate metadata key")
            md[k] = (vt, v[0], v[1]) if vt == ARRAY else (vt, v, None)
        if "general.alignment" in md and md["general.alignment"][0] != UINT32:
            raise ValueError("alignment metadata must be uint32")
        g = GGUFFile(version=version, metadata=md)
        names = set()
        for _ in range(n_t):
            name = r.string(); nd = r.u("<I")
            if not name or len(name.encode("utf-8")) > 64 or name in names or not 1 <= nd <= 4:
                raise ValueError("invalid tensor name or dimension count")
            names.add(name)
            dims = tuple(r.u("<Q") for _ in range(nd))
            tid, off = r.u("<I"), r.u("<Q")
            g.tensors.append(TensorInfo(name, dims, tid, off))
        a = g.alignment
        start = align_offset(r.p, a)
        if start > size or start > max_header:
            raise ValueError("aligned header exceeds file or configured limit")
        g.header_bytes = start
        g.padding_bytes = start - r.p
        previous_end = 0
        for t in sorted(g.tensors, key=lambda x: x.offset):
            length = t.nbytes
            if t.offset % a or t.offset < previous_end or t.offset + length > size - start:
                raise ValueError(f"{t.name}: misaligned, overlapping or truncated tensor")
            previous_end = t.offset + length
            if with_data:
                f.seek(start + t.offset)
                t.data = f.read(length)
                if len(t.data) != length:
                    raise ValueError(f"{t.name}: data truncated")
        g.data_bytes = previous_end
        return g


def metadata_digest(g: GGUFFile, exclude_prefixes=()) -> str:
    """sha256 over the metadata as (key, type, value) triples in key order. Lets a change board pin the
    chat template and tokenizer that live inside a GGUF file separately from the weights."""
    h = hashlib.sha256()
    for k in sorted(g.metadata):
        if any(k.startswith(p) for p in exclude_prefixes):
            continue
        vt, v, et = g.metadata[k]
        h.update(repr((k, vt, et, v)).encode("utf-8"))
    return h.hexdigest()


def inventory(g: GGUFFile):
    """Per-type count, elements and bytes, plus the average bits per weight of the tensor data."""
    rows = {}
    for t in g.tensors:
        r = rows.setdefault(t.type_name, [0, 0, 0])
        r[0] += 1; r[1] += t.n_elements; r[2] += t.nbytes
    n = sum(r[1] for r in rows.values()); b = sum(r[2] for r in rows.values())
    return rows, (8 * b / n if n else 0.0)
