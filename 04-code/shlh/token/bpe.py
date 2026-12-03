"""Byte-level byte-pair encoding (BPE), trained and applied in pure Python.

Ids 0-255 are the raw bytes, so any text can be encoded and there is no unknown token.
Each merge adds one id. Special tokens are atomic strings with ids above the merges; they are matched
before pre-tokenisation and never split.
"""
from collections import Counter
from .pretok import pretokenize


def _pairs(word):
    return zip(word, word[1:])


def train_from_counts(word_counts, num_merges, base=None):
    """Learn merges from {tuple_of_ids: count}. Ties go to the smallest (left id, right id) pair.

    Returns (merges, trace): merges is a list of ((a, b), new_id); trace lists (pair, count) per merge.
    """
    words = dict(word_counts)
    next_id = base if base is not None else 256
    merges, trace = [], []
    for _ in range(num_merges):
        pc = Counter()
        for w, c in words.items():
            for p in _pairs(w):
                pc[p] += c
        if not pc:
            break
        best_count = max(pc.values())
        best = min(p for p, c in pc.items() if c == best_count)
        merges.append((best, next_id)); trace.append((best, best_count))
        new_words = {}
        for w, c in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                    out.append(next_id); i += 2
                else:
                    out.append(w[i]); i += 1
            t = tuple(out); new_words[t] = new_words.get(t, 0) + c
        words = new_words
        next_id += 1
    return merges, trace


class BPETokenizer:
    def __init__(self, merges, specials=(), name="bpe"):
        self.name = name
        self.merges = list(merges)
        self.rank = {pair: r for r, (pair, _) in enumerate(self.merges)}
        self.pair_id = {pair: nid for pair, nid in self.merges}
        self.bytes_of = {i: bytes([i]) for i in range(256)}
        for (a, b), nid in self.merges:
            self.bytes_of[nid] = self.bytes_of[a] + self.bytes_of[b]
        base = 256 + len(self.merges)
        self.special = {s: base + k for k, s in enumerate(specials)}
        self.special_of = {v: k for k, v in self.special.items()}
        for s, i in self.special.items():
            self.bytes_of[i] = s.encode("utf-8")

    @property
    def vocab_size(self):
        return 256 + len(self.merges) + len(self.special)

    @classmethod
    def train(cls, texts, num_merges, specials=(), name="bpe"):
        wc = Counter()
        for t in texts:
            for piece in pretokenize(t):
                wc[tuple(piece.encode("utf-8"))] += 1
        merges, _ = train_from_counts(wc, num_merges)
        return cls(merges, specials, name)

    def _encode_piece(self, piece):
        w = list(piece.encode("utf-8"))
        while len(w) > 1:
            ranked = [(self.rank.get(p, None), i) for i, p in enumerate(_pairs(w))]
            ranked = [(r, i) for r, i in ranked if r is not None]
            if not ranked:
                break
            r, i = min(ranked)
            pair = (w[i], w[i + 1])
            out, j = [], 0
            while j < len(w):                       # merge every occurrence of this pair
                if j + 1 < len(w) and (w[j], w[j + 1]) == pair:
                    out.append(self.pair_id[pair]); j += 2
                else:
                    out.append(w[j]); j += 1
            w = out
        return w

    def encode(self, text, allow_special=True):
        ids = []
        segments = [text]
        if allow_special and self.special:
            segments = _split_specials(text, list(self.special))
        for seg in segments:
            if allow_special and seg in self.special:
                ids.append(self.special[seg]); continue
            for piece in pretokenize(seg):
                ids.extend(self._encode_piece(piece))
        return ids

    def decode_bytes(self, ids):
        return b"".join(self.bytes_of[i] for i in ids)

    def decode(self, ids):
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def piece(self, i):
        return self.bytes_of[i].decode("utf-8", errors="replace")


def _split_specials(text, specials):
    out, i = [], 0
    specials = sorted(specials, key=len, reverse=True)
    buf_start = 0
    while i < len(text):
        hit = next((s for s in specials if text.startswith(s, i)), None)
        if hit:
            if buf_start < i:
                out.append(text[buf_start:i])
            out.append(hit); i += len(hit); buf_start = i
        else:
            i += 1
    if buf_start < len(text):
        out.append(text[buf_start:])
    return out


def stream_decode(tok, ids):
    """Decode token by token two ways: naively (each token's bytes alone) and with an incremental UTF-8
    decoder that holds incomplete characters back. Returns (naive_pieces, buffered_pieces)."""
    import codecs
    naive = [tok.bytes_of[i].decode("utf-8", errors="replace") for i in ids]
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buffered = [dec.decode(tok.bytes_of[i]) for i in ids]
    tail = dec.decode(b"", final=True)
    if tail:
        buffered[-1] += tail
    return naive, buffered
