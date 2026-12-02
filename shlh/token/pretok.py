r"""Pre-tokenisation: split text into pieces before byte-pair merges are applied.

A simplified form of the o200k_base pattern published in tiktoken (openai_public.py, read 28 Nov 2026):
  letters  [^\r\n L N]? [L M]+          one optional leading non-letter, non-digit character, then a letter run
  digits   N{1,3}                       digit runs cut into chunks of at most three, left to right
  symbols  ' '? [^\s L N]+ [\r\n/]*     punctuation and symbols, with one optional leading space
  newlines \s*[\r\n]+
  spaces   \s+(?!\S) | \s+              a space run gives up its last space to the following piece
L = Unicode letters, M = combining marks (Devanagari vowel signs and virama are marks), N = numbers.
The upper/lower-case split of the real pattern and its contraction suffixes are left out; the book says so.
"""
import unicodedata


def _cls(ch):
    c = unicodedata.category(ch)
    if c[0] in "LM":
        return "L"
    if c[0] == "N":
        return "N"
    if ch.isspace():
        return "S"
    return "P"


def pretokenize(text):
    out, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        k = _cls(ch)
        nxt = _cls(text[i + 1]) if i + 1 < n else None
        # letters, with one optional leading character that is not a newline, letter or digit
        if k == "L" or (ch not in "\r\n" and k in "SP" and nxt == "L"):
            j = i + 1 if k != "L" else i
            while j < n and _cls(text[j]) == "L":
                j += 1
            out.append(text[i:j]); i = j; continue
        if k == "N":
            j = i
            while j < n and _cls(text[j]) == "N" and j - i < 3:
                j += 1
            out.append(text[i:j]); i = j; continue
        if k == "P" or (ch == " " and nxt == "P"):
            j = i + 1 if ch == " " else i
            while j < n and _cls(text[j]) == "P":
                j += 1
            while j < n and text[j] in "\r\n/":
                j += 1
            out.append(text[i:j]); i = j; continue
        # whitespace
        j = i
        while j < n and text[j].isspace():
            j += 1
        if any(c in "\r\n" for c in text[i:j]):
            last_nl = max(text.rfind("\n", i, j), text.rfind("\r", i, j))
            out.append(text[i:last_nl + 1]); i = last_nl + 1; continue
        if j < n and j - i > 1:
            out.append(text[i:j - 1]); i = j - 1; continue   # leave one space for the next piece
        out.append(text[i:j]); i = j
    return out
