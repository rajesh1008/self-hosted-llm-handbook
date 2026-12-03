"""Modelfile parser, writer and linter (Chapter 11).

Instruction set and parameter table as read in Ollama's Modelfile reference on 28 November 2026 (S-0145):
FROM (required), PARAMETER, TEMPLATE, SYSTEM, ADAPTER, LICENSE, MESSAGE, CAPABILITY, REQUIRES; instructions are
not case sensitive and may appear in any order; triple-quoted strings span lines; `stop` may repeat.

The linter encodes this book's rules for a Modelfile that a team relies on (a proposal, Section 11.3):
  L1 FROM names a tag, never an implicit or explicit 'latest' (a tag can move; the model lock pins the digest).
  L2 num_ctx is set explicitly (Ollama's pages give three different defaults, Section 11.1).
  L3 num_predict is bounded (the reference default -1 is unbounded; Chapter 7's runaway-output incident).
  L4 a temperature above 0 with no seed is flagged for anything whose output is compared run to run.
  L5 parameter names must be in the reference table (a misspelt name is a silent no-op risk; see Lab 11.2 Part C).
  L6 REQUIRES states the minimum server version the persona was tested on.
"""
from __future__ import annotations
import re, math
from dataclasses import dataclass, field

INSTRUCTIONS = {"FROM", "PARAMETER", "TEMPLATE", "SYSTEM", "ADAPTER", "LICENSE", "MESSAGE", "CAPABILITY", "REQUIRES"}
# name: (type, default stated in the Modelfile reference, S-0145)
PARAMETERS = {
    "num_ctx": (int, 2048), "repeat_last_n": (int, 64), "repeat_penalty": (float, 1.0),
    "temperature": (float, 0.8), "seed": (int, 0), "stop": (str, None), "num_predict": (int, -1),
    "draft_num_predict": (int, 4), "top_k": (int, 40), "top_p": (float, 0.9), "min_p": (float, 0.0),
}
MULTI = {"PARAMETER", "MESSAGE", "CAPABILITY", "FROM", "ADAPTER"}


@dataclass
class Modelfile:
    from_: list = field(default_factory=list)
    parameters: list = field(default_factory=list)      # (name, value) in file order; stop may repeat
    template: str | None = None
    system: str | None = None
    adapters: list = field(default_factory=list)
    license: str | None = None
    messages: list = field(default_factory=list)        # (role, text)
    capabilities: list = field(default_factory=list)
    requires: str | None = None
    comments: list = field(default_factory=list)

    def params(self) -> dict:
        d: dict = {}
        for k, v in self.parameters:
            if k == "stop":
                d.setdefault("stop", []).append(v)
            else:
                d[k] = v
        return d


_TRIPLE = re.compile(r'"""(.*?)"""', re.S)


def _value(raw: str) -> str:
    raw = raw.strip()
    m = _TRIPLE.fullmatch(raw)
    if m:
        return m.group(1)
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        return raw[1:-1]
    return raw


def parse(text: str) -> Modelfile:
    mf = Modelfile()
    i, lines = 0, text.splitlines()
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        i += 1
        if not s:
            continue
        if s.startswith("#"):
            mf.comments.append(s[1:].strip()); continue
        word, _, rest = s.partition(" ")
        ins = word.upper()
        if ins not in INSTRUCTIONS:
            raise ValueError(f"line {i}: unknown instruction {word!r}")
        # gather a triple-quoted value that spans lines
        if rest.count('"""') == 1:
            buf = [rest]
            while i < len(lines):
                buf.append(lines[i]); i += 1
                if '"""' in lines[i - 1]:
                    break
            else:
                raise ValueError("unterminated triple-quoted string")
            rest = "\n".join(buf)
        if ins == "FROM":
            mf.from_.append(rest.strip())
        elif ins == "PARAMETER":
            name, _, val = rest.strip().partition(" ")
            name = name.lower()
            typ = PARAMETERS.get(name, (str, None))[0]
            v = _value(val)
            try:
                v = typ(v) if typ is not str else v
            except ValueError:
                raise ValueError(f"line {i}: {name} expects {typ.__name__}, got {v!r}")
            mf.parameters.append((name, v))
        elif ins == "TEMPLATE":
            mf.template = _value(rest)
        elif ins == "SYSTEM":
            mf.system = _value(rest)
        elif ins == "ADAPTER":
            mf.adapters.append(rest.strip())
        elif ins == "LICENSE":
            mf.license = _value(rest)
        elif ins == "MESSAGE":
            role, _, msg = rest.strip().partition(" ")
            mf.messages.append((role.lower(), _value(msg)))
        elif ins == "CAPABILITY":
            mf.capabilities.append(rest.strip())
        elif ins == "REQUIRES":
            mf.requires = rest.strip()
    if not mf.from_:
        raise ValueError("FROM is required")
    return mf


def _q(s: str) -> str:
    return f'"""{s}"""' if ("\n" in s or '"' in s) else f'"{s}"'


def write(mf: Modelfile) -> str:
    out = [f"# {c}" for c in mf.comments]
    out += [f"FROM {f}" for f in mf.from_]
    out += [f"ADAPTER {a}" for a in mf.adapters]
    if mf.requires:
        out.append(f"REQUIRES {mf.requires}")
    for k, v in mf.parameters:
        out.append(f"PARAMETER {k} {_q(v) if k == 'stop' else v}")
    if mf.system is not None:
        out.append(f'SYSTEM """{mf.system}"""')
    if mf.template is not None:
        out.append(f'TEMPLATE """{mf.template}"""')
    for role, msg in mf.messages:
        out.append(f"MESSAGE {role} {_q(msg)}")
    out += [f"CAPABILITY {c}" for c in mf.capabilities]
    if mf.license is not None:
        out.append(f'LICENSE """{mf.license}"""')
    return "\n".join(out) + "\n"


def lint(mf: Modelfile, compared_run_to_run: bool = True) -> list[tuple[str, str]]:
    found = []
    p = mf.params()
    for f in mf.from_:
        if f.startswith((".", "/")):
            continue              # a local file: identity comes from the file's hash, checked by the store
        last = f.rsplit("/", 1)[-1]
        if ":" not in last or last.endswith(":latest"):
            found.append(("L1", f"FROM {f} resolves to a movable tag; name an explicit tag and pin its manifest digest"))
    if "num_ctx" not in p or type(p["num_ctx"]) is not int or p["num_ctx"] <= 0:
        found.append(("L2", "num_ctx not set; the server's default depends on version, memory and settings"))
    if p.get("num_predict", -1) in (-1, None) or p.get("num_predict", 0) <= 0:
        found.append(("L3", "num_predict unbounded; set the largest output the task needs"))
    if compared_run_to_run and p.get("temperature", PARAMETERS["temperature"][1]) > 0 and "seed" not in p:
        found.append(("L4", "temperature > 0 with no seed; runs cannot be compared output for output"))
    for k, _ in mf.parameters:
        if k not in PARAMETERS:
            found.append(("L5", f"parameter {k!r} is not in the Modelfile reference table"))
    if not mf.requires or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?", mf.requires):
        found.append(("L6", "REQUIRES missing or invalid; state the minimum tested server version"))
    for k, value in p.items():
        if k in ("temperature", "top_p", "min_p", "repeat_penalty") and (not math.isfinite(value) or value < 0 or (k in ("top_p", "min_p") and value > 1)):
            found.append(("L7", f"non-finite or invalid sampling value for {k}"))
    if any(not f.strip() for f in mf.from_): found.append(("L8", "empty FROM"))
    return found
