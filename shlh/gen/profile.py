"""Generation profiles: every setting that changes an output, written down, linted and fingerprinted.

A profile is this book's proposal for the unit of reproducibility above the model lock (Chapter 10): the
model and template digests say which network and which prompt format; the profile says how tokens were
chosen. An audit replay re-runs the stored request under the stored profile and compares the result with
the stored output field by field; it does not expect bit-identical text.
"""
import hashlib, json, re
from dataclasses import dataclass, field, asdict

SAMPLER_KEYS = ("temperature", "top_k", "top_p", "min_p", "repeat_penalty", "repeat_last_n",
                "presence_penalty", "frequency_penalty", "seed")


@dataclass
class GenerationProfile:
    persona: str
    engine: str
    engine_version: str
    model_digest: str
    template_digest: str
    task: str                         # "extraction", "routing", "drafting", "coding"
    sampler: dict = field(default_factory=dict)
    max_tokens: int = 0
    num_ctx: int = 0
    stop: list = field(default_factory=list)
    reasoning: dict = field(default_factory=dict)   # {"model_reasons": bool, "effort": "low", "budget": 512}
    schema_id: str = ""
    schema: dict = field(default_factory=dict)
    system_prompt: str = ""
    expected_output_tokens: int = 0
    expected_prompt_tokens: int = 0

    def canonical(self):
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def fingerprint(self):
        return hashlib.sha256(self.canonical().encode()).hexdigest()[:16]


def _schema_terms(schema):
    props = schema.get("properties", {})
    names = set(props)
    enums = set()
    for v in props.values():
        enums.update(map(str, v.get("enum", [])))
    return names, enums


def lint(p: GenerationProfile):
    """Rules (this book's proposal). Returns a list of (rule, message) for every failure."""
    out = []
    missing = [k for k in SAMPLER_KEYS if k not in p.sampler]
    if missing:
        out.append(("R1 explicit sampler", "left to the engine default: " + ", ".join(missing)))
    if p.task in ("extraction", "routing"):
        if p.sampler.get("repeat_penalty", 1.0) not in (1.0, 0.0) or p.sampler.get("frequency_penalty", 0) or p.sampler.get("presence_penalty", 0):
            out.append(("R2 no penalties when copying", "repetition penalties punish tokens the answer must copy from the input"))
    if p.sampler.get("temperature", 1.0) > 0 and str(p.sampler.get("seed", "")) in ("", "-1", "None"):
        out.append(("R3 seed with sampling", "temperature > 0 without a fixed seed"))
    if p.reasoning.get("model_reasons"):
        if "effort" not in p.reasoning or "budget" not in p.reasoning:
            out.append(("R4 reasoning set", "reasoning model with effort or budget left to defaults"))
        need = p.reasoning.get("budget", p.reasoning.get("expected_tokens", 0)) + p.expected_output_tokens
        if p.max_tokens < need:
            out.append(("R5 output budget", f"max_tokens {p.max_tokens} < reasoning (budget or expected) + expected output = {need}"))
    elif p.max_tokens < p.expected_output_tokens:
        out.append(("R5 output budget", f"max_tokens {p.max_tokens} < expected output {p.expected_output_tokens}"))
    if p.num_ctx and p.expected_prompt_tokens + p.max_tokens > p.num_ctx:
        out.append(("R6 context budget", f"prompt {p.expected_prompt_tokens} + max_tokens {p.max_tokens} > num_ctx {p.num_ctx}"))
    if p.schema:
        names, enums = _schema_terms(p.schema)
        words = set(re.findall(r"[A-Za-z_]+", p.system_prompt))
        absent = sorted(n for n in names | enums if n not in words)
        if absent:
            out.append(("R7 prompt matches schema", "schema terms missing from the system prompt: " + ", ".join(absent)))
        quoted = set(re.findall(r'"([a-z_]+)"', p.system_prompt))
        extra = sorted(q for q in quoted if q not in names | enums)
        if extra:
            out.append(("R7 prompt matches schema", "prompt names fields or values the schema does not allow: " + ", ".join(extra)))
    return out


def replay_compare(stored: dict, rerun: dict, keys):
    """Field-by-field comparison of two structured outputs. Returns 'identical', 'same decision' (every
    key in `keys` equal) or 'different', with the differing keys."""
    keys = tuple(keys)
    if not keys:
        raise ValueError("decision keys must be explicitly specified")
    diff = [k for k in keys if k not in stored or k not in rerun or stored[k] != rerun[k]]
    if stored == rerun and not diff:
        return "identical", []
    return ("same decision", []) if not diff else ("different", diff)


def to_yaml(p: GenerationProfile):
    import yaml
    d = asdict(p); d["fingerprint"] = p.fingerprint()
    return yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=100)
