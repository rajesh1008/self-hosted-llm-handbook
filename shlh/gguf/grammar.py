"""Constrained decoding mechanics and a JSON-schema lint for llama.cpp's schema-to-grammar converter.

Constrained decoding, as llama.cpp's grammar sampler and similar tools do it: at each step, tokens that
cannot continue a valid output are masked and the remaining probabilities renormalised. The function
greedy_constrained() does that over a toy vocabulary; label_scores() scores every complete label by its
sequence probability instead. The two can disagree, which is the mechanism Section 12.8 works by hand.

lint_schema() flags features the llama.cpp grammar guide lists as unsupported or broken (S-0166, read
28 Nov 2026). The guide says unsupported features "are skipped silently", so a schema can look enforced
when part of it is not.
"""
import math


def greedy_constrained(step_probs, labels, prefix=()):
    """step_probs(prefix_tokens) -> dict token -> probability (the model). labels: allowed complete token
    sequences. Returns (chosen label, trace of (allowed mass, chosen token, renormalised p))."""
    labels = [tuple(l) for l in labels]
    if not labels or any(not l for l in labels) or len(set(labels)) != len(labels):
        raise ValueError("empty or duplicate labels")
    if any(a != b and b[:len(a)] == a for a in labels for b in labels):
        raise ValueError("prefix-overlapping labels need an explicit stop token")
    out, trace = list(prefix), []
    while True:
        live = [l for l in labels if tuple(l[:len(out)]) == tuple(out)]
        done = [l for l in live if len(l) == len(out)]
        if done:
            return tuple(out), trace
        if not live:
            raise ValueError("prefix cannot reach an allowed label")
        allowed = {l[len(out)] for l in live}
        p = step_probs(tuple(out))
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in p.values()) or not math.isclose(sum(p.values()), 1.0, abs_tol=1e-9):
            raise ValueError("invalid probability distribution")
        mass = sum(p.get(t, 0.0) for t in allowed)
        if mass <= 0:
            raise ValueError("no positive probability allowed by grammar")
        tok = max(sorted(allowed), key=lambda t: p.get(t, 0.0))
        trace.append((mass, tok, p.get(tok, 0.0) / mass if mass else 0.0))
        out.append(tok)


def label_scores(step_probs, labels):
    """Model probability of each complete label: product of the step probabilities along its tokens."""
    res = {}
    for l in labels:
        pr, pre = 1.0, []
        for t in l:
            pr *= step_probs(tuple(pre)).get(t, 0.0); pre.append(t)
        res[tuple(l)] = pr
    return res


UNSUPPORTED = [
    ("properties+anyOf", "can't mix properties with anyOf/oneOf in the same type"),
    ("prefixItems", "prefixItems is broken (items works)"),
    ("number-bounds", "minimum/maximum/exclusive bounds only for type integer, not number"),
    ("nested-ref", "nested $ref is broken"),
    ("pattern-anchors", "patterns must start with ^ and end with $"),
    ("remote-ref", "remote $ref not supported in the C++ converter"),
    ("format", "string formats lack uri and email"),
    ("patternProperties", "patternProperties not supported"),
    ("unlikely", "uniqueItems, contains/minContains, $anchor, not, if/then/else, dependentSchemas unlikely to be implemented"),
    ("additionalProperties-true", "additionalProperties true may produce keys with unescaped newlines"),
]


def lint_schema(schema, path="$", in_ref=False):
    """Returns a list of (json path, rule id, message)."""
    issues = []
    msg = dict(UNSUPPORTED)
    if not isinstance(schema, dict):
        return issues
    t = schema.get("type")
    if "properties" in schema and ("anyOf" in schema or "oneOf" in schema):
        issues.append((path, "properties+anyOf", msg["properties+anyOf"]))
    if "prefixItems" in schema:
        issues.append((path, "prefixItems", msg["prefixItems"]))
    if t == "number" and any(k in schema for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")):
        issues.append((path, "number-bounds", msg["number-bounds"]))
    if "$ref" in schema:
        r = schema["$ref"]
        if not r.startswith("#"):
            issues.append((path, "remote-ref", msg["remote-ref"]))
        if in_ref:
            issues.append((path, "nested-ref", msg["nested-ref"]))
    if "pattern" in schema:
        p = schema["pattern"]
        if not (p.startswith("^") and p.endswith("$")):
            issues.append((path, "pattern-anchors", msg["pattern-anchors"]))
    if schema.get("format") in ("uri", "email"):
        issues.append((path, "format", msg["format"]))
    if "patternProperties" in schema:
        issues.append((path, "patternProperties", msg["patternProperties"]))
    for k in ("uniqueItems", "contains", "minContains", "$anchor", "not", "if", "then", "else", "dependentSchemas"):
        if k in schema:
            issues.append((path, "unlikely", f"{k}: " + msg["unlikely"]))
    if schema.get("additionalProperties") is True:
        issues.append((path, "additionalProperties-true", msg["additionalProperties-true"]))
    for k, sub in schema.get("properties", {}).items():
        issues += lint_schema(sub, f"{path}.{k}", in_ref)
    if isinstance(schema.get("items"), dict):
        issues += lint_schema(schema["items"], f"{path}[]", in_ref)
    for key in ("anyOf", "oneOf", "allOf"):
        for i, sub in enumerate(schema.get(key, [])):
            issues += lint_schema(sub, f"{path}.{key}[{i}]", in_ref)
    for key in ("$defs", "definitions"):
        for k, sub in schema.get(key, {}).items():
            issues += lint_schema(sub, f"{path}.{key}.{k}", True)
    return issues


def validate(obj, schema):
    """Small validator for the subset the book's schemas use (type, enum, required, properties,
    additionalProperties false, integer/number bounds, string maxLength). Returns a list of errors."""
    errs = []
    t = schema.get("type")
    types = {"object": dict, "string": str, "boolean": bool, "array": list}
    if t == "integer":
        if not (isinstance(obj, int) and not isinstance(obj, bool)):
            return [f"expected integer, got {obj!r}"]
    elif t == "number":
        if not (isinstance(obj, (int, float)) and not isinstance(obj, bool)):
            return [f"expected number, got {obj!r}"]
    elif t in types and not isinstance(obj, types[t]):
        return [f"expected {t}, got {type(obj).__name__}"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{obj!r} not in enum")
    for k in ("minimum", "maximum"):
        if k in schema and isinstance(obj, (int, float)):
            if (k == "minimum" and obj < schema[k]) or (k == "maximum" and obj > schema[k]):
                errs.append(f"{obj} violates {k} {schema[k]}")
    if t == "string" and "maxLength" in schema and len(obj) > schema["maxLength"]:
        errs.append("string too long")
    if t == "object":
        for r in schema.get("required", []):
            if r not in obj:
                errs.append(f"missing {r}")
        props = schema.get("properties", {})
        for k, v in obj.items():
            if k in props:
                errs += [f"{k}: {e}" for e in validate(v, props[k])]
            elif schema.get("additionalProperties") is False:
                errs.append(f"unexpected key {k}")
    return errs


def kl(p, q, eps=1e-12):
    return sum(pi * math.log((pi + eps) / (q.get(k, 0.0) + eps)) for k, pi in p.items() if pi > 0)
