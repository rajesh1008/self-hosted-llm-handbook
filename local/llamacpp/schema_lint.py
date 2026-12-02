#!/usr/bin/env python3
"""Flag JSON-schema features that llama.cpp's schema-to-grammar converter documents as unsupported or broken
(grammars/README.md, read 28 Nov 2026). Those features are skipped silently, so the grammar enforces less
than the schema says. Exit status 1 if anything is found.

    python3 local/llamacpp/schema_lint.py schema.json [more.json ...]
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shlh.gguf.grammar import lint_schema

bad = 0
for p in sys.argv[1:]:
    sch = json.load(open(p))
    sch = sch.get("schema", sch.get("json_schema", {}).get("schema", sch)) if isinstance(sch, dict) else sch
    for path, rule, msg in lint_schema(sch):
        print(f"{p}: {path}: [{rule}] {msg}"); bad += 1
print(f"{bad} finding(s)")
sys.exit(1 if bad else 0)
