"""The "ask the policy" persona as a generation profile (Chapter 14). Run to print its lint result and YAML:
    python3 apps/ask_policy/persona.py
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from shlh.gen.profile import GenerationProfile, lint, to_yaml

POLICY = open(os.path.join(HERE, "policy.md"), encoding="utf-8").read()

INSTRUCTIONS = (
    "You answer questions from Saffron Ledger staff about the client data handling policy below. "
    "Answer only from the policy text. Quote the clause number for every rule you state, for example (4.2). "
    "If the policy does not answer the question, say so and suggest asking the data-protection officer. "
    "Answers are a first reading, not a ruling. Keep answers under 150 words."
)


def profile(engine="ollama", engine_version="0.40.17", model_digest="(model lock)", template_digest="(model lock)"):
    # The policy text goes after the fixed instructions and nothing that changes per turn (no date, no user
    # name) is placed in the system message, so the whole system prompt is a reusable prefix.
    return GenerationProfile(
        persona="saffron/policy:v1", engine=engine, engine_version=engine_version,
        model_digest=model_digest, template_digest=template_digest, task="answering",
        sampler={"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
                 "repeat_last_n": 0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 15},
        max_tokens=1024, num_ctx=16384, stop=[],
        reasoning={"model_reasons": True, "effort": "low", "budget": 512},
        system_prompt=INSTRUCTIONS + "\n\n" + POLICY,
        expected_output_tokens=220, expected_prompt_tokens=9000)


if __name__ == "__main__":
    p = profile()
    print("lint:", lint(p) or "0 failures")
    print(to_yaml(p))
