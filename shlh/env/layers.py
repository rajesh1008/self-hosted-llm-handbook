"""The environment as a stack of layers, and how fast an unpinned stack drifts (Chapter 10).

A measurement on a laptop (tokens per second, a golden-set score, a memory peak) is a function of every
layer below it. Re-running it gives the same answer only if no layer that affects it has changed. If layer i
changes as a Poisson process with rate lambda_i per month, the probability that it is unchanged after t
months is exp(-lambda_i t), and the probability that the whole stack is unchanged is

    P(t) = exp(-t * sum_i lambda_i)

because independent exponential waiting times compose by adding their rates. Pinning a layer sets its rate
to zero for as long as the pin holds; *recording* a layer (writing down what was there) does not stop drift
but turns an unexplained difference into an explained one. The rates used in Lab 10.1 are labelled: one is
an observed release count (uv's changelog, read 28 November 2026); the rest are case assumptions.
"""
from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Layer:
    name: str
    examples: str
    pinned_by: str          # the artefact that fixes it, or "" if it can only be recorded
    recorded_by: str        # what the environment record captures
    rate_per_month: float   # changes per month when nothing is pinned
    rate_source: str


# Order: bottom of the stack first.
LAYERS = [
    Layer("hardware and firmware", "chip, memory size, power mode, battery vs mains",
          "", "sysctl hw.model, hw.memsize; pmset -g", 0.0,
          "chip and memory fixed per machine; power source and mode change per run and are recorded per run, not modelled as a rate"),
    Layer("operating system", "macOS version and build, Metal driver",
          "", "sw_vers", 0.5, "case assumption: one point or security update every two months"),
    Layer("system tools", "Homebrew and formulae (git, cmake, llama.cpp, ollama)",
          "Brewfile with --no-upgrade; versioned formulae; brew pin", "brew --version; brew list --versions",
          4.0, "case assumption: about four formula changes a month among the tools a developer installs"),
    Layer("Python interpreter", "CPython version and build",
          ".python-version with a full patch version; uv-managed build", "sys.version; uv python list",
          0.5, "case assumption"),
    Layer("Python packages", "numpy, mlx, mlx-lm, transformers and their dependencies",
          "uv.lock (versions, hashes, platform markers)", "importlib.metadata for every installed distribution",
          4.5, "observed for uv itself: releases 0.13.5 (21 Oct) to 0.13.9 (17 Nov 2026), four intervals in 27 days (S-0130); one busy package's rate"),
    Layer("native back-ends", "the wheel chosen for this macOS (mlx macosx_14/15/26/27 builds), Metal kernels",
          "uv.lock plus a pinned macOS version", "wheel tag from the installed distribution's WHEEL file",
          0.5, "case assumption: follows the OS layer"),
    Layer("engines", "ollama, llama.cpp, LM Studio runtime",
          "versioned install or pinned build", "ollama --version; llama-server --version", 4.0,
          "case assumption: about four engine versions a month actually installed by the team (llama.cpp tags builds far more often)"),
    Layer("model artefacts", "weights, tokenizer, chat template, generation config, quantisation settings",
          "models.lock (repo, commit, file sha256)", "hub commit and file hashes; Ollama manifest digest",
          1.0, "case assumption: a repo or tag re-published about monthly"),
    Layer("runtime settings", "environment variables, wired limit, context and parallelism defaults",
          "a checked-in env file read by every script", "environment snapshot of named variables",
          1.0, "case assumption"),
]


def p_unchanged(rates, months: float) -> float:
    """Probability that every layer with these rates is unchanged after `months`."""
    return math.exp(-months * sum(rates))


def half_life_months(rates) -> float:
    """Time until the stack is more likely changed than not: ln 2 / sum of rates."""
    s = sum(rates)
    return math.inf if s == 0 else math.log(2) / s


def packages_unchanged(n_packages: int, rate_each: float, months: float) -> float:
    """n independent packages each releasing at `rate_each` per month, none pinned."""
    return math.exp(-n_packages * rate_each * months)
