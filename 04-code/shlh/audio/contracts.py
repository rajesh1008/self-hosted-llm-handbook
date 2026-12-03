"""Chapter 16 teaching contracts. No real ASR, diarisation or playback."""
from dataclasses import dataclass
from collections import deque
from math import isfinite
from typing import Iterable
import unicodedata


def edit_distance(reference, hypothesis):
    """Unit-cost insertions, deletions and substitutions, two-row DP."""
    prev = list(range(len(hypothesis) + 1))
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j-1] + (a != b)))
        prev = row
    return prev[-1]


def words(text):
    # Keep punctuation; casefold and NFC are a documented teaching policy.
    return unicodedata.normalize('NFC', text).casefold().split()


def corpus_wer(pairs):
    """Micro-average; empty references still contribute insertions."""
    errors = total = 0
    for ref, hyp in pairs:
        r, h = words(ref), words(hyp)
        errors += edit_distance(r, h)
        total += len(r)
    if total == 0:
        raise ValueError('WER undefined when entire reference corpus is empty')
    return errors, total, errors / total


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    speaker: str

    def __post_init__(self):
        if not (isfinite(self.start) and isfinite(self.end) and 0 <= self.start < self.end and self.speaker):
            raise ValueError('invalid turn')


def attribute_word(start, end, turns: Iterable[Turn], min_fraction=0.5):
    """Assign only with unique sufficient overlap; ties/gaps become UNKNOWN.

    Union intervals per speaker to avoid double-counting redundant turns.
    This is an attribution heuristic, not a diarisation model or DER scorer.
    """
    if not (isfinite(start) and isfinite(end) and 0 <= start < end and 0 < min_fraction <= 1):
        raise ValueError('invalid word or threshold')
    intervals = {}
    for t in turns:
        a, b = max(start, t.start), min(end, t.end)
        if a < b:
            intervals.setdefault(t.speaker, []).append((a, b))
    scores = []
    for name, spans in intervals.items():
        total = 0.0
        a, b = sorted(spans)[0]
        for x, y in sorted(spans)[1:]:
            if x > b:
                total += b-a
                a,b = x,y
            else:
                b = max(b,y)
        scores.append((total + b-a, name))
    scores.sort(reverse=True)
    if not scores or scores[0][0] < min_fraction * (end-start):
        return 'UNKNOWN'
    if len(scores) > 1 and abs(scores[0][0] - scores[1][0]) <= 1e-9:
        return 'UNKNOWN'
    return scores[0][1]


class PlaybackFence:
    """Single-threaded turn-generation reference; not a synchronisation primitive."""
    def __init__(self, max_bytes=5760):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError('positive byte budget required')
        self.generation = 0
        self.pending = deque()
        self.max_bytes = max_bytes
        self.queued_bytes = 0

    def interrupt(self):
        self.generation += 1
        self.pending.clear()
        self.queued_bytes = 0
        return self.generation

    def enqueue(self, generation, pcm):
        return self.try_enqueue(generation, pcm) == 'accepted'

    def try_enqueue(self, generation, pcm):
        if generation != self.generation:
            return 'stale'
        if not isinstance(pcm, bytes) or not pcm:
            raise ValueError('nonempty bytes required')
        if len(pcm) > self.max_bytes - self.queued_bytes:
            return 'full'  # producer must pause or abort; never silently discard current audio
        self.pending.append((generation, pcm))
        self.queued_bytes += len(pcm)
        return 'accepted' 

    def dequeue(self):
        while self.pending:
            generation, pcm = self.pending.popleft()
            self.queued_bytes -= len(pcm)
            if generation == self.generation:
                return pcm
        return None
