"""CPU reference for a causal 48-to-16 kHz FIR decimator and endpoint contract.

Not a general resampler, microphone driver, trained VAD or speech recogniser.
Input samples must be consecutive. The caller must reset on a discontinuity.
"""
from dataclasses import dataclass
import numpy as np


class Decimator48To16:
    def __init__(self, taps=127, cutoff_hz=6800):
        if type(taps) is not int or taps < 3 or taps % 2 == 0 or not 0 < cutoff_hz < 8000:
            raise ValueError('require odd FIR length and cutoff below 8 kHz')
        n = np.arange(taps) - (taps - 1) / 2
        fc = cutoff_hz / 48000
        h = 2 * fc * np.sinc(2 * fc * n) * np.hamming(taps)
        self.h = h / h.sum()
        self.delay_samples = (taps - 1) // 2
        self.reset()

    def reset(self):
        self.history = np.zeros(len(self.h) - 1)
        self.input_count = 0

    def push(self, chunk):
        x = np.asarray(chunk, dtype=np.float64)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError('finite mono input required')
        if not x.size:
            return np.empty(0)
        joined = np.concatenate([self.history, x])
        y = np.convolve(joined, self.h, mode='valid')
        # Global input sample numbers, not the chunk-local index, define phase.
        keep = (-self.input_count) % 3
        self.input_count += x.size
        self.history = joined[-(len(self.h)-1):].copy()
        return y[keep::3]


@dataclass(frozen=True)
class Endpoint:
    start_frame: int
    end_frame: int  # exclusive; includes the silence hold
    reason: str


class EndpointDetector:
    """One boolean per fixed-length consecutive frame; no raw audio retained.

    Start on min_active consecutive frames, close after silence_frames quiet
    frames or at max_frames. Flush explicitly at end of recording.
    """
    def __init__(self, min_active=3, silence_frames=10, max_frames=1500):
        if not all(type(n) is int and n > 0 for n in (min_active, silence_frames, max_frames)) or max_frames < min_active:
            raise ValueError('invalid endpoint policy')
        self.min_active, self.silence_frames, self.max_frames = min_active, silence_frames, max_frames
        self.index = 0
        self.active_run = self.quiet_run = 0
        self.start = None

    def push(self, speech):
        if type(speech) is not bool:
            raise ValueError('expected boolean VAD decision')
        i = self.index
        self.index += 1
        if self.start is None:
            self.active_run = self.active_run + 1 if speech else 0
            if self.active_run < self.min_active:
                return None
            self.start = i - self.min_active + 1
            self.quiet_run = 0
        else:
            self.quiet_run = 0 if speech else self.quiet_run + 1
        if self.index - self.start >= self.max_frames:
            return self._close('duration_limit')
        if self.quiet_run >= self.silence_frames:
            return self._close('silence')
        return None

    def _close(self, reason):
        result = Endpoint(self.start, self.index, reason)
        self.start = None
        self.active_run = self.quiet_run = 0
        return result

    def flush(self):
        if self.start is not None:
            return self._close('end_of_input')
        self.active_run = self.quiet_run = 0
        return None
