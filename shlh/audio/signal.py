"""First-principles audio teaching tools for The Self-Hosted LLM Handbook.

All functions operate on mono float samples in [-1, 1]. Numerical and signal
processing helpers only: NO microphone, internet, GPU or ASR inference occurs.

CAVEATS: fft_resample_offline assumes a periodic complete recording and is NOT
appropriate for live audio chunks without windowing, anti-aliasing and state;
vad_energy_zcr is a deliberately weak deterministic baseline, not a substitute
for a trained VAD validated against speech from the deployment domain.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import gcd
import numpy as np


def pcm_bytes_per_second(sample_rate: int, channels: int, bit_depth: int) -> int:
    """Uncompressed integer PCM; bit_depth is a positive multiple of 8."""
    if sample_rate <= 0 or channels <= 0 or bit_depth <= 0 or bit_depth % 8:
        raise ValueError("positive sample rate/channels and byte-aligned bit depth required")
    return sample_rate * channels * (bit_depth // 8)


def fft_resample_offline(samples: np.ndarray, original_hz: int, target_hz: int) -> np.ndarray:
    """Band-limited FFT-domain resampling of a *whole periodic* mono recording.

    The retained spectrum is scaled by output/input frame count; components
    above the new Nyquist limit are removed on downsampling. The FFT's periodic
    boundary assumption can ring around joins and must be treated explicitly.
    """
    if original_hz <= 0 or target_hz <= 0:
        raise ValueError("sample rates must be positive")
    src = np.asarray(samples, dtype=np.float64)
    if src.ndim != 1 or src.size == 0 or not np.isfinite(src).all():
        raise ValueError("nonempty finite mono signal required")
    n_out = int(round(src.size * target_hz / original_hz))
    if n_out < 2:
        raise ValueError("target frame count too small")
    spectrum = np.fft.rfft(src)
    target = np.zeros(n_out // 2 + 1, dtype=np.complex128)
    n_copy = min(len(target), len(spectrum))
    target[:n_copy] = spectrum[:n_copy]
    # A real-valued Nyquist bin has no imaginary component.
    if n_out % 2 == 0:
        target[-1] = target[-1].real
    # For even input -> longer output, the original Nyquist must be divided
    # across positive and negative frequency bins rather than doubled.
    if n_out > src.size and src.size % 2 == 0:
        target[src.size // 2] *= 0.5
    return np.fft.irfft(target, n=n_out).astype(np.float64) * (n_out / src.size)


def frame_metrics(samples: np.ndarray, sample_rate: int, frame_ms: int = 20, hop_ms: int = 10):
    """Return frame starts (samples), RMS energy and zero-crossing rate."""
    if sample_rate <= 0 or frame_ms <= 0 or hop_ms <= 0:
        raise ValueError("positive rates/window sizes required")
    win = int(round(sample_rate * frame_ms / 1000))
    hop = int(round(sample_rate * hop_ms / 1000))
    if win < 2 or hop < 1:
        raise ValueError("frame and hop too short at this sample rate")
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim != 1 or data.size < win or not np.isfinite(data).all():
        raise ValueError("invalid mono waveform or recording shorter than one frame")
    starts = np.arange(0, data.size - win + 1, hop, dtype=np.int64)
    frames = np.lib.stride_tricks.sliding_window_view(data, win)[starts]
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    zcr = np.mean((frames[:, 1:] >= 0) != (frames[:, :-1] >= 0), axis=1)
    return starts, rms, zcr


def vad_energy_zcr(
    samples: np.ndarray, sample_rate: int, *, frame_ms: int = 20,
    hop_ms: int = 10, rms_threshold: float = 0.03,
    max_zcr: float = 0.28, hangover_ms: int = 100,
):
    """Energy-and-ZCR baseline, with a hold after each detected frame.

    Not a phonetic classifier. This baseline can detect tones and low-ZCR noise,
    and can miss whispered or distant speech. Use only for the labelled lab.
    """
    if rms_threshold < 0 or not (0 <= max_zcr <= 1) or hangover_ms < 0:
        raise ValueError("invalid VAD threshold or hangover")
    starts, rms, zcr = frame_metrics(samples, sample_rate, frame_ms, hop_ms)
    raw = (rms >= rms_threshold) & (zcr <= max_zcr)
    held = np.zeros_like(raw)
    remaining = 0
    hangover_frames = int(np.ceil(hangover_ms / hop_ms))
    for i, active in enumerate(raw):
        if active:
            remaining = hangover_frames
            held[i] = True
        elif remaining > 0:
            held[i] = True
            remaining -= 1
    return starts, raw, held, rms, zcr


def chunk_audio(samples: np.ndarray, sample_rate: int, *, window_s: float = 30.0,
                overlap_s: float = 2.0):
    """Yield (start_sample,end_sample) chunks covering every sample.

    Transcript deduplication/timestamp reconciliation are separate tasks.
    """
    if sample_rate <= 0 or window_s <= 0 or overlap_s < 0 or overlap_s >= window_s:
        raise ValueError("window must be longer than overlap")
    arr = np.asarray(samples)
    if arr.ndim != 1:
        raise ValueError("mono signal required")
    window = max(1, int(round(window_s * sample_rate)))
    overlap = int(round(overlap_s * sample_rate))
    if overlap >= window:
        raise ValueError("rounded overlap must be smaller than window")
    pos = 0
    while pos < arr.size:
        end = min(pos + window, arr.size)
        yield pos, end
        if end == arr.size:
            break
        pos = end - overlap


@dataclass(frozen=True)
class LatencyBudget:
    capture_ms: float
    vad_hangover_ms: float
    asr_ms: float
    llm_ttft_ms: float
    tts_first_audio_ms: float
    network_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (self.capture_ms + self.vad_hangover_ms + self.asr_ms
                + self.llm_ttft_ms + self.tts_first_audio_ms + self.network_ms)


def latency_budget_ms(*, capture_ms: float, vad_hangover_ms: float,
                      audio_window_s: float, asr_realtime_factor: float,
                      llm_ttft_ms: float, tts_first_audio_ms: float,
                      network_ms: float = 0.0) -> LatencyBudget:
    values = (capture_ms, vad_hangover_ms, audio_window_s, asr_realtime_factor,
              llm_ttft_ms, tts_first_audio_ms, network_ms)
    if not all(np.isfinite(x) and x >= 0 for x in values):
        raise ValueError("nonnegative finite latency inputs required")
    return LatencyBudget(capture_ms, vad_hangover_ms,
                         audio_window_s * asr_realtime_factor * 1000,
                         llm_ttft_ms, tts_first_audio_ms, network_ms)
