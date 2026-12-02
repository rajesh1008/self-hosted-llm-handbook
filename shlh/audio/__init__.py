"""Chapter 16: deterministic, CPU-only audio arithmetic and teaching VAD.

Not a production speech recogniser or security-grade VAD.
"""
from .signal import pcm_bytes_per_second, fft_resample_offline, frame_metrics, vad_energy_zcr, chunk_audio, latency_budget_ms
