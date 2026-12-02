"""CPU-only contract tests for Chapter 16 audio pipeline arithmetic."""
import numpy as np
import pytest
from shlh.audio import (pcm_bytes_per_second, fft_resample_offline,
                        frame_metrics, vad_energy_zcr, chunk_audio, latency_budget_ms)


def test_pcm_arithmetic():
    assert pcm_bytes_per_second(16000, 1, 16) == 32000
    assert pcm_bytes_per_second(48000, 2, 24) == 288000
    with pytest.raises(ValueError):
        pcm_bytes_per_second(16000, 1, 7)


def test_fft_resample_retains_in_band_and_removes_out_of_band():
    fs = 48000
    t = np.arange(fs, dtype=np.float64) / fs
    in_band = np.sin(2 * np.pi * 1000 * t)
    out_band = np.sin(2 * np.pi * 11000 * t)
    y = fft_resample_offline(in_band, 48000, 16000)
    z = fft_resample_offline(out_band, 48000, 16000)
    assert y.size == 16000
    assert np.sqrt(np.mean((y - np.sin(2*np.pi*1000*np.arange(16000)/16000))**2)) < 1e-8
    assert np.sqrt(np.mean(z*z)) < 1e-8
    naive = out_band[::3]
    assert np.sqrt(np.mean(naive * naive)) > 0.6  # alias appears after naive decimation


def test_silence_and_tone_vad_with_hangover():
    fs = 16000
    x = np.zeros(fs, dtype=np.float64)
    x[fs//4:fs//2] = .2*np.sin(2*np.pi*180*np.arange(fs//4)/fs)
    starts, raw, held, rms, zcr = vad_energy_zcr(x, fs, hangover_ms=90)
    assert raw.any()
    assert held.sum() >= raw.sum()
    assert held.sum() > raw.sum()
    assert not held[0]
    assert not held[-1]
    assert len(starts) == len(rms) == len(zcr)


def test_chunking_no_gaps_and_correct_overlap():
    x=np.zeros(65000, dtype=np.float64)
    chunks=list(chunk_audio(x,1000,window_s=30,overlap_s=2))
    assert chunks == [(0,30000),(28000,58000),(56000,65000)]
    assert chunks[0][0] == 0 and chunks[-1][1] == len(x)
    with pytest.raises(ValueError):
        list(chunk_audio(x,1000,window_s=2,overlap_s=2))


def test_latency_budget_arithmetic():
    b = latency_budget_ms(capture_ms=120, vad_hangover_ms=180,
                          audio_window_s=2.4, asr_realtime_factor=.25,
                          llm_ttft_ms=450, tts_first_audio_ms=210,
                          network_ms=40)
    assert b.asr_ms == pytest.approx(600)
    assert b.total_ms == pytest.approx(1600)
    with pytest.raises(ValueError):
        latency_budget_ms(capture_ms=-1,vad_hangover_ms=0,audio_window_s=1,
                          asr_realtime_factor=0,llm_ttft_ms=0,tts_first_audio_ms=0)


def test_frame_validation():
    with pytest.raises(ValueError):
        frame_metrics(np.zeros(4),16000)
    with pytest.raises(ValueError):
        fft_resample_offline(np.array([float('nan')]),48000,16000)
