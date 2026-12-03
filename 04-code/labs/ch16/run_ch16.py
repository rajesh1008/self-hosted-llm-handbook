"""Chapter 16 CPU lab: signal arithmetic, aliasing, simple VAD and latency budget.

EXECUTED means this exact code ran on a CPU. Synthetic tones are not real speech.
There is no microphone, ASR model, TTS model or Mac hardware in this lab.
"""
from pathlib import Path
import json
import numpy as np
from shlh.audio import (pcm_bytes_per_second, fft_resample_offline,
                        vad_energy_zcr, chunk_audio, latency_budget_ms)


def frame_truth(starts, sample_rate, *, frame_ms=20):
    # Speech-like segments on synthetic data; 50%-of-frame overlap criterion.
    truth=[(0.45,1.35),(1.8,2.6),(3.5,4.25)]
    mids=(starts+round(sample_rate*frame_ms/2000))/sample_rate
    return np.array([any(a <= m < b for a,b in truth) for m in mids])


def main():
    fs = 16000
    n = fs*5
    rng=np.random.default_rng(16016)
    t=np.arange(n)/fs
    # Silence plus speech-like tonal segments with slowly changing pitch.
    x=np.zeros(n)
    spans=[(.45,1.35),(1.8,2.6),(3.5,4.25)]
    for a,b in spans:
        i,j=round(a*fs),round(b*fs)
        u=t[i:j]-a
        taper=np.sin(np.pi*np.linspace(0,1,j-i))**2
        x[i:j] += taper*(.16*np.sin(2*np.pi*(160*u + 12*u*u))
                          +.07*np.sin(2*np.pi*340*u))
    # Strong short noise burst, intentionally capable of confusing energy VAD.
    i,j=int(2.9*fs),int(3.15*fs)
    x[i:j] += rng.normal(0,.11,j-i)
    starts,raw,held,rms,zcr=vad_energy_zcr(x,fs,rms_threshold=.03,max_zcr=.28,hangover_ms=110)
    truth=frame_truth(starts,fs)
    tp=int(np.sum(held&truth)); fp=int(np.sum(held&~truth)); fn=int(np.sum((~held)&truth))
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    t48=np.arange(48000)/48000
    high=np.sin(2*np.pi*11000*t48)
    naive=high[::3]
    filtered=fft_resample_offline(high,48000,16000)
    budget=latency_budget_ms(capture_ms=120,vad_hangover_ms=180,
                audio_window_s=2.4,asr_realtime_factor=.25,
                llm_ttft_ms=450,tts_first_audio_ms=210,network_ms=40)
    result={
      'evidence':'EXECUTED_CPU_SYNTHETIC_AUDIO_NO_ASR_OR_MAC',
      'sample_rate':fs, 'pcm_16khz_mono_16bit_bytes_per_second':pcm_bytes_per_second(16000,1,16),
      'frames':len(starts), 'frame_counts':{'tp':tp,'fp':fp,'fn':fn},
      'frame_precision':round(precision,6), 'frame_recall':round(recall,6),
      'noise_burst':'seeded synthetic Gaussian noise 2.90–3.15 s',
      'alias_test':{'source_tone_hz':11000,'target_sample_rate_hz':16000,
                    'naive_rms':round(float(np.sqrt(np.mean(naive**2))),8),
                    'fft_antialias_rms':round(float(np.sqrt(np.mean(filtered**2))),8)},
      'chunk_65_s_30_s_window_2_s_overlap':list(chunk_audio(np.zeros(65000),1000,window_s=30,overlap_s=2)),
      'latency_budget_ms':{'capture':budget.capture_ms,'vad':budget.vad_hangover_ms,
                 'asr_synthetic_estimate':budget.asr_ms,'llm_ttft_synthetic_estimate':budget.llm_ttft_ms,
                 'tts_synthetic_estimate':budget.tts_first_audio_ms,'network':budget.network_ms,
                 'total_synthetic_estimate':budget.total_ms},
    }
    output=Path(__file__).resolve().parents[2]/'runs/ch16'
    output.mkdir(parents=True,exist_ok=True)
    (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'derived.txt').write_text('CPU SYNTHETIC CH16\n'+json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
