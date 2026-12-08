#!/usr/bin/env python3
"""
Fetch ElevenLabs v4 (`liam`) clips for `jolteon_fun_60s_cues.json` via OpenRouter TTS
(after passing the strict pre-TTS gate), lock the zero-overlap timeline
(`output/jolteon_fun_60s_locked.json`), and master an upbeat, playful studio stereo mix
(`output/jolteon_fun_60s_master.wav`) with custom synced SFX for all 6 cuts!
"""
import json
import math
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent
TUT_ROOT = Path(os.environ.get("TEXELATLAS_TUTORIALS_DIR", str(ROOT.parent.parent / "tutorials")))
PLUGIN_SCRIPTS = Path.home() / ".gemini/config/plugins/texelatlas-storycraft/skills/episode-script/scripts"
sys.path.insert(0, str(PLUGIN_SCRIPTS))
from check_script_before_tts import assert_script_ready

CUES_JSON = ROOT / "jolteon_fun_60s_cues.json"
OUT_DIR = ROOT / "output"
CLIPS_DIR = OUT_DIR / "voice_clips_fun_60s"
LOCKED_JSON = OUT_DIR / "jolteon_fun_60s_locked.json"
OUT_WAV = OUT_DIR / "jolteon_fun_60s_master.wav"
SR = 44100


def load_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    for env_path in [TUT_ROOT / ".env", ROOT.parent / ".env", ROOT / ".env"]:
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if line.startswith("OPENROUTER_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    raise RuntimeError("Missing OPENROUTER_API_KEY in environment or .env")


def call_openrouter_tts(api_key: str, model: str, voice: str, text: str, out_mp3: Path):
    payload = json.dumps({
        "model": model,
        "input": text,
        "voice": voice,
        "response_format": "mp3",
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/audio/speech",
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/wrong-nebula/jolteon",
            "X-Title": "Jolteon 60s Showcase",
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=150) as resp:
                out_mp3.write_bytes(resp.read())
                return
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"OpenRouter TTS HTTP {e.code}: {err_body}")
        except TimeoutError:
            if attempt == 2:
                raise
            print(f"           timeout on attempt {attempt + 1}, retrying...", flush=True)


def decode_mp3_mono(path: Path, tempo: float = 1.0) -> np.ndarray:
    filters = ["silenceremove=start_periods=1:start_silence=0.03:start_threshold=-38dB:stop_periods=-1:stop_duration=0.09:stop_threshold=-38dB"]
    if abs(tempo - 1.0) > 0.005:
        filters.append(f"atempo={tempo:.4f}")
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-filter:a", ",".join(filters), "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def apply_stereo_plate_reverb(L, R, wet=0.17, rt60=0.68):
    rng = np.random.default_rng(7761)
    ir_len = int(SR * rt60)
    t = np.linspace(0, rt60, ir_len, endpoint=False)
    decay = np.exp(-t * (6.9 / rt60))
    pre = int(0.012 * SR)
    irL = np.zeros(ir_len)
    irR = np.zeros(ir_len)
    irL[pre:] = rng.standard_normal(ir_len - pre) * decay[:ir_len - pre]
    irR[pre:] = rng.standard_normal(ir_len - pre) * decay[:ir_len - pre]
    b, a = signal.butter(2, 5400 / (SR / 2), btype="low")
    irL = signal.lfilter(b, a, irL)
    irR = signal.lfilter(b, a, irR)
    irL /= (np.sqrt(np.sum(irL ** 2)) + 1e-9)
    irR /= (np.sqrt(np.sum(irR ** 2)) + 1e-9)
    wetL = signal.fftconvolve(L, irL, mode="full")[:len(L)]
    wetR = signal.fftconvolve(R, irR, mode="full")[:len(R)]
    return L * (1.0 - wet * 0.22) + wetL * wet, R * (1.0 - wet * 0.22) + wetR * wet


def synth_note(freq, dur, vel=0.11, style="marimba"):
    n = max(1, int(SR * dur))
    t = np.linspace(0, dur, n, endpoint=False)
    if style == "celesta":
        env = np.minimum(1.0, t / 0.005) * np.exp(-t * 3.0)
        sig = (0.68 * np.sin(2 * np.pi * freq * t)
               + 0.22 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 5.2)
               + 0.10 * np.sin(2 * np.pi * freq * 4.0 * t) * np.exp(-t * 9.0))
    elif style == "marimba":
        env = np.minimum(1.0, t / 0.004) * np.exp(-t * 5.8)
        sig = (0.78 * np.sin(2 * np.pi * freq * t)
               + 0.18 * np.sin(2 * np.pi * freq * 3.98 * t) * np.exp(-t * 14.0))
    elif style == "pluck":
        env = np.minimum(1.0, t / 0.003) * np.exp(-t * 6.5)
        sig = (0.65 * np.sin(2 * np.pi * freq * t)
               + 0.25 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 9.0)
               + 0.10 * np.sin(2 * np.pi * freq * 3.0 * t) * np.exp(-t * 12.0))
    elif style == "bass":
        env = np.minimum(1.0, t / 0.008) * np.exp(-t * 3.6)
        sig = (0.72 * np.sin(2 * np.pi * freq * t)
               + 0.22 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 5.5)
               + 0.06 * np.sin(2 * np.pi * freq * 3.0 * t) * np.exp(-t * 9.0))
    else:
        env = np.minimum(1.0, t / 0.005) * np.exp(-t * 2.4)
        sig = (0.66 * np.sin(2 * np.pi * freq * t)
               + 0.22 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 3.8)
               + 0.12 * np.sin(2 * np.pi * freq * 3.0 * t) * np.exp(-t * 6.5))
    return sig * env * vel


def synth_pad(freqs, dur, attack=0.35, release=0.9, vel=0.07):
    n = max(1, int(SR * dur))
    t = np.linspace(0, dur, n, endpoint=False)
    env = np.minimum(1.0, t / max(0.05, attack)) * np.minimum(1.0, (dur - t) / max(0.05, release))
    outL = np.zeros(n)
    outR = np.zeros(n)
    for idx, f in enumerate(freqs):
        det = 1.0 + (idx - len(freqs) * 0.5) * 0.0018
        phL = 2 * np.pi * f * det * t
        phR = 2 * np.pi * f * (2.0 - det) * t
        outL += 0.72 * np.sin(phL) + 0.20 * np.sin(phL * 2.0)
        outR += 0.72 * np.sin(phR) + 0.20 * np.sin(phR * 2.0)
    outL /= max(1, len(freqs))
    outR /= max(1, len(freqs))
    b, a = signal.butter(2, 1900 / (SR / 2), btype="low")
    return signal.lfilter(b, a, outL) * env * vel, signal.lfilter(b, a, outR) * env * vel


def synth_shaker(rng, dur=0.045, vel=0.04):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    env = np.minimum(1.0, t / 0.004) * np.exp(-t * 65.0)
    b, a = signal.butter(2, [4500 / (SR / 2), 11000 / (SR / 2)], btype="band")
    return signal.lfilter(b, a, rng.standard_normal(n)) * env * vel


def synth_kick(dur=0.14, vel=0.13):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f = 48.0 + 115.0 * np.exp(-t * 34.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.minimum(1.0, t / 0.003) * np.exp(-t * 22.0)
    return np.sin(ph) * env * vel


def add_stereo(bufL, bufR, start_sec, sigL, sigR=None, pan=0.0):
    if sigR is None:
        gL = math.cos((pan + 1.0) * math.pi * 0.25)
        gR = math.sin((pan + 1.0) * math.pi * 0.25)
        sigR = sigL * gR
        sigL = sigL * gL
    i0 = max(0, int(round(start_sec * SR)))
    end = min(len(bufL), i0 + len(sigL))
    if end > i0:
        bufL[i0:end] += sigL[:end - i0]
        bufR[i0:end] += sigR[:end - i0]


def sfx_whoosh(rng, dur=0.16, vel=0.12):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    env = np.sin(np.pi * t / dur) ** 1.6
    b, a = signal.butter(2, [380 / (SR / 2), 2600 / (SR / 2)], btype="band")
    return signal.lfilter(b, a, rng.standard_normal(n)) * env * vel


def sfx_pop(freq=680.0, dur=0.08, vel=0.11):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f = freq * (1.0 + 0.55 * np.exp(-t * 45.0))
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.minimum(1.0, t / 0.003) * np.exp(-t * 38.0)
    return np.sin(ph) * env * vel


def sfx_bonk(dur=0.14, vel=0.11):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f = 240.0 * np.exp(-t * 8.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.minimum(1.0, t / 0.004) * np.exp(-t * 20.0)
    return np.sin(ph) * env * vel


def sfx_race_beep(freq=660.0, dur=0.10, vel=0.10):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    env = np.minimum(1.0, t / 0.004) * np.minimum(1.0, (dur - t) / 0.015)
    return (0.8 * np.sin(2 * np.pi * freq * t) + 0.2 * np.sin(4 * np.pi * freq * t)) * env * vel


def sfx_bloom_chord(dur=1.6, vel=0.13):
    freqs = [146.83, 220.0, 293.66, 369.99, 440.0, 587.33, 739.99]
    L, R = synth_pad(freqs, dur, attack=0.10, release=1.1, vel=vel)
    for k, f in enumerate(freqs[2:]):
        add_stereo(L, R, k * 0.04, synth_note(f * 2.0, 0.85, vel=vel * 0.42, style="celesta"), pan=(k - 2) * 0.24)
    return L, R


def main():
    assert_script_ready(CUES_JSON, strict=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    spec = json.loads(CUES_JSON.read_text())
    model = spec.get("voice_model", "elevenlabs/eleven-v4")
    voice = spec.get("voice_id", "liam")
    tag = f"{model.replace('/', '_')}__{voice}"

    # 1. Fetch all 6 clips via OpenRouter TTS (cached if already present)
    api_key = None
    clip_paths = []
    for c in spec["cues"]:
        out_mp3 = CLIPS_DIR / f"{c['id']}__{tag}.mp3"
        clip_paths.append(out_mp3)
        if out_mp3.exists() and out_mp3.stat().st_size > 8_000:
            print(f"  [cached] {out_mp3.name} ({out_mp3.stat().st_size / 1024:.1f} KB)", flush=True)
            continue
        if api_key is None:
            api_key = load_api_key()
        print(f"  [TTS]    {c['id']} ({voice}, {len(c['narration'].split())} words)...", flush=True)
        call_openrouter_tts(api_key, model, voice, c["narration"], out_mp3)
        print(f"           saved {out_mp3.name} ({out_mp3.stat().st_size / 1024:.1f} KB)", flush=True)

    # 2. Measure 1.0x raw voice durations and fit strictly <= 59.0s (natural brisk cadence)
    raw_durs = [len(decode_mp3_mono(p, tempo=1.0)) / SR for p in clip_paths]
    raw_voice_sum = sum(raw_durs)
    post_gap = 0.12
    tail_pad = 0.55
    gaps_sum = sum(float(c.get("pre_gap_sec", 0.10)) + post_gap for c in spec["cues"]) + tail_pad
    target_voice_budget = 59.0 - gaps_sum
    if raw_voice_sum <= target_voice_budget:
        tempo = 1.04
    else:
        tempo = min(1.30, raw_voice_sum / max(20.0, target_voice_budget))
    print(f"Raw voice sum={raw_voice_sum:.2f}s | gaps+tail={gaps_sum:.2f}s | chosen tempo={tempo:.3f}x", flush=True)

    t_cur = 0.0
    segs = []
    waves = []
    for c, clip in zip(spec["cues"], clip_paths):
        v = decode_mp3_mono(clip, tempo=tempo)
        waves.append(v)
        dur = len(v) / SR
        pre = float(c.get("pre_gap_sec", 0.10))
        s_start = t_cur
        v_start = t_cur + pre
        v_end = v_start + dur
        s_end = v_end + post_gap
        segs.append({
            "seg_id": c["id"],
            "act": c["act"],
            "scene": c["scene"],
            "narration": c["narration"],
            "symbols_on_screen": c.get("symbols_on_screen", []),
            "clip_path": str(clip.relative_to(ROOT)),
            "tempo": round(tempo, 4),
            "start_sec": round(s_start, 4),
            "voice_start_sec": round(v_start, 4),
            "voice_duration_sec": round(dur, 4),
            "voice_end_sec": round(v_end, 4),
            "end_sec": round(s_end, 4),
            "duration_sec": round(s_end - s_start, 4),
        })
        t_cur = s_end

    total_dur = round(t_cur + tail_pad, 4)
    segs[-1]["end_sec"] = total_dur
    segs[-1]["duration_sec"] = round(total_dur - segs[-1]["start_sec"], 4)

    n_samples = int(math.ceil(total_dur * SR))
    voice_buf = np.zeros(n_samples, dtype=np.float64)
    musL = np.zeros(n_samples, dtype=np.float64)
    musR = np.zeros(n_samples, dtype=np.float64)
    sfxL = np.zeros(n_samples, dtype=np.float64)
    sfxR = np.zeros(n_samples, dtype=np.float64)
    rng = np.random.default_rng(202699)

    # Clean RMS-normalized Liam narration
    for s, v in zip(segs, waves):
        rms = math.sqrt(float(np.mean(v ** 2)) + 1e-12)
        if rms > 1e-5:
            v = v * (0.180 / rms)
        i0 = int(round(s["voice_start_sec"] * SR))
        end = min(n_samples, i0 + len(v))
        voice_buf[i0:end] += v[:end - i0]

    # Upbeat 126 BPM playful studio groove (eighth-note = 0.238s)
    step = 0.238
    PROFILES = [
        ("marimba", 146.83, [293.66, 369.99, 440.00, 587.33, 440.00, 369.99, 493.88, 587.33], [146.83, 220.0, 293.66, 369.99]),
        ("pluck",   164.81, [329.63, 440.00, 493.88, 659.25, 587.33, 493.88, 440.00, 587.33], None),
        ("marimba", 130.81, [261.63, 329.63, 392.00, 523.25, 493.88, 392.00, 440.00, 523.25], [130.81, 196.0, 261.63, 329.63]),
        ("celesta", 146.83, [293.66, 369.99, 440.00, 587.33, 659.25, 587.33, 493.88, 440.00], [146.83, 220.0, 293.66, 369.99]),
        ("marimba", 164.81, [329.63, 392.00, 493.88, 659.25, 739.99, 659.25, 587.33, 659.25], [164.81, 246.94, 329.63, 493.88]),
        ("celesta", 146.83, [293.66, 369.99, 440.00, 587.33, 659.25, 739.99, 880.00, 739.99], [146.83, 220.0, 293.66, 369.99, 587.33]),
    ]

    for idx, s in enumerate(segs):
        style, bass_f, scale, pad_freqs = PROFILES[idx % len(PROFILES)]
        st = s["start_sec"]
        if idx > 0:
            add_stereo(sfxL, sfxR, max(0.0, st - 0.04), sfx_whoosh(rng, 0.16, 0.12))

        # Custom playful synced SFX per cut!
        if idx == 0:
            # Cold-Start Race: start light beeps + instant 348ms Jolteon win chime!
            add_stereo(sfxL, sfxR, st + 0.12, sfx_race_beep(523.25, 0.09, 0.09), pan=-0.2)
            add_stereo(sfxL, sfxR, st + 0.30, sfx_race_beep(587.33, 0.09, 0.09), pan=-0.1)
            add_stereo(sfxL, sfxR, st + 0.50, sfx_race_beep(880.00, 0.12, 0.11), pan=0.0)
            add_stereo(sfxL, sfxR, st + 0.85, synth_note(1174.66, 0.36, 0.12, "celesta"), pan=-0.25)
            add_stereo(sfxL, sfxR, st + 0.93, synth_note(1479.98, 0.40, 0.11, "celesta"), pan=-0.15)
        elif idx == 1:
            # 6 scene line chips snapping in + STRICT=PASS chime!
            for k, f in enumerate([523.25, 587.33, 659.25, 739.99, 880.00, 987.77]):
                add_stereo(sfxL, sfxR, st + 0.18 + k * 0.14, sfx_pop(f, 0.075, 0.09), pan=-0.30 + k * 0.12)
            add_stereo(sfxL, sfxR, st + 1.45, synth_note(1174.66, 0.32, 0.11, "celesta"), pan=0.0)
            add_stereo(sfxL, sfxR, st + 1.54, synth_note(1479.98, 0.36, 0.11, "celesta"), pan=0.15)
        elif idx == 2:
            # 311 FPS Metal RT chime + playful Chrome 1.25 GB RAM bonk!
            add_stereo(sfxL, sfxR, st + 0.95, synth_note(1046.50, 0.28, 0.11, "celesta"), pan=-0.35)
            add_stereo(sfxL, sfxR, st + 1.04, synth_note(1318.51, 0.34, 0.11, "celesta"), pan=-0.28)
            add_stereo(sfxL, sfxR, st + 1.42, sfx_bonk(0.14, 0.11), pan=0.35)
        elif idx == 3:
            # Silky split-wipe shimmer chime!
            for k, f in enumerate([739.99, 880.00, 1174.66, 1479.98]):
                add_stereo(sfxL, sfxR, st + 1.15 + k * 0.08, synth_note(f, 0.34, 0.10, "celesta"), pan=-0.25 + k * 0.16)
        elif idx == 4:
            # 6-character Mexican wave ascending bounce pops!
            wave_f = [587.33, 659.25, 739.99, 880.00, 987.77, 1174.66]
            for k, f in enumerate(wave_f):
                add_stereo(sfxL, sfxR, st + 0.60 + k * 0.18, sfx_pop(f, 0.09, 0.095), pan=-0.40 + k * 0.16)
        elif idx == 5:
            # 4 bouncing gallery card pops + joyful bloom chord!
            for k, f in enumerate([587.33, 739.99, 880.00, 1174.66]):
                add_stereo(sfxL, sfxR, st + 0.08 + k * 0.08, sfx_pop(f, 0.08, 0.09), pan=-0.30 + k * 0.20)
            bL, bR = sfx_bloom_chord(1.5, vel=0.12)
            add_stereo(sfxL, sfxR, st + 0.45, bL, bR)

        if pad_freqs is not None:
            pL, pR = synth_pad(pad_freqs, max(1.0, s["duration_sec"] - 0.12), attack=0.35, release=0.8, vel=0.062 if idx < len(segs) - 1 else 0.095)
            add_stereo(musL, musR, st + 0.04, pL, pR)

        t_m = st + 0.06
        k = 0
        stop_t = (total_dur - 0.9) if idx == len(segs) - 1 else (s["end_sec"] - 0.10)
        while t_m < stop_t:
            vel = 0.084 if style != "celesta" else 0.074
            add_stereo(musL, musR, t_m, synth_note(scale[k % len(scale)], step * 1.4, vel, style), pan=((k % 5) - 2) * 0.22)
            if k % 4 == 0:
                add_stereo(musL, musR, t_m, synth_kick(0.13, 0.105))
                add_stereo(musL, musR, t_m, synth_note(bass_f, 0.45, 0.090, "bass"))
            elif k % 4 == 2:
                add_stereo(musL, musR, t_m, synth_shaker(rng, 0.045, 0.035), pan=0.18)
            t_m += step
            k += 1

    bL, bR = sfx_bloom_chord(1.6, vel=0.13)
    add_stereo(sfxL, sfxR, max(0.0, total_dur - 1.6), bL, bR)

    musL, musR = apply_stereo_plate_reverb(musL, musR, wet=0.17, rt60=0.68)
    sfxL, sfxR = apply_stereo_plate_reverb(sfxL, sfxR, wet=0.14, rt60=0.55)

    # Smooth sidechain ducking under voiceover
    v_env = np.abs(voice_buf)
    b_env, a_env = signal.butter(2, 6.0 / (SR / 2), btype="low")
    v_smooth = np.clip(signal.lfilter(b_env, a_env, v_env) * 8.5, 0.0, 1.0)
    duck = 1.0 - 0.56 * v_smooth

    mixL = voice_buf * 0.96 + musL * duck + sfxL * 0.80
    mixR = voice_buf * 0.96 + musR * duck + sfxR * 0.80

    peak = max(float(np.max(np.abs(mixL))), float(np.max(np.abs(mixR))), 1e-6)
    if peak > 0.89:
        g = 0.89 / peak
        mixL *= g
        mixR *= g
    mixL = np.tanh(mixL * 1.04) / 1.04 * 0.95
    mixR = np.tanh(mixR * 1.04) / 1.04 * 0.95

    stereo = np.stack([mixL, mixR], axis=1)
    wavfile.write(str(OUT_WAV), SR, np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16))
    rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(stereo ** 2)) + 1e-12))
    peak_db = 20.0 * math.log10(float(np.max(np.abs(stereo))) + 1e-12)

    locked = {
        "episode": spec["episode"],
        "style": spec["style"],
        "voice_id": voice,
        "total_duration_sec": total_dur,
        "master_wav": str(OUT_WAV.relative_to(ROOT)),
        "segments": segs,
    }
    LOCKED_JSON.write_text(json.dumps(locked, indent=2))
    print(f"JOLTEON_60S_AUDIO_DONE: {OUT_WAV.name} ({total_dur:.2f}s | voice={voice} | RMS {rms_db:.1f} dB | Peak {peak_db:.1f} dB)", flush=True)
    for s in segs:
        print(f"  {s['seg_id']}: {s['start_sec']:6.2f}s -> {s['end_sec']:6.2f}s (voice {s['voice_duration_sec']:5.2f}s) | {s['act']}", flush=True)


if __name__ == "__main__":
    main()
