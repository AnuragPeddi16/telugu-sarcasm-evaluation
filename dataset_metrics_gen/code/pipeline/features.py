# -*- coding: utf-8 -*-
"""Stage 2: extract prosody / voice-quality features per WAV file.

Outputs features.csv with one row per utterance:
  style, line, duration_s, voiced_ratio, f0_mean_hz, f0_median_hz, f0_std_hz,
  f0_range_st, f0_slope_st_per_s, f0_kurtosis, energy_mean_db, energy_std_db,
  energy_range_db, energy_trend_db_per_s, speech_rate_cps, pause_count,
  pause_total_s, zcr_mean, spectral_centroid_hz, spectral_rolloff_hz,
  spectral_bandwidth_hz, spectral_flatness_mean, spectral_tilt_db_per_oct,
  jitter_local_pct, shimmer_local_pct, hnr_db, clip_ratio, peak_dbfs
"""
import csv
import math
import os
import sys

import numpy as np

try:
    import librosa
    LIB_OK = True
except Exception:  # pragma: no cover
    LIB_OK = False

try:
    import parselmouth
    from parselmouth.praat import call
    PM_OK = True
except Exception:  # pragma: no cover
    PM_OK = False

CACHE = "cache_wav"
STYLES = ["sarcastic", "neutral_tone", "normal"]
REF_TEXT = {
    "sarcastic": "telugu_sarcasm_tts_formatted.txt",
    "neutral_tone": "telugu_sarcasm_tts_formatted.txt",
    "normal": "telugu_normal_tts_formatted.txt",
}
FMIN, FMAX = 60.0, 400.0


def load_ref_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f.readlines()]


def frame_db(x, sr, frame=0.032, hop=0.010):
    fl = int(frame * sr)
    hp = int(hop * sr)
    n = 1 + max(0, (len(x) - fl) // hp)
    db = np.empty(n)
    for i in range(n):
        seg = x[i * hp:i * hp + fl]
        db[i] = 20 * math.log10(max(np.sqrt(np.mean(seg ** 2)), 1e-10))
    return db, hp / sr


def linfit(y):
    t = np.arange(len(y), dtype=float)
    if len(y) < 2:
        return 0.0
    tm, ym = t.mean(), y.mean()
    den = ((t - tm) ** 2).sum()
    return float(((t - tm) * (y - ym)).sum() / den) if den > 0 else 0.0


def spectral_tilt_db_per_oct(x, sr):
    S = np.abs(librosa.stft(x, n_fft=1024)) ** 2
    ltas = S.mean(axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    m = (freqs > 100) & (freqs < sr / 2 - 100) & (ltas > 1e-12)
    if m.sum() < 10:
        return float("nan")
    xf = np.log2(freqs[m])
    yf = 20 * np.log10(ltas[m])
    A = np.vstack([xf, np.ones_like(xf)]).T
    coef, *_ = np.linalg.lstsq(A, yf, rcond=None)
    return float(coef[0])


def praat_voice_quality(path):
    snd = parselmouth.Sound(str(path))
    pitch = snd.to_pitch(pitch_floor=FMIN, pitch_ceiling=FMAX)
    pp = call(pitch, "To PointProcess")
    jitter = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call(
        [snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6
    )
    har = snd.to_harmonicity_cc()
    hnr = call(har, "Get mean", 0, 0)
    return 100 * jitter, 100 * shimmer, hnr


def extract_one(path, ref_len):
    y, sr = librosa.load(path, sr=16000, mono=True)
    if len(y) < sr * 0.2:
        return None
    rows = {}
    dur = len(y) / sr
    rows["duration_s"] = dur
    rows["peak_dbfs"] = 20 * math.log10(max(np.abs(y).max(), 1e-10))
    rows["clip_ratio"] = float(np.mean(np.abs(y) > 0.99))

    # energy
    db, hop_s = frame_db(y, sr)
    rows["energy_mean_db"] = float(np.mean(db))
    rows["energy_std_db"] = float(np.std(db))
    rows["energy_range_db"] = float(np.percentile(db, 95) - np.percentile(db, 5))
    rows["energy_trend_db_per_s"] = linfit(db)

    # silence / VAD (energy threshold relative to median)
    thr = np.median(db) - 12.0
    active = db > thr
    rows["voiced_ratio"] = float(active.mean())

    # pauses >= 180 ms inside the active region
    pauses, run, gap_s = [], 0, 0.180
    min_gap = int(round(gap_s / hop_s))
    run_start = None
    pause_count, pause_total = 0, 0.0
    for v in active:
        if not v:
            if run == 0:
                run_start = True
            run += 1
        else:
            if run >= min_gap:
                pause_count += 1
                pause_total += run * hop_s
            run = 0
    rows["pause_count"] = pause_count
    rows["pause_total_s"] = pause_total
    if dur > 0.1:
        rows["speech_rate_cps"] = ref_len / dur
    else:
        rows["speech_rate_cps"] = float("nan")

    # F0
    f0, vflag, _ = librosa.pyin(
        y, fmin=FMIN, fmax=FMAX, sr=sr, frame_length=1024, center=True
    )
    fv = f0[~np.isnan(f0)]
    if len(fv) > 10:
        st = 12 * np.log2(fv / FMIN)
        rows["f0_mean_hz"] = float(np.mean(fv))
        rows["f0_median_hz"] = float(np.median(fv))
        rows["f0_std_hz"] = float(np.std(fv))
        rows["f0_range_st"] = float(
            12 * math.log2(max(np.percentile(fv, 95), 1e-6) / max(np.percentile(fv, 5), 1e-6))
        )
        rows["f0_slope_st_per_s"] = float(linfit(st) / hop_s)
        from scipy.stats import kurtosis
        rows["f0_kurtosis"] = float(kurtosis(fv, fisher=False))
    else:
        for k in ("f0_mean_hz", "f0_median_hz", "f0_std_hz", "f0_range_st",
                  "f0_slope_st_per_s", "f0_kurtosis"):
            rows[k] = float("nan")

    # spectral descriptors
    rows["zcr_mean"] = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    roll = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    flat = librosa.feature.spectral_flatness(y=y)[0]
    rows["spectral_centroid_hz"] = float(np.mean(cent))
    rows["spectral_rolloff_hz"] = float(np.mean(roll))
    rows["spectral_bandwidth_hz"] = float(np.mean(bw))
    rows["spectral_flatness_mean"] = float(np.mean(flat))
    rows["spectral_tilt_db_per_oct"] = spectral_tilt_db_per_oct(y, sr)

    # voice quality via Praat
    if PM_OK:
        try:
            j, s, h = praat_voice_quality(path)
            rows["jitter_local_pct"], rows["shimmer_local_pct"], rows["hnr_db"] = j, s, h
        except Exception:
            rows["jitter_local_pct"] = rows["shimmer_local_pct"] = rows["hnr_db"] = float("nan")
    else:
        rows["jitter_local_pct"] = rows["shimmer_local_pct"] = rows["hnr_db"] = float("nan")
    return rows


CSV_PATH = "features.csv"


def load_done():
    import csv as _csv
    done = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, encoding="utf-8") as f:
            for r in _csv.DictReader(f):
                done.add((r["style"], r["line"]))
    return done


def append_row(row):
    import csv as _csv
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", encoding="utf-8", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def main(max_seconds=200):
    import time
    t0 = time.time()
    refs = {s: load_ref_lines(REF_TEXT[s]) for s in STYLES}
    done = load_done()
    n_new = 0
    for style in STYLES:
        wdir = os.path.join(CACHE, style)
        if not os.path.isdir(wdir):
            print(f"missing {wdir}; run prep_audio.py first", flush=True)
            continue
        wavs = sorted(w for w in os.listdir(wdir) if w.endswith(".wav"))
        for i, w in enumerate(wavs, 1):
            stem = os.path.splitext(w)[0]  # sample_NNN
            try:
                line_no = int(stem.split("_")[1])
            except Exception:
                line_no = i
            if (style, str(line_no)) in done:
                continue
            if time.time() - t0 > max_seconds:
                print(f"time budget reached; {n_new} new rows this run; rerun to continue", flush=True)
                return
            ref = ""
            if 1 <= line_no <= len(refs[style]):
                ref = refs[style][line_no - 1]
            ref_len = len([c for c in ref if not c.isspace()])
            try:
                r = extract_one(os.path.join(wdir, w), ref_len)
            except Exception as e:
                print(f"FAIL {style}/{w}: {e}", flush=True)
                continue
            if r is None:
                continue
            r["style"] = style
            r["line"] = line_no
            r["ref_len_chars"] = ref_len
            append_row(r)
            done.add((style, str(line_no)))
            n_new += 1
        print(f"{style}: pass complete ({n_new} new this run)", flush=True)
    print(f"ALL DONE: {n_new} new rows; CSV rows total = {len(done) + n_new}")


if __name__ == "__main__":
    sec = 200
    if len(sys.argv) > 1:
        sec = int(sys.argv[1])
    main(max_seconds=sec)

