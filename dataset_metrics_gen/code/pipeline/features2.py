# -*- coding: utf-8 -*-
"""Stage 2b: EXTRA CPU metrics -> features2.csv (resume-safe, joinable by style+line).

New metrics (rationale in evaluation_metrics_research.md):
  pause_p50_s, pause_p90_s, longest_pause_s  - pause-duration distribution (deadpan)
  f0_slope_r2        - linearity of semitone F0 contour (R^2 of OLS fit)
  f0_jump_rate       - voiced-frame F0 discontinuities (|12*log2(f1/f0)| > 4 st) -> octave/noise artifacts
  creaky_ratio       - voiced frames with F0 < 80 Hz (creak/deadpan)
  loudness_peak_pos  - relative time of loudest frame (0..1) (final-emphasis detection)
  loudness_peak_count- count of local maxima in smoothed dB envelope above its p60
  npvi_energy        - normalized Pairwise Variability Index over energy-envelope peaks (rhythm)
  silence_ratio      - fraction of frames below (median dB - 12)
  f0_min_hz, f0_max_hz - 5th/95th percentile absolute pitch
  speech_rate_var    - std of chars/s over 3 equal time segments (tempo variability)

Usage: python features2.py [max_seconds=240]
"""
import csv
import math
import os
import sys
import time

import numpy as np
import librosa

import features as F  # reuse helpers/constants

CACHE = "cache_wav"
STYLES = F.STYLES
REF_TEXT = F.REF_TEXT
CSV_PATH = "features2.csv"


def frame_db_np(x, sr, frame=0.032, hop=0.010):
    fl, hp = int(frame * sr), int(hop * sr)
    n = 1 + max(0, (len(x) - fl) // hp)
    out = np.empty(n)
    for i in range(n):
        seg = x[i * hp:i * hp + fl]
        out[i] = 20 * math.log10(max(float(np.sqrt(np.mean(seg ** 2))), 1e-10))
    return out, hp / sr


def smooth(v, k=5):
    if len(v) < k:
        return v
    kern = np.ones(k) / k
    return np.convolve(v, kern, mode="same")


def local_maxima(v, min_dist):
    idx = []
    n = len(v)
    for i in range(1, n - 1):
        if v[i] >= v[i - 1] and v[i] > v[i + 1]:
            if idx and i - idx[-1] < min_dist:
                if v[i] > v[idx[-1]]:
                    idx[-1] = i
            else:
                idx.append(i)
    return np.asarray(idx)


def extract_one(path, ref_len):
    y, sr = librosa.load(path, sr=16000, mono=True)
    if len(y) < sr * 0.2:
        return None
    rows = {}
    db, hop_s = frame_db_np(y, sr)

    # --- pauses ---
    thr = np.median(db) - 12.0
    active = db > thr
    min_gap = int(round(0.180 / hop_s))
    pauses, run = [], 0
    for v in active:
        if not v:
            run += 1
        else:
            if run >= min_gap:
                pauses.append(run * hop_s)
            run = 0
    if run >= min_gap:
        pauses.append(run * hop_s)
    rows["longest_pause_s"] = float(max(pauses)) if pauses else 0.0
    rows["pause_p50_s"] = float(np.percentile(pauses, 50)) if pauses else 0.0
    rows["pause_p90_s"] = float(np.percentile(pauses, 90)) if pauses else 0.0
    rows["silence_ratio"] = float(1.0 - active.mean())

    # --- energy envelope shape ---
    db_s = smooth(db, 5)
    imax = int(np.argmax(db_s))
    rows["loudness_peak_pos"] = float(imax / max(len(db_s) - 1, 1))
    p60 = np.percentile(db_s, 60)
    peaks = local_maxima(db_s, min_dist=int(round(0.100 / hop_s)))
    rows["loudness_peak_count"] = int(np.sum(db_s[peaks] > p60)) if len(peaks) else 0
    if len(peaks) > 2:
        a = 10 ** (db_s[peaks] / 20.0)  # linear amplitude: nPVI needs positive quantities
        d = np.abs(np.diff(a)) / ((a[1:] + a[:-1]) / 2 + 1e-12)
        rows["npvi_energy"] = float(100.0 * np.mean(d))
    else:
        rows["npvi_energy"] = float("nan")

    # --- tempo variability over 3 segments ---
    if ref_len > 0:
        seg_n = len(db) // 3
        rates = []
        for k in range(3):
            seg = active[k * seg_n:(k + 1) * seg_n] if seg_n else active
            voiced_t = float(seg.sum()) * hop_s
            rates.append((ref_len / 3) / voiced_t if voiced_t > 0.3 else np.nan)
        rows["speech_rate_var"] = float(np.nanstd(rates))
    else:
        rows["speech_rate_var"] = float("nan")

    # --- pitch contour shape ---
    f0, _, _ = librosa.pyin(y, fmin=F.FMIN, fmax=F.FMAX, sr=sr,
                            frame_length=1024, center=True)
    fv = f0[~np.isnan(f0)]
    if len(fv) > 20:
        st = 12 * np.log2(fv / F.FMIN)
        t = np.arange(len(st), dtype=float)
        tm, sm = t.mean(), st.mean()
        den = ((t - tm) ** 2).sum()
        slope = ((t - tm) * (st - sm)).sum() / den
        r2 = float(np.corrcoef(t, st)[0, 1] ** 2) if den > 0 else 0.0
        rows["f0_slope_r2"] = r2
        rows["f0_jump_rate"] = float(np.mean(np.abs(np.diff(st)) > 4.0))
        rows["creaky_ratio"] = float(np.mean(fv < 80.0))
        rows["f0_min_hz"] = float(np.percentile(fv, 5))
        rows["f0_max_hz"] = float(np.percentile(fv, 95))
    else:
        for k in ("f0_slope_r2", "f0_jump_rate", "creaky_ratio",
                  "f0_min_hz", "f0_max_hz"):
            rows[k] = float("nan")
    return rows


FIELDS = None  # set from first row


def load_done():
    done = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r["style"], r["line"]))
    return done


def append_row(row):
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def main(max_seconds=240, limit=None):
    t0 = time.time()
    refs = {s: F.load_ref_lines(REF_TEXT[s]) for s in STYLES}
    done = load_done()
    n_new = 0
    for style in STYLES:
        wdir = os.path.join(CACHE, style)
        if not os.path.isdir(wdir):
            continue
        wavs = sorted(w for w in os.listdir(wdir) if w.endswith(".wav"))
        if limit:
            wavs = wavs[:limit]
        for i, w in enumerate(wavs, 1):
            stem = os.path.splitext(w)[0]
            try:
                line_no = int(stem.split("_")[1])
            except Exception:
                line_no = i
            if (style, str(line_no)) in done:
                continue
            if time.time() - t0 > max_seconds:
                print(f"time budget reached; {n_new} new rows; rerun to continue", flush=True)
                return
            ref = refs[style][line_no - 1] if line_no <= len(refs[style]) else ""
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
            append_row(r)
            done.add((style, str(line_no)))
            n_new += 1
        print(f"{style}: pass complete ({n_new} new this run)", flush=True)
    print(f"ALL DONE: {n_new} new rows")


if __name__ == "__main__":
    sec = 240
    lim = None
    if len(sys.argv) > 1:
        sec = int(sys.argv[1])
    if len(sys.argv) > 2:
        lim = int(sys.argv[2])
    main(max_seconds=sec, limit=lim)
