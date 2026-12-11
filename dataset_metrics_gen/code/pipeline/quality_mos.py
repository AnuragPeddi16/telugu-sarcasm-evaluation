# -*- coding: utf-8 -*-
"""Stage 4: no-reference neural MOS via DNSMOS (speechmos pip package).

Writes dnsmos.csv incrementally (resume-safe):
  style, line, sigmos, bakmos, ovrlmos
Usage: python quality_mos.py [max_seconds]
Skips (style, line) pairs already present in dnsmos.csv.
"""
import csv
import os
import sys
import time

CACHE = "cache_wav"
STYLES = ["sarcastic", "neutral_tone", "normal"]
FIELDS = ["style", "line", "sigmos", "bakmos", "ovrlmos"]
CSV_PATH = "dnsmos.csv"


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
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main(max_seconds=200):
    import librosa
    from speechmos import dnsmos

    t0 = time.time()
    done = load_done()
    n_new = 0
    for style in STYLES:
        wdir = os.path.join(CACHE, style)
        if not os.path.isdir(wdir):
            continue
        wavs = sorted(w for w in os.listdir(wdir) if w.endswith(".wav"))
        for w in wavs:
            stem = os.path.splitext(w)[0]
            try:
                line_no = str(int(stem.split("_")[1]))
            except Exception:
                line_no = "0"
            if (style, line_no) in done:
                continue
            if time.time() - t0 > max_seconds:
                print(f"time budget reached; {n_new} new rows so far; rerun to continue")
                return
            try:
                audio, _ = librosa.load(os.path.join(wdir, w), sr=16000, mono=True)
                res = dnsmos.run(audio, sr=16000)
                if isinstance(res, list):
                    res = res[0]
                append_row({
                    "style": style, "line": line_no,
                    "sigmos": round(float(res["sig_mos"]), 3),
                    "bakmos": round(float(res["bak_mos"]), 3),
                    "ovrlmos": round(float(res["ovrl_mos"]), 3),
                })
                n_new += 1
            except Exception as e:
                print(f"DNSMOS FAIL {style}/{w}: {e}", flush=True)
        print(f"{style}: pass complete", flush=True)
    print(f"ALL DONE: {n_new} new rows this run; total file rows now in {CSV_PATH}")


if __name__ == "__main__":
    sec = 200
    if len(sys.argv) > 1:
        sec = int(sys.argv[1])
    main(max_seconds=sec)
