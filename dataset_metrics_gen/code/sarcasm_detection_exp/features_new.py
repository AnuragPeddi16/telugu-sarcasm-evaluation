# -*- coding: utf-8 -*-
"""Feature extraction + DNSMOS for the new 60 experiment clips -> features_new.csv.

Reuses the parent pipeline's extractors; CWD-independent; resume-safe.
"""
import csv
import os
import sys
import time

import librosa

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())
sys.path.insert(0, ROOT)

import features as F  # noqa: E402
import features2 as F2  # noqa: E402

CONDS = ["sarcastic", "neutral_tone", "exaggerated", "deadpan", "normal_rewrite"]
CSV_PATH = "features_new.csv"


def load_done():
    done = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r["cond"], r["line"]))
    return done


def append_row(row):
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def main(max_seconds=240):
    t0 = time.time()
    done = load_done()
    n_new = 0
    for cond in CONDS:
        for i in range(1, 13):
            key = (cond, str(i))
            if key in done:
                continue
            if time.time() - t0 > max_seconds:
                print(f"time budget; {n_new} rows; rerun to continue", flush=True)
                return
            path = os.path.join("audio", cond, f"line_{i:03d}.mp3")
            if not os.path.exists(path):
                continue
            ref_len = 120  # no reference text alignment needed for style contrasts
            try:
                r1 = F.extract_one(path, ref_len)
                r2 = F2.extract_one(path, ref_len)
                r = {**{k: v for k, v in r1.items()},
                     **{k: v for k, v in r2.items() if k not in r1}}
                r["cond"] = cond
                r["line"] = i
                append_row(r)
                done.add(key)
                n_new += 1
            except Exception as e:
                print(f"FAIL {cond}/{i}: {e}", flush=True)
        print(f"{cond}: pass complete ({n_new} total new)", flush=True)
    print(f"ALL DONE: {n_new} rows")
    # DNSMOS
    from speechmos import dnsmos
    out = []
    for cond in CONDS:
        for i in range(1, 13):
            path = os.path.join("audio", cond, f"line_{i:03d}.mp3")
            if not os.path.exists(path):
                continue
            try:
                audio, _ = librosa.load(path, sr=16000, mono=True)
                res = dnsmos.run(audio, sr=16000)
                out.append({"cond": cond, "line": i,
                            "ovrlmos": round(float(res["ovrl_mos"]), 3),
                            "sigmos": round(float(res["sig_mos"]), 3),
                            "bakmos": round(float(res["bak_mos"]), 3)})
            except Exception as e:
                print(f"DNSMOS FAIL {cond}/{i}: {e}", flush=True)
    if out:
        with open("dnsmos_new.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)
        print(f"wrote dnsmos_new.csv ({len(out)} rows)")


if __name__ == "__main__":
    main(max_seconds=int(sys.argv[1]) if len(sys.argv) > 1 else 240)
