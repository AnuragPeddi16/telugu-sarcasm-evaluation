# -*- coding: utf-8 -*-
"""Vendor matrix: features + DNSMOS for gTTS clips, then a 4-vendor comparison
(Gemini sarcastic / Gemini neutral / Edge-TTS / gTTS) on lines 101-130.
Outputs outputs/vendor_matrix.md + gtts_features.csv
"""
import csv
import os
import sys
import time

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())
sys.path.insert(0, ROOT)

import features as F  # noqa: E402
import features2 as F2  # noqa: E402

CSV_PATH = "gtts_features.csv"
KEY = ["f0_mean_hz", "f0_range_st", "f0_slope_st_per_s", "energy_std_db",
       "speech_rate_cps", "pause_total_s", "creaky_ratio", "hnr_db",
       "spectral_tilt_db_per_oct", "ovrlmos", "duration_s"]


def load_done():
    done = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add(r["line"])
    return done


def extract_gtts(max_seconds=240):
    import librosa
    from speechmos import dnsmos
    t0 = time.time()
    done = load_done()
    rows = []
    for i in range(101, 131):
        key = str(i)
        if key in done:
            continue
        if time.time() - t0 > max_seconds:
            print("time budget; rerun to continue", flush=True)
            return rows, done
        path = os.path.join("gtts_audio", f"sample_{i:03d}.mp3")
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            continue
        try:
            r1 = F.extract_one(path, 120)
            r2 = F2.extract_one(path, 120)
            r = {**r1, **{k: v for k, v in r2.items() if k not in r1}}
            audio, _ = librosa.load(path, sr=16000, mono=True)
            res = dnsmos.run(audio, sr=16000)
            r["ovrlmos"] = round(float(res["ovrl_mos"]), 3)
            r["sigmos"] = round(float(res["sig_mos"]), 3)
            r["bakmos"] = round(float(res["bak_mos"]), 3)
            r["cond"] = "gtts"
            r["line"] = i
            rows.append(r)
            done.add(key)
        except Exception as e:
            print(f"FAIL {i}: {e}", flush=True)
    if rows:
        with open(CSV_PATH, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if f.tell() == 0:
                w.writeheader()
            w.writerows(rows)
    print(f"extracted {len(rows)} gtts rows; total {len(done)}")
    return rows, done


def main():
    rows, done = extract_gtts()
    gtts = pd.read_csv(CSV_PATH) if os.path.exists(CSV_PATH) else pd.DataFrame()
    if len(gtts) == 0:
        print("no gtts rows yet")
        return
    base = pd.read_csv(os.path.join(ROOT, "features.csv"))
    base2 = pd.read_csv(os.path.join(ROOT, "features2.csv"))
    b = base.merge(base2, on=["style", "line"], how="left")
    b = b[b["line"].between(101, 130)]
    dn = pd.read_csv(os.path.join(ROOT, "dnsmos.csv"))
    b = b.merge(dn[["style", "line", "ovrlmos"]], on=["style", "line"], how="left")
    edge = pd.read_csv("edge_features.csv")
    edge["style"] = "edge_tts"
    gtts["style"] = "gtts"
    allc = pd.concat([b, edge, gtts], ignore_index=True)

    order = ["sarcastic", "neutral_tone", "edge_tts", "gtts"]
    names = {"sarcastic": "Gemini sarcastic", "neutral_tone": "Gemini neutral",
             "edge_tts": "Edge-TTS (MS)", "gtts": "gTTS (Google Translate)"}
    out = ["# Four-vendor/system comparison on identical texts (lines 101-130)\n",
           "Same Telugu dialogues across four synthetic systems.\n",
           "| Metric | " + " | ".join(names[s] for s in order) + " |",
           "|---|" + "---|" * 4]
    for k in KEY:
        row = [k]
        for s in order:
            v = allc[allc["style"] == s][k]
            row.append(f"{v.mean():.3f} ± {v.std():.3f}")
        out.append("| " + " | ".join(row) + " |")

    # paired d: each vendor's neutral vs Gemini sarcastic (same text)
    g = b[b["style"] == "sarcastic"].set_index("line")
    out.append("\n## Paired Cohen's d vs Gemini-sarcastic (same text; + = vendor higher)\n")
    for s in order[1:]:
        e = allc[allc["style"] == s].set_index("line")
        shared = sorted(set(e.index) & set(g.index))
        diffs = []
        for k in KEY:
            d = (e.loc[shared, k] - g.loc[shared, k]).dropna()
            sd = d.std(ddof=0)
            dd = float(d.mean() / sd) if sd > 1e-9 else float("nan")
            diffs.append((k, dd))
        diffs = [(k, d) for k, d in diffs if not np.isnan(d)]
        top = sorted(diffs, key=lambda t: -abs(t[1]))[:4]
        out.append(f"- **{names[s]}**: " + "; ".join(f"{k} d={dd:+.2f}" for k, dd in top))
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/vendor_matrix.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("wrote outputs/vendor_matrix.md")


if __name__ == "__main__":
    main()

pass
