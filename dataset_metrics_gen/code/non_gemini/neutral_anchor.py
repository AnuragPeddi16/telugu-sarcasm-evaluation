# -*- coding: utf-8 -*-
"""Is Gemini's forced-neutral a TRUE neutral? Compare, on identical texts
(lines 101-130), the paired prosody distance from Gemini-sarcastic to:
  (a) Gemini's own neutral-tone renders, and
  (b) Microsoft Edge-TTS neutral renders (a dedicated neutral TTS).
If (b) >> (a), Gemini's 'neutral' is acoustically close to its sarcasm,
i.e., not a true neutral baseline.
Outputs outputs/neutral_anchor.md
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())
sys.path.insert(0, ROOT)

KEY = ["f0_mean_hz", "f0_range_st", "f0_slope_st_per_s", "energy_std_db",
       "energy_mean_db", "speech_rate_cps", "pause_total_s", "creaky_ratio",
       "hnr_db", "spectral_tilt_db_per_oct", "voiced_ratio", "f0_kurtosis",
       "jitter_local_pct", "shimmer_local_pct", "zcr_mean",
       "spectral_centroid_hz", "spectral_flatness_mean", "duration_s"]


def zdist(dfA, dfB, key):
    """mean |z| distance between matched lines of two conditions."""
    a = dfA.set_index("line")
    b = dfB.set_index("line")
    shared = sorted(set(a.index) & set(b.index))
    pool = pd.concat([a.loc[shared, key], b.loc[shared, key]])
    sd = pool.std(ddof=0)
    ds = []
    for k in key:
        s = sd[k] if sd[k] > 1e-9 else 1.0
        ds.append(((a.loc[shared, k] - b.loc[shared, k]) / s).abs())
    D = pd.concat(ds, axis=1).mean(axis=1)  # per-line mean z distance
    return D


def main():
    base = pd.read_csv(os.path.join(ROOT, "features.csv"))
    base2 = pd.read_csv(os.path.join(ROOT, "features2.csv"))
    b = base.merge(base2, on=["style", "line"], how="left")
    b = b[b["line"].between(101, 130)]
    edge = pd.read_csv("edge_features.csv")
    edge["style"] = "edge_tts"
    gtts = pd.read_csv("gtts_features.csv")
    gtts["style"] = "gtts"
    allc = pd.concat([b, edge, gtts], ignore_index=True)
    get = lambda s: allc[allc["style"] == s]

    sar = get("sarcastic")
    gneu = get("neutral_tone")
    D_gneu = zdist(sar, gneu, KEY)
    D_edge = zdist(sar, get("edge_tts"), KEY)
    D_gtts = zdist(sar, get("gtts"), KEY)
    D_xvend = zdist(gneu, get("edge_tts"), KEY)

    out = ["# Is Gemini's 'neutral-tone' a true neutral? (cross-vendor anchor test)\n"]
    out.append(f"- Paired prosody distance D(Gemini-sarcastic -> Gemini-neutral): "
               f"**{D_gneu.mean():.3f} ± {D_gneu.std():.3f}**")
    out.append(f"- Paired prosody distance D(Gemini-sarcastic -> Edge-TTS neutral): "
               f"**{D_edge.mean():.3f} ± {D_edge.std():.3f}**")
    out.append(f"- Paired prosody distance D(Gemini-sarcastic -> gTTS): "
               f"**{D_gtts.mean():.3f} ± {D_gtts.std():.3f}**")
    out.append(f"- Cross-vendor neutral distance D(Gemini-neutral -> Edge-TTS): "
               f"**{D_xvend.mean():.3f} ± {D_xvend.std():.3f}**")
    t, p = stats.ttest_rel(D_edge, D_gneu)
    out.append(f"\n- Paired t-test (Edge-distance > Gemini-distance): t={t:.2f}, p={p:.4f} "
               f"(n={len(D_edge)} lines)")
    ratio = D_edge.mean() / D_gneu.mean()
    out.append(f"- Distance ratio Edge/Gemini-neutral: **{ratio:.2f}x**")
    out.append("""
**Reading:** if the cross-vendor neutral (Edge-TTS, a dedicated neutral TTS) is much
farther from Gemini's sarcastic renders than Gemini's own 'neutral' renders are, then
Gemini's forced-neutral is NOT a true neutral baseline — it is pulled toward the
sarcastic rendering (shared voice/prosody priors). That partially confounds the
benchmark's sarcastic-vs-neutral contrast and motivates a cross-vendor neutral anchor.
""")
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/neutral_anchor.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()

pass
