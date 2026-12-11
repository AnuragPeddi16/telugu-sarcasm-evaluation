# -*- coding: utf-8 -*-
"""Automatic per-pair 'sarcasm-contrast score' for the 100 matched pairs.

Fully automatic (no human labels, no API calls): combines four standardized
pair-level components from the existing metric tables, all keyed by line:
  D          - paired prosody distance (mean |z| across features; pairs.csv)
  d_creak    - creaky_ratio(sarcastic) - creaky_ratio(neutral)   [features2]
  d_peakpos  - loudness_peak_pos(neutral) - loudness_peak_pos(sarcastic)
               (sarcasm renders peak earlier; sign fixed so + = more contrast)
  d_cer      - CER(sarcastic) - CER(neutral)  [transcriptions.csv]

Each component is z-scored across the 100 pairs; S = mean of components.
Sign convention: larger S = sarcastic render more distinct/more 'sarcastic-marked'
than its neutral twin (relative to the dataset distribution).
Output: pair_scores.csv (also merged into pairs.csv columns).
"""
import csv
import os

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())

pairs = pd.read_csv(os.path.join(ROOT, "pairs.csv"))
tr = pd.read_csv(os.path.join(ROOT, "transcriptions.csv"))
tr = tr[tr["asr_model"] == "openai/whisper-large-v3-turbo"]

# paired dCER per line
sar_cer = tr[tr["style"] == "sarcastic"].set_index("line")["cer"]
neu_cer = tr[tr["style"] == "neutral_tone"].set_index("line")["cer"]
pairs["d_cer"] = pairs["line"].map(sar_cer - neu_cer)

# components (fix signs so + = contrast in the 'sarcastic-marked' direction)
comp = pd.DataFrame({
    "line": pairs["line"],
    "D": pairs["D"],
    "d_creak": pairs["delta_creaky_ratio"],          # sar - neu; + = more creak in sar
    "d_peakpos": -pairs["delta_loudness_peak_pos"],  # neu - sar; + = sar peaks earlier
    "d_cer": pairs["d_cer"],                         # + = sar harder for ASR
}).dropna()

Z = comp.copy()
for c in ["D", "d_creak", "d_peakpos", "d_cer"]:
    Z["z_" + c] = (comp[c] - comp[c].mean()) / (comp[c].std(ddof=0) + 1e-12)
Z["S"] = Z[["z_D", "z_d_creak", "z_d_peakpos", "z_d_cer"]].mean(axis=1)

Z[["S", "z_D", "z_d_creak", "z_d_peakpos", "z_d_cer"]].describe().to_csv(
    "outputs_pairscore_summary.csv")

out = pairs[["line", "text_sarcastic", "D"]].merge(
    Z[["line", "S", "z_D", "z_d_creak", "z_d_peakpos", "z_d_cer",
       "d_creak", "d_peakpos", "d_cer"]], on="line", how="left")
out.to_csv("pair_scores.csv", index=False)
print("wrote pair_scores.csv", len(out), "rows")
print(Z[["S"]].describe().round(3))
