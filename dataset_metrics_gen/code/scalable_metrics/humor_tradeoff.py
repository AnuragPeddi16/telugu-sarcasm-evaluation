# -*- coding: utf-8 -*-
"""(a) Humor-axis analysis: correlate Gemini funniness with acoustic marking and
perceived-sarcasm judgments. (b) Pair-level expressiveness-intelligibility
trade-off: Spearman(dCER, D) over all 130 pairs + scatter figure.
Outputs: outputs/humor_tradeoff.md + figures/humor_vs_marking.png, fig_tradeoff.png
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())
FIGDIR = os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs("outputs", exist_ok=True)

ps = pd.read_csv("pair_scores.csv")           # 130 pairs
pi = pd.read_csv("pair_intensity.csv")        # v2 scores (100 pairs)
tr = pd.read_csv(os.path.join(ROOT, "transcriptions.csv"))
tr = tr[tr["asr_model"] == "openai/whisper-large-v3-turbo"]

# ---- (b) trade-off over all pairs ----
sar = tr[tr["style"] == "sarcastic"].set_index("line")["cer"]
neu = tr[tr["style"] == "neutral_tone"].set_index("line")["cer"]
ps["d_cer"] = ps["line"].map(sar - neu)
sub = ps.dropna(subset=["d_cer", "D"])
rho, p = stats.spearmanr(sub["d_cer"], sub["D"])
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(sub["D"], sub["d_cer"], alpha=0.6, color="#d62728")
z = np.polyfit(sub["D"], sub["d_cer"], 1)
xs = np.linspace(sub["D"].min(), sub["D"].max(), 50)
ax.plot(xs, np.polyval(z, xs), "k--", lw=1)
ax.set_xlabel("paired prosody distance D")
ax.set_ylabel("paired dCER (sarcastic - neutral)")
ax.set_title(f"Expressiveness-intelligibility trade-off (n={len(sub)} pairs)\n"
             f"Spearman rho = {rho:.3f}, p = {p:.3f}")
fig.tight_layout()
fig.savefig(os.path.join(FIGDIR, "fig_tradeoff.png"), dpi=150)
plt.close(fig)

# ---- (a) humor axis ----
hum = json.load(open("gemini_humor.json", encoding="utf-8"))
h = pd.DataFrame([{"line": int(k), **v} for k, v in hum.items()])
h = h.merge(ps[["line", "D", "S", "d_cer"]], on="line", how="left")
rows = []
out = ["# Humor axis & expressiveness-intelligibility trade-off\n"]

out.append("## A. Humor probe (Gemini ratings, 30 sarcastic benchmark clips)\n")
fh, sh = h["funniness"], h["sarcasm"]
out.append(f"- Gemini funniness: mean {fh.mean():.2f} ± {fh.std():.2f} (0-5, anchored rubric)")
out.append(f"- Gemini sarcasm (audio): mean {sh.mean():.2f} ± {sh.std():.2f}")
r_fs, p_fs = stats.spearmanr(fh, sh)
out.append(f"- Spearman(funniness, sarcasm) = **{r_fs:.3f}** (p={p_fs:.3f}) — the abstract's "
           "sarcasm-vs-humour question, quantified: do funnier clips read as more sarcastic?")
for name, col in (("prosody distance D", "D"), ("creak delta", "d_cer"), ("score S", "S")):
    s2 = h.dropna(subset=[col])
    r2, p2 = stats.spearmanr(s2["funniness"], s2[col])
    out.append(f"- Spearman(funniness, {name}) = {r2:.3f} (p={p2:.3f})")
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(h["sarcasm"], h["funniness"], alpha=0.7, color="#1f77b4")
ax.set_xlabel("Gemini perceived sarcasm (0-5, audio)")
ax.set_ylabel("Gemini funniness (0-5, audio)")
ax.set_title("Humor vs sarcasm perception (30 clips)")
fig.tight_layout()
fig.savefig(os.path.join(FIGDIR, "fig_humor_sarcasm.png"), dpi=150)
plt.close(fig)
out.append("![Humor vs sarcasm](figures/fig_humor_sarcasm.png)\n")

out.append("## B. Expressiveness-intelligibility trade-off (all matched pairs)\n")
out.append(f"- Spearman(dCER, D) = **{rho:.3f}** (p={p:.3f}, n={len(sub)}): "
           + ("pairs with larger prosodic contrast also cost more intelligibility" if rho > 0
              else "no monotone trade-off across pairs"))
out.append("![Trade-off](figures/fig_tradeoff.png)\n")

with open("outputs/humor_tradeoff.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("\n".join(out))

pass
