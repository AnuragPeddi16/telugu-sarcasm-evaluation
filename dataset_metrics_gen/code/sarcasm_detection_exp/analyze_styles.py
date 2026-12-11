# -*- coding: utf-8 -*-
"""Style analysis across the 5 Gemini delivery conditions (same 12 texts).

Questions answered:
 A. Does the TTS actually differentiate sarcastic / exaggerated / deadpan /
    neutral / sincere renditions of identical text?
 B. Which acoustic characteristics change (paired Cohen's d per feature)?
Outputs outputs/style_analysis.md
"""
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.getcwd()))
import aggregate_ext as X  # noqa: E402  (parent dir on sys.path)

COLS = [c for c in X.ALL_COLS]
LABELS = X.LABELS


def load():
    df = pd.read_csv("features_new.csv")
    mos = pd.read_csv("dnsmos_new.csv")
    df = df.merge(mos, on=["cond", "line"], how="left")
    return df


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 1e-9 else float("nan")


def logreg_cv(Xa, Xb, groups):
    """Paired leave-one-line-out logistic accuracy between two conditions."""
    X = np.vstack([Xa, Xb])
    y = np.array([1] * len(Xa) + [0] * len(Xb))
    g = np.array(list(groups) + list(groups))
    logo = LeaveOneGroupOut()
    preds = np.zeros_like(y)
    for tr, te in logo.split(X, y, groups=g):
        # drop features with nan in train
        ok = ~np.isnan(X[tr]).any(axis=0)
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, C=0.5))
        clf.fit(X[tr][:, ok], y[tr])
        preds[te] = clf.predict(X[te][:, ok])
    return float((preds == y).mean()), g, y


def main():
    df = load()
    wide = {c: df[df["cond"] == c].sort_values("line").reset_index(drop=True)
            for c in ["sarcastic", "neutral_tone", "exaggerated", "deadpan", "normal_rewrite"]}
    out = []
    out.append("# Gemini-TTS style analysis — 12 matched texts x 5 delivery conditions\n")
    out.append("All contrasts use IDENTICAL text across conditions (paired by line), so differences "
               "are pure delivery/prosody. Line-wise leave-one-out logistic accuracy = separability.\n")

    # DNSMOS table
    out.append("\n## Quality (DNSMOS) per condition\n")
    out.append("| Condition | OVRL | SIG | BAK |")
    out.append("|---|---|---|---|")
    for c in wide:
        sub = wide[c]
        out.append(f"| {c} | {sub['ovrlmos'].mean():.2f} | {sub['sigmos'].mean():.2f} | {sub['bakmos'].mean():.2f} |")

    # separability matrix
    out.append("\n## Separability (leave-one-line-out logistic accuracy, same-text pairs)\n")
    out.append("| Pair | Accuracy (chance 50%) |")
    out.append("|---|---|")
    accs = {}
    pairs = [("sarcastic", "neutral_tone"), ("sarcastic", "exaggerated"),
             ("sarcastic", "deadpan"), ("exaggerated", "deadpan"),
             ("exaggerated", "neutral_tone"), ("deadpan", "neutral_tone"),
             ("sarcastic", "normal_rewrite"), ("neutral_tone", "normal_rewrite")]
    for a, b in pairs:
        acc, g, y = logreg_cv(wide[a][COLS].values, wide[b][COLS].values, wide[a]["line"].values)
        accs[f"{a}_vs_{b}"] = acc
        out.append(f"| {a} vs {b} | **{acc*100:.1f}%** |")

    # paired effect sizes vs sarcastic and vs neutral
    for base, others in (("sarcastic", ["exaggerated", "deadpan", "neutral_tone", "normal_rewrite"]),):
        out.append(f"\n## Paired Cohen's d vs `{base}` (positive = larger in `{base}`'s partner)\n")
        out.append("| Feature | exaggerated | deadpan | neutral_tone | normal_rewrite |")
        out.append("|---|---|---|---|---|")
        for col in COLS:
            row = [LABELS.get(col, col)]
            for o in others:
                d = cohen_d(wide[base][col].values, wide[o][col].values)
                row.append(f"{d:+.2f}" if not math.isnan(d) else "n/a")
            out.append("| " + " | ".join(row) + " |")

    # top discriminative features for the interesting pairs
    out.append("\n## Top features (|d| >= 0.8) per pair\n")
    for a, b in [("exaggerated", "deadpan"), ("exaggerated", "neutral_tone"),
                 ("deadpan", "neutral_tone"), ("sarcastic", "neutral_tone")]:
        diffs = [(col, cohen_d(wide[a][col].values, wide[b][col].values)) for col in COLS]
        diffs = [(c, d) for c, d in diffs if not math.isnan(d) and abs(d) >= 0.8]
        diffs.sort(key=lambda t: -abs(t[1]))
        out.append(f"- **{a} vs {b}**: " + (", ".join(f"{LABELS.get(c, c)} ({d:+.2f})" for c, d in diffs[:6]) or "none >= 0.8"))

    with open("outputs/style_analysis.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("wrote outputs/style_analysis.md")
    for k, v in accs.items():
        print(f"{k}: {v*100:.1f}%")


if __name__ == "__main__":
    main()
