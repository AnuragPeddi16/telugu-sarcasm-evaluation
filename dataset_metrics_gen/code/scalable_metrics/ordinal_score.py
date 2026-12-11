# -*- coding: utf-8 -*-
"""Scalable metric v2: LEARNED ordinal sarcasm-intensity, trained on the graded
Gemini flavor renders (sarcasm_detection_exp), applied to ALL benchmark pairs.

Training data: 48 utterances with ordinal intensity
    neutral_tone=0, sarcastic=1, deadpan=1, exaggerated=2
Model: GradientBoostingRegressor -> per-utterance predicted intensity.
Pair score v2 = I(sarcastic) - I(neutral); validated vs Gemini pair-choice (AUC)
and compared with hand-crafted v1 (S).
Outputs: pair_intensity.csv + outputs/ordinal_validation.md
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())
sys.path.insert(0, ROOT)
INTENSITY = {"neutral_tone": 0, "sarcastic": 1, "deadpan": 1, "exaggerated": 2}


def load_training():
    import aggregate_ext as X
    cols = X.ALL_COLS
    new = pd.read_csv(os.path.join(ROOT, "sarcasm_detection_exp", "features_new.csv"))
    mos = pd.read_csv(os.path.join(ROOT, "sarcasm_detection_exp", "dnsmos_new.csv"))
    new = new.merge(mos, on=["cond", "line"], how="left")
    new = new[new["cond"].isin(INTENSITY)].copy()
    new["intensity"] = new["cond"].map(INTENSITY)
    return new, cols

# (duplicate load_training removed)

def main():
    new, cols = load_training()
    trX = new[cols].values.astype(float)
    trY = new["intensity"].values
    groups = new["line"].values

    imp = SimpleImputer(strategy="median")
    preds = np.zeros(len(trY))
    for tr, te in LeaveOneGroupOut().split(trX, trY, groups=groups):
        imp.fit(trX[tr])
        model = make_pipeline(StandardScaler(),
                              GradientBoostingRegressor(random_state=0))
        model.fit(imp.transform(trX[tr]), trY[tr])
        preds[te] = model.predict(imp.transform(trX[te]))
    mae = float(np.mean(np.abs(preds - trY)))
    corr = float(np.corrcoef(preds, trY)[0, 1])

    imp.fit(trX)
    model = make_pipeline(StandardScaler(), GradientBoostingRegressor(random_state=0))
    model.fit(imp.transform(trX), trY)

    pairs = pd.read_csv("pair_scores.csv")
    feat = pd.read_csv(os.path.join(ROOT, "features.csv"))
    feat2 = pd.read_csv(os.path.join(ROOT, "features2.csv"))
    f = feat.merge(feat2, on=["style", "line"], how="left")
    rows = []
    for _, r in pairs.iterrows():
        out = {"line": int(r["line"]), "S": r["S"]}
        for style, tag in (("sarcastic", "sar"), ("neutral_tone", "neu")):
            row = f[(f["style"] == style) & (f["line"] == r["line"])]
            if len(row) == 0:
                out[f"I_{tag}"] = np.nan
                continue
            xv = row[cols].values.astype(float)
            out[f"I_{tag}"] = float(model.predict(imp.transform(xv))[0])
        out["S2"] = out["I_sar"] - out["I_neu"]
        rows.append(out)
    df = pd.DataFrame(rows)
    df.to_csv("pair_intensity.csv", index=False)

    choice = json.load(open("pair_choice.json", encoding="utf-8"))
    recs = []
    for i in range(1, 101):
        ab, ba = choice.get(f"{i}:AB"), choice.get(f"{i}:BA")
        if ab is None or ba is None:
            continue

        def dec(order, v):
            if v == "first":
                return "sarcastic" if order == "AB" else "neutral_tone"
            if v == "second":
                return "neutral_tone" if order == "AB" else "sarcastic"
            return "same"
        p1, p2 = dec("AB", ab), dec("BA", ba)
        votes = {"sarcastic": (p1 == "sarcastic") + (p2 == "sarcastic"),
                 "neutral_tone": (p1 == "neutral_tone") + (p2 == "neutral_tone")}
        if votes["sarcastic"] > votes["neutral_tone"]:
            y = 1
        elif votes["neutral_tone"] > votes["sarcastic"]:
            y = 0
        else:
            continue
        recs.append({"line": i, "sar_pref": y})
    sub = pd.DataFrame(recs).merge(df[["line", "S2", "S"]], on="line").dropna()
    auc2 = roc_auc_score(sub["sar_pref"], sub["S2"])
    auc1 = roc_auc_score(sub["sar_pref"], sub["S"])
    from scipy import stats
    rho2, p2v = stats.spearmanr(sub["S2"], sub["sar_pref"])

    md = []
    md.append("# Scalable metric v2: learned ordinal sarcasm-intensity\n")
    md.append(f"- Training: 48 graded Gemini renders (neutral=0, sar=1, deadpan=1, exaggerated=2), "
              f"leave-one-line-out CV: MAE {mae:.3f}, r {corr:.2f}")
    md.append(f"- Applied to all {len(df)} benchmark pairs -> `pair_intensity.csv` "
              f"(v2 score = I(sar) - I(neu); mean {df['S2'].mean():.3f}, SD {df['S2'].std():.3f})")
    md.append(f"- Validation vs Gemini pair-choice (n={len(sub)} decisive pairs): "
              f"**v2 AUC {auc2:.3f}** vs v1 AUC {auc1:.3f}; Spearman(v2, pref) = {rho2:.3f} (p={p2v:.3f})")
    md.append("\n> If v2 AUC > v1: the learned intensity model (which saw the graded flavors) "
              "captures perceptual contrast better than the hand-crafted score — evidence that "
              "scaling the graded-flavor dataset improves scalable evaluation.")
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ordinal_validation.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
