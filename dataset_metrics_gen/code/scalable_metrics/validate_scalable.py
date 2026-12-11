# -*- coding: utf-8 -*-
"""Validate the scalable (no-human) metrics against Gemini pseudo-human judgments.

1. Pair-choice agreement: does the automatic pair score S predict Gemini's
   'which sounds more sarcastic' choice (200 order-controlled judgments)?
2. Quality validation: Spearman correlation between DNSMOS (OVRL/SIG) and
   Gemini naturalness MOS on 60 clips.
Outputs outputs/validation_report.md + validations.csv
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())

scores = pd.read_csv("pair_scores.csv")
choice = json.load(open("pair_choice.json", encoding="utf-8"))
mos_g = {k: (v["naturalness_mos"] if isinstance(v, dict) else float(v))
         for k, v in json.load(open("gemini_mos2.json", encoding="utf-8")).items()}
os.makedirs("outputs", exist_ok=True)


# ---------- 1. pair-choice agreement ----------
rows = []
for i in range(1, 101):
    ab = choice.get(f"{i}:AB")
    ba = choice.get(f"{i}:BA")
    if ab is None or ba is None:
        continue
    # decode: AB order = (sarcastic first, neutral second); BA = reverse
    dec = {}
    for order, v in (("AB", ab), ("BA", ba)):
        if v == "first":
            dec[order] = "sarcastic" if order == "AB" else "neutral_tone"
        elif v == "second":
            dec[order] = "neutral_tone" if order == "AB" else "sarcastic"
        else:
            dec[order] = "same"
    rows.append({"line": i, "pick_AB": ab, "pick_BA": ba,
                 "pick1": dec["AB"], "pick2": dec["BA"]})
pc = pd.DataFrame(rows)

# order-consistency: same clip picked in both orders?
pc["consistent"] = pc["pick1"] == pc["pick2"]
n_consistent = int(pc["consistent"].sum())
same_both = int((pc["pick1"] == "same").sum())

# when consistent & not 'same', which clip was picked?
sar_picked = int((pc.loc[pc["consistent"] & (pc["pick1"] != "same"), "pick1"] == "sarcastic").sum())
decided = int((pc["consistent"] & (pc["pick1"] != "same")).sum())

# merge score
pc = pc.merge(scores[["line", "S", "z_D", "z_d_creak", "z_d_peakpos", "z_d_cer"]], on="line")

# does S predict the (sign-consistent) choice? Use pair-level 'sarcastic preferred' indicator
# from the majority of the two orders where a clip was named.
def pref(row):
    votes = {"sarcastic": 0, "neutral_tone": 0}
    for p in (row["pick1"], row["pick2"]):
        if p in votes:
            votes[p] += 1
    if votes["sarcastic"] > votes["neutral_tone"]:
        return 1
    if votes["neutral_tone"] > votes["sarcastic"]:
        return 0
    return np.nan
pc["sar_pref"] = pc.apply(pref, axis=1)
sub = pc.dropna(subset=["sar_pref", "S"])
auc_rows = []
try:
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(sub["sar_pref"], sub["S"])
except Exception:
    auc = float("nan")
rho, pval = stats.spearmanr(sub["S"], sub["sar_pref"], nan_policy="omit")

# per-component AUCs
comp_auc = {}
for c in ("z_D", "z_d_creak", "z_d_peakpos", "z_d_cer"):
    s2 = pc.dropna(subset=["sar_pref", c])
    try:
        comp_auc[c] = roc_auc_score(s2["sar_pref"], s2[c])
    except Exception:
        comp_auc[c] = float("nan")

# ---------- 2. DNSMOS vs Gemini MOS ----------
dn = pd.read_csv(os.path.join(ROOT, "dnsmos.csv"))
rows2 = []
for key, m in mos_g.items():
    cond, i = key.split(":")
    dn_row = dn[(dn["style"] == cond) & (dn["line"] == int(i))]
    if len(dn_row):
        rows2.append({"cond": cond, "line": int(i), "gemini_mos": m,
                      "ovrl": float(dn_row["ovrlmos"].iloc[0]),
                      "sig": float(dn_row["sigmos"].iloc[0]),
                      "bak": float(dn_row["bakmos"].iloc[0])})
q = pd.DataFrame(rows2)
rho_ovrl, p1 = stats.spearmanr(q["gemini_mos"], q["ovrl"])
rho_sig, p2 = stats.spearmanr(q["gemini_mos"], q["sig"])
r_pear, p3 = stats.pearsonr(q["gemini_mos"], q["ovrl"])

# ---------- write report ----------
out = []
out.append("# Scalable-metric validation (no-human pipeline vs Gemini pseudo-judge)\n")
out.append("Automatic pair score S = mean z-score of {paired prosody distance D, creak delta, "
           "loudness-peak-position delta, paired dCER} over the 100 matched pairs.\n")
out.append("## 1. Gemini pair-choice (100 pairs x 2 orders = 200 judgments)\n")
out.append(f"- Order-consistent pairs (same clip picked both ways): **{n_consistent}/100** "
           f"(of which 'same' both times: {same_both})")
out.append(f"- Decisive & consistent pairs: **{decided}**; of those, sarcastic clip picked: "
           f"**{sar_picked}** ({sar_picked/max(decided,1)*100:.0f}%)")
out.append(f"- Automatic S predicts Gemini's preferred clip: **AUC = {auc:.3f}** "
           f"(chance 0.5; n={len(sub)} pairs where Gemini expressed a preference)")
out.append(f"- Spearman(S, sar_pref) = **{rho:.3f}** (p={pval:.3f})")
out.append(f"- Component AUCs: " + ", ".join(f"{c}: {v:.3f}" for c, v in comp_auc.items()))
out.append("\n## 2. Quality metric validation (Gemini naturalness MOS vs DNSMOS, 60 clips)\n")
out.append(f"- Spearman(Gemini MOS, DNSMOS OVRL) = **{rho_ovrl:.3f}** (p={p1:.4f})")
out.append(f"- Spearman(Gemini MOS, DNSMOS SIG)  = **{rho_sig:.3f}** (p={p2:.4f})")
out.append(f"- Pearson(Gemini MOS, DNSMOS OVRL) = {r_pear:.3f} (p={p3:.4f})")
out.append(f"- Gemini MOS mean {q['gemini_mos'].mean():.2f} ± {q['gemini_mos'].std():.2f}; "
           f"DNSMOS OVRL mean {q['ovrl'].mean():.2f}")
# per-style MOS (does the pseudo-judge penalize sarcastic delivery?)
mos_sar = q[q["cond"] == "sarcastic"]["gemini_mos"]
mos_neu = q[q["cond"] == "neutral_tone"]["gemini_mos"]
u, pu = stats.mannwhitneyu(mos_sar, mos_neu)
out.append(f"- Per-style Gemini MOS: sarcastic {mos_sar.mean():.2f} (n={len(mos_sar)}) vs "
           f"neutral {mos_neu.mean():.2f} (n={len(mos_neu)}); Mann-Whitney p={pu:.3f}")
out.append(f"- Per-style DNSMOS OVRL: sarcastic {q[q['cond']=='sarcastic']['ovrl'].mean():.2f} vs "
           f"neutral {q[q['cond']=='neutral_tone']['ovrl'].mean():.2f}")
out.append("\n> Degenerate-judge note: an unanchored prompt made Gemini return 5.0 for ALL 60 clips "
           "(gemini_mos.json, kept as a failure-mode record). The anchored P.800-style rubric with "
           "temperature 0.7 restored variance — an important LLM-judge calibration lesson for the "
           "benchmark's 'validate the judge' protocol.")
out.append("\n> Caveat: Gemini judgments are a *pseudo-human* proxy (transcript-dominated, see "
           "sarcasm_detection_exp/EXPERIMENT_REPORT.md); the pipeline demonstrates how scalable "
           "metrics will be validated against real human ratings once collected — same protocol, "
           "human labels in place of Gemini labels.")
q.to_csv("validations.csv", index=False)
pc.to_csv("pair_choice_decoded.csv", index=False)
with open("outputs/validation_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("\n".join(out))
