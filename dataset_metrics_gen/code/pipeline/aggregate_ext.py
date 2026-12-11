# -*- coding: utf-8 -*-
"""Extended aggregation: merges features.csv + features2.csv + dnsmos.csv +
llm_labels.json; computes GLOBAL and per-style metrics, 3-way effects,
one-vs-rest separability, stratified paired contrast, pairs.csv export.

All tables keyed by (style, line) => fully segregable.
"""
import csv
import json
import math
import os
import random

import numpy as np
from scipy import stats

import aggregate as A  # helpers: mean_ci, cohens_d, FEAT_COLS, LABEL, fmt

F2_COLS = [
    "pause_p50_s", "pause_p90_s", "longest_pause_s", "silence_ratio",
    "loudness_peak_pos", "loudness_peak_count", "npvi_energy",
    "speech_rate_var", "f0_slope_r2", "f0_jump_rate", "creaky_ratio",
    "f0_min_hz", "f0_max_hz",
]
F2_LABEL = {
    "pause_p50_s": "Pause median (s)", "pause_p90_s": "Pause p90 (s)",
    "longest_pause_s": "Longest pause (s)", "silence_ratio": "Silence ratio",
    "loudness_peak_pos": "Loudness peak pos (0-1)",
    "loudness_peak_count": "Loudness peak count",
    "npvi_energy": "nPVI (energy rhythm)", "speech_rate_var": "Rate variability",
    "f0_slope_r2": "F0 contour linearity (R2)",
    "f0_jump_rate": "F0 jump rate", "creaky_ratio": "Creaky ratio",
    "f0_min_hz": "F0 p05 (Hz)", "f0_max_hz": "F0 p95 (Hz)",
}

ALL_COLS = A.FEAT_COLS[:-1] + F2_COLS  # drop duration_s from prosody core? keep both
ALL_COLS = A.FEAT_COLS + F2_COLS       # include duration too
LABELS = dict(A.LABEL); LABELS.update(F2_LABEL)


def load_merged():
    f1 = A.load_csv("features.csv", A.FEAT_COLS + ["ref_len_chars", "clip_ratio", "peak_dbfs"])
    f2 = A.load_csv("features2.csv", F2_COLS)
    m = {(r["style"], r["line"]): r for r in f1}
    for r in f2:
        key = (r["style"], r["line"])
        if key in m:
            m[key].update(r)
    rows = list(m.values())
    # attach DNSMOS
    if os.path.exists("dnsmos.csv"):
        for r in A.load_csv("dnsmos.csv", ["sigmos", "bakmos", "ovrlmos"]):
            key = (r["style"], r["line"])
            if key in m:
                m[key]["sigmos"] = r["sigmos"]
                m[key]["bakmos"] = r["bakmos"]
                m[key]["ovrlmos"] = r["ovrlmos"]
    # attach llm label
    labels = {}
    if os.path.exists("llm_labels.json"):
        with open("llm_labels.json", encoding="utf-8") as f:
            labels = json.load(f)
    for r in rows:
        lab = labels.get(str(r["line"])) if r["style"] in ("sarcastic", "neutral_tone") else None
        r["text_sarcastic"] = bool(lab["sarcastic_from_text"]) if lab else None
        r["text_conf"] = float(lab["confidence"]) if lab else float("nan")
    return rows, labels


def group_table(rows, cols):
    out = {}
    for s in A.STYLES + ["__global__"]:
        sub = rows if s == "__global__" else [r for r in rows if r["style"] == s]
        out[s] = {c: A.mean_ci([r.get(c, float("nan")) for r in sub]) for c in cols}
    return out


def effects3(rows, cols):
    out = []
    pairs = [("sarcastic", "neutral_tone"), ("sarcastic", "normal"),
             ("neutral_tone", "normal")]
    for c in cols:
        e = {"feat": c}
        for a, b in pairs:
            xa = [r[c] for r in rows if r["style"] == a]
            xb = [r[c] for r in rows if r["style"] == b]
            e[f"d_{a[:3]}_{b[:3]}"] = A.cohens_d(xa, xb)
            t, p = stats.ttest_ind([x for x in xa if not math.isnan(x)],
                                   [x for x in xb if not math.isnan(x)],
                                   equal_var=False)
            e[f"p_{a[:3]}_{b[:3]}"] = p
        out.append(e)
    out.sort(key=lambda e: -abs(e["d_sar_neu"] if not math.isnan(e["d_sar_neu"]) else 0))
    return out


def paired_contrast_full(rows, cols):
    """Matched-text sarcastic vs neutral_tone distance + placebo + per-pair rows."""
    sar = {r["line"]: r for r in rows if r["style"] == "sarcastic"}
    neu = {r["line"]: r for r in rows if r["style"] == "neutral_tone"}
    shared = sorted(set(sar) & set(neu))
    sigma = {}
    for c in cols:
        pool = [r[c] for ln in shared for r in (sar[ln], neu[ln])]
        s = float(np.nanstd(pool))
        sigma[c] = s if s > 1e-9 else 1.0

    def dist(r1, r2):
        vals = [abs(r1.get(c, np.nan) - r2.get(c, np.nan)) / sigma[c] for c in cols]
        vals = [v for v in vals if not math.isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")

    per_pair = []
    for ln in shared:
        per_pair.append({"line": ln, "D": dist(sar[ln], neu[ln]),
                         "text_sarcastic": sar[ln].get("text_sarcastic")})
    rng = random.Random(42)
    lines = sorted(sar.keys())
    placebo = []
    for _ in range(1000):
        a, b = rng.sample(lines, 2)
        placebo.append(dist(sar[a], sar[b]))
    D = [p["D"] for p in per_pair if not math.isnan(p["D"])]
    # stratify by llm text label
    strat = {}
    for lab in (True, False):
        vals = [p["D"] for p in per_pair
                if not math.isnan(p["D"]) and p["text_sarcastic"] is lab]
        strat["text_sarcastic" if lab else "text_not_sarcastic"] = {
            "n": len(vals),
            "D_mean": float(np.mean(vals)) if vals else float("nan"),
            "D_std": float(np.std(vals)) if vals else float("nan"),
        }
    return {"n_pairs": len(shared), "D_mean": float(np.mean(D)),
            "D_median": float(np.median(D)), "D_std": float(np.std(D)),
            "placebo_mean": float(np.mean(placebo)),
            "placebo_std": float(np.std(placebo)),
            "D_values": D, "placebo_values": placebo,
            "stratified": strat, "per_pair": per_pair}
def _logistic_train_test(X, y, tr_idx, te_idx, l2=1e-2, lr=0.05, iters=3000):

    mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0)
    sd[sd < 1e-9] = 1.0
    Xz = (X - mu) / sd
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(iters):
        z = Xz[tr_idx] @ w + b
        p = 1 / (1 + np.exp(-z))
        gw = Xz[tr_idx].T @ (p - y[tr_idx]) / len(tr_idx) + l2 * w
        gb = float(np.mean(p - y[tr_idx]))
        w -= lr * gw; b -= lr * gb
    p_te = 1 / (1 + np.exp(-(Xz[te_idx] @ w + b)))
    pred = (p_te > 0.5).astype(int)
    return float((pred == y[te_idx]).mean()), w


def _split_indices(lines, train_frac=0.7):
    thr = np.percentile(lines, train_frac * 100)
    return np.where(lines <= thr)[0], np.where(lines > thr)[0]


def separability_all(rows, cols):
    """sar-vs-neu (paired lines), sar-vs-nor, neu-vs-nor, and 3 one-vs-rest."""
    styles = {"sarcastic": [], "neutral_tone": [], "normal": []}
    out = {"binary": {}, "one_vs_rest": {}}
    for s, lst in styles.items():
        lst.extend([(r["line"], r) for r in rows if r["style"] == s])
    d = {s: {ln: r for ln, r in lst} for s, lst in styles.items()}

    def prep(pair_names):
        a, b = pair_names
        shared = sorted(set(d[a]) & set(d[b]))
        X, y, lines = [], [], []
        for ln in shared:
            ra, rb = d[a][ln], d[b][ln]
            xs = [ra.get(c, np.nan) for c in cols] + [rb.get(c, np.nan) for c in cols]
            if any(math.isnan(v) for v in xs):
                continue
            X.append([ra.get(c, np.nan) for c in cols]); y.append(1); lines.append(ln)
            X.append([rb.get(c, np.nan) for c in cols]); y.append(0); lines.append(ln)
        return np.asarray(X, float), np.asarray(y), np.asarray(lines)

    for pair in [("sarcastic", "neutral_tone"), ("sarcastic", "normal"),
                 ("neutral_tone", "normal")]:
        X, y, lines = prep(pair)
        if len(X) < 20:
            continue
        tr, te = _split_indices(lines)
        acc, w = _logistic_train_test(X, y, tr, te)
        key = f"{pair[0][:3]}_vs_{pair[1][:3]}"
        out["binary"][key] = {"acc": acc, "n_train": int(len(tr)),
                              "n_test": int(len(te)),
                              "top": sorted(zip(cols, w), key=lambda t: -abs(t[1]))[:5]}

    # one-vs-rest on all rows
    X, y, lines = [], [], []
    smap = {"sarcastic": 0, "neutral_tone": 1, "normal": 2}
    for r in rows:
        xs = [r.get(c, np.nan) for c in cols]
        if any(math.isnan(v) for v in xs):
            continue
        X.append(xs); y.append(smap[r["style"]]); lines.append(r["line"])
    X = np.asarray(X, float); y = np.asarray(y); lines = np.asarray(lines)
    tr, te = _split_indices(lines)
    for cls, name in enumerate(smap):
        yb = (y == cls).astype(int)
        acc, w = _logistic_train_test(X, yb, tr, te)
        out["one_vs_rest"][name] = {"acc": acc,
                                    "top": sorted(zip(cols, w), key=lambda t: -abs(t[1]))[:5]}
    return out


def export_pairs(rows, pc):
    """pairs.csv: per matched line, features of both renderings + deltas + D."""
    cols = ALL_COLS
    sar = {r["line"]: r for r in rows if r["style"] == "sarcastic"}
    neu = {r["line"]: r for r in rows if r["style"] == "neutral_tone"}
    fields = ["line", "text_sarcastic", "D"]
    for c in cols:
        fields += [f"sar_{c}", f"neu_{c}", f"delta_{c}"]
    with open("pairs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for p in pc["per_pair"]:
            ln = p["line"]
            row = {"line": ln, "text_sarcastic": p["text_sarcastic"], "D": round(p["D"], 3)}
            for c in cols:
                a, b = sar[ln].get(c, ""), neu[ln].get(c, "")
                try:
                    row[f"sar_{c}"] = round(float(a), 4)
                    row[f"neu_{c}"] = round(float(b), 4)
                    row[f"delta_{c}"] = round(float(a) - float(b), 4)
                except Exception:
                    row[f"sar_{c}"] = a; row[f"neu_{c}"] = b; row[f"delta_{c}"] = ""
            w.writerow(row)
    return "pairs.csv"


def cer_stats(rows=None):
    """ASR-CER/WER per style + paired dCER (works for any transcriptions.csv)."""
    if not os.path.exists("transcriptions.csv"):
        return None
    cer_rows = A.load_csv("transcriptions.csv", ["cer", "wer", "telugu_ratio"])
    if not cer_rows:
        return None
    # model name from the first data row via csv reader (hyp may contain commas)
    asr_model = None
    with open("transcriptions.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            asr_model = r.get("asr_model", None)
            break
    out = {"rows": cer_rows, "stats": {}}
    for s in A.STYLES:
        cs = [r["cer"] for r in cer_rows if r["style"] == s]
        ws = [r["wer"] for r in cer_rows if r["style"] == s]
        if cs:
            out["stats"][s] = {
                "n": len(cs),
                "cer_mean": float(np.nanmean(cs)),
                "cer_median": float(np.nanmedian(cs)),
                "wer_mean": float(np.nanmean(ws)),
            }
    trs = [r.get("telugu_ratio") for r in cer_rows]
    sar = {r["line"]: r["cer"] for r in cer_rows if r["style"] == "sarcastic"}
    neu = {r["line"]: r["cer"] for r in cer_rows if r["style"] == "neutral_tone"}
    shared = sorted(set(sar) & set(neu))
    dcer = [sar[l] - neu[l] for l in shared]
    out["paired"] = {
        "n": len(dcer),
        "median": float(np.median(dcer)) if dcer else float("nan"),
        "mean": float(np.mean(dcer)) if dcer else float("nan"),
        "frac_zero": float(np.mean([abs(d) < 1e-9 for d in dcer])) if dcer else float("nan"),
        "frac_sarc_worse": float(np.mean([d > 0 for d in dcer])) if dcer else float("nan"),
    }
    if trs and any(t is not None and t != "" for t in trs):
        for s in A.STYLES:
            ts = [float(r["telugu_ratio"]) for r in cer_rows
                  if r["style"] == s and r.get("telugu_ratio") not in ("", None)]
            if ts:
                out["stats"][s]["telugu_ratio_mean"] = float(np.nanmean(ts))
    with open("transcriptions.csv", encoding="utf-8") as f:
        first = f.readline()
    out["has_model_col"] = "asr_model" in first
    out["asr_model"] = asr_model or "whisper ASR"
    return out



def main_ext():
    rows, labels = load_merged()
    ctx = {"rows": rows, "labels": labels}
    ctx["cols"] = ALL_COLS
    ctx["table"] = group_table(rows, ALL_COLS)
    ctx["effects3"] = effects3(rows, ALL_COLS)
    ctx["sep"] = separability_all(rows, ALL_COLS)
    pc = paired_contrast_full(rows, ALL_COLS)
    ctx["pc"] = pc
    ctx["pairs_csv"] = export_pairs(rows, pc)
    ctx["cer"] = cer_stats()
    # DNSMOS per style (from merged rows)
    mos = {}
    for s in A.STYLES + ["__global__"]:
        sub = rows if s == "__global__" else [r for r in rows if r["style"] == s]
        mos[s] = {k: A.mean_ci([r[k] for r in sub if k in r])
                  for k in ("ovrlmos", "sigmos", "bakmos")}
    ctx["mos"] = mos
    # label distribution
    if labels:
        ctx["label_counts"] = {
            "sarcastic_from_text": sum(1 for v in labels.values() if v["sarcastic_from_text"]),
            "not_sarcastic_from_text": sum(1 for v in labels.values() if not v["sarcastic_from_text"]),
        }
    return ctx


if __name__ == "__main__":
    ctx = main_ext()
    print("rows:", len(ctx["rows"]), "| pairs:", ctx["pc"]["n_pairs"])
    print("D:", round(ctx["pc"]["D_mean"], 3), "placebo:", round(ctx["pc"]["placebo_mean"], 3))
    print("binary sep:", {k: round(v["acc"], 3) for k, v in ctx["sep"]["binary"].items()})
    print("one-vs-rest:", {k: round(v["acc"], 3) for k, v in ctx["sep"]["one_vs_rest"].items()})
    print("stratified:", {k: (v["n"], round(v["D_mean"], 3)) for k, v in ctx["pc"]["stratified"].items()})

