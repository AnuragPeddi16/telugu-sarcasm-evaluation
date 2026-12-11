# -*- coding: utf-8 -*-
"""Stage 5: aggregate analysis -> metrics_results.md

Reads features.csv, transcriptions.csv, dnsmos.csv; computes per-style
group statistics, paired prosody contrasts (sarcastic vs neutral_tone on
identical text), Cohen's d effect sizes, style-separability classifier
accuracy, and writes metrics_results.md + analysis_tables.csv.
"""
import csv
import math
import os
import random
import numpy as np
from scipy import stats

FEAT_COLS = [
    "f0_mean_hz", "f0_std_hz", "f0_range_st", "f0_slope_st_per_s",
    "f0_kurtosis", "energy_mean_db", "energy_std_db", "energy_range_db",
    "energy_trend_db_per_s", "speech_rate_cps", "voiced_ratio",
    "pause_count", "pause_total_s", "spectral_centroid_hz",
    "spectral_flatness_mean", "spectral_tilt_db_per_oct",
    "jitter_local_pct", "shimmer_local_pct", "hnr_db", "duration_s",
]
LABEL = {
    "f0_mean_hz": "F0 mean (Hz)", "f0_std_hz": "F0 std (Hz)",
    "f0_range_st": "F0 range (st)", "f0_slope_st_per_s": "F0 slope (st/s)",
    "f0_kurtosis": "F0 kurtosis", "energy_mean_db": "Energy mean (dB)",
    "energy_std_db": "Energy std (dB)", "energy_range_db": "Energy range (dB)",
    "energy_trend_db_per_s": "Energy trend (dB/s)",
    "speech_rate_cps": "Speech rate (chars/s)", "voiced_ratio": "Voiced ratio",
    "pause_count": "Pause count", "pause_total_s": "Pause total (s)",
    "spectral_centroid_hz": "Spec. centroid (Hz)",
    "spectral_flatness_mean": "Spec. flatness",
    "spectral_tilt_db_per_oct": "Spec. tilt (dB/oct)",
    "jitter_local_pct": "Jitter (local %)", "shimmer_local_pct": "Shimmer (local %)",
    "hnr_db": "HNR (dB)", "duration_s": "Duration (s)",
}
STYLES = ["sarcastic", "neutral_tone", "normal"]


def load_csv(path, num_cols):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {"style": r["style"], "line": int(r["line"])}
            for c in num_cols:
                try:
                    d[c] = float(r[c])
                except Exception:
                    d[c] = float("nan")
            rows.append(d)
    return rows


def mean_ci(xs):
    xs = np.asarray([x for x in xs if not math.isnan(x)], dtype=float)
    if len(xs) == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(np.mean(xs))
    sd = float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0
    if len(xs) > 1:
        h = float(stats.t.ppf(0.975, len(xs) - 1) * sd / math.sqrt(len(xs)))
    else:
        h = 0.0
    return m, m - h, m + h


def cohens_d(a, b):
    a = np.asarray([x for x in a if not math.isnan(x)])
    b = np.asarray([x for x in b if not math.isnan(x)])
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sa, sb = a.var(ddof=1), b.var(ddof=1)
    pooled = math.sqrt(((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2))
    if pooled == 0:
        return float("nan")
    return float((a.mean() - b.mean()) / pooled)


def paired_contrasts(feat_rows):
    """D_i between matched sarcastic / neutral_tone lines + placebo."""
    sar = {r["line"]: r for r in feat_rows if r["style"] == "sarcastic"}
    neu = {r["line"]: r for r in feat_rows if r["style"] == "neutral_tone"}
    shared = sorted(set(sar) & set(neu))
    if not shared:
        return None
    cols = [c for c in FEAT_COLS if c != "duration_s"]
    pooled = [r[c] for l in shared for r in (sar[l], neu[l]) for c in cols]
    sigma = {c: float(np.nanstd([r[c] for l in shared for r in (sar[l], neu[l])]))
             for c in cols}
    sigma = {c: (s if s > 1e-9 else 1.0) for c, s in sigma.items()}

    def d_between(r1, r2):
        vals = [abs(r1[c] - r2[c]) / sigma[c] for c in cols]
        return float(np.nanmean(vals))

    D = [d_between(sar[l], neu[l]) for l in shared]

    # placebo: random within-style pairs (sarcastic vs sarcastic other line)
    rng = random.Random(42)
    lines = sorted(sar.keys())
    placebo = []
    for _ in range(500):
        a, b = rng.sample(lines, 2)
        placebo.append(d_between(sar[a], sar[b]))
    return {
        "n_pairs": len(shared), "shared": shared,
        "D_mean": float(np.mean(D)), "D_median": float(np.median(D)),
        "D_std": float(np.std(D)),
        "placebo_mean": float(np.mean(placebo)),
        "placebo_std": float(np.std(placebo)),
        "D_values": D, "placebo_values": placebo,
    }


def separability(feat_rows, train_frac=0.7):
    """Logistic regression sarcastic vs neutral_tone; split by line number."""
    sar = {r["line"]: r for r in feat_rows if r["style"] == "sarcastic"}
    neu = {r["line"]: r for r in feat_rows if r["style"] == "neutral_tone"}
    shared = sorted(set(sar) & set(neu))
    if len(shared) < 20:
        return None
    cols = [c for c in FEAT_COLS if c != "duration_s"]
    X = []
    y = []
    lines = []
    for l in shared:
        xs = [sar[l][c] for c in cols] + [neu[l][c] for c in cols]
        if any(math.isnan(v) for v in xs):
            continue
        X.append([sar[l][c] for c in cols]); y.append(1); lines.append(l)
        X.append([neu[l][c] for c in cols]); y.append(0); lines.append(l)
    X = np.asarray(X); y = np.asarray(y); lines = np.asarray(lines)
    split_line = np.percentile(lines, train_frac * 100)
    tr, te = lines <= split_line, lines > split_line
    mu, sd = X[tr].mean(0), X[tr].std(0)
    sd[sd < 1e-9] = 1.0
    Xz = (X - mu) / sd
    w = np.zeros(X.shape[1]); b = 0.0
    lr, n_iter = 0.05, 3000
    for _ in range(n_iter):
        z = Xz[tr] @ w + b
        p = 1 / (1 + np.exp(-z))
        gw = Xz[tr].T @ (p - y[tr]) / tr.sum()
        gb = float(np.mean(p - y[tr]))
        w -= lr * gw; b -= lr * gb
    p_te = 1 / (1 + np.exp(-(Xz[te] @ w + b)))
    pred = (p_te > 0.5).astype(int)
    acc = float((pred == y[te]).mean())
    coef_rank = sorted(zip(cols, w), key=lambda t: -abs(t[1]))
    return {"acc": acc, "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "top": coef_rank[:6], "split_line": float(split_line)}


def fmt(m, lo, hi, nd=2):
    if math.isnan(m):
        return "n/a"
    return f"{m:.{nd}f} ± {(hi - lo) / 2:.{nd}f}"


def main():
    feat_rows = load_csv("features.csv", FEAT_COLS + ["ref_len_chars", "clip_ratio", "peak_dbfs"])
    n_by_style = {s: sum(1 for r in feat_rows if r["style"] == s) for s in STYLES}
    print("feature rows:", n_by_style)

    # ---------- per-style prosody table ----------
    table = {s: {} for s in STYLES}
    for s in STYLES:
        for c in FEAT_COLS:
            m, lo, hi = mean_ci([r[c] for r in feat_rows if r["style"] == s])
            table[s][c] = (m, lo, hi)

    # ---------- paired contrasts ----------
    pc = paired_contrasts(feat_rows)
    sep = separability(feat_rows)

    # ---------- effect sizes ----------
    effects = []
    for c in FEAT_COLS:
        if c == "duration_s":
            continue
        sar = [r[c] for r in feat_rows if r["style"] == "sarcastic"]
        neu = [r[c] for r in feat_rows if r["style"] == "neutral_tone"]
        nor = [r[c] for r in feat_rows if r["style"] == "normal"]
        d_sn = cohens_d(sar, neu)
        d_sn_n = cohens_d(sar, nor)
        t, p = stats.ttest_ind([x for x in sar if not math.isnan(x)],
                               [x for x in neu if not math.isnan(x)],
                               equal_var=False)
        effects.append({"feat": c, "d_sar_vs_neu": d_sn,
                        "d_sar_vs_nor": d_sn_n, "p_sar_vs_neu": p})
    effects.sort(key=lambda e: -(abs(e["d_sar_vs_neu"]) if not math.isnan(e["d_sar_vs_neu"]) else 0))

    # ---------- CER ----------
    cer_rows = load_csv("transcriptions.csv", ["cer", "wer"]) if os.path.exists("transcriptions.csv") else []
    cer_stats = {}
    if cer_rows:
        for s in STYLES:
            cs = [r["cer"] for r in cer_rows if r["style"] == s]
            ws = [r["wer"] for r in cer_rows if r["style"] == s]
            cer_stats[s] = {
                "n": len(cs),
                "cer_mean": float(np.nanmean(cs)) if cs else float("nan"),
                "cer_median": float(np.nanmedian(cs)) if cs else float("nan"),
                "wer_mean": float(np.nanmean(ws)) if ws else float("nan"),
            }
        sar = {r["line"]: r["cer"] for r in cer_rows if r["style"] == "sarcastic"}
        neu = {r["line"]: r["cer"] for r in cer_rows if r["style"] == "neutral_tone"}
        shared = sorted(set(sar) & set(neu))
        dcer = [sar[l] - neu[l] for l in shared]
        cer_paired = {
            "n": len(dcer),
            "median": float(np.median(dcer)) if dcer else float("nan"),
            "mean": float(np.mean(dcer)) if dcer else float("nan"),
            "frac_zero": float(np.mean([abs(d) < 1e-9 for d in dcer])) if dcer else float("nan"),
            "frac_sarc_worse": float(np.mean([d > 0 for d in dcer])) if dcer else float("nan"),
        }

    # ---------- DNSMOS ----------
    mos_rows = load_csv("dnsmos.csv", ["sigmos", "bakmos", "ovrlmos"]) if os.path.exists("dnsmos.csv") else []
    mos_stats = {}
    for s in STYLES:
        for k in ("sigmos", "bakmos", "ovrlmos"):
            m, lo, hi = mean_ci([r[k] for r in mos_rows if r["style"] == s])
            mos_stats.setdefault(s, {})[k] = (m, lo, hi)

    return dict(locals())

if __name__ == "__main__":
    import json
    ctx = main()
    print("analysis core done; run _agg_part3.py main() to write report")
