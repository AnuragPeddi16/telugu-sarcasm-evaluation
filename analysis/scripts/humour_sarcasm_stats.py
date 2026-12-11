"""Correlate label-free audio humour metrics with sarcasm (sarcastic vs. sincere clips).

Sarcasm side = the dataset's own conditions (no LLM, no human ratings):
    sarcastic   sarcastic line k, sarcastic delivery
    normal      sincere line k (same setup as sarcastic line k), normal delivery
    normal_tone sarcastic line k, normal delivery (items 1-100; confirmed by the duration check printed first)

So sarcastic vs normal_tone isolates the delivery (same words), normal_tone vs normal isolates the
wording (same neutral tone), and sarcastic vs normal is both together.

For every metric and every pair of conditions, items present in both are paired by k:
    r_pb        point-biserial correlation of the metric with the label (A=1, B=0)
    r_pb_ci     95% CI, bootstrap over items (pairs resampled together)
    r_pb_dur    same, after regressing duration out of the metric
    auc         P(metric of a random A clip > metric of a random B clip)
    dz          paired Cohen's d (mean of A-B differences / SD of differences)
    p_wilcoxon  paired Wilcoxon signed-rank; p_holm = Holm-adjusted within a comparison

Usage:
    python scripts/humour_sarcasm_stats.py [--metrics results/audio_metrics.csv]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HUMOUR = ["laugh_max", "laugh_mean", "e2v_happy", "msp_valence", "aes_ce"]
PROSODY = ["duration_s", "f0_mean_st", "f0_sd_st", "intensity_mean_db", "voiced_frac"]
COMPARISONS = [("sarcastic", "normal"), ("sarcastic", "normal_tone"), ("normal_tone", "normal")]


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


def pb(a, b):
    x = np.r_[a, b]
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    if np.std(x) == 0:
        return np.nan
    return stats.pearsonr(x, y)[0]


def compare(df, metric, A, B, rng, n_boot=2000):
    w = df.pivot(index="item", columns="condition", values=metric)[[A, B]].dropna()
    d = df.pivot(index="item", columns="condition", values="duration_s")[[A, B]].loc[w.index]
    a, b = w[A].to_numpy(), w[B].to_numpy()
    n = len(w)
    res = {"metric": metric, "A": A, "B": B, "n_pairs": n,
           "mean_A": a.mean(), "mean_B": b.mean(), "sd_all": np.r_[a, b].std()}
    if n < 5 or res["sd_all"] < 1e-9:
        return res | {"note": "constant or too few pairs"}
    res["r_pb"] = pb(a, b)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        boots.append(pb(a[i], b[i]))
    res["r_pb_lo"], res["r_pb_hi"] = np.nanpercentile(boots, [2.5, 97.5])
    # duration-controlled: residualise metric on duration over the pooled clips
    x = np.r_[a, b]
    dur = np.r_[d[A].to_numpy(), d[B].to_numpy()]
    if metric != "duration_s" and np.std(dur) > 0:
        resid = x - np.polyval(np.polyfit(dur, x, 1), dur)
        res["r_pb_dur"] = pb(resid[:n], resid[n:])
    res["auc"] = stats.mannwhitneyu(a, b).statistic / (n * n)
    diff = a - b
    res["dz"] = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan
    res["p_wilcoxon"] = stats.wilcoxon(a, b).pvalue if np.any(diff != 0) else np.nan
    # how often the metric is essentially "off" (useful for laughter)
    res["frac_below_0.05"] = float(np.mean(np.r_[a, b] < 0.05)) if metric.startswith("laugh") else np.nan
    return res


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=root / "results" / "audio_metrics.csv", type=Path)
    ap.add_argument("--dedup", default=root / "Telugu_sarcasm_formatted_dedup_report.csv", type=Path)
    ap.add_argument("--out", default=root / "results" / "humour_vs_sarcasm_stats.csv", type=Path)
    a = ap.parse_args()

    df = pd.read_csv(a.metrics)
    # drop items whose sarcastic text was removed as a duplicate by yi_dedup.py
    if a.dedup.exists():
        rep = pd.read_csv(a.dedup, encoding="utf-8-sig")
        dup = set(rep.loc[rep.status == "removed", "original_id"].astype(int))
        hit = sorted(dup & set(df.item))
        df = df[~df.item.isin(dup)]
        print(f"dropped duplicate items (dedup report): {hit}")

    # mapping check: same text => durations track each other closely
    dur = df.pivot(index="item", columns="condition", values="duration_s")
    print("\nMapping check (Spearman of clip durations over shared items):")
    for x, y in [("normal_tone", "sarcastic"), ("normal_tone", "normal"), ("sarcastic", "normal")]:
        if {x, y} <= set(dur.columns):
            s = dur[[x, y]].dropna()
            print(f"  {x:11s} vs {y:9s}: rho={stats.spearmanr(s[x], s[y])[0]:.2f}  (n={len(s)})")

    metrics = [c for c in df.columns if c not in ("condition", "item") and pd.api.types.is_numeric_dtype(df[c])]
    rng = np.random.default_rng(0)
    rows = []
    for A, B in COMPARISONS:
        if not {A, B} <= set(df.condition):
            continue
        block = [compare(df, m, A, B, rng) for m in metrics]
        ps = holm([r.get("p_wilcoxon", np.nan) for r in block])
        for r, p in zip(block, ps):
            r["p_holm"] = p
            r["family"] = "humour" if r["metric"] in HUMOUR else "prosody" if r["metric"] in PROSODY else "other"
        rows += block
    res = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)

    show = ["metric", "n_pairs", "mean_A", "mean_B", "r_pb", "r_pb_lo", "r_pb_hi", "r_pb_dur", "auc", "dz", "p_holm"]
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    for (A, B), g in res.groupby(["A", "B"], sort=False):
        print(f"\n=== {A} (A) vs {B} (B) ===")
        for fam in ["humour", "other", "prosody"]:
            h = g[g.family == fam]
            if len(h):
                print(f"-- {fam}")
                print(h.reindex(columns=show).to_string(index=False))
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
