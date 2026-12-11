# -*- coding: utf-8 -*-
"""Detection-model experiment: train small classifiers on the NEW Gemini samples,
evaluate on the ORIGINAL dataset (and reverse). CPU only.

Models: LogisticRegression (+ GradientBoosting for importance ranking).
Features: ALL_COLS from the parent pipeline (joinable by style/line).
Outputs outputs/detection_report.md
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.getcwd()))
import aggregate_ext as X  # noqa: E402

COLS = X.ALL_COLS


def load_all():
    new = pd.read_csv("features_new.csv")
    mos = pd.read_csv("dnsmos_new.csv")
    new = new.merge(mos, on=["cond", "line"], how="left")
    new["style"] = new["cond"]
    root = os.path.dirname(os.getcwd())
    cwd = os.getcwd()
    os.chdir(root)
    try:
        ctx = X.main_ext()
    finally:
        os.chdir(cwd)
    old = pd.DataFrame([{k: r.get(k, np.nan) for k in set(COLS) | {"style", "line"}}
                        for r in ctx["rows"]])
    return new, old


def fit_predict(train_X, train_y, test_X, model="logreg"):
    imp = SimpleImputer(strategy="median").fit(train_X)
    scaler = StandardScaler().fit(imp.transform(train_X))
    if model == "logreg":
        clf = LogisticRegression(max_iter=3000, C=0.3)
    else:
        clf = GradientBoostingClassifier(random_state=0)
    clf.fit(scaler.transform(imp.transform(train_X)), train_y)
    p = clf.predict_proba(scaler.transform(imp.transform(test_X)))[:, 1]
    return clf, p, scaler, imp


def cv_internal(df, pos, neg, n_splits=5, matched_only=False):
    """GroupKFold CV inside one cohort (line-wise groups)."""
    a = df[df["style"] == pos].sort_values("line")
    b = df[df["style"] == neg].sort_values("line")
    if matched_only:
        shared = sorted(set(a["line"]) & set(b["line"]))
        a, b = a[a["line"].isin(shared)], b[b["line"].isin(shared)]
    X = pd.concat([a, b])[COLS].values
    y = np.array([1] * len(a) + [0] * len(b))
    g = pd.concat([a, b])["line"].values
    preds = np.zeros_like(y, dtype=float)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups=g):
        _, p, _, _ = fit_predict(X[tr], y[tr], X[te])
        preds[te] = p
    return y, preds


def accs_of(y, p):
    from sklearn.metrics import balanced_accuracy_score
    return {
        "acc": accuracy_score(y, p > 0.5) * 100,
        "bal_acc": balanced_accuracy_score(y, p > 0.5) * 100,
        "auc": roc_auc_score(y, p) * 100 if len(set(y)) > 1 else float("nan"),
    }


def main():
    new, old = load_all()
    R = []
    R.append("# Detection-model transfer experiment\n")
    R.append("Detectors trained on the NEW 12-text x 5-condition Gemini renders, evaluated "
             "on the ORIGINAL dataset (and reverse). Labels: sarcastic=1, neutral-tone=0 "
             "unless stated. Features = the standard prosody/voice-quality set.\n")

    new_s = new[new["cond"] == "sarcastic"].sort_values("line")
    new_n = new[new["cond"] == "neutral_tone"].sort_values("line")
    new_e = new[new["cond"] == "exaggerated"].sort_values("line")
    new_d = new[new["cond"] == "deadpan"].sort_values("line")
    old_s = old[old["style"] == "sarcastic"].sort_values("line")
    old_n = old[old["style"] == "neutral_tone"].sort_values("line")

    # internal CV references
    y_new, p_new = cv_internal(new, "sarcastic", "neutral_tone", matched_only=True)
    a = accs_of(y_new, p_new)
    R.append(f"- **Internal CV (new data, matched 12v12, line-grouped)**: acc {a['acc']:.1f}%, "
             f"bal-acc {a['bal_acc']:.1f}%, AUC {a['auc']:.0f}%")
    y_old, p_old = cv_internal(old, "sarcastic", "neutral_tone", matched_only=True)
    a = accs_of(y_old, p_old)
    R.append(f"- **Internal CV (original, matched 100v100, line-grouped)**: acc {a['acc']:.1f}%, "
             f"bal-acc {a['bal_acc']:.1f}%, AUC {a['auc']:.0f}%")
    y_old_all, p_old_all = cv_internal(old, "sarcastic", "neutral_tone")
    a = accs_of(y_old_all, p_old_all)
    R.append(f"- **Internal CV (original, all 399v100, line-grouped)**: acc {a['acc']:.1f}%, "
             f"bal-acc {a['bal_acc']:.1f}%, AUC {a['auc']:.0f}% (class-imbalanced: acc inflated)")

    # E1: new -> original
    trX = pd.concat([new_s, new_n])[COLS].values
    trY = np.array([1] * len(new_s) + [0] * len(new_n))
    teX = pd.concat([old_s, old_n])[COLS].values
    teY = np.array([1] * len(old_s) + [0] * len(old_n))
    _, p, _, _ = fit_predict(trX, trY, teX)
    R.append("\n## E1: train NEW (sarcastic 12 vs neutral 12) -> test ORIGINAL (399 vs 100)")
    R.append(f"- acc {accuracy_score(teY, p>0.5)*100:.1f}%, F1 {f1_score(teY, p>0.5):.2f}, AUC {roc_auc_score(teY, p):.2f}")

    # E1b: new (3 sarc flavors) vs neutral -> original
    trX = pd.concat([new_s, new_e, new_d, new_n])[COLS].values
    trY = np.array([1] * (len(new_s) + len(new_e) + len(new_d)) + [0] * len(new_n))
    _, p, _, _ = fit_predict(trX, trY, teX)
    R.append("\n## E1b: train NEW (3 sarcasm flavors 36 vs neutral 12) -> test ORIGINAL")
    R.append(f"- acc {accuracy_score(teY, p>0.5)*100:.1f}%, F1 {f1_score(teY, p>0.5):.2f}, AUC {roc_auc_score(teY, p):.2f}")

    # E2: original -> new
    trX, trY = teX, teY
    teX2 = pd.concat([new_s, new_n])[COLS].values
    teY2 = np.array([1] * len(new_s) + [0] * len(new_n))
    _, p, _, _ = fit_predict(trX, trY, teX2)
    R.append("\n## E2: train ORIGINAL -> test NEW (12v12)")
    R.append(f"- acc {accuracy_score(teY2, p>0.5)*100:.1f}%, F1 {f1_score(teY2, p>0.5):.2f}, AUC {roc_auc_score(teY2, p):.2f}")

    # E3: feature importance from original-trained detector (GB)
    clf, _, _, _ = fit_predict(trX, trY, teX2, model="gb")
    imp = sorted(zip(COLS, clf.feature_importances_), key=lambda t: -t[1])[:10]
    R.append("\n## E3: what the ORIGINAL-data detector relies on (GradientBoosting top-10)")
    for c, v in imp:
        R.append(f"- {X.LABELS.get(c, c)}: {v:.3f}")

    # E4: 3-way flavor classification on NEW data (leave-one-out)
    trX = pd.concat([new_s, new_e, new_d])[COLS].values
    trY = np.array([0] * len(new_s) + [1] * len(new_e) + [2] * len(new_d))
    clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        LogisticRegression(max_iter=3000))
    preds, ys = [], []
    for i in range(len(trX)):
        tr = [j for j in range(len(trX)) if j != i]
        clf.fit(trX[tr], trY[tr])
        preds.append(clf.predict(trX[i:i + 1])[0])
        ys.append(trY[i])
    cm = confusion_matrix(ys, preds, labels=[0, 1, 2])
    R.append("\n## E4: leave-one-out 3-way flavor classification on NEW (sar / exaggerated / deadpan)")
    R.append(f"- acc {np.mean(np.array(preds) == np.array(ys)) * 100:.1f}% (chance 33%)")
    R.append(f"- confusion (rows=true sar/exag/deadpan): {cm.tolist()}")

    with open("outputs/detection_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(R))
    print("\n".join(R))
    print("wrote outputs/detection_report.md")


if __name__ == "__main__":
    main()
