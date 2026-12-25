"""Predicting breast cancer recurrence with survival analysis.

Data: German Breast Cancer Study Group 2 (GBSG2) trial, 686 women with
node-positive breast cancer, followed for recurrence-free survival.
Most patients have not had a recurrence by the end of follow-up: their outcome
is *censored*. Ignoring that, as ordinary regression or classification would,
gives biased answers. This script shows the bias, then fits proper models.

Run:  python src/survival.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sksurv.datasets import load_gbsg2
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, integrated_brier_score
from sksurv.nonparametric import kaplan_meier_estimator

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


def load():
    X, y = load_gbsg2()
    X = X.copy()
    X["horTh"] = (X["horTh"] == "yes").astype(float)           # hormone therapy
    X["menostat"] = (X["menostat"] == "Post").astype(float)    # postmenopausal
    grade = X.pop("tgrade").astype(str)                        # tumour grade I/II/III
    X["grade_II"] = (grade == "II").astype(float)
    X["grade_III"] = (grade == "III").astype(float)
    X = X.astype(float)
    return X, y


def km_median(event, time):
    t, s = kaplan_meier_estimator(event, time)
    below = np.where(s <= 0.5)[0]
    return t[below[0]] if len(below) else np.inf, t, s


def main():
    X, y = load()
    event, time = y["cens"], y["time"]
    n = len(y)
    print(f"GBSG2: {n} patients, {event.sum()} recurrences, "
          f"{(~event).sum()} censored ({(~event).mean():.0%})\n")

    # 1. Why censoring matters
    t_naive_drop = np.median(time[event])     # only patients who recurred
    t_naive_all = np.median(time)             # treat censoring as recurrence
    t_km, _, _ = km_median(event, time)
    print("Median recurrence-free survival (days):")
    print(f"  drop censored patients     : {t_naive_drop:7.0f}   (biased low)")
    print(f"  treat censoring as event   : {t_naive_all:7.0f}   (biased low)")
    print(f"  Kaplan-Meier (correct)     : {t_km:7.0f}\n")

    # 2. Kaplan-Meier by hormone therapy
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for flag, label, c in [(0, "no hormone therapy", "tab:red"), (1, "hormone therapy", "tab:blue")]:
        m = X["horTh"].values == flag
        _, t, s = km_median(event[m], time[m])
        ax.step(t / 365.25, s, where="post", color=c, label=f"{label} (n={m.sum()})")
    ax.set_xlabel("years since surgery")
    ax.set_ylabel("probability recurrence-free")
    ax.set_title("Kaplan–Meier: recurrence-free survival, GBSG2")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "kaplan_meier.png", dpi=150)

    # 3. Models, evaluated over repeated splits
    rows = []
    last = None
    for seed in range(20):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed,
                                              stratify=y["cens"])
        models = {
            "Cox proportional hazards": CoxPHSurvivalAnalysis(alpha=0.1),
            "Random survival forest": RandomSurvivalForest(
                n_estimators=300, min_samples_leaf=15, max_features="sqrt",
                n_jobs=-1, random_state=seed),
        }
        lo, hi = np.percentile(yte["time"], [10, 80])
        times = np.linspace(lo, min(hi, ytr["time"].max() * 0.99), 30)
        for name, m in models.items():
            m.fit(Xtr, ytr)
            risk = m.predict(Xte)
            c = concordance_index_censored(yte["cens"], yte["time"], risk)[0]
            surv = np.vstack([f(times) for f in m.predict_survival_function(Xte)])
            ibs = integrated_brier_score(ytr, yte, surv, times)
            rows.append({"model": name, "c_index": c, "ibs": ibs})
        last = (models, Xtr, Xte, ytr, yte)

    res = pd.DataFrame(rows).groupby("model").agg(["mean", "std"])
    print("Held-out performance (20 random 70/30 splits):")
    print("  C-index: chance of ranking two patients' risk correctly (0.5 = coin flip)")
    print("  IBS: integrated Brier score of predicted survival curves (lower is better)\n")
    for model, r in res.iterrows():
        print(f"  {model:<26} C-index {r[('c_index','mean')]:.3f} ± {r[('c_index','std')]:.3f}   "
              f"IBS {r[('ibs','mean')]:.3f} ± {r[('ibs','std')]:.3f}")
    print()

    # 4. Cox hazard ratios (fit on all data, for interpretation)
    cox = CoxPHSurvivalAnalysis(alpha=0.1).fit(X, y)
    hr = pd.Series(np.exp(cox.coef_), index=X.columns)
    scale = {"pnodes": "per positive lymph node", "tsize": "per mm tumour size",
             "age": "per year of age", "progrec": "per fmol progesterone receptor",
             "estrec": "per fmol estrogen receptor"}
    print("Cox hazard ratios (>1 = higher recurrence risk):")
    for k, v in hr.sort_values(ascending=False).items():
        print(f"  {k:<10} {v:6.3f}  {scale.get(k, '')}")
    print()

    # 5. Personalised survival curves for three example patients
    models, Xtr, Xte, ytr, yte = last
    rsf = models["Random survival forest"]
    risk = rsf.predict(Xte)
    picks = np.argsort(risk)[[0, len(risk) // 2, -1]]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, label, c in zip(picks, ["lowest predicted risk", "median risk", "highest predicted risk"],
                           ["tab:green", "tab:gray", "tab:red"]):
        f = rsf.predict_survival_function(Xte.iloc[[i]])[0]
        p = Xte.iloc[i]
        ax.step(f.x / 365.25, f.y, where="post", color=c,
                label=f"{label}: {int(p.pnodes)} positive node(s), {int(p.tsize)} mm tumour")
    ax.set_xlabel("years since surgery")
    ax.set_ylabel("predicted probability recurrence-free")
    ax.set_title("Random survival forest: individual predictions")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "individual_curves.png", dpi=150)

    # 6. What drives the forest's predictions
    def cindex_scorer(model, Xs, ys):
        return concordance_index_censored(ys["cens"], ys["time"], model.predict(Xs))[0]

    imp = permutation_importance(rsf, Xte, yte, scoring=cindex_scorer, n_repeats=15,
                                 random_state=0)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    names = {"pnodes": "positive lymph nodes", "progrec": "progesterone receptor", "estrec": "estrogen receptor", "age": "age", "horTh": "hormone therapy", "grade_III": "tumour grade III", "grade_II": "tumour grade II", "tsize": "tumour size", "menostat": "postmenopausal"}
    ax.barh([names[c] for c in X.columns[order]], imp.importances_mean[order], xerr=imp.importances_std[order],
            color="tab:blue")
    ax.set_xlabel("drop in C-index when feature is shuffled")
    ax.set_title("What the model relies on")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)


if __name__ == "__main__":
    main()
