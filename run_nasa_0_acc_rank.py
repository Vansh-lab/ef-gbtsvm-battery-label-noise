"""Post-hoc 0%-noise NASA LOBO comparison with every model tuned by ACC.

Protocol: PREREG_NASA_0_ACC_RANK.md. This does not alter the feature CSV or labels.
It writes isolated per-fold checkpoints and the per-fold rows of every model of the rerun (results/nasa_0_accobjective/, not shipped:
the rerun also fitted classifiers that the paper does not use). The summary printed and saved here is restricted to the six models
of the paper that the rerun contains and that Section 4.1 uses (EF-GBTSVM-J, GBTSVM, HF-GBTSVM, EF-TSVM, RBF-SVM and the single-feature
threshold); the protocol asked for ranks over the whole pool of that time, and only this reporting step was changed afterwards, not the
fitting.
"""
from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from run_experiments import build_models, load_dataset, metrics, score_of

warnings.filterwarnings("ignore")

DATA = "data/nasa_battery_phys.csv"
OUT = "results/nasa_0_accobjective"
N_ITER = 150
N_JOBS = 2
MODELS = ["EF-GBTSVM-J", "GBTSVM", "HF-GBTSVM", "EF-TSVM", "TSVM",
          "SVM", "RVFL", "RandomForest", "MLP", "XGBoost"]
PAPER_MODELS = ["EF-GBTSVM-J", "GBTSVM", "HF-GBTSVM", "EF-TSVM", "SVM", "Stump-fair"]   # the models of this rerun that the paper uses


def stump_acc_fold(X, y, groups, tr, te, feature_names, fold):
    """Select a depth-1 feature by ACC using only the three outer-training cells."""
    Xtr, Xte, ytr, yte, gtr = X[tr], X[te], y[tr], y[te], groups[tr]
    cv = GroupKFold(n_splits=min(3, len(np.unique(gtr))))
    scores = []
    for fi in range(X.shape[1]):
        score = cross_val_score(
            DecisionTreeClassifier(max_depth=1, random_state=0),
            Xtr[:, [fi]], ytr, groups=gtr, cv=cv, scoring="accuracy", n_jobs=1
        ).mean()
        scores.append(score)
    fi = int(np.argmax(scores))
    model = DecisionTreeClassifier(max_depth=1, random_state=0)
    model.fit(Xtr[:, [fi]], ytr)
    pred = model.predict(Xte[:, [fi]])
    sc = model.predict_proba(Xte[:, [fi]])[:, 1]
    row = metrics(yte, pred, sc)
    row.update(run=fold, model="Stump-fair", feature=feature_names[fi],
               selected_inner_acc=float(scores[fi]))
    return row


def main():
    os.makedirs(os.path.join(OUT, "checkpoints"), exist_ok=True)
    X, y, groups = load_dataset(DATA, "degraded", group_col="battery")
    header = pd.read_csv(DATA, nrows=0).columns.tolist()
    feature_names = [c for c in header if c not in ("battery", "degraded")]
    if X.shape != (636, 12) or set(pd.read_csv(DATA, usecols=["battery"]).battery.unique()) != {
        "B0005", "B0006", "B0007", "B0018"
    }:
        raise SystemExit(f"Unexpected data shape/cells: {X.shape}")

    idx = np.arange(len(y))
    unique_groups = np.unique(groups)
    all_rows = []
    for fold, group in enumerate(unique_groups):
        tr, te = idx[groups != group], idx[groups == group]
        ck = os.path.join(OUT, "checkpoints", f"fold{fold}.csv")
        if os.path.exists(ck):
            print(f"fold {fold}/{group}: loading checkpoint", flush=True)
            all_rows.extend(pd.read_csv(ck).to_dict("records"))
            continue

        Xtr, Xte, ytr, yte, gtr = X[tr], X[te], y[tr], y[te], groups[tr]
        cv = GroupKFold(n_splits=min(3, len(np.unique(gtr))))
        fold_rows = []
        candidates = build_models(seed=fold, include=MODELS, grids="equal")
        for name, (est, grid) in candidates.items():
            pipe = Pipeline([("scale", StandardScaler()), ("clf", est)])
            pgrid = {f"clf__{k}": v for k, v in grid.items()}
            total = int(np.prod([len(v) for v in grid.values()]))
            search = RandomizedSearchCV(
                pipe, pgrid, n_iter=min(N_ITER, total), scoring="accuracy", cv=cv,
                random_state=fold, n_jobs=N_JOBS, refit=False
            )
            t0 = time.time()
            search.fit(Xtr, ytr, groups=gtr)
            best = search.best_params_
            final = Pipeline([("scale", StandardScaler()), ("clf", est)]).set_params(**best)
            final.fit(Xtr, ytr)
            pred = final.predict(Xte)
            score = final.decision_function(Xte) if name == "SVM" else score_of(final, Xte)
            row = metrics(yte, pred, score)
            row.update(run=fold, model=name,
                       tune_time=time.time() - t0,
                       params=repr({k.replace("clf__", ""): v for k, v in best.items()}))
            fold_rows.append(row)
            print(f"fold{fold} {name:13s} ACC={row['ACC']:.2f} BACC={row['BACC']:.2f} "
                  f"F1={row['F1']:.2f} AUC={row['AUC']:.2f}", flush=True)

        fold_rows.append(stump_acc_fold(X, y, groups, tr, te, feature_names, fold))
        pd.DataFrame(fold_rows).to_csv(ck + ".tmp", index=False)
        os.replace(ck + ".tmp", ck)
        all_rows.extend(fold_rows)
        print(f"fold {fold}/{group}: checkpoint saved", flush=True)

    runs = pd.DataFrame(all_rows)
    runs["noise_pct"] = 0.0
    runs.to_csv(os.path.join(OUT, "runs_all_fitted_models.csv"), index=False)      # per-fold rows of every model of the rerun
    metrics_names = ["ACC", "BACC", "F1", "AUC"]
    means = runs.groupby("model")[metrics_names].mean().reindex(PAPER_MODELS)
    sds = runs.groupby("model")[metrics_names].std().reindex(PAPER_MODELS)
    out = pd.DataFrame({"model": PAPER_MODELS})
    for metric in metrics_names:
        out[f"{metric}_mean"] = means[metric].to_numpy()
        out[f"{metric}_sd"] = sds[metric].to_numpy()
    out.to_csv(os.path.join(OUT, "summary_paper_models.csv"), index=False, float_format="%.6f")
    print("\n=== Summary of the six models the paper uses (mean across four held-out cells) ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
