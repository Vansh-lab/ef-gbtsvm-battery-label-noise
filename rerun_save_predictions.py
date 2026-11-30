"""Phase-B re-run that ONLY adds saving of per-sample predictions/scores and RandomizedSearchCV
cv_results_. Protocol is a verbatim copy of run_experiments.py main() for:
  --data data/nasa_battery_phys.csv --noise N --n-iter 150 --grids equal --n-jobs 4 --group-col battery
(same splits, same seeds, same flips, same grids, same scoring). Nothing in model code is changed.
Output: results/rerun_preds/noise{N}_fold{k}_{model}.npz  and  results/rerun_preds/noise{N}_runs.csv
usage: python rerun_save_predictions.py 0.1
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from run_experiments import build_models, load_dataset, flip_labels, score_of, metrics
warnings.filterwarnings("ignore")

noise = float(sys.argv[1]); out = "results/rerun_preds"; os.makedirs(out, exist_ok=True)
X, y, groups = load_dataset("data/nasa_battery_phys.csv", None, [], "infer", group_col="battery")
idx_all = np.arange(len(X))
splits = [(idx_all[groups != g], idx_all[groups == g]) for g in np.unique(groups)]
rows = []
for run, (tr, te) in enumerate(splits):
    seed = run
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    gtr = groups[tr]
    ytr_clean = ytr.copy()
    if noise > 0:
        ytr = flip_labels(ytr, noise, np.random.RandomState(1000 + seed))
    for mname, (est, grid) in build_models(seed, None, "equal").items():
        pipe = Pipeline([("scale", StandardScaler()), ("clf", est)])
        pgrid = {f"clf__{k}": v for k, v in grid.items()}
        n_comb = int(np.prod([len(v) for v in grid.values()]))
        cv = GroupKFold(min(5, len(np.unique(gtr))))
        search = RandomizedSearchCV(pipe, pgrid, n_iter=min(150, n_comb), scoring="balanced_accuracy",
                                    cv=cv, random_state=seed, n_jobs=4, refit=False)
        t0 = time.time(); search.fit(Xtr, ytr, groups=gtr); best = search.best_params_
        final = Pipeline([("scale", StandardScaler()), ("clf", est)]).set_params(**best)
        t1 = time.time(); final.fit(Xtr, ytr); train_time = time.time() - t1
        pred = final.predict(Xte)
        sc = score_of(final, Xte) if mname != "SVM" else final.decision_function(Xte)
        m = metrics(yte, pred, sc)
        m.update(noise=noise, run=run, model=mname, train_time=train_time, tune_time=t1 - t0,
                 params={k.replace("clf__", ""): v for k, v in best.items()})
        rows.append(m)
        np.savez_compressed(f"{out}/noise{int(noise*100)}_fold{run}_{mname}.npz",
                            test_idx=te, y_true=yte, y_pred=pred, score=sc)
        cvr = pd.DataFrame(search.cv_results_).drop(columns=["params"], errors="ignore")
        cvr.insert(0, "model", mname); cvr.insert(0, "fold", run); cvr.insert(0, "noise", noise)
        cvr["params_str"] = [str({k.replace("clf__", ""): v for k, v in p.items()}) for p in search.cv_results_["params"]]
        cvr.to_csv(f"{out}/cv_noise{int(noise*100)}_fold{run}_{mname}.csv", index=False)
        print(f"run{run} {mname:13s} ACC={m['ACC']:.2f} AUC={m['AUC']:.2f} fit={train_time:.2f}s {m['params']}", flush=True)
        pd.DataFrame(rows).to_csv(f"{out}/noise{int(noise*100)}_runs.csv", index=False)
