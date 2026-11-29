"""Independent refit check of recorded rows (not part of the frozen run; changes nothing).

Refits EF-GBTSVM-A at the 4.28% pattern (finegrid6 rows) and EF-GBTSVM-L8 at 0% (Phase B rows) on folds 0 and 2
with their recorded best parameters and compares the test metrics with the recorded rows.
"""
import ast

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from run_experiments import build_models, flip_labels, load_dataset, metrics, score_of

X, y, groups = load_dataset("data/nasa_battery_phys.csv", "degraded", group_col="battery")
idx = np.arange(len(X))
splits = [(idx[groups != g], idx[groups == g]) for g in np.unique(groups)]
r6 = pd.read_csv("results/finegrid6_N428_runs.csv")
p0 = pd.read_csv("results/phys_phase_b_noise0_runs.csv")
for model, rate, rows in (("EF-GBTSVM-A", 0.0428, r6), ("EF-GBTSVM-L8", 0.0, p0)):
    for run in (0, 2):
        tr, te = splits[run]
        ytr = y[tr]
        if rate:
            ytr = flip_labels(ytr, rate, np.random.RandomState(1000 + run))
        est, _ = build_models(run, None, "equal")[model]
        rec = rows[(rows.model == model) & (rows.run == run)].iloc[0]
        params = ast.literal_eval(rec["params"]) if isinstance(rec["params"], str) else rec["params"]
        pipe = Pipeline([("scale", StandardScaler()), ("clf", est)]).set_params(**{f"clf__{k}": v for k, v in params.items()})
        pipe.fit(X[tr], ytr)
        m = metrics(y[te], pipe.predict(X[te]), score_of(pipe, X[te]))
        print(model, "rate", rate, "fold", run, "refit ACC/BACC/F1/AUC",
              [round(m[k], 4) for k in ("ACC", "BACC", "F1", "AUC")], "recorded",
              [round(float(rec[k]), 4) for k in ("ACC", "BACC", "F1", "AUC")], flush=True)
