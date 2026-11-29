"""Within-family completion run at the representative 4.28% pattern (post hoc, exploratory).

Runs the five EF-GBTSVM-family models that finegrid5 did not run (EF-GBTSVM, -W, -L, -A, -L8) under exactly the
protocol of run_finegrid5.py: same data, same LOBO folds, same flips (20, 20, 20, 21; RandomState(1000 + fold)),
same seeds, same 'equal' grids and 150-candidate cap, same inner GroupKFold, scorer and metrics.
EF-GBTSVM-PF is not fitted: as in every earlier phase it is the per-fold selection recorded in
results/phase_a/phys2_selection.csv, so it is reconstructed from the L8 and J rows by finegrid6_analysis.py.
J, GBTSVM and HF-GBTSVM are taken from results/finegrid5_N428_runs.csv and are not re-run.

Full protocol: PREREG_FINEGRID6.md. The runner refuses to start unless every frozen file (the same list and hashes as
run_finegrid5.py), PREREG_FINEGRID6.md and this file match the hashes in PREREG_FINEGRID6.sha256.

    python run_finegrid6.py [--n-jobs 4]
"""
import hashlib
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from run_experiments import build_models, flip_labels, load_dataset, metrics, score_of
from run_finegrid5 import FROZEN, check_frozen   # the very same frozen-file list and check

warnings.filterwarnings("ignore")

DATA = "data/nasa_battery_phys.csv"
OUT = "results"
N_ITER = 150
N_JOBS = 4
FAMILY_NEW = ["EF-GBTSVM", "EF-GBTSVM-W", "EF-GBTSVM-L", "EF-GBTSVM-A", "EF-GBTSVM-L8"]
COND, RATE = "N428", 0.0428
FREEZE = "PREREG_FINEGRID6.sha256"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_freeze():
    recorded = {}
    for line in open(FREEZE, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#"):
            h, name = line.split(None, 1)
            recorded[name.strip()] = h
    for name in ("PREREG_FINEGRID6.md", "run_finegrid6.py"):
        if name not in recorded:
            raise SystemExit(f"{FREEZE} has no entry for {name}")
        if sha(name) != recorded[name]:
            raise SystemExit(f"{name} changed since it was frozen in {FREEZE}; not running")
    print("PREREG_FINEGRID6.md and run_finegrid6.py match", FREEZE, flush=True)


def main():
    args, n_jobs = sys.argv[1:], N_JOBS
    if "--n-jobs" in args:
        i = args.index("--n-jobs")
        n_jobs = int(args[i + 1])
    check_frozen()
    check_freeze()
    X, y, groups = load_dataset(DATA, "degraded", group_col="battery")
    idx_all = np.arange(len(X))
    splits = [(idx_all[groups != g], idx_all[groups == g]) for g in np.unique(groups)]
    print(f"{X.shape[0]} samples, {X.shape[1]} features, class balance {np.bincount(y)}; "
          f"folds={len(splits)}; n_iter={N_ITER}; models={FAMILY_NEW}", flush=True)
    ckdir = os.path.join(OUT, "finegrid6_ckpt")
    os.makedirs(ckdir, exist_ok=True)
    rows = []
    for run, (tr, te) in enumerate(splits):
        seed = run
        Xtr, Xte, yte = X[tr], X[te], y[te]
        ytr_clean, gtr = y[tr], groups[tr]
        ytr = flip_labels(ytr_clean, RATE, np.random.RandomState(1000 + run))
        n_flipped = int((ytr != ytr_clean).sum())
        print(f"  fold {run}: flipped {n_flipped}/{len(tr)} ({100 * n_flipped / len(tr):.2f}%)", flush=True)
        fold_rows = []
        for mname, (est, grid) in build_models(seed, None, "equal").items():
            if mname not in FAMILY_NEW:
                continue
            ck = os.path.join(ckdir, f"{COND}_fold{run}_{mname}.csv")
            if os.path.exists(ck):
                rows += pd.read_csv(ck).to_dict("records")
                print(f"  fold {run} {mname}: loaded {ck}", flush=True)
                continue
            pipe = Pipeline([("scale", StandardScaler()), ("clf", est)])
            pgrid = {f"clf__{k}": v for k, v in grid.items()}
            n_comb = int(np.prod([len(v) for v in grid.values()]))
            cv = GroupKFold(min(5, len(np.unique(gtr))))
            search = RandomizedSearchCV(pipe, pgrid, n_iter=min(N_ITER, n_comb),
                                        scoring="balanced_accuracy", cv=cv, random_state=seed,
                                        n_jobs=n_jobs, refit=False)
            t0 = time.time()
            search.fit(Xtr, ytr, groups=gtr)
            best = search.best_params_
            final = Pipeline([("scale", StandardScaler()), ("clf", est)]).set_params(**best)
            t1 = time.time()
            final.fit(Xtr, ytr)
            train_time = time.time() - t1
            pred = final.predict(Xte)
            sc = score_of(final, Xte)
            m = metrics(yte, pred, sc)
            ptr = final.predict(Xtr)
            m.update(noise_pct=round(RATE * 1000, 2), run=run, model=mname,
                     train_time=train_time, tune_time=t1 - t0,
                     train_acc_noisy=100 * accuracy_score(ytr, ptr),
                     train_acc_clean=100 * accuracy_score(ytr_clean, ptr),
                     params={k.replace("clf__", ""): v for k, v in best.items()})
            rows.append(m)
            pd.DataFrame([m]).to_csv(ck + ".tmp", index=False)
            os.replace(ck + ".tmp", ck)
            print(f"run{run} {mname:13s} ACC={m['ACC']:.2f} BACC={m['BACC']:.2f} F1={m['F1']:.2f} "
                  f"AUC={m['AUC']:.2f} fit={train_time:.2f}s  {m['params']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"finegrid6_{COND}_runs.csv"), index=False)
    print(f"=== finished {COND} ({len(df)} rows) ===", flush=True)


if __name__ == "__main__":
    sys.exit(main())
