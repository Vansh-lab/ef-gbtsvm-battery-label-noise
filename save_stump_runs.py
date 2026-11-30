"""Save the per-fold runs of the single-feature threshold ('Stump-fair') at 0%, 10% and 20% label noise.

    python save_stump_runs.py [--data data/nasa_battery_phys.csv] [--out results/phys_stump_fair_runs.csv]

run_experiments.py does not fit the single-feature threshold; phys_stump.stump_runs does, on the same leave-one-battery-out folds
and with the same training-label flips (seed 1000 + fold). Its per-fold results are needed by finegrid6_twelve.py (Table 5, 0%)
and by make_all_conditions_record.py (0%, 10% and 20% of the supplement). Saving them once lets both run without the NASA feature
file. The threshold is chosen per fold by battery-grouped inner CV on the (noisy) training cells only, as for every other model.

Output columns: noise_pct, run (0-3 = held-out cell B0005, B0006, B0007, B0018), model, ACC, BACC, F1, AUC (percent),
train_acc_noisy and train_acc_clean (accuracy on the training cells against the flipped and against the true labels), feature.

Needs the NASA feature file (see the README); about a minute of CPU time.
"""
import argparse
import os

import pandas as pd

from phys_stump import stump_runs

NOISES = (0.0, 0.1, 0.2)
COLUMNS = ["noise_pct", "run", "model", "ACC", "BACC", "F1", "AUC", "train_acc_noisy", "train_acc_clean", "feature"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/nasa_battery_phys.csv")
    ap.add_argument("--out", default=os.path.join("results", "phys_stump_fair_runs.csv"))
    args = ap.parse_args()
    frames = []
    for noise in NOISES:
        d = stump_runs(noise, "fair", path=args.data)
        d["noise_pct"] = int(round(noise * 100))
        frames.append(d[COLUMNS])
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows to {args.out}")
    print(df.groupby("noise_pct")[["ACC", "BACC", "F1", "AUC"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
