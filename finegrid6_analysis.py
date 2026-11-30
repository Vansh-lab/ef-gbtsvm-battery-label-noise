"""Helpers of the twelve-model comparison of the paper (Table 5): the per-fold rounding, the reconstruction of EF-GBTSVM-PF and the
mean / standard deviation / rank summary. Data only; no test, no claim (post hoc, exploratory).

    python finegrid6_twelve.py        # the analysis: per-fold values, means, standard deviations and ranks of the twelve models

This module only holds the helpers finegrid6_twelve.py uses; running it directly runs that analysis.

Inputs
  results/phys_phase_b_noise0_runs.csv     the clean-label run (rows of the paper's models are read)
  results/phys_stump_fair_runs.csv         the single-feature threshold at 0% (save_stump_runs.py)
  results/finegrid5_N428_runs.csv          EF-GBTSVM-J, GBTSVM, HF-GBTSVM, EF-TSVM, RBF-SVM and the threshold at the 4.28% pattern
  results/finegrid6_N428_runs.csv          EF-GBTSVM, -W, -L, -A, -L8 at the 4.28% pattern (run_finegrid6.py)
  results/phase_a/phys2_selection.csv      per-fold selection that defines EF-GBTSVM-PF (L8, J, L8, L8)
Outputs (finegrid6_twelve.py)
  results/finegrid6_twelve_per_fold.csv    per-fold values of the twelve models, both conditions
  results/finegrid6_twelve_summary.csv     mean, std (ddof = 1) and twelve-model rank of ACC/BACC/F1/AUC, both conditions

Rank rule (PREREG_FINEGRID6.md section 4 and its addendum): descending means, ties share the lowest rank (competition ranking).
Per-fold values are rounded to 6 decimals before averaging and the means are rounded to 6 decimals before ranking, because the
metrics are count fractions whose last float bits differ between a CSV and a live computation; without it genuine ties go undetected.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
METRICS = ["ACC", "BACC", "F1", "AUC"]
FAMILY9 = ["EF-GBTSVM-J", "EF-GBTSVM-PF", "EF-GBTSVM-L8", "EF-GBTSVM-W", "EF-GBTSVM-L", "EF-GBTSVM-A",
           "EF-GBTSVM", "HF-GBTSVM", "GBTSVM"]
PRIMARY = "EF-GBTSVM-PF"
SEL = os.path.join(RES, "phase_a", "phys2_selection.csv")


def add_pf(df):
    """Append the rows of EF-GBTSVM-PF: on each held-out cell the row of the variant that cell's own inner CV selected."""
    sel = pd.read_csv(SEL)
    rows = [df[(df["run"] == int(r.fold)) & (df["model"] == r.selected)] for r in sel.itertuples()]
    pick = pd.concat(rows)
    assert len(pick) == 4 and sorted(pick["run"]) == [0, 1, 2, 3], pick[["run", "model"]]
    return pd.concat([df, pick.assign(model=PRIMARY)], ignore_index=True)


def zero():
    """Per-fold values of the clean-label run (6 decimals), the single-feature threshold and EF-GBTSVM-PF included."""
    d = pd.read_csv(os.path.join(RES, "phys_phase_b_noise0_runs.csv"))[["run", "model"] + METRICS]
    s = pd.read_csv(os.path.join(RES, "phys_stump_fair_runs.csv"))
    fair = s[s["noise_pct"] == 0][["run", "model"] + METRICS]
    d = pd.concat([d, fair], ignore_index=True)
    d[METRICS] = d[METRICS].round(6)
    return add_pf(d)


def summarise(d, models, label):
    d = d[d["model"].isin(models)]
    g = d.groupby("model")[METRICS]
    mean = g.mean().round(6)
    std = g.std(ddof=1)
    out = pd.DataFrame(index=models)
    for m in METRICS:
        out[f"{m}_mean"] = mean.loc[models, m]
        out[f"{m}_std"] = std.loc[models, m]
        out[f"{m}_rank"] = mean.loc[models, m].rank(ascending=False, method="min").astype(int)
    out.insert(0, "condition", label)
    out.index.name = "model"
    return out.reset_index()


if __name__ == "__main__":
    from finegrid6_twelve import main
    main()
