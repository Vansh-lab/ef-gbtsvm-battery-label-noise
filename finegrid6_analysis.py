"""Within-family analysis of PREREG_FINEGRID6.md (post hoc, exploratory). Data only; no test, no claim.

    python finegrid6_analysis.py [--zero-only]

Inputs
  results/phys_phase_b_noise0_runs.csv     Phase B at 0% (15 models x 4 folds)
  phys_stump.stump_runs(0.0, "fair")       Stump-fair at 0%, as in phase_b_analysis.py
  results/finegrid5_N428_runs.csv          J, GBTSVM, HF-GBTSVM and the baselines at the 4.28% pattern
  results/finegrid6_N428_runs.csv          EF-GBTSVM, -W, -L, -A, -L8 at the 4.28% pattern (run_finegrid6.py)
  results/phase_a/phys2_selection.csv      per-fold selection that defines EF-GBTSVM-PF (L8, J, L8, L8)
Outputs
  results/finegrid6_family9_per_fold.csv   per fold values of the nine models, both conditions
  results/finegrid6_family9_summary.csv    mean, std (ddof = 1) and nine-model rank of ACC/BACC/F1/AUC, both conditions
  results/finegrid6_seventeen_0pct.csv     the seventeen-model comparison at 0% with seventeen-model ranks

Rank rule (PREREG_FINEGRID6.md section 4 and its addendum): descending means, ties share the lowest rank. Per fold
values are rounded to 6 decimals before averaging and the means are rounded to 6 decimals before ranking, because the
metrics are count fractions whose last float bits differ between a CSV and a live computation (the same rounding as
phase_b_analysis.py); without it genuine ties go undetected.
"""
import sys

import numpy as np
import pandas as pd

METRICS = ["ACC", "BACC", "F1", "AUC"]
FAMILY9 = ["EF-GBTSVM-J", "EF-GBTSVM-PF", "EF-GBTSVM-L8", "EF-GBTSVM-W", "EF-GBTSVM-L", "EF-GBTSVM-A",
           "EF-GBTSVM", "HF-GBTSVM", "GBTSVM"]
PRIMARY = "EF-GBTSVM-PF"
SEL = "results/phase_a/phys2_selection.csv"


def add_pf(df):
    sel = pd.read_csv(SEL)
    rows = [df[(df["run"] == int(r.fold)) & (df["model"] == r.selected)] for r in sel.itertuples()]
    pick = pd.concat(rows)
    assert len(pick) == 4 and sorted(pick["run"]) == [0, 1, 2, 3], pick[["run", "model"]]
    return pd.concat([df, pick.assign(model=PRIMARY)], ignore_index=True)


def zero():
    from phys_stump import stump_runs
    d = pd.read_csv("results/phys_phase_b_noise0_runs.csv")[["run", "model"] + METRICS]
    fair = stump_runs(0.0, "fair")[["run", "model"] + METRICS]
    d = pd.concat([d, fair], ignore_index=True)
    d[METRICS] = d[METRICS].round(6)
    return add_pf(d)


def n428():
    a = pd.read_csv("results/finegrid5_N428_runs.csv")
    a = a[a["model"].isin(["EF-GBTSVM-J", "GBTSVM", "HF-GBTSVM"])][["run", "model"] + METRICS]
    b = pd.read_csv("results/finegrid6_N428_runs.csv")[["run", "model"] + METRICS]
    d = pd.concat([a, b], ignore_index=True)
    d[METRICS] = d[METRICS].round(6)
    d = add_pf(d)
    cnt = d.groupby("model").size()
    assert (cnt == 4).all() and set(FAMILY9) <= set(cnt.index), cnt.to_dict()
    return d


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


def main():
    zero_only = "--zero-only" in sys.argv
    z = zero()
    fam = [summarise(z, FAMILY9, "0%")]
    per_fold = [z[z["model"].isin(FAMILY9)].assign(condition="0%")]
    all17 = sorted(z["model"].unique())
    assert len(all17) == 17, all17
    s17 = summarise(z, all17, "0%")
    s17.to_csv("results/finegrid6_seventeen_0pct.csv", index=False)
    old = pd.read_csv("results/phase_b_summary_table.csv")
    old = old[old.noise_pct == 0].set_index("model")
    bad = [(r.model, "ACC", int(r.ACC_rank), int(old.loc[r.model, "rank_ACC_all17"])) for r in s17.itertuples()
           if int(r.ACC_rank) != int(old.loc[r.model, "rank_ACC_all17"])]
    bad += [(r.model, "BACC", int(r.BACC_rank), int(old.loc[r.model, "rank_BACC_all17"])) for r in s17.itertuples()
            if int(r.BACC_rank) != int(old.loc[r.model, "rank_BACC_all17"])]
    print("seventeen-model 0% table written;", len(s17), "rows; rank differences against phase_b_summary_table.csv "
          "(model, metric, here, there):", bad or "none")
    if not zero_only:
        n = n428()
        fam.append(summarise(n, FAMILY9, "4.28%"))
        per_fold.append(n[n["model"].isin(FAMILY9)].assign(condition="4.28%"))
    pd.concat(fam, ignore_index=True).to_csv("results/finegrid6_family9_summary.csv", index=False)
    pd.concat(per_fold, ignore_index=True)[["condition", "model", "run"] + METRICS].sort_values(
        ["condition", "model", "run"]).to_csv("results/finegrid6_family9_per_fold.csv", index=False)
    show = pd.concat(fam, ignore_index=True)
    pd.set_option("display.width", 250)
    print(show.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
