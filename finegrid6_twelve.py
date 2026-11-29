"""Twelve-model comparison: the nine granular-ball family models plus three further classifiers
(EF-TSVM, RBF-SVM, single-feature threshold), ranked among the twelve.

Reuses finegrid6_analysis.zero()/n428()/summarise() so the rounding and ranking rule is identical to the
nine-model table (PREREG_FINEGRID6 section 4 + addendum): per-fold values rounded to 6 decimals before averaging,
means rounded to 6 decimals before competition ranking (ties share the lowest rank), std ddof=1. The nine family
numbers therefore come out byte-identical to results/finegrid6_family9_summary.csv; the three added models get
full-precision means from the same per-fold sources.

0%     all twelve come from the archived Phase-B run (phys_phase_b_noise0_runs.csv + stump_runs(0.0,'fair')).
4.28%  J, GBTSVM, HF-GBTSVM, EF-TSVM, SVM, Stump-fair from finegrid5_N428_runs.csv; EF-GBTSVM/-W/-L/-A/-L8 from
       finegrid6_N428_runs.csv; EF-GBTSVM-PF reconstructed per fold (L8, J, L8, L8).

Outputs results/finegrid6_twelve_summary.csv and results/finegrid6_twelve_per_fold.csv.
"""
import pandas as pd

import finegrid6_analysis as F

TWELVE = F.FAMILY9 + ["EF-TSVM", "SVM", "Stump-fair"]
METRICS = F.METRICS


def n428_twelve():
    a = pd.read_csv("results/finegrid5_N428_runs.csv")
    a = a[a["model"].isin(["EF-GBTSVM-J", "GBTSVM", "HF-GBTSVM", "EF-TSVM", "SVM", "Stump-fair"])][["run", "model"] + METRICS]
    b = pd.read_csv("results/finegrid6_N428_runs.csv")[["run", "model"] + METRICS]
    d = pd.concat([a, b], ignore_index=True)
    d[METRICS] = d[METRICS].round(6)
    d = F.add_pf(d)                                  # PF is a family model; defined per fold
    cnt = d.groupby("model").size()
    assert (cnt == 4).all() and set(TWELVE) <= set(cnt.index), cnt.to_dict()
    return d


def main():
    z = F.zero()                                     # all 17 models at 0%, per fold, rounded to 6 dp
    n = n428_twelve()
    fam = [F.summarise(z, TWELVE, "0%"), F.summarise(n, TWELVE, "4.28%")]
    per_fold = [z[z["model"].isin(TWELVE)].assign(condition="0%"),
                n[n["model"].isin(TWELVE)].assign(condition="4.28%")]
    pd.concat(fam, ignore_index=True).to_csv("results/finegrid6_twelve_summary.csv", index=False)
    pd.concat(per_fold, ignore_index=True)[["condition", "model", "run"] + METRICS].sort_values(
        ["condition", "model", "run"]).to_csv("results/finegrid6_twelve_per_fold.csv", index=False)

    # prove the nine family rows are unchanged from the nine-model table
    nine = pd.read_csv("results/finegrid6_family9_summary.csv").set_index(["condition", "model"])
    twelve = pd.concat(fam, ignore_index=True).set_index(["condition", "model"])
    diff = []
    for key in nine.index:
        for m in METRICS:
            a, b = nine.loc[key, f"{m}_mean"], twelve.loc[key, f"{m}_mean"]
            if abs(a - b) > 1e-9:
                diff.append((key, m, a, b))
    print("family means identical to the nine-model table:", "yes" if not diff else diff)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = pd.concat(fam, ignore_index=True)
    print(show.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
