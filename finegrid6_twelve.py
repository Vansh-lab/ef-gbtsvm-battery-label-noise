"""Twelve-model comparison of the paper: the nine granular-ball models plus EF-TSVM, RBF-SVM and the single-feature threshold,
ranked among the twelve, at 0% and at the 4.28% pattern (Table 5 of the paper).

    python finegrid6_twelve.py

Reuses finegrid6_analysis.zero() / summarise(), so the rounding and ranking rule is the one of PREREG_FINEGRID6 section 4 and its
addendum: per-fold values rounded to 6 decimals before averaging, means rounded to 6 decimals before competition ranking (ties
share the lowest rank), standard deviation with ddof = 1.

0%     the nine granular-ball models, EF-TSVM and RBF-SVM come from the clean-label run (results/phys_phase_b_noise0_runs.csv), the
       single-feature threshold from results/phys_stump_fair_runs.csv; EF-GBTSVM-PF is reconstructed per fold from
       results/phase_a/phys2_selection.csv.
4.28%  J, GBTSVM, HF-GBTSVM, EF-TSVM, RBF-SVM and the single-feature threshold from results/finegrid5_N428_runs.csv;
       EF-GBTSVM, -W, -L, -A and -L8 from results/finegrid6_N428_runs.csv (run_finegrid6.py); EF-GBTSVM-PF reconstructed per fold.

No NASA recordings are needed: the threshold's per-fold runs are saved in results/ by save_stump_runs.py.
Outputs results/finegrid6_twelve_summary.csv and results/finegrid6_twelve_per_fold.csv.
"""
import os

import pandas as pd

import finegrid6_analysis as F

TWELVE = F.FAMILY9 + ["EF-TSVM", "SVM", "Stump-fair"]
METRICS = F.METRICS
RES = F.RES


def n428_twelve():
    a = pd.read_csv(os.path.join(RES, "finegrid5_N428_runs.csv"))
    a = a[a["model"].isin(["EF-GBTSVM-J", "GBTSVM", "HF-GBTSVM", "EF-TSVM", "SVM", "Stump-fair"])][["run", "model"] + METRICS]
    b = pd.read_csv(os.path.join(RES, "finegrid6_N428_runs.csv"))[["run", "model"] + METRICS]
    d = pd.concat([a, b], ignore_index=True)
    d[METRICS] = d[METRICS].round(6)
    d = F.add_pf(d)                                  # PF is a family model; defined per fold
    cnt = d.groupby("model").size()
    assert (cnt == 4).all() and set(TWELVE) <= set(cnt.index), cnt.to_dict()
    return d


def conditions():
    """Per-fold values (6 decimals) of the twelve models at both conditions: {'0%': frame, '4.28%': frame}."""
    return {"0%": F.zero(), "4.28%": n428_twelve()}


def per_fold(conds=None):
    """The per-fold table of Table 5: columns condition, model, run, ACC, BACC, F1, AUC (96 rows)."""
    conds = conds or conditions()
    frames = [conds[c][conds[c]["model"].isin(TWELVE)].assign(condition=c) for c in ("0%", "4.28%")]
    return pd.concat(frames, ignore_index=True)[["condition", "model", "run"] + METRICS].sort_values(
        ["condition", "model", "run"]).reset_index(drop=True)


def main():
    conds = conditions()
    fam = [F.summarise(conds["0%"], TWELVE, "0%"), F.summarise(conds["4.28%"], TWELVE, "4.28%")]
    pd.concat(fam, ignore_index=True).to_csv(os.path.join(RES, "finegrid6_twelve_summary.csv"), index=False)
    per_fold(conds).to_csv(os.path.join(RES, "finegrid6_twelve_per_fold.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(pd.concat(fam, ignore_index=True).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
