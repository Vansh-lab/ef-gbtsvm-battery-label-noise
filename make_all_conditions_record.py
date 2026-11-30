"""Build the thirty-condition record of the supplement (Tables S1 and S2, Figs. S1 and S2) from the recorded per-fold runs.

    python make_all_conditions_record.py          # writes results/paper_all_conditions_six_models.csv

Six of the paper's twelve models were run at every one of the thirty label-noise conditions: EF-GBTSVM-J, GBTSVM, HF-GBTSVM,
EF-TSVM, RBF-SVM (stored as 'SVM') and the single-feature threshold ('Stump-fair'). For each condition the mean test accuracy
(ACC_mean) and the mean balanced accuracy (BACC_mean) over the four held-out cells are computed from the per-fold run files that the
runners wrote (only the rows of these six models are read):

    0, 10, 20 %              results/phys_phase_b_noise{0,10,20}_runs.csv        (run_experiments.py)
                             results/phys_stump_fair_runs.csv                    (save_stump_runs.py; the threshold model)
    2, 4, 6, 8 %             results/finegrid_N0{2,4,6,8}_runs.csv               (run_finegrid.py)
    4.2 .. 5.8 %             results/finegrid3_N0{42,44,...,58}_runs.csv         (run_finegrid3.py)
    4.28 % and 4.37 %        results/finegrid5_N428_runs.csv, finegrid5_N437_runs.csv   (run_finegrid5.py)
    6.2 .. 7.8 %             results/finegrid2_N0{62,64,...,78}_runs.csv         (run_finegrid2.py)
    30 %, 40 %, boundary     results/dlite_{N30,N40,BND}_runs.csv                (run_dlite.py)

Nothing is filtered: every recorded condition is listed, including those where EF-GBTSVM-J does poorly.

Rounding. The means of the conditions that were first written to two-decimal summary tables (0-10 %, 20 %, 6.2-7.8 %, the stress
conditions) are computed the way those tables were: per-fold values rounded to six decimals, averaged over the four cells, then
rounded to two decimals. The means of the 4.2-5.8 % conditions and of the 4.28 % and 4.37 % patterns are kept unrounded.

Duplicate pattern. The 4.37 % pattern repeats the flips of 4.4 % exactly, so both conditions carry identical numbers; the thirty
conditions hold 29 distinct flip patterns.

If results/nasa_0_accobjective/runs_all_fitted_models.csv exists (written by run_nasa_0_acc_rank.py; that output folder is not shipped
because the rerun also fitted classifiers that the paper does not use), the per-fold rows of the six models of the paper that the
rerun contains (EF-GBTSVM-J, GBTSVM, HF-GBTSVM, EF-TSVM, RBF-SVM and the single-feature threshold; 0 % noise, every model tuned by
accuracy; Section 4.1 of the paper) are written to results/accuracy_objective_0pct_six_models.csv, the file the paper's checks read.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "paper_all_conditions_six_models.csv")
SIX = ["EF-GBTSVM-J", "GBTSVM", "HF-GBTSVM", "EF-TSVM", "SVM", "Stump-fair"]
METRICS = ["ACC", "BACC", "F1", "AUC"]


def runs_of_six(name):
    """Per-fold rows of the six models from one run file of results/ (other rows of the file are not read further)."""
    d = pd.read_csv(os.path.join(RES, name))
    d = d[d.model.isin(SIX)]
    if sorted(d.groupby("model").size().to_dict().items()) != sorted((m, 4) for m in SIX):
        raise SystemExit(f"{name}: expected four held-out cells for each of the six models")
    return d


def means(d, rounded):
    """ACC and BACC means per model. rounded=True reproduces the earlier two-decimal summary tables."""
    out = {}
    for col in ("ACC", "BACC"):
        if rounded:
            out[col] = {m: round(float(d[d.model.eq(m)][col].round(6).mean()), 2) for m in SIX}
        else:
            out[col] = {m: float(d[d.model.eq(m)][col].mean()) for m in SIX}
    return out["ACC"], out["BACC"]


def build():
    """Return the thirty-condition record as a DataFrame (condition, group, model, ACC_mean, BACC_mean)."""
    rows = []            # (label, group, {model: ACC_mean}, {model: BACC_mean})
    stump = pd.read_csv(os.path.join(RES, "phys_stump_fair_runs.csv"))

    def phase_b(level):
        d = runs_of_six_without_stump(f"phys_phase_b_noise{level}_runs.csv")
        return pd.concat([d, stump[stump.noise_pct == level][["run", "model"] + METRICS]], ignore_index=True)

    def runs_of_six_without_stump(name):
        d = pd.read_csv(os.path.join(RES, name))
        d = d[d.model.isin([m for m in SIX if m != "Stump-fair"])]
        return d[["run", "model"] + METRICS]

    # --- sweep: 0, 2, 4, 6, 8, 10 and 20 % (two-decimal means)
    sweep = {0: phase_b(0), 10: phase_b(10), 20: phase_b(20)}
    for n in (2, 4, 6, 8):
        sweep[n] = runs_of_six(f"finegrid_N0{n}_runs.csv")
    for level in (0, 2, 4, 6, 8, 10, 20):
        rows.append((f"{level}%", "sweep", *means(sweep[level], rounded=True)))

    # --- exploratory 4.2-5.8 %: unrounded means over the four held-out cells (the file name carries tenths of a percent)
    for n in (42, 44, 46, 48, 50, 52, 54, 56, 58):
        rows.append((f"{n / 10:.1f}%", "4.2--5.8", *means(runs_of_six(f"finegrid3_N0{n}_runs.csv"), rounded=False)))

    # --- the two patterns kept from the 4.24-4.40 % request
    for fname, label in [("finegrid5_N428_runs.csv", "4.28%*"), ("finegrid5_N437_runs.csv", "4.37%")]:
        rows.append((label, "4.28/4.37", *means(runs_of_six(fname), rounded=False)))

    # --- exploratory 6.2-7.8 % (two-decimal means)
    for n in (62, 64, 66, 68, 70, 72, 74, 76, 78):
        rows.append((f"{n / 10:.1f}%", "6.2--7.8", *means(runs_of_six(f"finegrid2_N0{n}_runs.csv"), rounded=True)))

    # --- stress conditions (two-decimal means)
    for key, name in [("N30", "30% stress"), ("N40", "40% stress"), ("BND", "boundary stress")]:
        rows.append((name, "stress", *means(runs_of_six(f"dlite_{key}_runs.csv"), rounded=True)))

    recs = [{"condition": label, "group": group, "model": m, "ACC_mean": acc[m], "BACC_mean": bacc[m]}
            for label, group, acc, bacc in rows for m in SIX]
    return pd.DataFrame(recs)


def accuracy_objective_subset():
    src = os.path.join(RES, "nasa_0_accobjective", "runs_all_fitted_models.csv")
    if not os.path.exists(src):
        return None
    d = pd.read_csv(src)
    d = d[d.model.isin(SIX)][["model", "run", "ACC", "BACC", "F1", "AUC"]]
    d = d.sort_values(["model", "run"]).reset_index(drop=True)
    out = os.path.join(RES, "accuracy_objective_0pct_six_models.csv")
    d.to_csv(out, index=False, float_format="%.6f")
    return out


if __name__ == "__main__":
    df = build()
    df.to_csv(OUT, index=False, float_format="%.6f")
    print(f"{df.condition.nunique()} conditions x {len(SIX)} models -> {os.path.relpath(OUT, HERE)}")
    sub = accuracy_objective_subset()
    if sub:
        print(f"accuracy-objective rerun (six models) -> {os.path.relpath(sub, HERE)}")
