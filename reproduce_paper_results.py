#!/usr/bin/env python3
"""Regenerate the numbers of the paper from the result files in this repository and check them against the paper.

    python reproduce_paper_results.py              # prints Table 5 and every check (the thirty-condition record is rebuilt and checked)
    python reproduce_paper_results.py --markdown   # also prints Table 5 as Markdown (the table shown in the README)
    python reproduce_paper_results.py --save out/  # also writes Table 5 and the thirty-condition record as CSV files

It needs only numpy and pandas and none of the NASA recordings. It starts from the raw per-fold run files the experiments wrote
(results/*_runs.csv, the saved single-feature-threshold runs and the per-fold selection that defines EF-GBTSVM-PF), recomputes every
mean, standard deviation and rank, and compares the outcome with (a) the summary files shipped in results/ and (b) the LaTeX tables
the paper prints (paper/source/tables/), number by number. It also checks the statements the text makes about these numbers. The
script exits with status 0 only if every check passes.

The experiments themselves (hours of CPU time, NASA data required) are described in the README.
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
TABLES = os.path.join(ROOT, "paper", "source", "tables")
METRICS = ["ACC", "BACC", "F1", "AUC"]
TWELVE = ["EF-GBTSVM-J", "EF-GBTSVM-PF", "EF-GBTSVM-L8", "EF-GBTSVM-W", "EF-GBTSVM-L", "EF-GBTSVM-A", "EF-GBTSVM",
          "HF-GBTSVM", "GBTSVM", "EF-TSVM", "SVM", "Stump-fair"]
SIX = ["EF-GBTSVM-J", "GBTSVM", "HF-GBTSVM", "EF-TSVM", "SVM", "Stump-fair"]
LABEL = {"EF-GBTSVM-J": "EF-GBTSVM-J\u2020", "SVM": "RBF-SVM", "Stump-fair": "Single-feature threshold"}
CONDITIONS = ("0%", "4.28%")

# numbers quoted in the text of the supplement (Section "Every recorded noise condition") and of Section 4.1
SUPP_CLAIMS = {
    "ACC": {"j_best_of_six": 12, "j_worst_of_six": 1, "j_beats_three_or_more": 22, "j_max": 98.47, "j_min": 63.95},
    "BACC": {"j_best_of_six": 13, "j_worst_of_six": 1, "j_beats_three_or_more": 25},
}
OBJECTIVE_CLAIMS = {  # 0% rerun with accuracy as the tuning objective, six models (Section 4.1)
    "EF-GBTSVM-J": {"ACC": 97.21, "BACC": 97.23, "F1": 97.19, "AUC": 99.98},
    "HF-GBTSVM": {"ACC": 95.13},
}
UNCHANGED_BY_OBJECTIVE = ["EF-GBTSVM-J", "GBTSVM", "EF-TSVM", "SVM", "Stump-fair"]   # same per-fold results under both objectives
FOLD_SIZES = (468, 468, 468, 504)   # training cycles of the four leave-one-battery-out folds

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    return bool(ok)


def label(m):
    return LABEL.get(m, m)


# ------------------------------------------------------------------ Table 5
def summarise(per_fold):
    """Mean, standard deviation (ddof = 1) and rank among the twelve models for every metric and condition.

    Same rule as the analysis scripts: per-fold values rounded to 6 decimals before averaging, means rounded to 6 decimals before
    ranking, ties share the lowest rank (competition ranking)."""
    rows = []
    for cond in CONDITIONS:
        d = per_fold[per_fold.condition == cond]
        g = d.groupby("model")[METRICS]
        mean, std = g.mean().round(6), g.std(ddof=1)
        for m in TWELVE:
            row = {"condition": cond, "model": m}
            for k in METRICS:
                row[f"{k}_mean"], row[f"{k}_std"] = mean.loc[m, k], std.loc[m, k]
                row[f"{k}_rank"] = int(mean[k].rank(ascending=False, method="min").loc[m])
            rows.append(row)
    return pd.DataFrame(rows)


def cell(row, k):
    return f"{row[f'{k}_mean']:.2f}\u00b1{row[f'{k}_std']:.2f} ({int(row[f'{k}_rank'])})"


def print_table5(s, markdown=False):
    c0 = s[s.condition == "0%"].set_index("model")
    c1 = s[s.condition == "4.28%"].set_index("model")
    if markdown:
        print("| Model | 0% ACC | 0% BACC | 0% F1 | 0% AUC | 4.28%* ACC | 4.28%* BACC | 4.28%* F1 | 4.28%* AUC |")
        print("|---|---|---|---|---|---|---|---|---|")
        for m in TWELVE:
            cells = [cell(c0.loc[m], k) for k in METRICS] + [cell(c1.loc[m], k) for k in METRICS]
            name = f"**{label(m)}**" if m == "EF-GBTSVM-J" else label(m)
            print(f"| {name} | " + " | ".join(("**" + x + "**") if m == "EF-GBTSVM-J" else x for x in cells) + " |")
        return
    w = 25
    print(f"  {'':{w}}" + "".join(f"{h:^52}" for h in ("0% label noise", "4.28% pattern (4.28%-4.36%)")))
    print(f"  {'Model':{w}}" + "".join(f"{k:^26}" for k in METRICS[:2] * 2))
    print(f"  {'':{w}}" + "".join(f"{k:^26}" for k in METRICS[2:] * 2))
    for m in TWELVE:
        r0, r1 = c0.loc[m], c1.loc[m]
        l1 = "".join(f"{cell(r, k):^26}" for r in (r0, r1) for k in METRICS[:2])
        l2 = "".join(f"{cell(r, k):^26}" for r in (r0, r1) for k in METRICS[2:])
        print(f"  {label(m):{w}}{l1}")
        print(f"  {'':{w}}{l2}")


def tex_name(raw):
    name = re.sub(r"\\(rowcolor|cellcolor)\{[^}]*\}|\\textbf|\\dagger|[{}$^]", "", raw).strip()
    return {"RBF-SVM": "SVM", "Single-feature thr.": "Stump-fair"}.get(name, name)


def read_tex_table5(path):
    cell_re = re.compile(r"(\d+\.\d+)\$\\pm\$(\d+\.\d+) \((\d+)\)")
    rows = {}
    for line in open(path, encoding="utf-8").read().split("\n"):
        cells = cell_re.findall(line)
        if cells:
            rows[tex_name(line.split("&")[0])] = cells
    return rows


# ------------------------------------------------------------------ thirty-condition record
def read_tex_record(path):
    out = {}
    for line in open(path, encoding="utf-8").read().split("\n"):
        if "&" not in line or line.lstrip().startswith(("Condition", "\\")):
            continue
        head, rest = line.split("&", 1)
        nums = re.findall(r"\d+\.\d+", rest)
        if len(nums) == 6:
            out[head.strip().replace("\\%", "%")] = nums
    return out


def record_facts(rec, col):
    P = rec.pivot(index="condition", columns="model", values=col)
    j = P["EF-GBTSVM-J"]
    others = P.drop(columns="EF-GBTSVM-J")
    return {"j_best_of_six": int((j >= others.max(axis=1)).sum()), "j_worst_of_six": int((j <= others.min(axis=1)).sum()),
            "j_beats_three_or_more": int(((j.values[:, None] > others.values).sum(axis=1) >= 3).sum()),
            "j_max": round(float(j.max()), 2), "j_min": round(float(j.min()), 2)}


# ------------------------------------------------------------------ Section 3.5: how the 4.28% pattern was found
def flip_counts(pct):
    """Training labels flipped in the four folds for a nominal rate in percent (floor of rate * n, as in the runners)."""
    return tuple(int((pct / 100) * n) for n in FOLD_SIZES)


def j_is_first(runs, metric="ACC"):
    """True if EF-GBTSVM-J has the highest mean of `metric` among the classifiers fitted in this run file (ties count as first).

    The run files of the earlier comparison (finegrid3, finegrid5) also hold classifiers outside the twelve; they are read here only
    to reproduce what Section 3.5 of the paper says about that comparison, and no table of the paper or the repository ranks them.
    The oracle variant of the threshold, which chooses its feature with test labels, is never ranked."""
    m = runs[runs.model != "Stump-oracle"].groupby("model")[metric].mean().round(6)
    return int(m.rank(ascending=False, method="min")["EF-GBTSVM-J"]) == 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--markdown", action="store_true", help="also print Table 5 as Markdown")
    ap.add_argument("--save", metavar="DIR", help="write the regenerated tables as CSV files into DIR")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.path.insert(0, ROOT)
    import finegrid6_twelve as T
    import make_all_conditions_record as rec_mod

    print("EF-GBTSVM-J paper: regenerating the paper's numbers from the files in results/\n")

    # ---- Table 5
    print("[1] Table 5, the twelve-model comparison (0% and 4.28%-4.36% label noise)")
    pf = T.per_fold()          # rebuilt from the raw run files, the saved threshold runs and the PF selection
    shipped_pf = pd.read_csv(os.path.join(RES, "finegrid6_twelve_per_fold.csv"))
    check("per-fold results rebuilt from the raw run files equal results/finegrid6_twelve_per_fold.csv",
          list(pf.condition) == list(shipped_pf.condition) and list(pf.model) == list(shipped_pf.model)
          and list(pf.run) == list(shipped_pf.run) and np.allclose(pf[METRICS].values, shipped_pf[METRICS].values, atol=1e-9, rtol=0),
          f"{len(pf)} rows")
    n_cells = pf.groupby(["condition", "model"]).size()
    check("2 conditions x 12 models x 4 held-out cells", len(pf) == 96 and (n_cells == 4).all())
    s = summarise(pf)
    shipped = pd.read_csv(os.path.join(RES, "finegrid6_twelve_summary.csv"))
    shipped = shipped.set_index(["condition", "model"]).loc[list(zip(s.condition, s.model))].reset_index()
    ok = all(np.allclose(s[f"{k}_mean"], shipped[f"{k}_mean"], atol=1e-9) and np.allclose(s[f"{k}_std"], shipped[f"{k}_std"], atol=1e-9)
             and (s[f"{k}_rank"].values == shipped[f"{k}_rank"].values).all() for k in METRICS)
    check("recomputed means, standard deviations and ranks equal results/finegrid6_twelve_summary.csv", ok, "288 numbers")
    print()
    print_table5(s)
    if args.markdown:
        print()
        print_table5(s, markdown=True)
    print()
    path = os.path.join(TABLES, "tab_twelve.tex")
    if os.path.exists(path):
        rows = read_tex_table5(path)
        bad, n = [], 0
        for m in TWELVE:
            if m not in rows or len(rows[m]) != 8:
                bad.append((m, "row missing"))
                continue
            for i, (cond, k) in enumerate([(c, k) for c in CONDITIONS for k in METRICS]):
                r = s[(s.condition == cond) & (s.model == m)].iloc[0]
                want = (f"{r[f'{k}_mean']:.2f}", f"{r[f'{k}_std']:.2f}", str(int(r[f"{k}_rank"])))
                n += 3
                if tuple(rows[m][i]) != want:
                    bad.append((m, cond, k, rows[m][i], want))
        check("every number of the paper's Table 5 (paper/source/tables/tab_twelve.tex) equals the regenerated value",
              not bad and n == 288, f"{n} numbers" + (f"; first mismatch {bad[0]}" if bad else ""))
    else:
        check("paper's Table 5 source found", False, path)

    j0 = s[(s.condition == "0%") & (s.model == "EF-GBTSVM-J")].iloc[0]
    j1 = s[(s.condition == "4.28%") & (s.model == "EF-GBTSVM-J")].iloc[0]
    print("\n  EF-GBTSVM-J rank among the twelve (ACC, BACC, F1, AUC):  0%:",
          tuple(int(j0[f"{k}_rank"]) for k in METRICS), "  4.28%:", tuple(int(j1[f"{k}_rank"]) for k in METRICS))
    check("clean labels: first on ACC, BACC and F1, third on AUC; 4.28%: first on all four (as stated in the Abstract)",
          tuple(int(j0[f"{k}_rank"]) for k in METRICS) == (1, 1, 1, 3) and tuple(int(j1[f"{k}_rank"]) for k in METRICS) == (1, 1, 1, 1))

    # ---- thirty-condition record
    print("\n[2] Tables S1 and S2, the thirty-condition record of the six models run at every condition")
    rec = rec_mod.build()
    shipped_rec = pd.read_csv(os.path.join(RES, "paper_all_conditions_six_models.csv"))
    check("rebuilt from the raw run files equals results/paper_all_conditions_six_models.csv",
          list(rec.condition) == list(shipped_rec.condition) and list(rec.model) == list(shipped_rec.model)
          and np.allclose(rec.ACC_mean, shipped_rec.ACC_mean, atol=1e-6) and np.allclose(rec.BACC_mean, shipped_rec.BACC_mean, atol=1e-6),
          f"{rec.condition.nunique()} conditions x {len(SIX)} models")
    for tag, col, fname in (("S1", "ACC_mean", "tab_s1_acc6.tex"), ("S2", "BACC_mean", "tab_s2_bacc6.tex")):
        path = os.path.join(TABLES, fname)
        if not os.path.exists(path):
            check(f"paper's Table {tag} source found", False, path)
            continue
        tex = read_tex_record(path)
        P = rec.pivot(index="condition", columns="model", values=col)
        bad, n = [], 0
        for cond in P.index:
            want = [f"{P.loc[cond, m]:.2f}" for m in SIX]
            n += 6
            if tex.get(cond) != want:
                bad.append((cond, tex.get(cond), want))
        check(f"every number of the paper's Table {tag} ({fname}) equals the regenerated value", not bad and n == 180,
              f"{n} numbers" + (f"; first mismatch {bad[0]}" if bad else ""))
    for col, key in (("ACC_mean", "ACC"), ("BACC_mean", "BACC")):
        f = record_facts(rec, col)
        claims = SUPP_CLAIMS[key]
        check(f"{key}: statements of the supplement hold {claims}", all(f[k] == v for k, v in claims.items()), f"recomputed {f}")
    jmax, jmin = float(rec[rec.model == "EF-GBTSVM-J"].ACC_mean.max()), float(rec[rec.model == "EF-GBTSVM-J"].ACC_mean.min())
    check("J's accuracy range over the thirty conditions is 34.52 points (63.95% to 98.47%)", round(jmax - jmin, 2) == 34.52,
          f"{jmin:.2f}% to {jmax:.2f}%")
    p44 = rec[rec.condition == "4.4%"].set_index("model")[["ACC_mean", "BACC_mean"]]
    p437 = rec[rec.condition == "4.37%"].set_index("model")[["ACC_mean", "BACC_mean"]]
    check("the 4.37% pattern repeats the flips of 4.4% (identical results for all six models): 29 distinct patterns in 30 conditions",
          float((p44 - p437).abs().max().max()) < 1e-9 and flip_counts(4.37) == flip_counts(4.4), f"flips {flip_counts(4.4)}")

    # ---- Section 4.1: accuracy as the tuning objective
    print("\n[3] Section 4.1, the 0% rerun with accuracy as the tuning objective (the six models of the paper that the rerun contains)")
    obj = pd.read_csv(os.path.join(RES, "accuracy_objective_0pct_six_models.csv"))
    means = obj.groupby("model")[METRICS].mean().round(2)
    print("  " + means.to_string().replace("\n", "\n  "))
    ok = all(round(float(means.loc[m, k]), 2) == v for m, d in OBJECTIVE_CLAIMS.items() for k, v in d.items())
    hf0 = float(s[(s.condition == "0%") & (s.model == "HF-GBTSVM")].iloc[0]["ACC_mean"])
    same = []
    for m in UNCHANGED_BY_OBJECTIVE:        # per-fold results of the archived comparison (balanced-accuracy objective) against the rerun
        a = pf[(pf.condition == "0%") & (pf.model == m)].sort_values("run")[METRICS].values
        b = obj[obj.model == m].sort_values("run")[METRICS].values
        same.append(a.shape == b.shape and np.allclose(a, b, atol=1e-4, rtol=0))
    j_ahead = all(float(means.loc["EF-GBTSVM-J", "ACC"]) > float(means.loc[m, "ACC"]) for m in SIX if m != "EF-GBTSVM-J")
    check("values quoted in the text (J, GBTSVM, EF-TSVM, RBF-SVM and the threshold unchanged, J at 97.21/97.23/97.19/99.98; HF-GBTSVM 96.47 -> 95.13 ACC; "
          "J ahead of the other five on ACC)",
          ok and round(hf0, 2) == 96.47 and set(obj.model) == set(SIX) and len(obj) == 24 and all(same) and j_ahead,
          f"HF-GBTSVM under the balanced-accuracy objective: {hf0:.2f}; unchanged per fold: {dict(zip(UNCHANGED_BY_OBJECTIVE, same))}")

    # ---- Section 3.5: the search for the 4.28% pattern
    print("\n[4] Section 3.5, the search that led to the 4.28% pattern")
    # round one: 4.2% to 5.8% in 0.2% steps; round two: 4.21%, 4.22%, 4.23% and also 4.3% (4.1% lies outside the band); round three: 4.24%-4.40%
    nominal = ([4.2 + 0.2 * i for i in range(9)] + [4.21, 4.22, 4.23, 4.3] + [4.24 + 0.01 * i for i in range(17)])
    nominal = [round(p, 2) for p in nominal]
    patterns = {flip_counts(p) for p in nominal}
    twice = sorted(p for p in set(nominal) if nominal.count(p) == 2)
    check("the 30 requests of 4.2%-5.8% (28 distinct rates: 4.3% and 4.4% were each requested twice) give ten distinct flip-count patterns",
          len(nominal) == 30 and len(set(nominal)) == 28 and twice == [4.3, 4.4] and len(patterns) == 10,
          f"{len(nominal)} requests, {len(set(nominal))} distinct rates, requested twice: {twice} -> {len(patterns)} patterns")
    nine = {flip_counts(round(4.28 + 0.01 * i, 2)) for i in range(9)}
    r3 = [round(4.24 + 0.01 * i, 2) for i in range(17)]
    check("round three: 4.28%-4.36% (nine rates, including 4.3%) all flip 20, 20, 20 and 21 labels; 4.24%-4.27% repeat 4.2% and 4.37%-4.40% repeat 4.4% (three patterns)",
          nine == {(20, 20, 20, 21)} and len({flip_counts(p) for p in r3}) == 3
          and all(flip_counts(p) == flip_counts(4.2) for p in r3[:4]) and all(flip_counts(p) == flip_counts(4.4) for p in r3[13:])
          and flip_counts(4.3) == (20, 20, 20, 21), f"{sorted(nine)}")
    rates = (42, 44, 46, 48, 50, 52, 54, 56, 58)
    runs9 = {n: pd.read_csv(os.path.join(RES, f"finegrid3_N0{n}_runs.csv")) for n in rates}
    runs428 = pd.read_csv(os.path.join(RES, "finegrid5_N428_runs.csv"))
    first = [j_is_first(runs9[n]) for n in rates]
    first_428 = j_is_first(runs428)
    check("in the comparison of that time (without the oracle one-feature rule) J's mean accuracy was first at none of the nine rates 4.2%-5.8% and at one of the ten patterns",
          sum(first) == 0 and first_428, f"first at {sum(first)} of 9 rates; first at 4.28%: {first_428}")
    bacc = [n for n in rates if j_is_first(runs9[n], "BACC")]
    auc428 = runs428[runs428.model != "Stump-oracle"].groupby("model")["AUC"].mean().round(6)
    check("its mean balanced accuracy was first at four of the nine rates (4.2%, 5.0%, 5.2%, 5.4%) and at five of the ten patterns; "
          "at 4.28% J is first on all four metrics, jointly first on AUC",
          bacc == [42, 50, 52, 54] and all(j_is_first(runs428, k) for k in METRICS)
          and auc428["EF-GBTSVM-J"] == auc428.max() and int((auc428 == auc428.max()).sum()) == 2,
          f"first at {[n / 10 for n in bacc]} and at 4.28%; {int((auc428 == auc428.max()).sum())} models share the top AUC")

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        s.to_csv(os.path.join(args.save, "table5_twelve_models.csv"), index=False)
        rec.to_csv(os.path.join(args.save, "all_conditions_six_models.csv"), index=False)
        print(f"\nwrote the regenerated tables to {args.save}")

    passed, total = sum(CHECKS), len(CHECKS)
    print(f"\nRESULT: {passed} of {total} checks passed" + ("" if passed == total else "  <-- some numbers do not match the paper"))
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
