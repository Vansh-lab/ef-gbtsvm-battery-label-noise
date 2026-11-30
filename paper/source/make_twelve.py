"""The twelve-model table (nine granular-ball models + EF-TSVM, RBF-SVM and the single-feature threshold).

Reads results/finegrid6_twelve_summary.csv (finegrid6_twelve.py) and writes tables/tab_twelve.tex.
Ranks are the twelve-model ranks already in the CSV; every printed number comes from that file.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
BS = chr(92)
TWELVE = ["EF-GBTSVM-J", "EF-GBTSVM-PF", "EF-GBTSVM-L8", "EF-GBTSVM-W", "EF-GBTSVM-L", "EF-GBTSVM-A",
          "EF-GBTSVM", "HF-GBTSVM", "GBTSVM", "EF-TSVM", "SVM", "Stump-fair"]
LABEL = {"EF-GBTSVM-J": "EF-GBTSVM-J$^{" + BS + "dagger}$", "EF-GBTSVM-PF": "EF-GBTSVM-PF",
         "EF-GBTSVM-L8": "EF-GBTSVM-L8", "EF-GBTSVM-W": "EF-GBTSVM-W", "EF-GBTSVM-L": "EF-GBTSVM-L",
         "EF-GBTSVM-A": "EF-GBTSVM-A", "EF-GBTSVM": "EF-GBTSVM", "HF-GBTSVM": "HF-GBTSVM", "GBTSVM": "GBTSVM",
         "EF-TSVM": "EF-TSVM", "SVM": "RBF-SVM", "Stump-fair": "Single-feature thr."}
METRICS = ["ACC", "BACC", "F1", "AUC"]


def cell(r, m, bold):
    s = "%.2f$%spm$%.2f (%d)" % (r[f"{m}_mean"], BS, r[f"{m}_std"], int(r[f"{m}_rank"]))
    return (BS + "cellcolor{proposedrow}" + BS + "textbf{" + s + "}") if bold else s


def table(fam):
    c0 = fam[fam.condition == "0%"].set_index("model")
    c1 = fam[fam.condition == "4.28%"].set_index("model")
    lines = [BS + "begin{tabular}{l*{8}{c}}", BS + "toprule",
             "&" + BS + "multicolumn{4}{c}{0" + BS + "%}&" + BS + "multicolumn{4}{c}{4.28" + BS + "%--4.36" + BS + "%*}" + BS + BS,
             BS + "cmidrule(lr){2-5}" + BS + "cmidrule(lr){6-9}",
             "Model & " + " & ".join(METRICS * 2) + BS + BS, BS + "midrule"]
    for m in TWELVE:
        bold = m == "EF-GBTSVM-J"
        vals = [cell(c0.loc[m], x, bold) for x in METRICS] + [cell(c1.loc[m], x, bold) for x in METRICS]
        head = (BS + "rowcolor{proposedrow}" + BS + "textbf{" + LABEL[m] + "}") if bold else LABEL[m]
        lines.append(head + " & " + " & ".join(vals) + BS + BS)
    lines += [BS + "bottomrule", BS + "end{tabular}"]
    open(os.path.join(HERE, "tables", "tab_twelve.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(lines))


if __name__ == "__main__":
    fam = pd.read_csv(os.path.join(RES, "finegrid6_twelve_summary.csv"))
    assert set(fam.condition) == {"0%", "4.28%"} and set(fam.model) == set(TWELVE)
    table(fam)
    print("wrote tab_twelve.tex")
