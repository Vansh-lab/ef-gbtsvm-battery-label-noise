"""Supplement: the thirty-condition record for the six of the twelve models that have data at every condition
(EF-GBTSVM-J, GBTSVM, HF-GBTSVM, EF-TSVM, RBF-SVM, single-feature threshold), from results/paper_all_conditions_six_models.csv
(written by make_all_conditions_record.py from the recorded raw results).

Writes figures/fig_supp_allcond.pdf, figures/fig_supp_stress.pdf, tables/tab_s1_acc6.tex, tables/tab_s2_bacc6.tex and
tables/supp_facts.json (every number quoted in the supplement text is taken from this file by verify_paper.py).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
SIX = ["EF-GBTSVM-J", "GBTSVM", "HF-GBTSVM", "EF-TSVM", "SVM", "Stump-fair"]
LAB = {"EF-GBTSVM-J": "EF-GBTSVM-J†", "GBTSVM": "GBTSVM", "HF-GBTSVM": "HF-GBTSVM",
       "EF-TSVM": "EF-TSVM", "SVM": "RBF-SVM", "Stump-fair": "Single-feature thr."}
HEAD = {"EF-GBTSVM-J": "J$^{\\dagger}$", "GBTSVM": "GBTSVM", "HF-GBTSVM": "HF-GBTSVM",
        "EF-TSVM": "EF-TSVM", "SVM": "RBF-SVM", "Stump-fair": "Single-feat."}
COL = {"EF-GBTSVM-J": "#b2182b", "GBTSVM": "#636363", "HF-GBTSVM": "#6baed6",
       "EF-TSVM": "#c51b7d", "SVM": "#018571", "Stump-fair": "#bdbdbd"}
BS = chr(92)
A = pd.read_csv(os.path.join(HERE, "..", "..", "results", "paper_all_conditions_six_models.csv"))
A = A[A.model.isin(SIX)]
CONDS = list(dict.fromkeys(A.condition))
assert len(CONDS) == 30, len(CONDS)
GROUP = A.drop_duplicates("condition").set_index("condition").group
FS = 7.5
TWI, CWI = 522.0 / 72.0, 252.0 / 72.0
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "axes.linewidth": .6, "font.size": FS, "xtick.major.width": .6, "ytick.major.width": .6,
                     "savefig.bbox": None, "savefig.pad_inches": 0.0})


def val(c, m, col):
    return float(A[(A.condition == c) & (A.model == m)][col].iloc[0])


# ---- Fig. S1: accuracy at all thirty conditions
fig, ax = plt.subplots(figsize=(TWI, 3.15))
x = np.arange(30)
for m in SIX:
    v = [val(c, m, "ACC_mean") for c in CONDS]
    j = m == "EF-GBTSVM-J"
    ax.plot(x, v, "-o", color=COL[m], lw=1.7 if j else .9, ms=3.0 if j else 2.0, zorder=5 if j else 2, label=LAB[m])
ax.set_xticks(x)
ax.set_xticklabels(CONDS, rotation=90, fontsize=FS)
ax.set_ylabel("mean test accuracy (%)")
ax.set_xlabel("recorded label-noise condition")
ax.set_ylim(48, 102)
ax.grid(axis="y", lw=.3, color="#ddd")
ax.set_axisbelow(True)
for c in ["0%", "4.28%*"]:
    ax.axvline(CONDS.index(c), color="#999", lw=.6, ls=":", zorder=1)
ax.legend(fontsize=FS, ncol=3, loc="lower left", frameon=True, framealpha=.92, edgecolor="#ccc", handlelength=1.6,
          columnspacing=.9, labelspacing=.25, borderpad=.35)
fig.tight_layout(pad=.25)
fig.savefig("figures/fig_supp_allcond.pdf")
plt.close(fig)

# ---- Fig. S2: stress conditions
stress = ["30% stress", "40% stress", "boundary stress"]
fig, ax = plt.subplots(figsize=(CWI, 2.55))
y = np.arange(len(SIX))
w = .26
for k, (c, L) in enumerate(zip(stress, ["30%", "40%", "boundary"])):
    ax.barh(y + (k - 1) * w, [val(c, m, "ACC_mean") for m in SIX], height=w, label=L,
            color=["#b2182b", "#2166ac", "#67a9cf"][k], edgecolor="white", linewidth=.3)
ax.set_yticks(y)
ax.set_yticklabels([LAB[m] for m in SIX])
ax.invert_yaxis()
ax.set_xlabel("mean test accuracy (%)")
ax.set_xlim(45, 100)
ax.grid(axis="x", lw=.3, color="#ddd")
ax.set_axisbelow(True)
ax.legend(fontsize=FS, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), columnspacing=.8, handlelength=1.1,
          title="noise", title_fontsize=FS)
fig.tight_layout(pad=.25)
fig.savefig("figures/fig_supp_stress.pdf")
plt.close(fig)


# ---- Tables S1 (accuracy) and S2 (balanced accuracy), six models, no ranks
def table(col, path):
    lines = [BS + "begin{tabular}{l*{6}{c}}", BS + "toprule",
             "Condition & " + " & ".join(HEAD[m] for m in SIX) + " " + BS + BS, BS + "midrule"]
    prev = None
    for c in CONDS:
        g = GROUP[c]
        if prev is not None and g != prev:
            lines.append(BS + "addlinespace[2pt]")
        prev = g
        vals = ["%.2f" % val(c, m, col) for m in SIX]
        vals[0] = BS + "cellcolor{proposedrow}" + BS + "textbf{" + vals[0] + "}"
        lab = c.replace("%", BS + "%")
        lines.append(lab + " & " + " & ".join(vals) + " " + BS + BS)
    lines += [BS + "bottomrule", BS + "end{tabular}"]
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines))


table("ACC_mean", "tables/tab_s1_acc6.tex")
table("BACC_mean", "tables/tab_s2_bacc6.tex")

# ---- facts
facts = {}
for col, tag in [("ACC_mean", "acc"), ("BACC_mean", "bacc")]:
    jv = {c: val(c, "EF-GBTSVM-J", col) for c in CONDS}
    others = {m: {c: val(c, m, col) for c in CONDS} for m in SIX if m != "EF-GBTSVM-J"}
    best_other = {c: max(others[m][c] for m in others) for c in CONDS}
    worst_other = {c: min(others[m][c] for m in others) for c in CONDS}
    cmax = max(jv, key=jv.get)
    cmin = min(jv, key=jv.get)
    facts[tag] = {
        "j_max": jv[cmax], "j_max_cond": cmax, "j_min": jv[cmin], "j_min_cond": cmin,
        "n_j_best_of_six": sum(jv[c] >= best_other[c] for c in CONDS),
        "n_j_worst_of_six": sum(jv[c] <= worst_other[c] for c in CONDS),
        "n_j_above_half": sum(sum(jv[c] > others[m][c] for m in others) >= 3 for c in CONDS),
    }
for c in stress:
    facts[c] = {m: val(c, m, "ACC_mean") for m in SIX}
    facts[c + "_bacc"] = {m: val(c, m, "BACC_mean") for m in SIX}
# best-to-worst gap in accuracy among the six models at every condition (quoted in the supplement text)
Pacc = A.pivot(index="condition", columns="model", values="ACC_mean").loc[CONDS]
spread = Pacc.max(axis=1) - Pacc.min(axis=1)
facts["spread_acc"] = {
    "min": float(spread.min()), "min_cond": spread.idxmin(), "max": float(spread.max()), "max_cond": spread.idxmax(),
    "median": float(spread.median()), "median_without_stress": float(spread.drop(stress).median()),
    "n_below_6": int((spread < 6).sum()), "widest_four": list(spread.sort_values(ascending=False).index[:4]),
}
facts["n_conditions"] = len(CONDS)
facts["models"] = SIX
json.dump(facts, open("tables/supp_facts.json", "w"), indent=1)
print(json.dumps({k: v for k, v in facts.items() if k in ("acc", "bacc", "30% stress", "40% stress", "boundary stress")}, indent=1))
