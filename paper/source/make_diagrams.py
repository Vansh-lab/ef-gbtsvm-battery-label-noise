"""Draw the two diagrams of the paper: the workflow (Fig. 1) and the EF-GBTSVM-J architecture (Fig. 5).

    python make_diagrams.py        # writes figures/fig_workflow.pdf and figures/fig_j_architecture.pdf

Both are drawings, not measurements: no result file is read. The text in them restates the study design (four NASA cells,
twelve loaded-discharge features, the twelve-model comparison at 0% and the 4.28% pattern).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "savefig.bbox": "tight", "savefig.pad_inches": .03})
NAVY, BLUE, TEAL, GOLD, RED, GREY = "#264653", "#4c78a8", "#2a9d8f", "#e9c46a", "#b2182b", "#52616b"


def box(ax, x, y, w, h, title, lines, color):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.012,rounding_size=.018", fc="white", ec=color, lw=1.3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h * .72, title, ha="center", va="center", fontsize=8, fontweight="bold", color=NAVY)
    ax.text(x + w / 2, y + h * .36, "\n".join(lines), ha="center", va="center", fontsize=6.5, color=GREY, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=1, color=GREY))


def canvas(w, h):
    f, a = plt.subplots(figsize=(w, h))
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")
    return f, a


# ---- Fig. 1: the workflow, with stage 3 naming the twelve-model comparison
fig, ax = canvas(7.1, 2.9)
ax.text(.5, .96, "Leakage-audited NASA battery classification workflow", ha="center", va="top", fontsize=10, fontweight="bold", color=NAVY)
stages = [(.025, "1  RECORD AUDIT", ["4 NASA cells; 636 cycles", "Shared timing removed", "SOH < 0.80 labels"], BLUE),
          (.355, "2  PHYSICS FEATURES", ["12 loaded-discharge inputs", "6 raw + 6 first-cycle relative", "Train-only scaling"], TEAL),
          (.685, "3  TWELVE-MODEL TEST", ["9 granular-ball models +", "EF-TSVM, RBF-SVM, threshold", "LOBO; 0% and 4.28% flips"], GOLD)]
for x, t, l, c in stages:
    box(ax, x, .31, .29, .48, t, l, c)
arrow(ax, .318, .55, .348, .55)
arrow(ax, .648, .55, .678, .55)
ax.text(.5, .16, "4.28%–4.36% are nine requested rates but one identical integer-flip realization (20, 20, 20, 21).", ha="center", fontsize=6.7, color=RED)
ax.text(.5, .08, "The J variant and the favourable noise realization were selected post hoc; results are exploratory.", ha="center", fontsize=6.5, color=RED)
fig.savefig(OUT / "fig_workflow.pdf")
plt.close(fig)

# ---- Fig. 5: the computational path of EF-GBTSVM-J
fig, ax = canvas(7.1, 3.35)
ax.text(.5, .96, "EF-GBTSVM-J†: adaptive purity with an enhanced granular-ball twin SVM", ha="center", va="top", fontsize=9.2, fontweight="bold", color=NAVY)
steps = [(.025, "Outer LOBO", ["3 cells train", "1 cell held out"], BLUE),
         (.22, "Training labels", ["0%: unchanged", "4.28%*: exact-count flips"], GOLD),
         (.415, "Estimate η̂", ["5-NN out-of-fold error", "training data only"], TEAL),
         (.61, "Set purity τ", ["clip(0.95 − η̂ + Δ,", "0.55, 0.98)"], RED),
         (.805, "Balls → planes", ["2-means splitting", "RVFL map + twin planes"], BLUE)]
for x, t, l, c in steps:
    box(ax, x, .63, .17, .23, t, l, c)
for x in [.195, .39, .585, .78]:
    arrow(ax, x, .745, x + .022, .745)
box(ax, .08, .21, .37, .25, "Grouped inner CV", ["Choose Δ, C₁, hidden units and activation", "using training cells only; BACC scoring"], TEAL)
box(ax, .55, .21, .37, .25, "One held-out evaluation", ["Apply the fitted J model once", "to the untouched battery"], BLUE)
arrow(ax, .5, .61, .28, .48)
arrow(ax, .70, .61, .72, .48)
ax.text(.5, .105, "† J was selected after inspecting earlier outer-fold results.  * 4.28% represents the 4.28–4.36% duplicate-flip group.", ha="center", fontsize=6.4, color=RED)
fig.savefig(OUT / "fig_j_architecture.pdf")
plt.close(fig)
print("wrote fig_workflow.pdf and fig_j_architecture.pdf")
