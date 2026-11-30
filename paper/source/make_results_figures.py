"""Figures of the twelve-model paper (Figs. 9-13 and Fig. S3). The twelve are the nine granular-ball models plus EF-TSVM, RBF-SVM and
the single-feature threshold. Ten of them (all but EF-GBTSVM-PF and the single-feature threshold) have saved 0%
predictions and recorded run times.

Every value is read from results/ (finegrid6_twelve_summary.csv, finegrid6_twelve_per_fold.csv, finegrid5_N428_runs.csv,
finegrid6_N428_runs.csv, phase_b_train_gap.csv, rerun_preds/*.npz); nothing is typed in here. Figures are drawn at the
width they are printed at (scale 1.0), lettering 7.5 pt or larger.

  fig_twelve_heatmap.pdf  (a) ACC, (b) BACC heatmaps with twelve-model ranks, (c) ACC rank heatmap
  fig_profiles.pdf        (a) 0% and (b) 4.28% four-metric profiles, (c) J vs the best of the other eleven (ACC)
  fig_percell.pdf         (a) per-cell points, (b) boxes, (c) grouped bars
  fig_confusion.pdf       pooled confusion matrices at 0% for the ten fitted models
  fig_runtime.pdf         (a) fit time, (b) search time, (c) training minus test accuracy
  fig_roc.pdf             per-cell ROC curves at 0% for the ten fitted models (supplement)
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_curve  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results"
FIG = HERE / "figures"
os.chdir(HERE)

TWELVE = ["EF-GBTSVM-J", "EF-GBTSVM-PF", "EF-GBTSVM-L8", "EF-GBTSVM-W", "EF-GBTSVM-L", "EF-GBTSVM-A",
          "EF-GBTSVM", "HF-GBTSVM", "GBTSVM", "EF-TSVM", "SVM", "Stump-fair"]
FITTED = [m for m in TWELVE if m not in ("EF-GBTSVM-PF", "Stump-fair")]        # 10 with predictions, timing, gap
LABEL = {m: m for m in TWELVE}
LABEL["EF-GBTSVM-J"] = "EF-GBTSVM-J†"
LABEL["SVM"] = "RBF-SVM"
LABEL["Stump-fair"] = "Single-feature thr."
COLORS = dict(zip(TWELVE, ["#b2182b", "#e6550d", "#fd8d3c", "#31a354", "#74c476", "#756bb1", "#08519c", "#6baed6",
                           "#636363", "#c51b7d", "#018571", "#bdbdbd"]))
CELLS = ["B0005", "B0006", "B0007", "B0018"]
METRICS = ["ACC", "BACC", "F1", "AUC"]
CONDS = ["0%", "4.28%"]
CONDLAB = {"0%": "0%", "4.28%": "4.28%*"}
RED = "#b2182b"
NM = len(TWELVE)

summary = pd.read_csv(RES / "finegrid6_twelve_summary.csv")
perfold = pd.read_csv(RES / "finegrid6_twelve_per_fold.csv")
raw428 = pd.concat([pd.read_csv(RES / "finegrid5_N428_runs.csv"), pd.read_csv(RES / "finegrid6_N428_runs.csv")])
raw428 = raw428[raw428.model.isin(FITTED)]
assert raw428.groupby("model").size().eq(4).all(), raw428.groupby("model").size()
assert set(summary.model) == set(TWELVE) and len(perfold) == 2 * NM * 4

FS, FS_T, FS_S = 7.5, 8.0, 8.5
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "axes.linewidth": .6, "font.size": FS, "axes.titlesize": FS_T, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
                     "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.width": .6, "ytick.major.width": .6,
                     "savefig.bbox": "standard"})
TW = 522.0 / 72.0


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def ax_in(fig, x, y, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H])


def panel_tag(fig, x, y, tag):
    W, H = fig.get_size_inches()
    fig.text(x / W, y / H, tag, ha="left", va="top", fontsize=FS_S, fontweight="bold")


def srow(c, m):
    return summary[(summary.condition == c) & (summary.model == m)].iloc[0]


r_j = TWELVE.index("EF-GBTSVM-J")


def mark_j(ax, ncol):
    ax.add_patch(plt.Rectangle((-.5, r_j - .5), ncol, 1, fill=False, ec=RED, lw=1.4))


# ---------------------------------------------------------------- A: heatmaps + rank
H = 4.35
fig = plt.figure(figsize=(TW, H))
L, PW, G, B, T = 1.55, 1.52, .12, .54, .34
axs = [ax_in(fig, L + k * (PW + G), B, PW, H - B - T) for k in range(2)]
for k, (ax, metric, title) in enumerate(zip(axs, ["ACC", "BACC"], ["(a) Accuracy (%)", "(b) Balanced accuracy (%)"])):
    mat = np.array([[srow(c, m)[f"{metric}_mean"] for c in CONDS] for m in TWELVE])
    rk = np.array([[int(srow(c, m)[f"{metric}_rank"]) for c in CONDS] for m in TWELVE])
    im = ax.imshow(mat, cmap="Blues", vmin=84, vmax=100, aspect="auto")
    ax.set_xticks([0, 1], [CONDLAB[c] for c in CONDS])
    ax.set_yticks(range(NM), [LABEL[m] for m in TWELVE] if k == 0 else [])
    for i in range(NM):
        for q in range(2):
            ax.text(q, i, "%.2f\n[%d]" % (mat[i, q], rk[i, q]), ha="center", va="center", fontsize=FS, linespacing=1.15,
                    color="white" if mat[i, q] > 95.5 else "#222")
    mark_j(ax, 2)
    ax.set_title(title)
    ax.set_xlabel("training-label condition")
xcb = L + 2 * PW + G + .12
fig.colorbar(im, cax=ax_in(fig, xcb, B, .14, H - B - T), label="mean over four held-out cells (%)")
xr = xcb + .14 + .52
PWr = 1.00
ax = ax_in(fig, xr, B, PWr, H - B - T)
rm = np.array([[int(srow(c, m).ACC_rank) for c in CONDS] for m in TWELVE])
imr = ax.imshow(rm, cmap="viridis_r", vmin=1, vmax=NM, aspect="auto")
ax.set_xticks([0, 1], [CONDLAB[c] for c in CONDS])
ax.set_yticks(range(NM), [])
for i in range(NM):
    for q in range(2):
        ax.text(q, i, str(rm[i, q]), ha="center", va="center", fontsize=FS, color="white" if rm[i, q] > 6 else "black")
mark_j(ax, 2)
ax.set_title("(c) ACC rank")
ax.set_xlabel("training-label condition")
fig.colorbar(imr, cax=ax_in(fig, xr + PWr + .09, B, .14, H - B - T), ticks=[1, 4, 7, 10], label="rank of twelve (1 = best)")
assert xr + PWr + .09 + .14 + .42 <= TW + 1e-6, xr + PWr + .23
save(fig, "fig_twelve_heatmap.pdf")

# ---------------------------------------------------------------- B: profiles + J vs best of the other eleven
H = 3.30
fig = plt.figure(figsize=(TW, H))
L, PWp, G, B, T = .62, 1.92, .16, 1.08, .32
axs = [ax_in(fig, L + k * (PWp + G), B, PWp, H - B - T) for k in range(2)]
for k, (ax, c) in enumerate(zip(axs, CONDS)):
    for m in TWELVE:
        r = srow(c, m)
        ax.plot(range(4), [r[f"{x}_mean"] for x in METRICS], "-o", ms=2.4, lw=.9, color=COLORS[m], label=LABEL[m])
    ax.set_xticks(range(4), METRICS)
    ax.set_ylim(78, 101)                    # low enough to hold every plotted mean (lowest: EF-TSVM F1 at 4.28%, 79.56)
    ax.set_title("(a) 0%" if c == "0%" else "(b) 4.28%*")
    ax.grid(axis="y", lw=.4, color="#ddd")
    if k == 0:
        ax.set_ylabel("mean score (%)")
    else:
        ax.set_yticklabels([])
h, l = axs[0].get_legend_handles_labels()
xc = L + 2 * PWp + G + .72
PWc = TW - xc - .10
axc = ax_in(fig, xc, B, PWc, H - B - T)
xx = np.arange(2)
jr = [srow(c, "EF-GBTSVM-J") for c in CONDS]
best = [max(srow(c, m).ACC_mean for m in TWELVE if m != "EF-GBTSVM-J") for c in CONDS]
ja = [r.ACC_mean for r in jr]
axc.bar(xx, best, color="#d9e2f3", edgecolor="#9db0d3", linewidth=.5, label="best of other eleven")
axc.plot(xx, ja, "o-", color=RED, lw=1.2, label="EF-GBTSVM-J†")
for k in range(2):
    axc.annotate("%.2f%%\n(rank %d)" % (ja[k], int(jr[k].ACC_rank)), (k, ja[k]), xytext=(0, 6), textcoords="offset points",
                 ha="center", va="bottom", fontsize=FS, linespacing=1.3)
axc.set_xticks(xx, [CONDLAB[c] for c in CONDS])
axc.set_ylabel("mean ACC (%)")
axc.set_ylim(90, 101)
axc.set_xlim(-.62, 1.62)
axc.legend(frameon=False, fontsize=FS, loc="lower center", handlelength=1.2, borderaxespad=.2)
axc.grid(axis="y", lw=.4, color="#ddd")
axc.set_axisbelow(True)
axc.set_title("(c) J† vs best other")
fig.legend(h, l, loc="lower center", bbox_to_anchor=(.5, .006), ncol=6, fontsize=FS, frameon=False, handlelength=1.5,
           columnspacing=1.0, labelspacing=.26, handletextpad=.4)
save(fig, "fig_profiles.pdf")

# ---------------------------------------------------------------- C: per-cell accuracy
percell = {c: {(m, CELLS[int(r.run)]): float(r.ACC) for r in perfold[(perfold.condition == c)].itertuples() for m in [r.model]}
           for c in CONDS}
ytl = [LABEL[m] for m in TWELVE]


def draw_scatter(axs):
    jit = np.linspace(-.12, .12, 4)
    for k, (ax, c) in enumerate(zip(axs, CONDS)):
        for ci, cell in enumerate(CELLS):
            ax.scatter([percell[c][(m, cell)] for m in TWELVE], np.arange(NM) + jit[ci], s=12, label=cell, edgecolors="white", linewidths=.2)
        ax.set_xlim(48, 102)
        ax.set_xlabel("held-out accuracy (%)")
        ax.set_title("(a) " + CONDLAB[c])
        ax.grid(axis="x", lw=.4, color="#ddd")
        ax.set_ylim(-.6, NM - .4)
        ax.invert_yaxis()
        ax.set_yticks(range(NM), ytl if k == 0 else [])
    axs[0].legend(frameon=False, ncol=2, fontsize=FS, loc="lower left", handletextpad=.2, columnspacing=.8, labelspacing=.25)


def draw_box(axs):
    for k, (ax, c) in enumerate(zip(axs, CONDS)):
        d = [[percell[c][(m, cell)] for cell in CELLS] for m in TWELVE]
        ax.boxplot(d, vert=False, positions=np.arange(NM), patch_artist=True, showfliers=False,
                   boxprops={"facecolor": "#e6edf5", "edgecolor": "#697b8c"}, medianprops={"color": "#222"}, widths=.55)
        for i in range(NM):
            ax.scatter(d[i], np.full(4, i) + np.array([-.1, -.03, .03, .1]), s=8, color=["#2171b5", "#e6a000", "#2e8b57", "#9b59b6"],
                       edgecolors="white", linewidths=.2)
        ax.set_title("(b) " + CONDLAB[c])
        ax.set_xlim(48, 102)
        ax.set_xlabel("held-out accuracy (%)")
        ax.grid(axis="x", lw=.4, color="#ddd")
        ax.set_ylim(-.6, NM - .4)
        ax.invert_yaxis()
        ax.set_yticks(range(NM), [])


def draw_bars(axs):
    for k, (ax, c) in enumerate(zip(axs, CONDS)):
        x = np.arange(NM)
        w = .18
        for ci, cell in enumerate(CELLS):
            ax.bar(x + (ci - 1.5) * w, [percell[c][(m, cell)] for m in TWELVE], w, label=cell)
        ax.set_ylim(48, 101)
        ax.set_xlim(-.62, NM - .38)
        ax.set_ylabel(CONDLAB[c], rotation=0, labelpad=14, ha="right", va="center")
        ax.grid(axis="y", lw=.4, color="#ddd")
        ax.set_axisbelow(True)
        ax.set_xticks(range(NM), [])
    axs[0].legend(frameon=False, ncol=4, fontsize=FS, loc="lower center", bbox_to_anchor=(.5, 1.01), handlelength=1.3,
                  columnspacing=1.0, handletextpad=.4)
    axs[-1].set_xticks(range(NM), ytl, rotation=55, ha="right")
    f_ = axs[0].figure
    p0, p1 = axs[0].get_position(), axs[-1].get_position()
    f_.text(.26 / f_.get_size_inches()[0], (p0.y1 + p1.y0) / 2, "test accuracy (%)", rotation=90, ha="center", va="center", fontsize=FS)


H = 6.75
fig = plt.figure(figsize=(TW, H))
LA, PWA, GIN, GOUT = 1.55, 1.23, .10, .36
xs = [LA, LA + PWA + GIN, LA + 2 * PWA + GIN + GOUT, LA + 3 * PWA + 2 * GIN + GOUT]
assert xs[3] + PWA + .08 <= TW + 1e-6, xs[3] + PWA
YB, HA = 4.55, 1.90
axs_a = [ax_in(fig, xs[k], YB, PWA, HA) for k in (0, 1)]
axs_b = [ax_in(fig, xs[k], YB, PWA, HA) for k in (2, 3)]
draw_scatter(axs_a)
draw_box(axs_b)
h_, l_ = axs_a[0].get_legend_handles_labels()
axs_a[0].get_legend().remove()
fig.legend(h_, l_, loc="center", bbox_to_anchor=((xs[0] + xs[1] + PWA) / 2 / TW, 3.95 / H), ncol=4, fontsize=FS, frameon=False,
           handletextpad=.2, columnspacing=1.0)
LC, PC = 1.55, .92
draw_bars([ax_in(fig, LC, 1.55 + (1 - k) * (PC + .06), TW - LC - .10, PC) for k in range(2)])
panel_tag(fig, .05, 3.78, "(c)")
save(fig, "fig_percell.pdf")

# ---------------------------------------------------------------- D: pooled confusion matrices at 0% (ten fitted models)
pred = RES / "rerun_preds"
H = 3.50                                     # room above the top row for the ten panel titles
fig = plt.figure(figsize=(TW, H))
L, GX, GY, TB = .40, .26, .55, .30
PWc = (TW - L - .10 - 4 * GX) / 5
axs = [ax_in(fig, L + col * (PWc + GX), TB + (1 - row) * (PWc + GY), PWc, PWc) for row in range(2) for col in range(5)]
CM = {}
for ax, m in zip(axs, FITTED):
    yt, yp = [], []
    for f in range(4):
        a = np.load(pred / f"noise0_fold{f}_{m}.npz")
        yt.extend(a["y_true"])
        yp.extend(a["y_pred"])
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    CM[m] = cm
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    for i in range(2):
        for k in range(2):
            ax.text(k, i, str(cm[i, k]), ha="center", va="center", fontsize=FS, color="white" if cm[i, k] > .6 * cm.max() else "#222")
    ax.set_title(LABEL[m], fontsize=FS)
    ax.set_xticks([0, 1], ["H", "D"])
    ax.set_yticks([0, 1], ["H", "D"])
save(fig, "fig_confusion.pdf")
pd.DataFrame({m: CM[m].ravel() for m in FITTED}, index=["TN_H_H", "FP_H_D", "FN_D_H", "TP_D_D"]).T.to_csv(
    HERE / "tables" / "confusion_0pct_counts.csv")

# ---------------------------------------------------------------- E: runtime and train-minus-test gap (ten fitted models)
rt = raw428.groupby("model")[["train_time", "tune_time"]].mean().loc[FITTED]
pb = pd.read_csv(RES / "phase_b_train_gap.csv")
pb = pb[(pb.noise_pct == 0) & (pb.model.isin(FITTED))]
g0 = {m: float(pb[pb.model == m]["gap_clean"].mean()) for m in FITTED}
g4 = {m: float((raw428[raw428.model == m]["train_acc_clean"] - raw428[raw428.model == m]["ACC"]).mean()) for m in FITTED}
pd.DataFrame({"fit_time_s_428": rt.train_time, "search_time_s_428": rt.tune_time, "gap_0pct": pd.Series(g0),
              "gap_428": pd.Series(g4)}).to_csv(HERE / "tables" / "runtime_gap_values.csv")
H = 2.95
fig = plt.figure(figsize=(TW, H))
L, G, B, T = 1.55, .20, .54, .36
PW = (TW - L - .10 - 2 * G) / 3
axs = [ax_in(fig, L + k * (PW + G), B, PW, H - B - T) for k in range(3)]
y = np.arange(10)
for k, (ax, col, title) in enumerate(zip(axs[:2], ["train_time", "tune_time"], ["(a) Mean final-fit time (s)", "(b) Mean search time (s)"])):
    ax.barh(y, rt[col], color=[COLORS[m] for m in FITTED])
    ax.set_yticks(y, [LABEL[m] for m in FITTED] if k == 0 else [])
    ax.set_ylim(-.62, 9.62)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("seconds (log scale)")
    ax.grid(axis="x", which="both", lw=.3, color="#ddd")
    ax.set_xticks([.01, .1, 1, 10] if k == 0 else [10, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
    ax.xaxis.set_minor_formatter(NullFormatter())
ax = axs[2]
for k, (c, col, gd) in enumerate([("0%", "#2166ac", g0), ("4.28%", "#b2182b", g4)]):
    ax.barh(y + (k - .5) * .38, [gd[m] for m in FITTED], height=.38, label=c, color=col, edgecolor="white", linewidth=.3)
ax.axvline(0, color="#333", lw=.7)
ax.set_yticks(y, [])
ax.set_ylim(-.62, 9.62)
ax.invert_yaxis()
lo = min(min(g0.values()), min(g4.values()))
hi = max(max(g0.values()), max(g4.values()))
ax.set_xlim(min(lo - 1, -1.2), hi + 1.5)
ax.set_title("(c) Training minus test accuracy")
ax.set_xlabel("points")
ax.grid(axis="x", lw=.3, color="#ddd")
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=FS, ncol=1, loc="upper right", handlelength=1.1, borderaxespad=.3)
save(fig, "fig_runtime.pdf")

# ---------------------------------------------------------------- F: per-cell ROC at 0% (supplement, ten fitted models)
H = 2.95
Wr = 6.03
fig = plt.figure(figsize=(Wr, H))
L, GAP, B, T = .55, .13, 1.18, .26
PWr = (Wr - L - .08 - 3 * GAP) / 4
axs = [ax_in(fig, L + k * (PWr + GAP), B, PWr, H - B - T) for k in range(4)]
for k, (ax, cell) in enumerate(zip(axs, CELLS)):
    for m in FITTED:
        a = np.load(pred / f"noise0_fold{k}_{m}.npz")
        fpr, tpr, _ = roc_curve(a["y_true"], a["score"])
        ax.plot(fpr, tpr, color=COLORS[m], lw=.8, label=LABEL[m])
    ax.plot([0, 1], [0, 1], "--", color="#777", lw=.5)
    ax.set_title(cell)
    ax.set_xlabel("false-positive rate")
    ax.grid(lw=.3, color="#ddd")
    ax.set_xticks([0, .5, 1])
    ax.set_yticks([0, .5, 1])
    if k:
        ax.set_yticklabels([])
axs[0].set_ylabel("true-positive rate")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(.5, .010), ncol=5, fontsize=FS, frameon=False, handlelength=1.5,
           columnspacing=1.0, labelspacing=.26, handletextpad=.4)
save(fig, "fig_roc.pdf")
print("figures written; J gap0/gap428:", g0["EF-GBTSVM-J"], g4["EF-GBTSVM-J"])
