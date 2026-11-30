"""Verify the main paper and its supplement (twelve classifiers: nine granular-ball models + EF-TSVM, RBF-SVM, threshold).

 1. Table 5 (twelve-model table): all 288 numbers against results/finegrid6_twelve_summary.csv.
 2. Supplement Tables S1, S2: all 360 numbers against results/paper_all_conditions_six_models.csv (the recorded results).
 3. The sweep heatmap shows every ACC/BACC mean and rank.
 4. Every decimal in Section 4, the Abstract, the Conclusion and the supplement comes from the CSV files.
 5. Confusion counts quoted match the saved predictions (ten fitted models).
 6. Section 4 names only the twelve models (no other classifier is mentioned there), and the statements it makes about them
    hold: which models gain or lose accuracy from 0% to 4.28%, that EF-GBTSVM-W and -L give identical results, that the
    single-feature threshold's AUC equals its balanced accuracy.
 7. Wording: the humanised text is the compiled text; no stale wording; the PDF title metadata equals the printed titles.
 8. LaTeX: 0 errors / overfull / undefined; pages <= 18; no float after the Conclusion/References; figure numbering; refs resolve;
    supplement floats and pages; lettering >= 7 pt is checked by legibility.py / supp_legibility.py separately.

Run it after `pdflatex main.tex` and `pdflatex supp.tex` (three passes each) in this folder; it reads main.pdf, supp.pdf and their logs.
"""
import io
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
FAIL = []


def ok(cond, msg=""):
    if not cond:
        FAIL.append(msg)
    return "OK" if cond else "FAIL"


METRICS = ["ACC", "BACC", "F1", "AUC"]
TWELVE = ["EF-GBTSVM-J", "EF-GBTSVM-PF", "EF-GBTSVM-L8", "EF-GBTSVM-W", "EF-GBTSVM-L", "EF-GBTSVM-A",
          "EF-GBTSVM", "HF-GBTSVM", "GBTSVM", "EF-TSVM", "SVM", "Stump-fair"]
SIX = ["EF-GBTSVM-J", "GBTSVM", "HF-GBTSVM", "EF-TSVM", "SVM", "Stump-fair"]
fam = pd.read_csv(os.path.join(RES, "finegrid6_twelve_summary.csv"))
pf = pd.read_csv(os.path.join(RES, "finegrid6_twelve_per_fold.csv"))
assert set(fam.model) == set(TWELVE) and len(fam) == 24

# ---- 1. Table 5
CELL = re.compile(r"(\d+\.\d+)\$\\pm\$(\d+\.\d+) \((\d+)\)")
NAMEMAP = {"RBF-SVM": "SVM", "Single-feature thr.": "Stump-fair"}
rows = {}
for line in io.open("tables/tab_twelve.tex", encoding="utf-8").read().split("\n"):
    cells = CELL.findall(line)
    if cells:
        name = re.sub(r"\\(rowcolor|cellcolor)\{[^}]*\}|\\textbf|[{}]", "", line.split("&")[0]).strip()
        rows[name] = cells
bad, n = [], 0
for name, cells in rows.items():
    model = "EF-GBTSVM-J" if name.startswith("EF-GBTSVM-J") else NAMEMAP.get(name, name)
    assert len(cells) == 8, (name, len(cells))
    for k, (m, sd, rk) in enumerate(cells):
        cond, met = ("0%", METRICS[k]) if k < 4 else ("4.28%", METRICS[k - 4])
        r = fam[(fam.condition == cond) & (fam.model == model)].iloc[0]
        want = ("%.2f" % r[f"{met}_mean"], "%.2f" % r[f"{met}_std"], str(int(r[f"{met}_rank"])))
        n += 3
        if (m, sd, rk) != want:
            bad.append((model, cond, met, (m, sd, rk), want))
print(f"Table 5: {len(rows)} rows, {n} numbers against the CSV:", ok(not bad and len(rows) == 12, f"table5 {bad[:2]}"), bad[:2] or "")

# ---- 2. Tables S1, S2
A = pd.read_csv(os.path.join(RES, "paper_all_conditions_six_models.csv"))
A = A[A.model.isin(SIX)]
CONDS = list(dict.fromkeys(A.condition))
for path, col in [("tables/tab_s1_acc6.tex", "ACC_mean"), ("tables/tab_s2_bacc6.tex", "BACC_mean")]:
    txt = io.open(path, encoding="utf-8").read()
    got = [l for l in txt.split("\n") if re.match(r"^[0-9.]+\\%|^[0-9.]+\\%\*|^(30|40)\\% stress|^boundary stress", l)]
    bad, n = [], 0
    assert len(got) == 30, len(got)
    for c, line in zip(CONDS, got):
        nums = re.findall(r"\d+\.\d+", line.split("&", 1)[1])
        want = ["%.2f" % float(A[(A.condition == c) & (A.model == m)][col].iloc[0]) for m in SIX]
        n += 6
        if nums != want:
            bad.append((c, nums, want))
    print(f"{os.path.basename(path)}: 30 rows, {n} numbers against the recorded results:", ok(not bad, f"{path} {bad[:2]}"), bad[:2] or "")

# ---- 3. heatmap
ftxt = pymupdf.open("figures/fig_twelve_heatmap.pdf")[0].get_text()
miss = []
for cond in ("0%", "4.28%"):
    for m in TWELVE:
        r = fam[(fam.condition == cond) & (fam.model == m)].iloc[0]
        for met in ("ACC", "BACC"):
            if "%.2f" % r[f"{met}_mean"] not in ftxt or "[%d]" % int(r[f"{met}_rank"]) not in ftxt:
                miss.append((cond, m, met))
print("Fig. 9 heatmap shows every ACC/BACC mean and rank of the CSV:", ok(not miss, f"heatmap {miss[:2]}"), miss[:2] or "")

# ---- 4. decimals
src = io.open("main.tex", encoding="utf-8").read()
sup = io.open("supp.tex", encoding="utf-8").read()
facts = json.load(open("tables/supp_facts.json"))
rg = pd.read_csv("tables/runtime_gap_values.csv", index_col=0)
acc_obj = pd.read_csv(os.path.join(RES, "accuracy_objective_0pct_six_models.csv")).groupby("model")[["ACC", "BACC", "F1", "AUC"]].mean()
acc_obj.columns = [c + "_mean" for c in acc_obj.columns]
f2 = lambda v: "%.2f" % v
allowed = set()
for r in fam.itertuples():
    for met in METRICS:
        allowed.add(f2(getattr(r, f"{met}_mean")))
        allowed.add(f2(getattr(r, f"{met}_std")))
for r in pf.itertuples():
    for met in METRICS:
        allowed.add(f2(getattr(r, met)))
allowed |= {"4.28", "4.36"}
g = lambda m, c, k: float(fam[(fam.model == m) & (fam.condition == c)][k].iloc[0])
for c in ("0%", "4.28%"):
    d = fam[fam.condition == c]
    for met in METRICS:
        allowed.add(f2(d[f"{met}_mean"].max() - d[f"{met}_mean"].min()))
# best-other-than-J gaps on ACC
for c in ("0%", "4.28%"):
    d = fam[(fam.condition == c) & (fam.model != "EF-GBTSVM-J")]
    allowed.add(f2(g("EF-GBTSVM-J", c, "ACC_mean") - d.ACC_mean.max()))
for m in TWELVE:
    allowed.add(f2(abs(g(m, "4.28%", "ACC_mean") - g(m, "0%", "ACC_mean"))))      # delta ACC
# nine-model spreads quoted ("against 2.38 and 5.57 points among the nine")
nine = fam[fam.model.isin(TWELVE[:9])]          # the nine granular-ball models, taken from the twelve-model summary
for c in ("0%", "4.28%"):
    d = nine[nine.condition == c]
    allowed.add(f2(d["ACC_mean"].max() - d["ACC_mean"].min()))
for cond in ("0%", "4.28%"):
    pcr = pf[pf.condition == cond].groupby("model").ACC.agg(lambda x: x.max() - x.min())
    for v in pcr:
        allowed.add(f2(v))
for m in rg.index:
    allowed |= {f2(rg.loc[m, "fit_time_s_428"]), f2(rg.loc[m, "gap_0pct"]), f2(abs(rg.loc[m, "gap_428"]))}
for m in SIX:
    for met in METRICS:
        allowed.add(f2(acc_obj.loc[m, f"{met}_mean"]))
# supplement facts
facts_vals = set()
for k, v in facts.items():
    if isinstance(v, dict):
        for kk, vv in v.items():
            if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                facts_vals.add(f2(vv))
for k in ("acc", "bacc"):
    facts_vals |= {f2(facts[k]["j_max"]), f2(facts[k]["j_min"])}
facts_vals.add(f2(facts["acc"]["j_max"] - facts["acc"]["j_min"]))                 # 34.52
P = A.pivot(index="condition", columns="model", values="ACC_mean")
facts_vals |= {f2(v) for v in A.ACC_mean} | {f2(v) for v in A.BACC_mean}
CONST = {"0.80", "3.5", "4.2", "4.24", "4.37", "4.40", "4.4", "4.8", "5.2", "5.8", "6.2", "7.8", "64.3", "0.016", "0.80",
         "0.75", "0.85", "12.6", "17.9", "4.1", "4.3"}   # incl. noise-rate labels (4.1% and 4.3% are planned rates without a result) and the boundary-noise band/shares (checked in 6d)
STRIP = re.compile(r"\\[A-Za-z]+(\{[^}]*\})?")


def decimals(text):
    return re.findall(r"(?<![\d.])(\d+\.\d+)(?![\d.])", STRIP.sub(" ", text))


def strip_floats(t):
    return re.sub(r"\\begin\{(table\*?|figure\*?)\}.*?\\end\{\1\}", "", t, flags=re.S)


a = src.index(r"\section{Results and discussion}")
b = src.index(r"\subsection{Positioning against recent SOH literature}")
sec4 = strip_floats(src[a:b])
nums = decimals(sec4)
unk = sorted({x for x in nums if x not in allowed and x not in CONST})
print(f"Section 4: {len(nums)} decimal numbers, all from the CSV files:", ok(not unk, f"sec4 {unk}"), unk or "")
abst = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, re.S).group(1)
conc = src[src.index(r"\section{Conclusion and future work}"):src.index(r"\section*{Code and data availability}")]
for nm, t in (("Abstract", abst), ("Conclusion", conc)):
    nn = decimals(t)
    unk = sorted({x for x in nn if x not in allowed and x not in facts_vals and x not in CONST})
    print(f"{nm}: {len(nn)} decimal numbers, all from the CSV files:", ok(not unk, f"{nm} {unk}"), unk or "")
body = strip_floats(sup[sup.index(r"\section*{Every recorded noise condition}"):])
allowed_s = allowed | facts_vals
nn = decimals(body)
unk = sorted({x for x in nn if x not in allowed_s and x not in CONST})
print(f"Supplement text: {len(nn)} decimal numbers, all from the CSV files:", ok(not unk, f"supp {unk}"), unk or "")

# ---- 5. confusion counts
cc = pd.read_csv("tables/confusion_0pct_counts.csv", index_col=0)
J, HF, AA, GB, ET, RB = (cc.loc[x] for x in ["EF-GBTSVM-J", "HF-GBTSVM", "EF-GBTSVM-A", "GBTSVM", "EF-TSVM", "SVM"])
claims = [
    ("J: 16 false alarms, 0 misses, 277 degraded, 636 cycles", J.FP_H_D == 16 and J.FN_D_H == 0 and J.TP_D_D == 277 and J.sum() == 636),
    ("HF: 16 false alarms, 5 misses", HF.FP_H_D == 16 and HF.FN_D_H == 5),
    ("A: 26 errors, 15 false alarms, 11 misses", AA.FP_H_D + AA.FN_D_H == 26 and AA.FP_H_D == 15 and AA.FN_D_H == 11),
    ("EF-TSVM: 21 errors, 9 false alarms, 12 misses", ET.FP_H_D + ET.FN_D_H == 21 and ET.FP_H_D == 9 and ET.FN_D_H == 12),
    ("RBF-SVM: 2 false alarms, 88 misses", RB.FP_H_D == 2 and RB.FN_D_H == 88),
    ("J has the fewest errors of the ten", (J.FP_H_D + J.FN_D_H) == (cc.FP_H_D + cc.FN_D_H).min() and len(cc) == 10),
]
for msg, c in claims:
    print("Confusion:", msg, ok(bool(c), msg))
print("Runtime: J slowest fit (9.56 s), search 238 s, HF 213 s; RBF-SVM fastest fit; J smallest gap both conditions:",
      ok(rg.fit_time_s_428.idxmax() == "EF-GBTSVM-J" and round(rg.loc["EF-GBTSVM-J", "search_time_s_428"]) == 238
         and round(rg.loc["HF-GBTSVM", "search_time_s_428"]) == 213 and rg.fit_time_s_428.idxmin() == "SVM"
         and rg.gap_0pct.idxmin() == "EF-GBTSVM-J" and rg.gap_428.idxmin() == "EF-GBTSVM-J", "runtime"))

# ---- 6. Section 4 names only the twelve models
sec4_src = src[a:src.index(r"\section*{Code and data availability}")]
forb = []
for w in ["random forest", "Random forest", r"\bMLP\b", "XGBoost", "RVFL"]:
    if re.search(w, sec4_src):
        forb.append(w)
if re.search(r"(?<![A-Za-z-])TSVM(?![A-Za-z])", sec4_src):          # bare TSVM (EF-TSVM / RBF-SVM excluded)
    forb.append("TSVM")
print("Section 4 names only the twelve models (no RF/MLP/XGBoost/RVFL/bare TSVM):", ok(not forb, f"forbidden {forb}"), forb or "")

# ---- 6b. statements of Section 4.1 about the twelve models, recomputed from the per-fold file
flat = lambda t: re.sub(r"\s+", " ", t)
delta = {m: g(m, "4.28%", "ACC_mean") - g(m, "0%", "ACC_mean") for m in TWELVE}
gain = sorted(m for m, v in delta.items() if v > 0)
loss = {m: -v for m, v in delta.items() if v < 0}
st_ok = (gain == sorted(["EF-GBTSVM-J", "SVM", "EF-GBTSVM-W", "EF-GBTSVM-L"]) and len(loss) == 8
         and (f2(delta["EF-GBTSVM-J"]), f2(delta["SVM"]), f2(delta["EF-GBTSVM-W"])) == ("1.26", "4.26", "0.08")
         and min(loss, key=loss.get) == "EF-GBTSVM-A" and f2(min(loss.values())) == "0.62"
         and max(loss, key=loss.get) == "EF-TSVM" and f2(max(loss.values())) == "13.39"
         and "RBF-SVM 4.26 and W and L 0.08 each, while the other eight lose between 0.62 points (EF-GBTSVM-A) and 13.39 points (EF-TSVM)" in flat(src))
print("From 0% to 4.28%: J, RBF-SVM, W and L gain accuracy, the other eight lose 0.62 to 13.39 points:", ok(st_ok, "gain/loss sentence"))
cols = METRICS
pw = lambda m, c: pf[(pf.model == m) & (pf.condition == c)].sort_values("run")[cols].values
same = lambda a, b: bool((a == b).all())
wl_ok = (same(pw("EF-GBTSVM-W", "0%"), pw("EF-GBTSVM-L", "0%")) and same(pw("EF-GBTSVM-W", "4.28%"), pw("EF-GBTSVM-L", "4.28%"))
         and same(pw("EF-GBTSVM-PF", "0%"), pw("EF-GBTSVM-W", "0%")) and "W and L are one result listed twice" in flat(src))
print("W and L give identical per-fold results at both conditions, PF too at 0% (stated in Section 4.1):", ok(wl_ok, "W=L"))
st = pf[pf.model == "Stump-fair"]
print("Single-feature threshold: AUC equals BACC in every fold (stated in Section 4.2):",
      ok(bool((st.AUC - st.BACC).abs().max() < 1e-9) and "AUC equals its balanced accuracy" in flat(src), "stump AUC"))
# the printed title is the title of the PDF metadata
_title = "A Leakage-Audited Battery Study of EF-GBTSVM-J under Retrospective Label Noise"
_meta = [pymupdf.open(f).metadata.get("title") for f in ("main.pdf", "supp.pdf")]
print("PDF title metadata equals the printed titles:", ok(_meta == [_title, "Supplementary material: " + _title], f"metadata {_meta}"), _meta if _meta[0] != _title else "")
# wording that must not appear in the compiled paper or supplement: claims the shipped files cannot support, labels used inconsistently
_stale = ["Phase-B", "Phase B", "pre-registered", "hash-frozen", "other nine models", "behave nothing like it", "primary criterion",
          "primary selection criterion", "twenty-nine requests", "requested rates", "Requested rates", "the requested 4.28",
          "Nothing is left out", "Nothing recorded is left out", "protocols dated before", "first experiment", "no result of either",
          "real annotation pipeline", "at each of which six of the twelve models were run", "the same six of the twelve models are tabulated",
          "J's gap is the smallest"]
_hit = [w for w in _stale if w in src or w in sup]
print("No wording that overstates the record (pre-registered, hash-frozen, requested rates, ...):", ok(not _hit, f"stale {_hit}"), _hit or "")
_par = src[src.index(r"\subsection{What this study does differently}"):src.index(r"\subsection{Recent SOH studies")]
_miss = [w for w in ("First,", "Second,", "Third,", "Fourth,", "Fifth,", "Sixth,") if w not in _par]
print("The six points of Section 2.3 are numbered First ... Sixth without a gap:", ok(not _miss, f"ordinals {_miss}"), _miss or "")

# ---- 6c. statements corrected after the second audit, recomputed from the result files
sz = {c: int(n) for c, n in re.findall(r"(B00\d\d)&(\d+)&\d+&\d+", src)}                  # cycles per cell, Table 1
cells = ["B0005", "B0006", "B0007", "B0018"]
accj = pf[(pf.model == "EF-GBTSVM-J") & (pf.condition == "0%")].sort_values("run").ACC.values
acct = pf[(pf.model == "Stump-fair") & (pf.condition == "0%")].sort_values("run").ACC.values
dcyc = [round(a / 100 * sz[c]) - round(b / 100 * sz[c]) for a, b, c in zip(accj, acct, cells)]
print("0% margin over the single-feature threshold: 0.27 points (mean over cells) rests on a net of four cycles of 636 (+2, 0, +10, -8):",
      ok(dcyc == [2, 0, 10, -8] and sum(sz.values()) == 636 and f2(accj.mean() - acct.mean()) == "0.27"
         and "rests on a net of four cycles out of 636 (J two ahead on B0005, ten ahead on B0007, eight behind on B0018)" in flat(src), f"cycles {dcyc}"))
gapt = pd.read_csv(os.path.join(RES, "phase_b_train_gap.csv"))
gmin = gapt.groupby(["noise_pct", "model"]).gap_clean.mean().unstack(0).idxmin()
gabs = gapt.groupby(["noise_pct", "model"]).gap_clean.mean().unstack(0).abs().idxmin()
print("Training-minus-test gap: J's signed gap is lowest at 0% only (not at the 10% and 20% runs) and smallest in magnitude at 20% (Section 4.4):",
      ok(gmin[0] == "EF-GBTSVM-J" and gmin[10] != "EF-GBTSVM-J" and gmin[20] != "EF-GBTSVM-J" and gabs[20] == "EF-GBTSVM-J"
         and "J's signed gap is the lowest of the ten under both conditions" in flat(src)
         and "it argues against memorisation of the training cells, not against selection on the test cells" in flat(src)
         and "other models have a lower signed gap (at 20\\% the smallest gap in magnitude is J's)" in flat(src),
         f"gap minima {dict(gmin)}, smallest in magnitude {dict(gabs)}"))
spf = facts["spread_acc"]
print("Supplement: best-to-worst gap 4.11 (4.8%) to 45.39 (40% noise), median 11.86 / 11.58 without stress, widest four, under 6 at four:",
      ok(f2(spf["min"]) == "4.11" and spf["min_cond"] == "4.8%" and f2(spf["max"]) == "45.39" and spf["max_cond"] == "40% stress"
         and f2(spf["median"]) == "11.86" and f2(spf["median_without_stress"]) == "11.58" and spf["n_below_6"] == 4
         and set(spf["widest_four"]) == {"40% stress", "30% stress", "20%", "boundary stress"}
         and "ranges from 4.11 points of accuracy at 4.8\\% to 45.39 points at 40\\% noise, with a median of 11.86 points" in flat(sup)
         and "the median best-to-worst gap in accuracy is still 11.58 points" in flat(sup), "spread"))
d437 = A[A.condition == "4.37%"].set_index("model")[["ACC_mean", "BACC_mean"]]
d44 = A[A.condition == "4.4%"].set_index("model")[["ACC_mean", "BACC_mean"]]
print("Supplement: the 4.37% pattern repeats 4.4% exactly (29 distinct flip patterns among the 30 conditions):",
      ok(float((d437 - d44).abs().max().max()) < 1e-9 and "The 4.37\\% pattern repeats the flips of 4.4\\% exactly" in flat(sup), "4.37 duplicate"))
_ctext = [ln.strip() for ln in pymupdf.open("figures/fig_confusion.pdf")[0].get_text().split("\n")]
_want = [{"SVM": "RBF-SVM"}.get(m, m) for m in TWELVE if m not in ("EF-GBTSVM-PF", "Stump-fair")]    # the dagger of J is a drawn glyph
_gone = [m for m in _want if m not in _ctext]
print("Fig. 12: all ten panel titles are drawn (none clipped):", ok(not _gone, f"titles missing {_gone}"), _gone or "")
_lo = float(min(fam[f"{k}_mean"].min() for k in METRICS))
print("Fig. 10: every plotted mean lies inside the 78-100% axis the text names:", ok(_lo >= 78 and "78--100\\% display scale" in src, f"lowest mean {_lo:.2f}"))

# ---- 6d. statements corrected after the third audit
cellacc = {c: pf[pf.condition == c].pivot(index="model", columns="run", values="ACC") for c in ("0%", "4.28%")}
weakest7 = cellacc["0%"][cellacc["0%"].idxmin(axis=1) == 2]                 # run 2 = B0007
wlow = weakest7.min(axis=1)
rng428 = (cellacc["4.28%"].max() - cellacc["4.28%"].min()).sort_values(ascending=False)
print("Section 4.3: B0007 is the weakest cell for eight of the twelve models at 0% (91-95%); B0006 and B0018 separate the pool most at 4.28%:",
      ok(len(weakest7) == 8 and 91 <= wlow.min() and wlow.max() < 95.5 and set(rng428.index[:2]) == {1, 3}
         and "B0007 is the weakest cell for eight of the twelve models at 0\\% (91--95\\%)" in flat(src), f"{len(weakest7)} models, range {wlow.min():.2f}-{wlow.max():.2f}, widest cells {list(rng428.index[:2])}"))
flog = pd.read_csv(os.path.join(RES, "dlite_flip_log.csv"))
bnd = flog[flog.condition == "BND"]
print("Supplement: boundary noise flips half of the cycles with SOH 0.75-0.85, 12.6% to 17.9% of the training labels:",
      ok((bnd.n_flipped == (bnd.n_boundary / 2).astype(int)).all() and round(bnd.flip_pct.min(), 1) == 12.6 and round(bnd.flip_pct.max(), 1) == 17.9
         and "which is 12.6\\% to 17.9\\% of the training labels depending on the fold" in flat(sup), f"flip % {bnd.flip_pct.round(1).tolist()}"))
# Section 3.5 states things about the earlier search; the shipped protocol files must say them too
_root = os.path.abspath(os.path.join(HERE, "..", ".."))
_rd = lambda n: io.open(os.path.join(_root, n), encoding="utf-8").read()
_prov = {"PF was the planned primary model (phase_b_analysis.py)": "Primary model = EF-GBTSVM-PF" in _rd("phase_b_analysis.py"),
         "6.2-7.8% grid added because PF ranked first at 6% (PREREG_FINEGRID2.md)": "EF-GBTSVM-PF ranking" in _rd("PREREG_FINEGRID2.md") and "6% point" in _rd("PREREG_FINEGRID2.md"),
         "4.2-5.8% sweep requested after inspecting earlier results (PREREG_FINEGRID3)": "after inspecting the existing" in _rd("PREREG_FINEGRID3_4p2_5p8.md"),
         "round two also listed 4.1% and 4.3% (PREREG_FINEGRID4.md)": "4.1%, 4.3%, 4.21%, 4.22%, and 4.23%" in _rd("PREREG_FINEGRID4.md"),
         "candidate list shaped by earlier results (PREREG_DLITE.md)": "candidate list" in _rd("PREREG_DLITE.md") and "shaped by earlier test-fold results" in _rd("PREREG_DLITE.md"),
         "no result file for 4.1% is shipped (4.3% repeats the 4.28% pattern)": not [f for f in os.listdir(RES) if f.startswith(("finegrid4_N0", "finegrid4_N4", "finegrid4_ckpt"))],
         "stress conditions were already run when the fine grids were planned (PREREG_FINEGRID.md)": "already frozen and run" in flat(_rd("PREREG_FINEGRID.md")),
         "the sweeps and stress conditions listed in the text have run files": all(os.path.exists(os.path.join(RES, f)) for f in (
             "phys_phase_b_noise0_runs.csv", "phys_phase_b_noise10_runs.csv", "phys_phase_b_noise20_runs.csv", "finegrid_N02_runs.csv",
             "finegrid_N04_runs.csv", "finegrid_N06_runs.csv", "finegrid_N08_runs.csv", "dlite_N30_runs.csv", "dlite_N40_runs.csv", "dlite_BND_runs.csv")),
         "the candidates of PF are EF, L8, J, M and JM (results/phase_a/phys2_selection.csv)":
             set(pd.read_csv(os.path.join(RES, "phase_a", "phys2_selection.csv")).columns[4:]) ==
             {"EF-GBTSVM", "EF-GBTSVM-L8", "EF-GBTSVM-J", "EF-GBTSVM-M", "EF-GBTSVM-JM"}}
print("Section 3.5: the statements about the earlier search are supported by the shipped protocol files:",
      ok(all(_prov.values()) and "as its planned primary model" in flat(src)
         and "The analysis script of the first full run on these features names EF-GBTSVM-PF" in flat(src)
         and "The candidate list of PF (EF, L8, J, M, JM) was likewise shaped by earlier test-fold results on an earlier feature set" in flat(src)
         and "According to the protocol files, sweeps at 0, 2, 4, 6, 8, 10 and 20\\%, the three stress conditions and a grid over 6.2\\%--7.8\\%" in flat(src)
         and "were run before the 4.2\\%--5.8\\% search was requested" in flat(src)
         and "listed thirty requests (twenty-eight distinct rates; 4.3\\% and 4.4\\% were each requested twice)" in flat(src)
         and "(our account; the repository does not record why)" in flat(src)
         and "(level on AUC with one classifier outside the twelve)" in flat(src)
         and "the first has no result in the repository, and the second flips the labels of the 4.28\\% pattern, whose result stands for it" in flat(src)
         and "that grid was added because PF ranked first at 6\\%" in flat(src), f"provenance {[k for k, v in _prov.items() if not v]}"))

# ---- 6e. Section 4.1: the accuracy-objective rerun covers six models; five are unchanged, HF-GBTSVM is not
_ao = {m: acc_obj.loc[m].round(2) for m in SIX}
_same = [m for m in SIX if m != "HF-GBTSVM" and all(f2(_ao[m][f"{k}_mean"]) == f2(g(m, "0%", f"{k}_mean")) for k in METRICS)]
_ro = pd.read_csv(os.path.join(RES, "accuracy_objective_0pct_six_models.csv"))
_perfold_same = all(
    abs(pf[(pf.model == m) & (pf.condition == "0%")].sort_values("run")[METRICS].values
        - _ro[_ro.model == m].sort_values("run")[METRICS].values).max() < 1e-4
    for m in _same)
print("Section 4.1: accuracy-objective rerun of six models; J, GBTSVM, EF-TSVM, RBF-SVM and the threshold are unchanged, HF-GBTSVM falls to 95.13, J stays ahead of the other five:",
      ok(set(_ro.model) == set(SIX) and len(_ro) == 24 and sorted(_same) == sorted(set(SIX) - {"HF-GBTSVM"}) and _perfold_same
         and f2(g("HF-GBTSVM", "0%", "ACC_mean")) == "96.47" and f2(_ao["HF-GBTSVM"]["ACC_mean"]) == "95.13"
         and all(_ao["EF-GBTSVM-J"]["ACC_mean"] > _ao[m]["ACC_mean"] for m in SIX if m != "EF-GBTSVM-J")
         and "For six of the models (J, GBTSVM, HF-GBTSVM, EF-TSVM, RBF-SVM and the single-feature threshold)" in flat(src)
         and "under a protocol whose SHA-256 file states that it was written before the fits" in flat(src)
         and "states that it was written before the fits, and an addendum on rank ties followed" in flat(src)
         and "five of them give the same per-fold results as the archived run (J: 97.21\\% ACC, 97.23\\% BACC, 97.19\\% F1 and 99.98\\% AUC)" in flat(src)
         and "and J remains ahead of the other five on ACC" in flat(src)
         and "The other six models (EF-GBTSVM, -W, -L, -A, -L8 and -PF) were not repeated" in flat(src),
         f"unchanged {_same}, rows {len(_ro)}"))

# ---- 6f. the raw run files hold more than the six tabulated models at most conditions (supplement, abstract, conclusion, README)
_five = {"EF-GBTSVM", "EF-GBTSVM-W", "EF-GBTSVM-L", "EF-GBTSVM-A", "EF-GBTSVM-L8"}
_runfiles = (["phys_phase_b_noise10_runs.csv", "phys_phase_b_noise20_runs.csv"] + [f"finegrid_N0{n}_runs.csv" for n in (2, 4, 6, 8)]
             + [f"finegrid2_N0{n}_runs.csv" for n in (62, 64, 66, 68, 70, 72, 74, 76, 78)]
             + [f"finegrid3_N0{n}_runs.csv" for n in (42, 44, 46, 48, 50, 52, 54, 56, 58)]
             + ["finegrid5_N437_runs.csv", "dlite_N30_runs.csv", "dlite_N40_runs.csv", "dlite_BND_runs.csv"])
_with_five = [f for f in _runfiles if _five <= set(pd.read_csv(os.path.join(RES, f)).model)]
print("Supplement: the raw run files hold rows of EF-GBTSVM, -W, -L, -A and -L8 at 18 of the 28 conditions other than 0% and 4.28%; the main text says six models are tabulated:",
      ok(len(_runfiles) == 28 and len(_with_five) == 18 and "at 18 of the other 28 conditions" in flat(sup)
         and flat(src).count("for the six of the twelve models that were run at every one of them") == 2, f"{len(_with_five)} of {len(_runfiles)}"))

# ---- 6g. further statements of Sections 4.1, 4.4 and 4.5 recomputed from the result files
rk = lambda m, c, met: int(fam[(fam.model == m) & (fam.condition == c)][f"{met}_rank"].iloc[0])
_ext = (all(rk("EF-TSVM", "4.28%", k) == 12 for k in ("ACC", "BACC", "F1")) and rk("EF-TSVM", "0%", "AUC") == 1
        and all(rk("SVM", "0%", k) == 12 for k in ("ACC", "BACC", "F1")))
print("Section 4.1: EF-TSVM is last on ACC, BACC and F1 at 4.28% and first on AUC at 0%; RBF-SVM is last on ACC, BACC and F1 at 0%:",
      ok(_ext and "EF-TSVM and RBF-SVM sit at the extremes of the pool" in flat(src), "extremes"))
_spread = cellacc["4.28%"].max(axis=1) - cellacc["4.28%"].min(axis=1)
_a_l8 = abs(pw("EF-GBTSVM-A", "4.28%") - pw("EF-GBTSVM-L8", "0%")).max()
print("Section 4.5 and 4.8: J has the narrowest per-cell spread of the twelve at 4.28% (1.79 points); EF-GBTSVM-A at 4.28% equals L8 at 0% in every fold:",
      ok(_spread.idxmin() == "EF-GBTSVM-J" and f2(_spread.min()) == "1.79" and _a_l8 < 1e-9
         and "reproduces, fold by fold, L8's test metrics at 0\\%" in flat(src), f"spread {_spread.round(2).to_dict()}, A-L8 deviation {_a_l8:.1e}"))
_dev = 0.0
for _m in [m for m in TWELVE if m not in ("EF-GBTSVM-PF", "Stump-fair")]:
    for _f in range(4):
        _z = np.load(os.path.join(RES, "rerun_preds", f"noise0_fold{_f}_{_m}.npz"))
        _ref = float(pf[(pf.model == _m) & (pf.condition == "0%") & (pf.run == _f)].ACC.iloc[0])
        _dev = max(_dev, abs(float((_z["y_true"] == _z["y_pred"]).mean()) * 100 - _ref))
print("Section 4.4: the saved 0% predictions of the ten fitted models reproduce the archived per-fold accuracies:",
      ok(_dev < 1e-5 and "come from a repeat of the 0\\% run" in flat(src), f"largest deviation {_dev:.2e}"))


# ---- final wording guard: the edited wording must be what is compiled (a regenerated supp.tex would silently revert it)
_mt = io.open("main.tex", encoding="utf-8").read()
_st = io.open("supp.tex", encoding="utf-8").read()
_hum = {"main abstract": "A battery-management system often has to call a cycle healthy or degraded" in _mt,
        "main conclusion": "first among the twelve classifiers" in _mt,
        "supplement intro": "This supplement sits behind the main paper" in _st,
        "supplement stress paragraph": "picks out the three stress conditions" in _st}
print("Final wording is what is compiled:", ok(all(_hum.values()), f"final wording {[k for k, v in _hum.items() if not v]}"),
      [k for k, v in _hum.items() if not v] or "")

# ---- 7. LaTeX and placement
doc = pymupdf.open("main.pdf")
txt = [p.get_text() for p in doc]
dflat = re.sub(r"\s+", " ", re.sub(r"-\s*\n\s*", "", "\n".join(txt)))
sys.argv = ["x"]
os.environ.setdefault("LAB_BASE", "main.tex")
import optimise_layout as O  # noqa: E402

r = O.measure(".")
print("LaTeX: 0 errors/overfull:", ok(r["bad"] == 0, "latex"), "| undefined refs:", ok(r["unres"] == 0, "unres"))
print(f"Pages: {r['pages']} (limit 18) ->", ok(r["pages"] <= 18, "pages"))
print("No float after the Conclusion heading:", ok(r["after"] == 0, "after"))
print("At most two figures per page:", ok(not r["many"], "many"))
print("No near-blank page:", ok(not r["blank"], "blank"), r["blank"] or "")
# requirement is that no page is figures-only (every figure/table page carries running text); flag only near-empty float pages
bw = r["bw"]
floaty_strict = [p for p in r["floaty"] if bw[p - 1] < 80]
print("No figures-only page (every figure/table page carries running text, >= 80 words):", ok(not floaty_strict, "floaty"), floaty_strict or "")
dense = [(p, bw[p - 1]) for p in r["floaty"]]
if dense:
    print("  (dense figure pages, 80-150 words, acceptable:", dense, ")")
caps = sorted({int(x) for tt in txt for x in re.findall(r"(?m)^Fig\. (\d+)\. ", tt)})
tcaps = sorted({int(x) for tt in txt for x in re.findall(r"(?m)^Table (\d+)\. ", tt)})
print("Main paper Figs 1..13 and Tables 1..6 numbered:", ok(caps == list(range(1, 14)) and tcaps == list(range(1, 7)), "numbering"), caps, tcaps)
labs = set(re.findall(r"\\label\{([^}]+)\}", src))
refs = set(re.findall(r"\\ref\{([^}]+)\}", src))
print("Every \\ref has a label (main):", ok(refs <= labs, "refs"), sorted(refs - labs) or "")
print("Abstract/Conclusion carry the twelve-model ranking:",
      ok("first of the twelve on all four metrics" in dflat and "first among the twelve classifiers" in dflat, "abs/conc"))
rp = r["refpage"]
late = []
for i, page in enumerate(doc):
    if i + 1 < rp:
        continue
    ycap = [bl[1] for bl in page.get_text("blocks") if re.match(r"(Fig\.|Table) \d+\. ", bl[4])]
    yref = [bl[1] for bl in page.get_text("blocks") if bl[4].strip().startswith("References")]
    if ycap and (i + 1 > rp or not yref or min(ycap) > min(yref)):
        late.append(i + 1)
print(f"No figure or table caption after the References heading (page {rp}):", ok(not late, "late"), late or "")

# supplement
slog = open("supp.log", errors="replace").read()
sdoc = pymupdf.open("supp.pdf")
stxt = "\n".join(p.get_text() for p in sdoc)
sfig = sorted(set(re.findall(r"Fig\. (S\d+)\.", stxt)))
stab = sorted(set(re.findall(r"Table (S\d+)\.", stxt)))
print("Supplement floats Figs S1-S3, Tables S1-S2:", ok(sfig == ["S1", "S2", "S3"] and stab == ["S1", "S2"], "supp floats"), sfig, stab)
print("Supplement 0 errors / overfull / undefined:", ok(not re.findall(r"^!", slog, re.M) and "Overfull" not in slog and "undefined" not in slog, "supp latex"))
words = [sum(len(s["text"].split()) for blk in p.get_text("dict")["blocks"] for l in blk.get("lines", []) for s in l["spans"] if s["size"] >= 9.5) for p in sdoc]
print("Every supplement page carries running text (>= 80 words):", ok(min(words) >= 80, "supp words"), words)
print()
print("FAILED CHECKS:" if FAIL else "ALL CHECKS PASSED", FAIL or "")
sys.exit(1 if FAIL else 0)
