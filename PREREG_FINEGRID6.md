# PREREG_FINEGRID6: within-family comparison of the nine granular-ball models at 0% and at the representative 4.28% pattern

Status: **post hoc, exploratory.** This run was requested after EF-GBTSVM-J and the 4.28%--4.36% noise point had
been selected and after their results had been inspected (see PREREG_FINEGRID5_4p24_4p40.md and the retrospective
selection history in the manuscript). Nothing here is a preregistered primary result. Written 2026-11-29, before any
model of this run was fitted; frozen by SHA-256 in `PREREG_FINEGRID6.sha256`.

## 1. Question

Among the nine EF-GBTSVM-family granular-ball models (EF-GBTSVM, -W, -L, -A, -L8, -J, -PF, GBTSVM, HF-GBTSVM),
how do the four-cell LOBO means and ranks of ACC, BACC, F1 and AUC compare at 0% training-label noise and at the
representative 4.28%--4.36% flip pattern (20, 20, 20, 21 flips)? The full eleven-model pool comparison (manuscript
Tables 5 and 6 and the figures built on them) is not touched; this is a second, separate comparison.

## 2. Models and where each number comes from

| Model | 0% | 4.28% pattern |
|---|---|---|
| EF-GBTSVM-J, GBTSVM, HF-GBTSVM | `results/phys_phase_b_noise0_runs.csv` (Phase B) | `results/finegrid5_N428_runs.csv`, **not re-run** |
| EF-GBTSVM, -W, -L, -A, -L8 | `results/phys_phase_b_noise0_runs.csv` (Phase B) | **new run, this protocol** (`run_finegrid6.py`) |
| EF-GBTSVM-PF | per-fold selection, reconstructed | per-fold selection, reconstructed |

EF-GBTSVM-PF is not a separately fitted model. As in every earlier phase (Phase B, finegrid, finegrid2) it is
defined as the per-fold selection recorded in `results/phase_a/phys2_selection.csv`: L8 on folds 0, 2, 3
(held-out B0005, B0007, B0018) and J on fold 1 (held-out B0006). Its rows are copied from the L8 and J rows of the same
condition; no fit is made for PF. The five new fits are therefore EF-GBTSVM, -W, -L, -A and -L8, each on four folds
(20 fits); PF at 4.28% follows from the L8 rows of this run and the J rows of finegrid5.

## 3. Fixed protocol of the new run (identical to run_finegrid5.py)

- Data `data/nasa_battery_phys.csv` (four NASA cells, 636 cycles, 12 loaded-discharge features), label degraded when
  SOH < 0.80; leave-one-battery-out outer folds; training folds of 468, 468, 468 and 504 cycles.
- Flips: unchanged `flip_labels`, rate 0.0428, `np.random.RandomState(1000 + fold)`, giving 20, 20, 20 and 21
  flips; test labels are never flipped. These are the flips of finegrid5's N428 run.
- Seeds: `seed = fold` for the model and the search, as in finegrid5.
- Models, grids and tuning budget from `build_models(seed, None, "equal")`: randomised search of
  `min(150, |grid|)` candidates, `GroupKFold(min(5, number of training cells))` inner folds, scorer balanced accuracy,
  `StandardScaler` in the pipeline, refit of the best parameters on the whole training part.
- Metrics from `metrics()`: ACC, BACC, F1, AUC (as percentages), plus the other columns that function returns.
- `--n-jobs` changes only parallelism; the search is seeded.
- The frozen-file list and hashes are those of `run_finegrid5.py` (`FROZEN`), checked by the runner before it starts;
  the runner also refuses to start if `PREREG_FINEGRID6.md` or `run_finegrid6.py` differs from the hash in
  `PREREG_FINEGRID6.sha256`.

## 4. Analysis (fixed before the run)

- Per model and condition: mean and sample standard deviation (ddof = 1) over the four held-out cells of ACC, BACC, F1
  and AUC, from the unrounded per-fold values.
- Nine-model ranks per metric and condition: descending means, competition ranking with ties sharing the lowest
  rank (`method="min"`) on the unrounded means, as in the manuscript's eleven-model ranks.
- Both conditions are reported in full for all nine models, whatever the outcome. If EF-GBTSVM-J is not rank 1 on a
  metric, that is reported as it stands.
- 0% for the supplement: the seventeen-model table of the Phase-B comparison (ACC, BACC, F1, AUC with
  standard deviations and seventeen-model ranks) from `results/phys_phase_b_noise0_runs.csv` and the PF reconstruction,
  ranked by the same rule.

## 5. What may be claimed

Descriptive statements about this nine-model family at these two conditions only. The 4.28% pattern is one flip
realization shared by the nine requested rates 4.28%--4.36%, the focal model and the point were selected post hoc, and four cells
do not support an inferential claim. A within-family rank 1 is not a ranking among all eleven models; the full-pool
ranks (Tables 5 and 6) are quoted beside it wherever it is mentioned.

## 6. Stopping rule and what will not change

One run per model and fold; no repetition, no change of grid, budget, seed, metric or rank rule after results are
seen. Existing manuscript tables, figures and the supplementary material of v6 to v8 are not altered by this run.

## 7. Outputs

`run_finegrid6.py`, `results/finegrid6_N428_runs.csv`, `results/finegrid6_ckpt/`, `finegrid6_analysis.py`,
`results/finegrid6_family9_per_fold.csv`, `results/finegrid6_family9_summary.csv` (means, standard deviations and
ranks, both conditions), `results/finegrid6_seventeen_0pct.csv`, and this file.
