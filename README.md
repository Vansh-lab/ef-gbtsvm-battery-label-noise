# EF-GBTSVM-J under retrospective label noise: battery degradation classification on NASA cells

Code, recorded results and the final paper **"A Leakage-Audited Battery Study of EF-GBTSVM-J under Retrospective Label Noise"**
(Vansh Sachan, Faculty of Technology, University of Delhi).

The EF-GBTSVM models are an independent re-implementation inspired by Quadir et al. [1]; this work is not affiliated with the
original authors. No file from their repository is included (their code is at <https://github.com/mtanveer1/EF-GBTSVM>).

## The paper

| | PDF | Word |
|---|---|---|
| Paper | [`paper/EF-GBTSVM-J_final_paper.pdf`](paper/EF-GBTSVM-J_final_paper.pdf) | [`paper/EF-GBTSVM-J_final_paper.docx`](paper/EF-GBTSVM-J_final_paper.docx) |
| Supplementary material | [`paper/EF-GBTSVM-J_final_paper_supplementary.pdf`](paper/EF-GBTSVM-J_final_paper_supplementary.pdf) | [`paper/EF-GBTSVM-J_final_paper_supplementary.docx`](paper/EF-GBTSVM-J_final_paper_supplementary.docx) |

The LaTeX source, the figures and tables it uses and the scripts that regenerate and check them are in [`paper/source/`](paper/source).

## What the paper does

- **Data.** Four NASA PCoE cells (B0005, B0006, B0007, B0018; 636 discharge cycles). A cycle is *degraded* when its state of health is
  below 0.80. B0005, B0006 and B0007 share identical discharge-time vectors, so whole-record timing summaries are excluded and twelve
  loaded-discharge features are used (six raw, six relative to each cell's label-free first cycle).
- **Evaluation.** Leave-one-battery-out: each cell is the test set once. Hyper-parameters are tuned by randomised search
  (min(150, grid size) candidates, the same cap of 150 for every model) with battery-grouped inner folds and balanced-accuracy scoring.
  Label noise is injected as exact-count symmetric flips into the training labels only; test labels stay clean.
- **Twelve classifiers.** Nine granular-ball models (EF-GBTSVM-J&dagger;, -PF, -L8, -W, -L, -A, EF-GBTSVM, HF-GBTSVM, GBTSVM), a
  sample-level enhanced twin SVM without balls (EF-TSVM), an RBF-kernel SVM and a single-feature threshold. EF-GBTSVM-J&dagger; adapts
  the granular-ball purity from a training-only out-of-fold 5-nearest-neighbour disagreement estimate.
- **Conditions.** Clean labels, and one flip pattern: the nominal rates 4.28%-4.36% all give the same integer flip counts
  (20, 20, 20 and 21 per fold) and are therefore one pattern, not nine replications. The supplement lists all thirty recorded noise
  conditions for the six models that were run at every one of them.

## Results (Table 5 of the paper)

Mean ± standard deviation over the four held-out cells, with the rank among the twelve models in parentheses (ties share the lowest
rank). Regenerated from the raw per-fold results by `python reproduce_paper_results.py`.

| Model | 0% ACC | 0% BACC | 0% F1 | 0% AUC | 4.28%* ACC | 4.28%* BACC | 4.28%* F1 | 4.28%* AUC |
|---|---|---|---|---|---|---|---|---|
| **EF-GBTSVM-J†** | **97.21±3.34 (1)** | **97.23±3.00 (1)** | **97.19±3.51 (1)** | **99.98±0.03 (3)** | **98.47±0.99 (1)** | **97.87±1.84 (1)** | **97.73±1.96 (1)** | **99.99±0.03 (1)** |
| EF-GBTSVM-PF | 95.25±3.11 (7) | 95.24±2.45 (5) | 93.57±6.03 (7) | 99.59±0.75 (8) | 92.90±11.45 (9) | 92.03±13.12 (9) | 89.04±18.12 (10) | 99.97±0.04 (2) |
| EF-GBTSVM-L8 | 95.10±2.97 (10) | 95.03±2.32 (8) | 93.45±5.92 (10) | 99.60±0.76 (6) | 92.90±11.45 (9) | 92.03±13.12 (9) | 89.04±18.12 (10) | 99.97±0.04 (2) |
| EF-GBTSVM-W | 95.25±3.11 (7) | 95.24±2.45 (5) | 93.57±6.03 (7) | 99.59±0.75 (8) | 95.33±2.91 (2) | 95.16±2.44 (2) | 93.73±5.95 (2) | 99.59±0.75 (6) |
| EF-GBTSVM-L | 95.25±3.11 (7) | 95.24±2.45 (5) | 93.57±6.03 (7) | 99.59±0.75 (8) | 95.33±2.91 (2) | 95.16±2.44 (2) | 93.73±5.95 (2) | 99.59±0.75 (6) |
| EF-GBTSVM-A | 95.73±2.47 (6) | 94.56±2.90 (10) | 94.35±3.80 (6) | 99.98±0.03 (3) | 95.10±2.97 (4) | 95.03±2.32 (4) | 93.45±5.92 (4) | 99.60±0.76 (5) |
| EF-GBTSVM | 94.83±3.68 (11) | 94.97±3.18 (9) | 93.29±6.32 (11) | 99.60±0.76 (6) | 94.12±8.24 (8) | 92.91±9.21 (8) | 91.43±11.80 (8) | 99.50±0.97 (8) |
| HF-GBTSVM | 96.47±2.92 (4) | 95.76±2.72 (2) | 95.79±3.29 (2) | 99.99±0.02 (2) | 94.60±8.08 (7) | 93.52±9.02 (6) | 92.19±11.38 (7) | 99.09±1.78 (9) |
| GBTSVM | 96.43±2.53 (5) | 94.44±4.54 (11) | 94.69±5.31 (5) | 99.96±0.05 (5) | 94.64±7.68 (6) | 94.34±8.92 (5) | 92.21±10.74 (6) | 99.97±0.04 (4) |
| EF-TSVM | 96.67±1.16 (3) | 95.34±2.83 (4) | 95.29±3.50 (3) | 100.00±0.01 (1) | 83.28±22.22 (12) | 84.57±17.59 (12) | 79.56±25.31 (12) | 82.94±32.15 (12) |
| RBF-SVM | 86.61±23.25 (12) | 88.29±17.83 (12) | 83.18±27.74 (12) | 99.12±1.71 (11) | 90.87±11.40 (11) | 90.96±9.07 (11) | 90.05±9.76 (9) | 98.92±2.12 (10) |
| Single-feature threshold | 96.94±1.97 (2) | 95.47±4.44 (3) | 95.25±5.19 (4) | 95.47±4.44 (12) | 94.86±3.56 (5) | 93.10±4.95 (7) | 92.53±5.90 (5) | 93.10±4.95 (11) |

&dagger; focal model, chosen after earlier results had been inspected. \* the 4.28% columns stand for the whole 4.28%-4.36% flip pattern.
EF-GBTSVM-W and -L returned identical results in every fold, and EF-GBTSVM-PF (the per-fold selection of L8 and J) coincides with
them at 0%. The single-feature threshold's AUC equals its balanced accuracy, because a rule with one split yields only two score values,
so its AUC rank is not comparable with the others.

- On clean labels EF-GBTSVM-J&dagger; ranks first of the twelve on accuracy, balanced accuracy and F1 and joint third on AUC (level with
  EF-GBTSVM-A at 99.98%, behind EF-TSVM at 100.00% and HF-GBTSVM at 99.99%). At the 4.28% pattern it ranks first on all four metrics.
- These are descriptive ranks on four cells. **The focal model and the 4.28% pattern were chosen after results had been inspected, so
  the paper makes no confirmatory or general claim of superiority.** Across all thirty recorded conditions (supplement) the accuracy of
  EF-GBTSVM-J&dagger; ranges from 63.95% under boundary-concentrated noise, where it is the lowest of the six models, to 98.47% at the 4.28%
  pattern; the 4.28% result is one point of that record.

## Reproduce the paper's results

### 1. One command (no NASA data needed)

```
pip install numpy pandas
python reproduce_paper_results.py
```

Starting from the raw per-fold run files the experiments wrote, it recomputes every mean, standard deviation and rank of Table 5,
rebuilds the thirty-condition record of the supplement, and compares both with the summaries shipped in `results/` **and with the LaTeX
tables the paper prints, number by number** (288 + 360 numbers), together with the statements the text makes about them (the ranks
of the abstract, the counts of the supplement, the accuracy-objective rerun, and the account of how the 4.28% pattern was found in
Section 3.5). It prints Table 5 and every check, and ends with `RESULT: 17 of 17 checks passed`; the exit status is non-zero if any
number differs. `--markdown` also prints Table 5 as Markdown and `--save DIR` writes the regenerated tables (Table 5 and the
thirty-condition record) as CSV.

### 2. Rebuild the paper

```
pip install -r requirements.txt                 # matplotlib, scikit-learn, pymupdf and python-docx are needed here; pdflatex with elsarticle
cd paper/source
python make_twelve.py                           # tables/tab_twelve.tex (Table 5) from results/finegrid6_twelve_summary.csv
python make_results_figures.py                  # Figs. 9-13 and Fig. S3 from the results (and the saved 0% predictions); also tables/confusion_0pct_counts.csv, runtime_gap_values.csv
python make_supplement.py                       # Figs. S1-S2 and Tables S1-S2 from results/paper_all_conditions_six_models.csv; also tables/supp_facts.json
python make_diagrams.py                         # Fig. 1 (workflow) and Fig. 7 (EF-GBTSVM-J architecture), drawings only
pdflatex main.tex && pdflatex main.tex && pdflatex main.tex     # the paper      -> paper/source/main.pdf (three passes settle the references)
pdflatex supp.tex && pdflatex supp.tex && pdflatex supp.tex     # the supplement -> paper/source/supp.pdf
python verify_paper.py                          # every printed number against the result files, wording, layout and placement checks
python build_word.py main                       # word/EF-GBTSVM-J_final_paper.docx (python build_word.py supp for the supplement)
python verify_word.py word/EF-GBTSVM-J_final_paper.docx main.tex     # the Word file against the LaTeX source
python verify_word.py word/EF-GBTSVM-J_final_paper_supplementary.docx supp.tex
```

The PDFs and Word files in `paper/` were built this way and copied from `paper/source/`. Figs. 2, 4-6 and 8 are computed from the NASA
recordings and the feature file derived from them, neither of which is redistributed, and Fig. 3 is a conceptual drawing; all of them
are shipped as PDFs in `paper/source/figures/`; the scripts that drew them are not shipped. `legibility.py`, `supp_legibility.py`
(lettering size) and `overlap_scan.py` (text overlap; on the shipped paper it reports 11 known false positives, 3 from labels and subscripts in Fig. 3 and
8 from the rotated tick labels of Fig. 5, and exits with status 1) check the figures and pages. `optimise_layout.py` is the float-placement search that laid out Section 4; it rewrites `main.tex` in
place, so keep a copy. A rebuild regenerates the figure PDFs with new embedded dates (compare them by rendering, not by bytes).

### 3. From the raw experiments (NASA data required, hours of CPU time)

Put `B0005.mat`, `B0006.mat`, `B0007.mat` and `B0018.mat` from the NASA PCoE repository in `data/raw/` (see *Data*), then, in this order:

```
python prep_nasa_battery.py data/raw/B0005.mat data/raw/B0006.mat data/raw/B0007.mat data/raw/B0018.mat --out data/nasa_battery.csv
python prep_phys_features.py data/raw/B0005.mat data/raw/B0006.mat data/raw/B0007.mat data/raw/B0018.mat --out data/nasa_battery_phys.csv
python phase_a_inner_cv.py --data data/nasa_battery_phys.csv --name phys2         # per-fold selection that defines EF-GBTSVM-PF (rewrites results/phase_a/phys2_*.csv, see the note below)
for noise in 0.0 0.1 0.2; do                                                       # the clean-label run (and 10%, 20%)
  python run_experiments.py --data data/nasa_battery_phys.csv --noise $noise --n-iter 150 --grids equal --n-jobs 4 --group-col battery --name phys_phase_b --out results/
done
python save_stump_runs.py                                                          # the single-feature threshold at 0%, 10% and 20%
python phase_b_train_gap.py                                                        # training-minus-test gap of the ten fitted models
python run_dlite.py                                                                # 30%, 40% and boundary-concentrated noise
python run_finegrid.py ; python run_finegrid2.py ; python run_finegrid3.py        # 2-8%; 6.2-7.8% and 4.2-5.8% (post hoc, exploratory)
python run_finegrid5.py N428 N437 ; python run_finegrid6.py                       # the 4.28% pattern; EF-GBTSVM family at 4.28%
python rerun_save_predictions.py 0.0 ; python run_nasa_0_acc_rank.py              # saved 0% predictions; accuracy-objective rerun
python finegrid6_twelve.py ; python check_finegrid6_refit.py                       # Table 5 data; refit check
python make_all_conditions_record.py && python reproduce_paper_results.py        # the record; also the six-model accuracy-objective extract from results/nasa_0_accobjective/
```

`run_finegrid*.py` and `run_dlite.py` check the SHA-256 of the code and the feature file they depend on against the values written into
the script (the hashes that `PREREG_FINEGRID.md`, `PREREG_FINEGRID2.md` and `PREREG_DLITE.md` record) and stop on a mismatch;
`run_finegrid6.py` also checks its own protocol file and itself against `PREREG_FINEGRID6.sha256`. These hashes are those of the files as
written on Windows (CRLF line endings): on Linux or macOS convert a rebuilt `data/nasa_battery_phys.csv` to CRLF before running
`run_dlite.py` or `run_finegrid*.py`, and keep the shipped `results/phase_a/phys2_selection.csv` instead of regenerating it
(`.gitattributes` keeps its bytes), or the runners stop with "frozen file changed". Most scripts' docstrings list their
inputs and outputs. Versions used: Python 3.13.9, numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, scikit-learn 1.8.0, cvxopt 1.3.3,
xgboost 3.1.3 (imported by the unmodified runner `run_experiments.py`); `requirements.txt` pins them. On Windows set
`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` and run one experiment at a time.

`data/nasa_battery.csv` (first command) is an intermediate: whole-record features that the paper does not use, read by
`prep_phys_features.py` only to check rows, battery order and labels; every result is computed from `data/nasa_battery_phys.csv`.

## Repository contents

| Path | What it is |
|---|---|
| `paper/` | The final paper and its supplement (PDF and Word), and `paper/source/` (LaTeX source, figures, tables and the scripts that regenerate and check them) |
| `reproduce_paper_results.py` | One command that regenerates and checks the paper's numbers (see above) |
| `requirements.txt`, `LICENSE`, `.gitignore`, `.gitattributes` | Pinned library versions; the MIT licence; files that are not tracked (build products and raw-experiment outputs outside the paper); files whose bytes must not change (see *About the recorded files*) |
| `efgbtsvm/` | The re-implementation: granular balls, random hidden-layer features, linear twin SVM, noise-adaptive purity |
| `prep_nasa_battery.py`, `prep_phys_features.py` | Feature files from the NASA recordings (the twelve loaded-discharge features) |
| `run_experiments.py`, `phase_a_inner_cv.py`, `phys_stump.py`, `save_stump_runs.py` | Leave-one-battery-out runner with equal tuning budgets; per-fold variant selection (EF-GBTSVM-PF); the single-feature threshold and its saved runs |
| `run_finegrid*.py`, `run_dlite.py`, `run_nasa_0_acc_rank.py`, `rerun_save_predictions.py` | The noise conditions of the supplement; the accuracy-objective rerun; the saved 0% predictions |
| `finegrid6_twelve.py`, `finegrid6_analysis.py`, `check_finegrid6_refit.py`, `make_all_conditions_record.py`, `phase_b_train_gap.py` | Table 5 data and its refit check; the thirty-condition record and the six-model accuracy-objective extract; the training-minus-test gap |
| `phase_b_analysis.py` | Kept byte-identical because the runners check its hash; not part of the pipeline (see below). Its docstring, which cites the unshipped `REPORT.md` (no file here verifies the claim), is the author's statement, cited in Section 3.5 of the paper, that EF-GBTSVM-PF was the planned primary model of the first full run on the twelve features (Phase B) |
| `PREREG_*.md`, `PREREG_FINEGRID6.sha256`, `PREREG_FINEGRID6_ADDENDUM.sha256`, `prereg/` | The protocols written for the runs after Phase B (some carry a date of their own, see below), the hash files of the last protocol and of its addendum, and the earlier versions of the stress-condition runner (`run_dlite_v1_reconstructed.py` is a reconstruction of the first) |
| `results/` | Raw per-fold runs of the experiments (of the accuracy-objective rerun only the extract of its six paper models), fold checkpoints and run logs; the saved 0% predictions; the files the paper's tables are built from (`finegrid6_twelve_*.csv`, `paper_all_conditions_six_models.csv`, `accuracy_objective_0pct_six_models.csv`, `phys_stump_fair_runs.csv`, `phase_b_train_gap.csv`) |

## About the recorded files

- **Raw run files.** `results/*_runs.csv`, the fold checkpoints (`results/finegrid_ckpt/`, `finegrid2_ckpt/` and `dlite_ckpt/`) and the
  logs are what the runners wrote. A runner fits every model of its experiment and prints a progress line for each, so besides the
  twelve models of the paper these files also hold rows of other classifiers from the earlier comparisons that Section 3.5 of the paper
  mentions, and rows of the paper's five family variants (EF-GBTSVM, -W, -L, -A, -L8) at 18 of the 28 conditions other than 0% and
  4.28%, where the supplement reports only six models. The paper's tables and figures do not use those rows, and no table in this repository ranks them. One script reads them for a single purpose: check [4] of `reproduce_paper_results.py` reproduces what
  Section 3.5 says about the earlier comparison (how often EF-GBTSVM-J led among all the models fitted then). The all-classifier summary
  tables that `run_experiments.py` printed at the end of each noise level were removed from `results/phys_phase_b.log`; its per-run lines
  remain, and running `run_experiments.py` again prints those tables on the terminal. `rerun_save_predictions.py` and
  `run_nasa_0_acc_rank.py` likewise fit more models than the paper uses: only the saved predictions of the paper's ten fitted models
  are shipped, the summary that `run_nasa_0_acc_rank.py` prints is restricted to the six models of the paper that the rerun contains,
  and `accuracy_objective_0pct_six_models.csv` is the six-model extract of that rerun (the other six models of the paper, EF-GBTSVM,
  -W, -L, -A, -L8 and -PF, were not part of it), whose full output (`results/nasa_0_accobjective/`) is not shipped.
- **Re-running.** The raw experiments also write files that are not part of the paper and are excluded by `.gitignore`:
  `results/phys_phase_b_noise*_summary.csv` (all-classifier summary tables), `results/rerun_preds/noise*_runs.csv` and `cv_*.csv`, the
  predictions of the classifiers outside the paper in `results/rerun_preds/`, the checkpoints of `run_finegrid3.py`, `run_finegrid4.py`,
  `run_finegrid5.py` and `run_finegrid6.py`, the run files of `run_finegrid4.py` (`results/finegrid4_N*_runs.csv`) and
  `results/nasa_0_accobjective/`. Do not run `phase_b_analysis.py`: it is kept unchanged only because the later runners check its hash,
  and it writes and prints rankings of every classifier of the first full run, which are not the paper's (its outputs
  `results/phase_b_per_fold.csv`, `phase_b_summary_table.csv`, `phase_b_stats.txt` and `phase_b_claims.txt` are excluded as well).
- **Phase A.** `results/phase_a/` holds the inner-cross-validation scores of the five candidates of EF-GBTSVM-PF (EF-GBTSVM, -L8, -J and
  the two mass-weighted variants M and JM, which are not among the twelve) and of two reference models (RBF-SVM and a one-feature rule);
  `phys2_selection.csv` is the per-fold choice that defines EF-GBTSVM-PF (L8, J, L8, L8). In that inner cross-validation (mean
  balanced accuracy on the flipped labels) the one-feature rule scored higher than the best candidate in all four folds and RBF-SVM in
  three; the references did not enter the selection.
- **Protocols.** `PREREG_*.md` are the plans written for the runs after Phase B (there is none for Phase A, for Phase B itself or for
  `rerun_save_predictions.py`; the words "pre-registered" in `phase_b_analysis.py` and "fixed before running" in `phase_a_inner_cv.py`
  rest on `REPORT.md`, which is not shipped). Five of the nine carry a date (`PREREG_DLITE.md`,
  `PREREG_FINEGRID.md`, `PREREG_FINEGRID2.md`, `PREREG_FINEGRID6.md` and its addendum); `PREREG_FINEGRID3_4p2_5p8.md`,
  `PREREG_FINEGRID4.md`, `PREREG_FINEGRID5_4p24_4p40.md` and `PREREG_NASA_0_ACC_RANK.md` carry none. The dates that exist are the
  files' own statements; no independent timestamp backs them. Only `PREREG_FINEGRID6.md` and its addendum have hash files (`PREREG_FINEGRID6.sha256`,
  `PREREG_FINEGRID6_ADDENDUM.sha256`); `run_finegrid6.py` checks the first at start, and the addendum says that run had already started
  when it was written and that no result file had been read. The protocols date from when the project still compared more classifiers and still planned
  summary and ranking tables over all of them (scripts and tables that are not shipped), so they mention other classifiers, earlier
  manuscript versions, output files and a "Phase C" on the same four cells (`PREREG_DLITE.md`) that are not in this repository. They are kept as written (apart from the edits listed below),
  and so are the files whose hashes the runners check: `run_experiments.py`, `phys_stump.py`, `phase_b_analysis.py`, `efgbtsvm/` and
  `results/phase_a/phys2_selection.csv` are byte-identical to the frozen versions (`.gitattributes` stops Git from converting the line
  endings of these and of `prereg/`, two of whose files carry the SHA-256 prefix of their bytes in their names). Comments and docstrings of the frozen
  files and the protocols refer to a project notebook (`REPORT.md`), to another dataset (a usage example of `run_experiments.py`, one
  line of `PREREG_FINEGRID.md`) and to external-validation routes on other cells or datasets that the protocols describe as closed
  (`PREREG_DLITE.md`, `PREREG_FINEGRID.md`, `PREREG_FINEGRID2.md`); none of them is part of this repository. `phys_stump.py` records that the single-feature threshold's inner cross-validation was changed once, from
  stratified folds scored by accuracy to battery-grouped folds scored by balanced accuracy, the protocol of every other model.
- **File names.** *Phase B* (`phys_phase_b_*`): the first full run, at 0%, 10% and 20% label noise; the clean-label column of Table 5
  comes from it. *finegrid*: the fine grids at 2-8% (`run_finegrid.py`), 6.2-7.8% (`run_finegrid2.py`) and 4.2-5.8% (`run_finegrid3.py`),
  the 4.28% and 4.37% patterns (`run_finegrid5.py`) and the EF-GBTSVM family at 4.28% (`run_finegrid6.py`). *D-lite*: the three stress
  conditions, 30%, 40% and boundary-concentrated noise (`run_dlite.py`; its logs record a first run that stopped with an error, and the
  runs that were started again afterwards).
- **Identical rows.** Some rows of Table 5 coincide: EF-GBTSVM-W and -L give identical results in every fold at both conditions;
  EF-GBTSVM-PF equals them at 0% and equals EF-GBTSVM-L8 at 4.28%; EF-GBTSVM-A at 4.28% equals EF-GBTSVM-L8 at 0% in every fold and
  metric (`check_finegrid6_refit.py` refits two folds of both and reproduces the recorded values; its output is
  `results/finegrid6_refit_check.out`).
- **The 4.21%-4.23% round.** `PREREG_FINEGRID4.md` and `run_finegrid4.py` belong to the second round of the search described in
  Section 3.5 of the paper. 4.21%-4.23% flip exactly the labels that 4.2% flips (`results/finegrid4_NOTE.md`), so nothing new was
  fitted for them. The protocol also planned 4.1% and 4.3%. No result file exists for 4.1% in this repository (a 4.1% run was started;
  its log, which is not shipped, records only the first model of the first fold); 4.3% is one of the nine
  nominal rates 4.28%-4.36% that flip the same labels, so the result of that pattern is its result and no separate file for it exists here. Do not run `run_finegrid4.py`: its docstring is nearly a copy of `run_finegrid3.py`'s (it even cites
  `PREREG_FINEGRID3_4p2_5p8.md`), and it would fit all five of its conditions (4.1%, 4.3%, 4.21%, 4.22% and 4.23%). The docstrings of
  `run_finegrid3.py` and `run_finegrid4.py` say that the full model pool is retained; the code fits a compact pool (five of the paper's
  models, five classifiers outside it, the single-feature threshold and its oracle variant), so the 4.2%-5.8% files hold none of the
  five family variants.
- **Edits made when the repository was reduced to this paper.** Besides the files that were removed (earlier drafts and notebooks,
  analysis scripts and summary tables that ranked all classifiers): the Windows user name inside file paths of three of the four
  stress-condition logs was replaced by `<user>`; the all-classifier summary blocks were removed from `results/phys_phase_b.log` (a
  one-line placeholder marks each);
  `results/finegrid4_NOTE.md` no longer states a rank among the 11 classifiers of that time, and its closing sentence (the 4.1% and 4.3%
  comparisons were "not yet complete") now says that no result files for them are part of this repository (its flip-count arithmetic
  is unchanged);
  `PREREG_FINEGRID5_4p24_4p40.md` lost twelve stray lines (a copied docstring and a command fragment) above its title; the reporting
  step of `run_nasa_0_acc_rank.py` was restricted to the six models of the paper that the rerun contains; `phase_b_train_gap.csv` and its script keep only
  the rows of the paper's ten fitted models (the retained rows are unchanged); usage lines that advertised other experiments were
  removed from the docstrings of `prep_nasa_battery.py` and `phase_a_inner_cv.py`. No recorded result was altered.

## Data

The NASA PCoE Battery Data Set [2] is not redistributed here, and neither are the processed CSVs: the data.nasa.gov catalogue record lists
its licence as "not specified". Download `B0005.mat`, `B0006.mat`, `B0007.mat` and `B0018.mat` from the NASA PCoE data set repository
(item 5, "Battery Data Set", <https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/>)
into `data/raw/`. The repository asks publications that use its data to acknowledge the data donors; the citation it gives is [2].

## Citation and licence

If you use this code, please cite the paper, the original method [1] and the data set [2]. The code in this repository is MIT-licensed
(see `LICENSE`); the NASA data and the original EF-GBTSVM code are not part of it and are not covered by that licence.

## References

1. A. Quadir, M. Sajid, M. Tanveer and P. N. Suganthan, "Enhanced feature based granular ball twin support vector machine,"
   arXiv:2410.05786, 2024 (v2, Feb. 2025). <https://arxiv.org/abs/2410.05786>. Authors' code: <https://github.com/mtanveer1/EF-GBTSVM>.
2. B. Saha and K. Goebel, "Battery data set," NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA, 2007.
