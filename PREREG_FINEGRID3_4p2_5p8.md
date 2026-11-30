# Exploratory protocol: fine noise sweep, 4.2%–5.8%

Recorded before running the requested sweep. The user requested 0.2 percentage-point steps after inspecting the existing 0%, 2%, 4%, 6%, 8%, 10%, 20% and 6.2%–7.8% results. This makes the present sweep post-hoc and exploratory.

## Fixed conditions and analysis

- New noise conditions: 4.2, 4.4, 4.6, 4.8, 5.0, 5.2, 5.4, 5.6, and 5.8%. Existing 6.0% results are reused; they are not rerun.
- Dataset/features: existing NASA four-cell LOBO set and 12 physics-guided features.
- Split: same four leave-one-battery-out folds. Identical symmetric label flips are injected into training labels only, using the existing fold-specific seeds and flip routine. Test labels remain untouched.
- Models: the same fixed 11-model compact comparison used in the revised paper: EF-GBTSVM-J, GBTSVM, HF-GBTSVM, EF-TSVM, TSVM, SVM, RVFL, RandomForest, MLP, XGBoost and Stump-fair, evaluated at every new condition. Same equal search budget (150 candidates where available), inner battery-grouped CV, balanced-accuracy tuning score, preprocessing, metrics, seeds and code hashes as Phase F. No model or grid is changed.
- Ranking: report means and descriptive ranks for ACC, BACC, F1 and AUC within the fixed 11-model pool. Existing 17-model records remain separate and will not be mixed into the new-noise comparison. The denominator will be printed next to every rank.
- Selection/claims: the sweep and any best-noise point selected from it are post-hoc. Report all nine conditions, including non-leading results. A rank within the reduced 11-model set is not comparable to a rank among all 17. No claim of general superiority or confirmatory evidence follows from choosing the best observed noise level.
- Outputs: new files only (`results/finegrid3_*`); do not overwrite previous experiment outputs or the manuscript.

The run uses `run_finegrid.py` unchanged in tuning, flip and scoring logic; `run_finegrid3.py` filters its frozen model set to the already-declared 11 compact-comparison entries, and changes only the requested noise rates, output/checkpoint names and the integer storage unit (tenths of a percentage point). The new script reuses the frozen-file hash checks from Phase F.
