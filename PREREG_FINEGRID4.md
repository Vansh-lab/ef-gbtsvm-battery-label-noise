# Preregistered protocol: bounded exploratory scan at 4.1%, 4.3%, and 4.21%–4.23%

This finite scan was specified after inspection of previous runs, so it is post-hoc and exploratory. It does not support confirmatory claims. The already-completed 4.0% result is reused; the five new conditions are exactly 4.1%, 4.3%, 4.21%, 4.22%, and 4.23%.

## Fixed protocol

- NASA four-cell loaded-discharge dataset and the existing 12 physics-guided features.
- Same four leave-one-battery-out folds; flip training labels only, with the frozen fold-specific random seeds and flip routine. Test labels remain unchanged.
- Same 11-model ranking pool: EF-GBTSVM-J, GBTSVM, HF-GBTSVM, EF-TSVM, TSVM, SVM, RVFL, RandomForest, MLP, XGBoost, and Stump-fair. Stump-oracle is excluded because it uses oracle label information.
- Same equal 150-candidate tuning budget where available, battery-grouped inner CV, balanced-accuracy tuning score, preprocessing, metrics, and model grids. Parallel worker count may be lowered for runtime stability; it does not change the candidate budget or scoring protocol.
- Rank ACC, BACC, F1, and AUC by mean over the four held-out cells, descending, within this 11-model pool. Report every condition whether favorable or unfavorable.

This scan ends after the five listed conditions, regardless of the resulting ranks. No data, model, metric, split, or result may be altered to obtain rank 1. Any best observed condition is post-hoc and must be labeled exploratory; it cannot replace a preregistered primary noise condition.

Outputs: `run_finegrid4.py`, `results/finegrid4_*`, and this protocol file. Previous result files and manuscript remain untouched.
