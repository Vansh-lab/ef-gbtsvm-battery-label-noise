# Post-hoc 0% NASA LOBO comparison with a common ACC tuning objective

This finite analysis responds to the request to try one accuracy-focused method. Previous results on these cells have already been inspected, so this is post-hoc exploratory work, not confirmatory testing. No data row, label, feature, outer fold, metric, or comparator will be removed or changed to obtain a desired rank.

## Frozen protocol

- Data: existing NASA feature CSV, 636 observations, 12 features, four cells B0005/B0006/B0007/B0018; 0% injected label noise.
- Outer evaluation: leave one entire battery out, with each held-out battery evaluated once.
- Model pool: EF-GBTSVM-J, GBTSVM, HF-GBTSVM, EF-TSVM, TSVM, SVM, RVFL, RandomForest, MLP, XGBoost, and Stump-fair (11 models).
- Tune every learned model using the same `equal` parameter grids, up to 150 randomized candidates, GroupKFold over the three outer-training cells, and ordinary accuracy as the tuning objective.
- Select Stump-fair's single feature using the same training-only GroupKFold accuracy objective; fit the stump on the three outer-training cells and evaluate on the untouched test cell.
- Report ACC, BACC, F1, and AUC means, standard deviations, and ranks over the fixed 11-model pool. Exact ties share the minimum rank.
- This scan ends after one pass. The results will not be used to alter data or claim that a post-hoc-selected noise/model setting was prespecified.

Outputs are isolated under `results/nasa_0_accobjective/`; the main manuscript and previous experiment files remain untouched.
