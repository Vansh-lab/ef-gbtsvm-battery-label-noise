# Bounded exploratory scan: requested 4.24%–4.40% label-noise levels

This is a post-hoc scan requested after prior results were inspected. It is exploratory. It will report all requested levels and will stop after the distinct flip patterns represented below; no model, data, score, metric, or split will be altered to force rank 1.

## Integer flip-count equivalence

The unchanged `flip_labels` implementation uses `int(rate * n_train)` and `RandomState(1000 + fold)`. Training-fold sizes are 468, 468, 468, and 504.

| Requested levels | Flip counts by fold | Treatment |
|---|---|---|
| 4.24%–4.27% | 19, 19, 19, 21 | Exact duplicate of completed 4.2% run; reuse those results |
| 4.28%–4.36% | 20, 20, 20, 21 | Run representative 4.28% once; map duplicate levels to it |
| 4.37%–4.40% | 20, 20, 20, 22 | Run representative 4.37% once; map duplicate levels to it |

Identical fold seeds and identical counts yield the same selected index sets and the same training-label arrays within each group.

## Fixed evaluation

- NASA four-cell LOBO and the same 12 loaded-discharge features.
- Same 11-model rank pool: EF-GBTSVM-J, GBTSVM, HF-GBTSVM, EF-TSVM, TSVM, SVM, RVFL, RandomForest, MLP, XGBoost, and Stump-fair. Stump-oracle is excluded from ranking.
- Same model grids, equal 150-candidate tuning budget where available, battery-grouped inner CV, balanced-accuracy tuning, preprocessing, seeds, and metrics.
- Ranks are descending means across the four held-out cells. Every requested level and duplicate mapping will be disclosed.
- The scan ends after 4.28% and 4.37% representative runs, even if rank 1 is not observed. Any selected best point remains exploratory and cannot be described as a preregistered primary result.

Outputs: `run_finegrid5.py`, `results/finegrid5_*`, and this protocol. Existing primary results and manuscript remain unchanged.
