
## Discrete flip-count equivalence (verified)

`flip_labels` selects `int(rate * n_train)` indices from `RandomState(1000 + fold)` without replacement. For the four training-fold sizes (468, 468, 468, 504), each of 4.21%, 4.22%, and 4.23% yields flip counts (19, 19, 19, 21), exactly the same as 4.2%. With identical seeds and sampling, these conditions produce the same flipped training labels and therefore the same model results as the completed 4.2% experiment (`results/finegrid3_N042_runs.csv`). At 4.2%, EF-GBTSVM-J is not first on mean accuracy in the comparison of that time, so none of 4.21%–4.23% can be first on all four metrics under this protocol; running them as separate model searches would only duplicate the same experiments.

No result files for the 4.1% and 4.3% comparisons that the protocol (`PREREG_FINEGRID4.md`) also planned are part of this repository.
