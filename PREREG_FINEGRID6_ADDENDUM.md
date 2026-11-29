# Addendum to PREREG_FINEGRID6.md (written 2026-11-29, before any result of the new run was seen)

Section 4 of PREREG_FINEGRID6.md says ranks use the unrounded means. The metrics are count fractions whose last
float bits differ between a CSV and a live computation, so genuine ties (for example EF-GBTSVM-L, -W and -PF at 0%)
would go undetected. As in `phase_b_analysis.py`, `finegrid6_analysis.py` therefore rounds each per-fold value
to 6 decimals before averaging and rounds each mean to 6 decimals before ranking, with ties sharing the lowest rank.
This clarifies the implementation of the rank rule; it does not change any grid, budget, seed, flip, metric or
model of the run, which had already started when this was written and had produced no result file that was read.
