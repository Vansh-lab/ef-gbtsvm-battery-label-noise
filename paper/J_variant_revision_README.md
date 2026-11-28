# EF-GBTSVM-J revision

current draft: J_variant_revision_v5.pdf (earlier versions kept for audit).

The current draft is 21 pages, with compile-ready source in
`J_variant_revision_v5_source.zip`; see `README_FOR_J_REVISION_v5.md` inside it for what
changed, the checks run and the known limits (page count above 18; sparse appendix
pages). v5 moves the former Results Figs. 12 to 16 into Appendix A. v4 remains at
`J_variant_revision_v4.pdf` (20 pages). v3 remains at `J_variant_revision_v3.pdf` (19 pages) and
v2 at `J_variant_revision_v2.pdf`
(16 pages) and the first draft at `J_variant_revision_EF-GBTSVM-J.pdf` (14 pages),
each with its own source zip.

v3 changes layout and placement only; no result value, table title, figure data, main
model or noise condition was altered. Captions follow the reference paper's style
("Fig. N." under figures, "Table N." above tables). Four figures were added from the
existing result CSVs — accuracy of all eleven models at all thirty recorded conditions,
an average-rank diagram over those conditions, the three stress conditions, and
training-minus-test accuracy — and every figure now sits in the section where its text
first mentions it, with an explanation paragraph on the same page.

Two things are worth knowing before reading it. The paper is 19 pages rather than 18:
cutting further would have meant shrinking figures that are already below a 6 pt print
size, so the page count was kept instead. And thirteen of the twenty-seven placed figure
files carry lettering under 6 pt at print size, the smallest near 4 pt; these are
pre-rendered artefacts inherited from v1 and v2, and regenerating them at their printed
size is a separate task that has not been done.

v2 corrects three baseline ranks at 4.28% that a floating-point comparison had inflated
(random forest BACC 4 to 3, MLP F1 3 to 2, RBF-SVM F1 9 to 8), repairs a boxplot figure
that labelled every model with its neighbour's name, and removes two booktabs commands
that printed as the words "midrule" and "bottomrule" inside tables. It adds the full
retrospective search history behind the focal model and the 4.28% condition, a paragraph
on the common accuracy-objective 0% run, and an appendix listing all thirty recorded
noise conditions for the eleven-model pool. No result value, table title, figure data,
main model or noise condition was changed.

This revision reports clean labels (0%) and one representative N428 label-flip pattern. Nominal rates 4.28%–4.36% produce the same exact flip counts in all four folds, so they represent one pattern. The focus on EF-GBTSVM-J and this noise region is post hoc and is described as exploratory. At N428, J has rank 1 in ACC, BACC and F1; its displayed AUC rank 1 is shared with MLP.
