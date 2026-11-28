# EF-GBTSVM-J revision

Current draft: `J_variant_revision_v2.pdf`; earlier versions kept for audit.

The current draft is 16 pages, with compile-ready source in
`J_variant_revision_v2_source.zip`. The first draft remains at
`J_variant_revision_EF-GBTSVM-J.pdf` (14 pages) with `J_variant_revision_source.zip`.

v2 corrects three baseline ranks at 4.28% that a floating-point comparison had inflated
(random forest BACC 4 to 3, MLP F1 3 to 2, RBF-SVM F1 9 to 8), repairs a boxplot figure
that labelled every model with its neighbour's name, and removes two booktabs commands
that printed as the words "midrule" and "bottomrule" inside tables. It adds the full
retrospective search history behind the focal model and the 4.28% condition, a paragraph
on the common accuracy-objective 0% run, and an appendix listing all thirty recorded
noise conditions for the eleven-model pool. No result value, table title, figure data,
main model or noise condition was changed.

This revision reports clean labels (0%) and one representative N428 label-flip pattern. Nominal rates 4.28%–4.36% produce the same exact flip counts in all four folds, so they represent one pattern. The focus on EF-GBTSVM-J and this noise region is post hoc and is described as exploratory. At N428, J has rank 1 in ACC, BACC and F1; its displayed AUC rank 1 is shared with MLP.
