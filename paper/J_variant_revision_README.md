# EF-GBTSVM-J revision

current draft: J_variant_revision_v12.pdf (+ supplementary: J_variant_revision_v12_supplementary.pdf; earlier versions kept for audit).

**Word versions (editable, same content as the PDFs):** `J_variant_revision_v12.docx` and `J_variant_revision_v12_supplementary.docx`,
built from the same LaTeX source (A4, two columns, numbered headings and equations, native tables, live DOI links).

v12 is v11 with (1) eleven main-paper paragraphs and one supplement paragraph that LaTeX had merged into long blocks now separated
(words, numbers, tables and figures unchanged), (2) the Word versions, and (3) a correction: the v11 *supplementary* PDF still carried the
original (un-humanised) wording because a build script overwrote the humanised text; v12 re-applies it and the verifier now checks it.
Compile-ready source for both PDFs is in `J_variant_revision_v12_source.zip`; see `README_FOR_J_REVISION_v12.md` inside it.

The v11 description follows (v12 keeps all of it). The current draft is 16 pages plus a 3-page supplementary PDF, with compile-ready
source for both in `J_variant_revision_v11_source.zip`; see `README_FOR_J_REVISION_v11.md` inside it for
what changed, the checks run and the known limits. v11 compares **twelve** classifiers and ranks
EF-GBTSVM-J among them: the nine granular-ball models of the EF-GBTSVM family (EF-GBTSVM-J, -PF,
-L8, -W, -L, -A, EF-GBTSVM, HF-GBTSVM, GBTSVM) plus three further models — a sample-level enhanced
twin SVM without balls (EF-TSVM), an RBF-kernel SVM (RBF-SVM) and a single-feature threshold. The
other five benchmark models (random forest, XGBoost, MLP, RVFL and the bare TSVM) are not shown.
On clean labels J is first of the twelve on ACC, BACC and F1 and third on AUC (behind EF-TSVM at
100.00% and HF-GBTSVM); at the 4.28% pattern it is first on all four. The supplement shows the six
models run at every condition (J, GBTSVM, HF-GBTSVM, EF-TSVM, RBF-SVM, single-feature threshold)
across the thirty-condition record. Every number comes from `results/finegrid6_twelve_summary.csv`
(built by `finegrid6_twelve.py`, which re-uses the exact rounding and ranking rule, so the nine
family rows are byte-identical to v10) and the recorded condition CSVs. The whole paper's prose was
rewritten for a plainer, more natural register under a token-for-token check that preserves every
number, citation, cross-reference and result value. Nothing in v1-v10 is deleted. v10 remains at
`J_variant_revision_v10.pdf` (nine granular-ball models only); v9 at `J_variant_revision_v9.pdf`
(eleven-model benchmark plus the nine-model within-family table). v6 keeps only the 0% and 4.28%--4.36%
results in the main paper (Figs. 1-16, Tables 1-7) and moves Tables A.8/A.9 and the
all-conditions figures to the supplement as S1-S4. v5 remains at `J_variant_revision_v5.pdf`
(21 pages, Results Figs. 12 to 16 in Appendix A). v4 remains at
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
