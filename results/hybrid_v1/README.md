# Hybrid experiment index

* [Current exploratory run](verified_grid/reports/HYBRID_SCIENTIFIC_REPORT.md) uses the packet and aligned protocol representation. Training and evaluation use a 12,000-row cap per partition. [Individual operating points](verified_grid/reports/CLASSIFIER_GATE_RESULTS.csv) include both source FPR caps and all three arms.
* [Source-only anchor comparison](feasibility_anchors/reports/BENIGN_ANCHOR_COMPARISON.csv) uses all eight candidates and 6,000 rows per partition. Several B05 autoencoder folds reached the iteration limit. Their estimates are provisional. These results did not determine the bounded grid's two-anchor shortlist.
* [Paired contrasts](verified_grid/reports/PAIRED_ABLATIONS.csv) report the value with each component minus the value without it. Lower loss, Brier score, FPR and AURC are preferable. AB01 and AB05–AB09 use source folds. Other comparisons use held-out target rows, subject to source feasibility.
* [Run instructions and limitations](../../docs/hybrid_v1.md) describe isolation, feature semantics and gate verification.

The earlier packet_grid used the same two-anchor screen before the optional B05 constructor correction. Its training code hash is historical. The invalid_attempts folder contains incomplete or rejected development outputs. Neither folder is a source for the current scientific report.
