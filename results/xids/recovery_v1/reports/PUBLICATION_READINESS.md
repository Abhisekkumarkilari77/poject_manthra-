# Recovery study: what may be claimed

**May be reported as exploratory**

- **G1** (met): 12 of 12 runs with 500 flows labelled as they come. Recall at least 85.8%, false alarms at most 4.7%.
- **G10** (met): Within 0.002 macro-F1 of retraining on every window, with alarms in 22.0% (CIC) and 45.5% (UNSW) of windows.
- **G2** (missed): Better than both comparators in 33 of 48 runs; 36 are needed. One detector wins only 9 of 24, and CIC to UNSW wins 6 of 12.
- **G8** (met): Chosen features beat all 13 in 12 of 12 runs under the original rule.

**Must be said next to it**

- **G1:** Without test flows that copy a labelled flow in all but duration, 6 of 12 runs pass; from CIC to UNSW false alarms rise to 6.1%. Source data adds little: macro-F1 0.871 against 0.870 for the labelled flows alone.
- **G10:** Retraining on every second window does as well (0.001), so the detector shows no advantage over a schedule. The old detector also passes on these flows (0.008). Only 61.1% of useful retraining moments are caught (target 80%).
- **G2:** It wins 37 runs against the original comparator. The gap comes from LightGBM, whose uncertainty or a signal picked with the same labels is already as good.
- **G8:** Not a usable detector: recall is 9.4% from CIC to UNSW, and false alarms reach 56.1%. With the same 100 labels, training on all 13 features scores macro-F1 0.803 against 0.531, and there choosing features only hurts.

**May not be claimed:** that G1, G2, G8 or G10 is filled, that any method transfers without labels, or that the results hold on another network.

**Still missing:** a test network that no study here has used, author names and the venue.
