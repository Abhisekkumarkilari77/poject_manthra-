# Causes and recovery plan

"Checked" means measured in this study. "Hypothesis" means not tested. The full list of failed gates with values and deficits is in `GAP_ACCEPTANCE_MATRIX.csv` and in the three `failure_analysis.md` files.

| Gap | Checked cause | Hypothesis | Next test | Gate for the next step |
|---|---|---|---|---|
| G5 | Weak ranking even with the best cut-off; score follows the predicted class; cut-off does not carry over; noisy signals | Steadier attributions and a separate score per predicted class help | On fit and calibration flows only: 20, 100 and 500 random orders, one detector per predicted class | Rank correlation of two runs at least 0.9, and calibration AUROC above entropy with an interval above zero in both directions |
| G6 | Budget chosen too small; correct near-identical flows fill it; unsteady timing | A cut-off on the score instead of a fixed share, or one explanation per group of near-identical flows, is steadier | Choose the policy by cross-validation over flow groups, with a budget of at most 40%; measure CPU use during each repeat and repeat disturbed ones | 80% coverage in every group fold and 50% saving in the slowest repeat |
| G11 | V-REx raises false alarms from CIC to UNSW; labels bring most of the gain | Too few labelled attacks in UNSW | Same comparison with equal numbers of attacks in both directions, more than three seeds, lambda chosen by cross-validation | Gain of at least 0.01 with an interval above zero in both directions |

## Order of work

1. Do the three tests above on fit and calibration flows only.
2. Agree the limits, the G11 margin and the label costs with the supervisor.
3. Freeze a new protocol and commit it before any run.
4. Test once on data that no earlier study has opened. In these two datasets there is none left: none: every comparable holdout label was opened by an earlier study. Without new data the claims stay exploratory.

The evaluation flows of this study are now used. They must not be used to choose anything in a later study that claims a confirmed result.
