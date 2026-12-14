# Independent H3 evaluation remains pending

The current E1 target is the previously scored UNSW-NB15 sample. The current E3 target is the previously scored CIC-IDS2017 sample. All three seeds in a direction use the same ordered examples. The two target digests appear in diagnostics/target_cohorts.csv. Repartitioning, removing duplicates or reordering these samples cannot make them fresh.

## Preserve the original H3

The registered analysis in docs/hypotheses.yaml uses the ungated RF reference, selective risk and accepted benign FPR, a 70–90% coverage requirement and a paired Wilcoxon test. Preserve the earlier inconclusive entry in results/tables/hypotheses_outcome.csv. Report the original frozen source policy separately from any proposed policy. Record insufficient evidence if the coverage condition or sample design prevents a valid comparison.

## Proposed V2 question for a separate prospective evaluation

Do the frozen QACS rankings reduce both accepted error and accepted FPR against random selection and confidence-only ranking at matched counts on new cohorts? A separate deployment question measures actual coverage under the group-weighted source cutoffs. Keep ranking and deployment conclusions separate.

1. Identify unused, provenance-tracked UNSW-NB15 and CIC-IDS2017 evaluation blocks. Record dataset version, capture period or session identifiers, stable flow keys, membership hashes and prior uses. Check for overlap with training, probability calibration, risk selection, source validation and all prior analyses of either direction. The six harmonised numeric features alone cannot certify this. If the existing releases are exhausted, document that limitation and register any extension to new captures separately.
2. Before accessing labels, fix the analysis units and a precision or power target for the paired contrasts. Use independently collected capture blocks when justified by provenance. Group linked sessions or hosts together. Treat the three seeds as paired model measurements within each block. If there are too few independent blocks for a defensible test, report that limitation.
3. Verify the six model digests and the source freeze. Lock cohort membership, endpoints, multiplicity family, exclusion rules, coverage rounding, confidence ranking and randomization before scoring. Retain the project feature units and order. Do not select favorable seeds, cutoffs, cohorts or endpoints after reviewing predictions.
4. Apply the original and V2 deployment cutoffs to every row. Independently compute the three diagnostic rankings per block with the recorded label-free tie rule and the same eligible population. Freeze per-flow masks, immutable identities and accepted counts before joining outcomes. Record infeasible counts and missing class denominators explicitly.
5. For original H3, preserve the registered test and coverage rule and document the independent pairing unit before analysis. For the separate V2 design, pair all methods on the same verified blocks, average the three seed measurements within each block and resample whole independent blocks jointly. Report 95% intervals, unadjusted probabilities, Holm-adjusted probabilities across the 24 planned endpoint contrasts and effect direction at alpha 0.05. Report attack recall, macro-F1 and inspection load alongside the two endpoints.
6. Save new evidence under a separate, versioned location. Review the independent analysis and its provenance before changing the scientific status or starting Gaps 4 and 5.

No independent p-value is available in this release. The 24 archived-sample contrasts in h3_statistical_results.csv are exploratory.
