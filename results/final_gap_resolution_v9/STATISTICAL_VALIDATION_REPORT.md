## Statistical validation

The registered evaluator used the strongest single signal within each run. Lower AURC is better. Direction-clustered intervals are based on six directions. Repeated targets limit independence. Three seeds on Friday do not supply three separate capture groups.

| CSV analysis | Mean paired gain | 95% lower bound |
|---|---:|---:|
| Remaining-gaps tables | -14.12% | -26.86% |
| Frozen proposed replay | -26.10% | -48.11% |
| Pairwise ranking trial | -23.25% | -45.01% |

For the ranking trial, one-sided sign flips over all 64 direction sign assignments gave p values 0.9844 and 1.0000 at zero and 10% gain. Holm correction within this two-test family gave 1.0000 and 1.0000. These exploratory tests assume symmetric independent direction effects. They do not adjust for earlier architecture searches.

The historical selective replay had accepted-recall gain lower bounds of -0.0143 and -0.0143 at the 80% and 95% gates. Both miss zero. Observed coverage was checked separately because the registered function groups by nominal coverage.

The original signed SHAP separation passed in 5/18 runs. Only 2 lower bounds reached 0.05 in the additional 1,000-resample feature-group bootstrap. This interval is descriptive. The historical data do not supply independent capture identifiers for this cohort.
