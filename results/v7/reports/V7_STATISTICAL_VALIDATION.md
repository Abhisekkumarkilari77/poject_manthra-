# Paired evidence

Seeds are averaged within direction. Positive benefit means lower AURC or higher recall, balanced accuracy or cosine. Tests use two-sided Wilcoxon, 64 sign flips, signed rank-biserial effects, 10,000 directional bootstrap draws and Holm correction over four Wilcoxon comparisons. The mild-noise test measures difference and cannot establish equivalence. The K10 comparison uses matched cross-benchmark pairs. Directions reuse three benchmarks and are dependent. Intervals are descriptive. No adjusted p-value falls below 0.05.

     gap      metric reference candidate  baseline  estimate  benefit  wins   ci_low  ci_high  wilcoxon  permutation  rank_biserial  holm
       3 auto_recall        P1        P4   0.09540   0.45950  0.36410     6  0.23685  0.48502   0.03125      0.03125        1.00000 0.125
       4    balanced        R0        R1   0.48940   0.48784 -0.00156     0 -0.00429 -0.00014   0.03125      0.03125       -1.00000 0.125
       5      cosine         1        10   0.83614   0.83096 -0.00519     2 -0.01195  0.00157   0.31250      0.25000       -0.52381 0.625
       2        aurc        R0        R5   0.58308   0.65853 -0.07545     2 -0.24336  0.06973   0.56250      0.40625       -0.33333 0.625