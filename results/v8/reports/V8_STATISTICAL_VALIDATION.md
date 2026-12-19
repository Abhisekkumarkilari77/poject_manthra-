# What the evidence supports

Exploratory two-sided Wilcoxon and all 64 sign flips compare direction means. Holm correction covers four contrasts. Positive gain favours the candidate. Intervals resample directions and nested seeds 10,000 times. Sensitivity tables omit one source or target at a time. Shared benchmarks make directions dependent. No adjusted result reaches 0.05. The noise difference test cannot demonstrate equivalence.

       gap       metric reference candidate   before    after     gain  wins   ci_low  ci_high  wilcoxon  permutation  rank_biserial   holm
    0    3  auto_recall        P1        P8  0.19355  0.24945  0.05591     6  0.01339  0.10860   0.03125      0.03125        1.00000  0.125
    1    5       cosine   nearest    unique  0.83299  0.51596 -0.31703     0 -0.56667 -0.15161   0.03125      0.03125       -1.00000  0.125
    2    2         aurc       RF0       RF8  0.59637  0.63895 -0.04258     2 -0.11771  0.03994   0.43750      0.37500       -0.42857  0.875
    3    4     balanced         0         1  0.50234  0.50227 -0.00007     3 -0.00025  0.00005   0.68750      0.43750       -0.23810  0.875

