# Gap 2 · Error ranking

All scores rank identical primary errors. U1–U3 are entropy, margin uncertainty and forest disagreement. D1–D4 are robust Mahalanobis, neighbour distance, Isolation Forest and local outlier factor. C captures calibration and vote differences, Q flags validity and missingness. U, D, V and combinations are ablations. RF0 reuses historical weights and distance with new entropy and validity. V6 uses the archived score. RF1–RF8 compare equal, constrained, logistic, forest, boosting, median rank, class-specific and ensemble fusion. Risk fitting uses four-fold grouped out-of-fold predictions with a separate reference subset. Calibration and threshold are source-only.

AURC averages cumulative error from lowest to highest score with seeded tie breaking. Capture is the error share in the highest-risk fifth. RF8 worsens mean AURC from 0.596 to 0.639. Its error AUROC is 0.440. Fusion remains unsupported.

                auc     aurc  capture  collapsed
    method                                      
    C1      0.54125  0.56585  0.21019    0.00000
    C2      0.48692  0.60657  0.18799    0.00000
    D       0.42315  0.63200  0.15209    0.00000
    D1      0.45158  0.61450  0.17096    0.00000
    D2      0.43699  0.63211  0.19208    0.00000
    D3      0.46256  0.62224  0.18841    0.00000
    D4      0.49272  0.61397  0.20575    0.00000
    DV      0.41658  0.63251  0.15096    0.00000
    Q1      0.48883  0.60162  0.19868    0.50000
    Q2      0.48884  0.60161  0.19868    0.66667
    RF0     0.50614  0.59637  0.21072    0.33333
    RF1     0.45659  0.61249  0.16402    0.00000
    RF2     0.45849  0.62571  0.16369    0.00000
    RF3     0.49637  0.60427  0.19589    0.00000
    RF4     0.42098  0.64677  0.15820    0.00000
    RF5     0.43165  0.63906  0.16398    0.00000
    RF6     0.45274  0.62206  0.17868    0.00000
    RF7     0.46552  0.60463  0.16432    0.00000
    RF8     0.44020  0.63895  0.16481    0.00000
    U       0.44212  0.63514  0.16714    0.00000
    U1      0.47199  0.61586  0.18622    0.00000
    U2      0.47199  0.61586  0.18622    0.00000
    U3      0.42611  0.64983  0.17218    0.00000
    UD      0.45703  0.62643  0.15869    0.00000
    UDV     0.44972  0.62694  0.15811    0.00000
    UV      0.43092  0.63585  0.16706    0.00000
    V       0.48883  0.60162  0.19868    0.50000
    V6      0.54587  0.57690  0.22627    0.66667

![Figure 6](../figures/06.png)
![Figure 7](../figures/07.png)
