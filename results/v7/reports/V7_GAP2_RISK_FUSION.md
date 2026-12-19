# Gap 2 · Can risk identify errors?

U1 to U5 measure probability uncertainty, entropy, margin uncertainty, disagreement between two forests and calibrated uncertainty. U1 and U3 are proportional. D1 is archived distance. D2 to D5 use five neighbours, robust covariance distance, Isolation Forest and maximum percentile deviation on three robust-scaled raw measurements. The reference contains 1,500 training rows excluded from error model fitting.

R0 scores archived classifier errors. R1 averages the uncertainty and distance percentile blocks. R2 weights them 70/30. R3 fits logistic regression to four-fold source group-held-out errors. R4 recalibrates R3 on the source selection split. R5 averages R4 and a forest error predictor. D1 and semantic checks remain separate. Ties use seeded random ordering. AURC averages cumulative error as records enter from lowest risk. Capture counts the error share in the highest-risk fifth.

R5 removes constant scores seen in 12 of 18 R0 runs. Average AURC worsens from 0.583 to 0.659. R0 versus R5 includes a classifier change. U and D provide controls on the same V7 errors.

    method     auc      ap    aurc  capture  collapsed
        D1 0.46524 0.60008 0.63009  0.17800    0.00000
        D2 0.49684 0.60492 0.61068  0.17214    0.00000
        D3 0.57069 0.67989 0.56954  0.23517    0.00000
        D4 0.53091 0.63892 0.58971  0.18952    0.00000
        D5 0.44303 0.59963 0.65448  0.19306    0.00000
        R0 0.52641 0.63044 0.58308  0.23267    0.66667
        R1 0.51351 0.64309 0.61370  0.22083    0.00000
        R2 0.51542 0.65078 0.62013  0.21874    0.00000
        R3 0.39267 0.57911 0.66877  0.15485    0.00000
        R4 0.39267 0.57911 0.66877  0.15485    0.00000
        R5 0.40599 0.58245 0.65853  0.16108    0.00000
        U1 0.52954 0.67519 0.61557  0.23145    0.00000
        U2 0.52954 0.67519 0.61557  0.23145    0.00000
        U3 0.52954 0.67519 0.61557  0.23145    0.00000
        U4 0.55890 0.67548 0.59370  0.21988    0.00000
        U5 0.40937 0.58245 0.66434  0.15405    0.00000