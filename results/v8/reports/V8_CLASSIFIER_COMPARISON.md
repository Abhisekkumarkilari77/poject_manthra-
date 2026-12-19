# Strict source-only transfer

Ten models across three feature sets give 540 target evaluations. The primary F3 Extra Trees model uses 40 balanced trees with minimum leaf size eight and depth 12. Platt calibration uses the source calibration split. The source selection split maximises recall minus FPR subject to FPR at most 10%. Transfer labels never choose the classifier. Vote averages eight calibrated probabilities. Stack fits logistic regression on eight raw outputs using source calibration rows. Some MLP fits reached 80 iterations. Five calibration variants are compared separately at 0.5.

Mean primary balanced accuracy rises from 48.94% to 50.23%. False positives fall from 54.70% to 24.48% while recall falls from 52.58% to 24.95%. Even the highest retrospective grid mean is only 52.01%. No configuration meets the initial 65% balanced accuracy goal on average.

    features       3        6        11
    model                              
    Cat       0.48964  0.49030  0.49875
    ET        0.50234  0.49859  0.48634
    LGB       0.49783  0.49398  0.48964
    LR        0.51455  0.49004  0.46517
    MLP       0.46553  0.45933  0.48194
    RF        0.50791  0.49834  0.49113
    SVM       0.51689  0.47701  0.46669
    Stack     0.50932  0.51179  0.52009
    Vote      0.51443  0.51354  0.51032
    XGB       0.49751  0.50008  0.49278

![Figure 3](../figures/03.png)
![Figure 4](../figures/04.png)
