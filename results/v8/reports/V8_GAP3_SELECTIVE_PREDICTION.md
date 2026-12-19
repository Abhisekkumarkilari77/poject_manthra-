# Gap 3 · The limits of review

P0 repeats automatic predictions. P1 and P2 use archived V6 and reconstructed V7 rankings on V8 decisions. P3–P9 use entropy, ensemble risk, class-conditional risk, a benign cost multiplier, conformal ambiguity, source-constrained selection and combined scores. Split-conformal sets are measured separately with no transfer guarantee. Rank mode uses unlabeled target order. Frozen mode uses source quantiles. Mandatory referrals and ties change realised coverage. P8 uses the selected penalty. The exact constrained cutoffs and infeasible settings are in constraints.csv.

At nominal 80% rank coverage P8 raises automatic recall from 19.35% to 24.95% versus P1. Accepted FPR rises from 24.55% to 30.76%. Only five runs sustain both 10% FPR and 80% coverage at the source-selected cutoff. Referrals never count as detections.

                   coverage  auto_recall      fpr  overall_fpr
    mode   policy                                             
    frozen P0       1.00000      0.24945  0.24477      0.24477
           P1       0.81334      0.20029  0.23945      0.19651
           P2       0.43021      0.12942  0.42407      0.17420
           P3       0.51210      0.22310  0.51606      0.21820
           P4       0.55273      0.21342  0.47408      0.20843
           P5       0.54973      0.20276  0.44952      0.19914
           P6       0.51694      0.21922  0.47795      0.21028
           P7       0.51213      0.22310  0.51594      0.21820
           P8       0.51295      0.23360  0.49735      0.21898
           P9       0.53159      0.21271  0.48204      0.21385
    rank   P0       1.00000      0.24945  0.24477      0.24477
           P1       0.79879      0.19355  0.24547      0.19012
           P2       0.79840      0.23228  0.27825      0.22751
           P3       0.79840      0.22974  0.28536      0.22779
           P4       0.79840      0.23033  0.29474      0.22857
           P5       0.79840      0.22980  0.29225      0.22824
           P6       0.79840      0.24945  0.30761      0.23751
           P7       0.79840      0.22974  0.28538      0.22779
           P8       0.79840      0.24945  0.30761      0.23751
           P9       0.79840      0.23000  0.29209      0.22814

![Figure 8](../figures/08.png)
![Figure 9](../figures/09.png)
![Figure 10](../figures/10.png)
