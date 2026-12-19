# Separate transfer protocols

Protocol B pools two source datasets for each held-out target and seed. Mean balanced accuracy is 50.50% versus 50.74% for its single-source control. Protocol C uses up to 10,000 unlabeled adaptation rows with target evaluation groups excluded. Methods align covariance, standardise domains, estimate importance weights, use linear transfer component analysis or project away the mean difference. These controls use raw probability at 0.5. Importance weighting reaches 52.29% balanced accuracy with 46.24% false alarms. The protocols have different information and operating points.

                    balanced   recall      fpr
    method                                    
    CORAL            0.51130  0.27054  0.24794
    control          0.46823  0.36809  0.43164
    importance       0.52294  0.50829  0.46240
    linear_TCA       0.47178  0.40876  0.46521
    mean_invariant   0.47520  0.37945  0.42905
    standardised     0.51612  0.50176  0.46952

![Figure 5](../figures/05.png)
