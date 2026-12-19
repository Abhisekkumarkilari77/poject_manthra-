# Where transfer breaks down

E1 and E2 train on CIC and test on UNSW and ToN. E3 and E4 train on UNSW and test on CIC and ToN. E5 and E6 train on ToN and test on CIC and UNSW. Seeds 11, 22 and 42 reuse the V7 source groups and matched 20,000 target rows. E1 and E2 have distinct CIC snapshots.

The domain classifier separates source and target with mean AUROC 0.962. This is evidence of shift, not proof of its cause. Diagnostics include KS, Wasserstein, JS, PSI on transformed features and RBF MMD squared on 512 rows per side. V8 primary predictions exceed 95% in one class on six runs. E1 recall averages 0.46%. Lower false alarms therefore do not establish improvement. Error slices use directionality and zero duration because the caches contain binary labels only.

                        balanced   recall      fpr
    experiment version                            
    E1         V7        0.62161  0.31986  0.07664
               V8        0.49448  0.00462  0.01567
    E2         V7        0.53979  0.19176  0.11218
               V8        0.53006  0.12239  0.06227
    E3         V7        0.48542  0.49648  0.52563
               V8        0.52357  0.34228  0.29513
    E4         V7        0.35088  0.34049  0.63874
               V8        0.41212  0.20199  0.37775
    E5         V7        0.49603  0.96023  0.96817
               V8        0.63149  0.74254  0.47957
    E6         V7        0.44267  0.84588  0.96054
               V8        0.42234  0.08290  0.23821

![Figure 1](../figures/01.png)
![Figure 2](../figures/02.png)
