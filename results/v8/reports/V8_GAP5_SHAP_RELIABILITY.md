# Gap 5 · Pair selection changes the answer

F3 explanations use all eight coalitions with 12 empirical background rows. A second background checks consistency. Tree-path SHAP explains F3, F6 and F11 forest probabilities before calibration. Attribution sums represent semantic groups. Repeated sample sizes 100, 250 and 500 are nested. The largest panel contains 9,000 row evaluations across 18 runs. Top-three overlap is trivial for F3, so top-one agreement is used. Sanity checks include shuffled training labels, local ridge, permutation importance and median replacement.

Nearest matching averages cosine 0.833 versus 0.516 for greedy unique matching. Distances also change. Restricted matching uses the 95th percentile source neighbour radius. Label matching is retrospective only. Numerical reconstruction error stays below 3e-13. ERS uses rescaled cosine, top-one overlap, rank, path agreement and background agreement. Variants 0 and 1 are original weights and equal weights, 2–6 single components and 7–11 leave-one-out. The source-trained logistic score averages AUROC 0.589 for predicting agreement with the largest median-replacement effect. This proxy does not establish explanation correctness.

                     matched      reuse  distance   cosine     top1
    pair                                                           
    label_posthoc  500.00000  452.88889   1.87185  0.56189  0.67367
    nearest        500.00000  412.00000   0.41676  0.83299  0.79522
    noise          500.00000    0.00000   0.00000  0.99990  0.99900
    probability    500.00000  413.94444   0.49583  0.84016  0.79489
    random         500.00000    0.00000  10.47613  0.18774  0.56456
    restricted     242.22222  199.66667   0.03836  0.98676  0.96795
    unique         500.00000    0.00000   1.08614  0.51596  0.70244

![Figure 12](../figures/12.png)
![Figure 13](../figures/13.png)
