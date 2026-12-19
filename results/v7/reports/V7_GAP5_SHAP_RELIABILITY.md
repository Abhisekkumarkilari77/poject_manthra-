# Gap 5 · Explanation reliability

Interventional TreeSHAP explains the forest attack probability before calibration. Each run uses 24 target rows, mild-noise versions and nearest source final-validation rows in robust-scaled F11 space. Matching allows repeated neighbours and can inflate similarity. This differs from historical V6 pairing.

Five background strategies use 25 to 200 source rows. Clusters and medoids use 3,000 candidates. Group sampling uses inverse frequency. K averages 1, 3, 5 or 10 random 50-row backgrounds and expected values. The reference is an independent 100-row background. Groups sum time, directional counts, volume, rate and balance. Ranks use absolute magnitude. Cosine retains sign. ERS weights rescaled cosine, top-three overlap, rescaled Spearman, reconstruction fidelity and rescaled reference cosine by .30, .25, .20, .15 and .10.

An initial precision mismatch of 0.0277 prompted rounding tree splits down to representable float32 boundaries in memory. Training and explanation predictions remained identical. Maximum reconstruction error across 432 configurations was 2.24e-8 against tolerance 0.0001. Fidelity measures reconstruction only. K10 noise cosine averaged 0.9988. Matched cross-benchmark cosine fell from 0.8361 to 0.8310. ERS remains exploratory.

    condition  K  cosine    top3  spearman  kendall  background     ERS
        cross  1 0.83614 0.79398   0.76869  0.70101     0.97766 0.89967
        cross  3 0.83138 0.79784   0.76900  0.69958     0.99141 0.90064
        cross  5 0.83092 0.81173   0.76970  0.69949     0.99290 0.90419
        cross 10 0.83096 0.81327   0.76423  0.69663     0.99301 0.90403
        noise  1 0.99891 0.99383   0.99632  0.99226     0.97766 0.99681
        noise  3 0.99854 0.99691   0.99423  0.98998     0.99141 0.99800
        noise  5 0.99873 0.99614   0.99537  0.99150     0.99290 0.99803
        noise 10 0.99877 0.99614   0.99581  0.99234     0.99301 0.99808