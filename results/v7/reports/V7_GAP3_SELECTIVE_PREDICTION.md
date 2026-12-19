# Gap 3 · What does review cost?

P0 repeats a full-prediction reference. P1 reuses V6 scores. Original tau results are in gap3/v6_native_frozen.csv. P2 uses uncertainty, P3 uses R5, P4 subtracts 0.5 risk for predicted attacks, P5 triples risk for predicted benign rows and P6 uses R4. Rank mode orders target rows without labels. Frozen mode uses source selection quantiles. Ties and mandatory referrals affect coverage.

Automatic recall counts accepted true positives over all attacks. FPR uses accepted benign traffic. At nominal 80% rank coverage P4 raises automatic recall from 9.54% to 45.95% versus P1, but FPR rises from 9.73% to 58.35%. Frozen P4 coverage averages only 43.02%. P3 offers a same-classifier control.

      mode policy  coverage  auto_recall  balanced     fpr  workload
    frozen     P0   1.00000      0.52578   0.48940 0.54698   0.00000
    frozen     P1   0.81492      0.10036   0.48578 0.13565   0.18508
    frozen     P2   0.43368      0.14690   0.47632 0.50834   0.56632
    frozen     P3   0.37889      0.11761   0.46786 0.54792   0.62111
    frozen     P4   0.43021      0.29678   0.55251 0.70066   0.56979
    frozen     P5   0.34856      0.13599   0.49039 0.60374   0.65144
    frozen     P6   0.44938      0.13169   0.46863 0.52313   0.55062
      rank     P0   1.00000      0.52578   0.48940 0.54698   0.00000
      rank     P1   0.79999      0.09540   0.51264 0.09730   0.20001
      rank     P2   0.79840      0.36163   0.48228 0.52498   0.20160
      rank     P3   0.79840      0.35997   0.47763 0.53024   0.20160
      rank     P4   0.79840      0.45950   0.51235 0.58351   0.20160
      rank     P5   0.79840      0.44436   0.50511 0.57749   0.20160
      rank     P6   0.79866      0.36126   0.47070 0.53064   0.20134