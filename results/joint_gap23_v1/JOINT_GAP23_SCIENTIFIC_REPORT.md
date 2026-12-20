# JCRS-V1 Joint Gap 2 & Gap 3 Scientific Report
- Runs: 18 (`E1-E6 x seeds [11, 22, 42]`), elapsed `775.09s`

## Gap 2 Summary
```text
                       aurc  rel_gain_vs_d_pct  rel_gain_vs_best_single_pct  error_auroc  collapsed
config                                                                                             
J00_Best_Single      0.6085            -8.3768                     -24.6865       0.4753        0.0
J01_D_only           0.5833             0.0000                     -14.4534       0.5149        0.0
J02_R8_Guarded       0.5750            -3.0530                     -19.3258       0.5232        0.0
J03_R10_D_PCA        0.5771             1.7316                     -12.2348       0.5092        0.0
J04_Multiview_Vstar  0.5949            -4.1654                     -19.9304       0.4970        0.0
J05_Cond_Heads       0.6340           -17.7529                     -37.4138       0.4375        0.0
J06_Pairwise_Rank    0.6250           -14.0795                     -32.5078       0.4575        0.0
J07_GroupDRO         0.6257           -14.3127                     -32.7733       0.4543        0.0
J12_JCRS_3Sig        0.6248           -13.5717                     -31.5330       0.4411        0.0
J17_JCRS_Full        0.6357           -18.2866                     -37.9889       0.4291        0.0
U_only               0.6149           -11.7712                     -29.5554       0.4873        0.0
V_pca_only           0.5980             2.2961                      -9.9151       0.4706        0.0
```

## Gap 3 Summary
```text
                                         coverage  accepted_fpr  auto_recall  auto_recall_loss  passes_fpr_cap  passes_zero_recall_loss
target_coverage policy                                                                                                                 
0.80            J13_Conformal_Risk         0.6377        0.1120       0.0847            0.0375          0.7222                   0.0556
                J14_Exact_Pareto           0.9843        0.0978       0.1221            0.0000          0.7222                   0.9444
                J15_Conformal_Pareto       0.6336        0.1119       0.0846            0.0376          0.7222                   0.0556
                J16_Specialist_Verifier    0.7277        0.2009       0.1998           -0.0777          0.4444                   0.7778
                P1_automatic               1.0000        0.0971       0.1221            0.0000          0.7222                   1.0000
                P_D_Pareto                 1.0000        0.0971       0.1221            0.0000          0.7222                   1.0000
0.95            J13_Conformal_Risk         0.6377        0.1120       0.0847            0.0375          0.7222                   0.0556
                J14_Exact_Pareto           0.9843        0.0978       0.1221            0.0000          0.8333                   0.9444
                J15_Conformal_Pareto       0.6336        0.1119       0.0846            0.0376          0.7222                   0.0556
                J16_Specialist_Verifier    0.7277        0.2009       0.1998           -0.0777          0.5000                   0.7778
                P1_automatic               1.0000        0.0971       0.1221            0.0000          0.8333                   1.0000
                P_D_Pareto                 1.0000        0.0971       0.1221            0.0000          0.8333                   1.0000
```

## Registered Gate 2
```json
{
  "J12_JCRS_3Sig": {
    "gap": 2,
    "status": "not_filled",
    "improvement_fraction": -0.3153299541029629,
    "paired_improvement_ci95_lower": -0.5992164594883227,
    "direction_improvements": {
      "E1": -0.08322034772344862,
      "E2": -0.10866739882760894,
      "E3": -0.7363090304408249,
      "E4": -0.009699602865213626,
      "E5": -0.8890339933126846,
      "E6": -0.06504935144799646
    },
    "control_aurc": 0.5419569142003543,
    "fusion_aurc": 0.6248151185063517,
    "risk_collapse": false
  },
  "J17_JCRS_Full": {
    "gap": 2,
    "status": "not_filled",
    "improvement_fraction": -0.3798894701384141,
    "paired_improvement_ci95_lower": -0.7453531269856788,
    "direction_improvements": {
      "E1": -0.08284107589510577,
      "E2": -0.10862040412638348,
      "E3": -1.1382756195296067,
      "E4": -0.0009282220805199222,
      "E5": -0.844592308816627,
      "E6": -0.10407919038224145
    },
    "control_aurc": 0.5419569142003543,
    "fusion_aurc": 0.635694533129675,
    "risk_collapse": false
  }
}
```

## Registered Gate 3
```json
{
  "J14_Exact_Pareto": {
    "gap": 3,
    "status": "not_filled",
    "coverage_gates_passed": [
      false,
      false
    ],
    "accepted_recall_gain_ci95_lower": [
      -2.407141223525724e-06,
      -2.407141223525724e-06
    ]
  },
  "J15_Conformal_Pareto": {
    "gap": 3,
    "status": "not_filled",
    "coverage_gates_passed": [
      false,
      false
    ],
    "accepted_recall_gain_ci95_lower": [
      -0.021710961040919723,
      -0.021710961040919723
    ]
  },
  "J16_Specialist_Verifier": {
    "gap": 3,
    "status": "not_filled",
    "coverage_gates_passed": [
      false,
      false
    ],
    "accepted_recall_gain_ci95_lower": [
      0.042503883358228634,
      0.042503883358228634
    ]
  }
}
```