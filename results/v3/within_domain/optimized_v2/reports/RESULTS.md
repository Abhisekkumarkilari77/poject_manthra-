# QACS-IDS | Optimized same-domain results

**96.52% mean accuracy** across three datasets, three seeds and eight conditions, up from 71.40% on the same rows. Every flow receives a classification. Each run has equal weight.

| Acceptance check | Result |
|---|---|
| Overall mean at least 90% | True |
| Conditions averaging at least 90% | 8 of 8 |
| Dataset-condition means at least 90% | 24 of 24 |
| Individual results at least 90% | 72 of 72 |
| Balanced accuracy at least 90% | 48 of 72 |
| False-positive rate at most 5% | 40 of 72 |

The lowest accuracy was 90.317% on UNSW seed 42, R4. The highest false-positive rate was **59.50%** on TON seed 22. The detector needs additional validation before use.

This is a benchmark reassessment. The original holdouts were examined in earlier studies. Repeated seeds and conditions share records. No independent confirmation cohort was available.

                cic       ton      unsw   overall
condition                                        
R0         0.999077  0.988499  0.908003  0.965193
R1         0.999077  0.988499  0.908015  0.965197
R2         0.999077  0.988509  0.907978  0.965188
R3         0.999077  0.988509  0.907990  0.965192
R4         0.999077  0.988509  0.907816  0.965134
R5         0.999077  0.988499  0.908003  0.965193
R6         0.999085  0.988489  0.907999  0.965191
R7         0.999085  0.988499  0.907804  0.965129

         old_accuracy  accuracy  balanced    recall  macro_f1       fpr      gain
dataset                                                                          
cic          0.912393  0.999079  0.998937  0.998704  0.998538  0.000829  0.086686
ton          0.702296  0.988501  0.897047  0.999082  0.921059  0.204987  0.286205
unsw         0.527447  0.907951  0.901920  0.961518  0.905774  0.157679  0.380504