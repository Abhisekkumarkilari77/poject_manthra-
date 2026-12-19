# Gap 4 · Measurement checks

Q0 is clean. Q1–3 use uniform duration jitter of ±1%, ±5% and ±10%. Q4 masks about 5% of durations. Q5 masks a block of backward counts. Q6–8 round to centiseconds, round to milliseconds and truncate to milliseconds as an exporter proxy. Q9 deduplicates repeated event IDs. Q10 checks inconsistent totals outside F3. Q11 combines jitter, rounding, masking and inconsistent totals. Metrics include flagged records after source median imputation.

The 216 cells have no numerical failures. Worst mild-noise losses stay under 0.08 percentage points for balanced accuracy and 0.04 for recall. Stability of a weak classifier does not establish useful detection. These tests do not resolve the original black-box hypothesis.

               balanced   recall      fpr    flags  consistency
    condition                                                  
    0           0.50234  0.24945  0.24477  0.00160      1.00000
    1           0.50227  0.24946  0.24493  0.00160      0.99935
    2           0.50211  0.24945  0.24524  0.00160      0.99751
    3           0.50236  0.24958  0.24485  0.00160      0.99546
    4           0.50133  0.24702  0.24435  0.05219      0.99480
    5           0.50564  0.25068  0.23940  0.10150      0.97519
    6           0.50624  0.26365  0.25116  0.00158      0.98391
    7           0.50575  0.25824  0.24674  0.00158      0.99040
    8           0.50490  0.25911  0.24931  0.00160      0.98877
    9           0.50234  0.24945  0.24477  0.00160      1.00000
    10          0.50234  0.24945  0.24477  0.05157      1.00000
    11          0.50421  0.25527  0.24686  0.09762      0.98402

![Figure 11](../figures/11.png)
