# 5G-NIDD compatibility audit (25 December 2026)

No label column was loaded.

## File
- `Data_sets/Combined.zip`, one member `Combined.csv`, 1,215,890 rows, 52 columns. SHA-256 `07531b251f3f35be70bf1d3dcca2e27274bd1b267c5a057c0fcea18668b9293d`.
- The plan's folder `Data_sets/5G-NIDD/` and `README.pdf` are not there. Source, version, licence and download date are not recorded.
- The paper (arXiv 2212.01298) gives the dataset link http://ieee-dataport.org/10203. The dataset licence was not found.

## Problems
1. **Records, not flows.** 60% of rows have `Cause = Status` and durations stop near 5 s. There are no IP addresses, ports or timestamps, so flows cannot be rebuilt. CIC-IDS2017 and UNSW-NB15 rows are whole flows.
2. **Bytes include Ethernet.** Smallest packets are 54 (TCP) and 42 (UDP) bytes. 14 bytes per packet are removed. The paper does not define the fields.
3. **GTP was stripped** by the dataset authors with TraceWrangler (paper summary, not checked word for word).
4. **Grouping is weak.** Only identical feature values can group rows; sessions cannot be kept together.

## Counts
| Step | Rows |
|---|---|
| In the file | 1,215,890 |
| Other protocols | 34,179 |
| Invalid | 0 |
| Duplicates of another row | 943,037 |
| Kept (at most 20 copies) | 535,612 |
