# QACS hybrid exploratory results

Each arm uses the same held-out rows. Only S is source-only. U and combined use unlabeled adaptation rows.
A missing threshold means source validation could not attain 65% recall under the registered cap. Such rows fail the gate.

| Protocol | Checks | Feasible | Passed |
|---|---:|---:|---:|
| S | 36 | 14 | 0 |
| U | 36 | 10 | 0 |
| combined | 36 | 14 | 0 |
| F6 matched refit | 36 | 12 | 0 |

The F6 control refits the configured random forest on the same source partitions. It is separate from the 108 hybrid checks.

## Directional results

Means below include only feasible source thresholds. A dash indicates no operating point. The final column counts target passes.

| Arm | Direction | Feasible | Balanced accuracy | Attack recall | FPR | Passed |
|---|---|---:|---:|---:|---:|---:|
| S | E1 | 1/6 | 57.9% | 28.9% | 13.0% | 0 |
| S | E2 | 1/6 | 37.5% | 11.8% | 36.7% | 0 |
| S | E3 | 2/6 | 53.6% | 20.9% | 13.7% | 0 |
| S | E4 | 2/6 | 39.7% | 20.9% | 41.5% | 0 |
| S | E5 | 4/6 | 65.0% | 63.9% | 34.0% | 0 |
| S | E6 | 4/6 | 37.3% | 29.8% | 55.3% | 0 |
| U | E1 | 0/6 | - | - | - | 0 |
| U | E2 | 0/6 | - | - | - | 0 |
| U | E3 | 1/6 | 23.9% | 11.0% | 63.3% | 0 |
| U | E4 | 1/6 | 47.1% | 45.5% | 51.2% | 0 |
| U | E5 | 4/6 | 62.8% | 59.7% | 34.0% | 0 |
| U | E6 | 4/6 | 36.6% | 27.2% | 53.9% | 0 |
| combined | E1 | 1/6 | 45.3% | 16.2% | 25.6% | 0 |
| combined | E2 | 1/6 | 42.9% | 7.6% | 21.9% | 0 |
| combined | E3 | 2/6 | 48.9% | 44.9% | 47.0% | 0 |
| combined | E4 | 2/6 | 43.6% | 35.6% | 48.5% | 0 |
| combined | E5 | 4/6 | 62.3% | 59.7% | 35.0% | 0 |
| combined | E6 | 4/6 | 36.8% | 28.6% | 54.9% | 0 |

Partition row limit is unlimited.
Byte equivalence and session-level disjointness are unresolved. CIC Monday only supports frozen FPR verification.
Downstream analyses require feasible thresholds. Duration noise is a negative control. Cross-benchmark SHAP alone cannot certify H5.
Directional intervals resample paired direction means. The six directions share three datasets, limiting inference.
See SCIENTIFIC_GATES.csv for the status of each gate.
**Scientific acceptance is unverified.**
