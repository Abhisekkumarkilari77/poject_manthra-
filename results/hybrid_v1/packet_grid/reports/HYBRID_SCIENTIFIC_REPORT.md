# QACS hybrid exploratory results

Each arm uses the same held-out rows. Only S is source-only. U and combined use unlabeled adaptation rows.
A missing threshold means source validation could not attain 65% recall under the registered cap. Such rows fail the gate.

| Protocol | Checks | Feasible | Passed |
|---|---:|---:|---:|
| S | 36 | 12 | 0 |
| U | 36 | 10 | 0 |
| combined | 36 | 12 | 0 |
| F6 matched refit | 36 | 14 | 0 |

The F6 control refits the configured random forest on the same source partitions. It is separate from the 108 hybrid checks.

## Directional results

Means below include only feasible source thresholds. A dash indicates no operating point. The final column counts target passes.

| Arm | Direction | Feasible | Balanced accuracy | Attack recall | FPR | Passed |
|---|---|---:|---:|---:|---:|---:|
| S | E1 | 1/6 | 47.5% | 7.5% | 12.5% | 0 |
| S | E2 | 1/6 | 45.2% | 9.7% | 19.4% | 0 |
| S | E3 | 2/6 | 52.4% | 17.8% | 12.9% | 0 |
| S | E4 | 2/6 | 39.7% | 22.5% | 43.1% | 0 |
| S | E5 | 3/6 | 65.9% | 66.8% | 35.0% | 0 |
| S | E6 | 3/6 | 37.2% | 33.2% | 58.8% | 0 |
| U | E1 | 0/6 | - | - | - | 0 |
| U | E2 | 0/6 | - | - | - | 0 |
| U | E3 | 2/6 | 39.2% | 18.7% | 40.3% | 0 |
| U | E4 | 2/6 | 35.5% | 14.9% | 43.9% | 0 |
| U | E5 | 3/6 | 65.6% | 60.1% | 28.9% | 0 |
| U | E6 | 3/6 | 37.9% | 31.9% | 56.1% | 0 |
| combined | E1 | 1/6 | 47.0% | 8.9% | 15.0% | 0 |
| combined | E2 | 1/6 | 41.7% | 9.0% | 25.6% | 0 |
| combined | E3 | 2/6 | 40.8% | 25.4% | 43.8% | 0 |
| combined | E4 | 2/6 | 29.0% | 20.0% | 62.1% | 0 |
| combined | E5 | 3/6 | 65.6% | 60.6% | 29.3% | 0 |
| combined | E6 | 3/6 | 42.6% | 21.8% | 36.7% | 0 |

Partition row limit is 12000.
Byte equivalence and session-level disjointness are unresolved. CIC Monday only supports frozen FPR verification.
Downstream analyses require feasible thresholds. Duration noise is a negative control. Cross-benchmark SHAP alone cannot certify H5.
Directional intervals resample paired direction means. The six directions share three datasets, limiting inference.
See SCIENTIFIC_GATES.csv for the status of each gate.
**Scientific acceptance is unverified.**
