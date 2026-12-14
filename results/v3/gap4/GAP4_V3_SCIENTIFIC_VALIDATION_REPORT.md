# Gap 4 V3 clean cohort audit

**H4 remains inconclusive.** This audit describes clean decisions only. No query experiments were performed. H4a, H4b and H4c are untested. No attack package, export integrity finding or robustness estimate follows from this audit.

The repository replay loader verified six real Schema 2 bundles with 200 trees each. Each frozen system evaluated its entire target cohort. Labels were used for counting after prediction. E1 trains on CIC-IDS2017 and evaluates UNSW-NB15. E3 reverses those roles. Target cohort hashes match across seeds within each direction, so independent_cohorts_n = 1 per direction. The counts below replace sampling for this descriptive audit only.

|Direction|Seed|Clean attacks|Detected and accepted (A)|Detected and inspected (B)|Missed by RF (C)|Inspected within C|
|---|---:|---:|---:|---:|---:|---:|
|E1|11|45332|129|9723|35480|21618|
|E1|22|45332|130|5227|39975|24100|
|E1|42|45332|3788|1586|39958|19926|
|E3|11|39423|65|0|39358|37475|
|E3|22|39423|46|0|39377|18096|
|E3|42|39423|201|1|39221|35606|

A + B + C equals the attack count. Inspection refers to routing for review. The outcome of that review is unknown. E3 clean recall ranges from 46/39423 to 202/39423 (0.12% to 0.51%). Existing misses cannot establish newly induced errors.

Run python -B results/v3/gap4/clean_audit.py from the project root to regenerate the aggregate CSV and verification manifest. The manifest compares a local snapshot immediately before replay with one after replay. It covers the 164 files in the Gap 3 protection scope plus Gap 3 outputs, sealed evidence, manifests and the hypothesis table, excluding Python bytecode caches. It does not establish historical integrity before this audit.
