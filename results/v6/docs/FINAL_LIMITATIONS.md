# Final Scientific Limitations (QACS-IDS V6)

1. **Retrospective Three-Benchmark Scope:** All experiments use `CIC-IDS2017`, `UNSW-NB15`, and `ToN-IoT` (`23` network CSVs). No independent external network site captures were available (`independent_sites = 0`).
2. **Small Directional Sample Size (`n = 6`):** With `6` transfer directions, exact one-sided Wilcoxon tests have a minimum raw `p = 0.015625`, limiting Holm-corrected significance under multi-test families.
3. **Zero Invalid Perturbations in Gap 4 Bounds:** Because black-box perturbations clip to source bounds, `0` hard-invalid perturbations occurred among `43,200` Gap 4 rows; invalid-input rejection is verified separately on unmodified `CIC` targets (`E3 7/7`, `E5 8/8`) and fixed software tests (`18/18`).
4. **Domain Shift in LODO & UNSW/ToN:** Multi-source LODO boosts `CIC` attack recall (`57.26%`) at higher FPR (`47.86%`), but does not overcome shift into `UNSW` (`0.17%` recall) or `ToN-IoT` (`2.68%` recall) within `6` flow features.
5. **Excluded Features:** Directional byte counters and `CIC` `Protocol` remain excluded due to unverified measurement-layer alignment.
