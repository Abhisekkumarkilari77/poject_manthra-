# Final Gap Status Matrix (V6 Three-Benchmark Scope)

| Gap | Implementation | Evidence Status | Hypothesis Verdict | Key Evidence Path |
|---|---|---|---|---|
| **Gap 1** | Implemented & evaluated (18 single-src + 9 LODO) | Supported | `H1` supported (`-29.75 pp`, `p_holm=0.03125`) | `results/v3/gap1/`, `results/v6/lodo/` |
| **Gap 2** | Implemented & evaluated (18 runs × 9 signal ablations) | Not supported | `H2` not supported (`p_holm >= 0.9375`) | `results/v5/tables/`, `results/v6/ablation/` |
| **Gap 3** | Implemented & evaluated (`R0`–`R4` + `protect0.5`) | Not supported | `H3` not supported (`p_holm >= 0.65625`) | `results/v5/tables/policy_summary.csv` |
| **Gap 4** | Implemented & evaluated (`216` configs, `43,200` rows) | Supported (E1/E3 block) | `H4` qualified support (`E2/E4/E5/E6` 0% block) | `results/v6/gap4/` |
| **Gap 5** | Implemented & evaluated (`72` cells, `54,000` pairs) | Supported | `H5` supported (`p_raw=0.0156` all 6 dirs) | `results/v6/gap5/` |
| **Gap 6** | Implemented & evaluated (`90` strategy rows) | Supported | `H6` supported (`82.18%` saving, `p_holm=1.14e-5`) | `results/v6/gap6/` |
| **Gap 7** | Implemented & evaluated (`0` leakage violations) | Supported | `H7` supported (`164/164` protected intact) | `results/v6/integrity/integrity_audit_v6.json` |
| **Gap 8** | Implemented & evaluated (`F6`, `F11` verified) | Supported | `G8` verified (`bytes`/`CIC-proto` excluded) | `results/v5/tables/feature_contract.csv` |
| **External** | **Blocked by unavailable external data** | Blocked | Prospective confirmation `pending` (`sites=0`) | `results/v5/manifests/confirmation_lock.json` |
