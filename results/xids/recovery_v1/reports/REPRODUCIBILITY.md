# Recovery study: how to repeat it

```powershell
python scripts/audit_xids_recovery.py
```
```powershell
python -m pytest tests/xids/recovery -q
```

The inner runs (about 1 hour on 8 cores) are `python scripts/run_xids_recovery.py inner g8`, then `g2`, `g10` and `g1`. Finished jobs are kept in `cache/`, so a stopped run continues. `choose` and `outer` refuse to run twice. To repeat them, use a copy of the project without `manifests/frozen.json` and the `*_outer.csv` tables.

Seeds: 11, 22, 42, 101, 202, 303. Versions are in [environment.json](../manifests/environment.json), code hashes in [model_registry.json](../manifests/model_registry.json), groups in [data_lineage.json](../manifests/data_lineage.json).

| Commit | Content |
|---|---|
| 810b5e9 | Declare exploratory recovery study for G1, G2, G8 and G10 before running it |
| 23ea5ee | Add recovery methods, runner and tests before the full runs |
| ed711e0 | Freeze recovery choices from inner groups before scoring outer groups |
| b73b40d | Add recovery reports, near-copy check and result tests |
| f6cdc7f | Record recovery results: G1, G8 and G10 meet the development target, G2 does not |
