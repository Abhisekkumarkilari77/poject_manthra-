# 2,000-label study

All files of the 2,000-label work on gaps G1 to G11 go in this folder, and it is committed only to the branch `2000-label`.

**Now:** phases 1 and 2 are built and locked ([PLAN.md](PLAN.md), logs [1](results/PHASE1_LOG.md) and [2](results/PHASE2_LOG.md)). The recipe choice is running.

**Running it later:** the code will import parts of the project that exist on `main` but not on `2000-label`. Work from a checkout of `main`, and bring the folder in with:

```powershell
git restore --source=origin/2000-label --worktree 2000_label
```

**Publishing:** `bash 2000_label/publish.sh "message"` commits this folder to `2000-label` and pushes it. It does not touch the checked-out branch.

`data/` stays on this computer.

## Phase 1 (built)

```powershell
py -3.11 -m pytest 2000_label/checks -q -p no:cacheprovider
```

```powershell
py -3.11 2000_label/code/run.py trial 1
```

Both use made-up labels only. `results/lock_1.json` holds the hashes of the locked files.
