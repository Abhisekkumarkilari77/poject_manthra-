# 2,000-label study

All files of the 2,000-label work on gaps G1 to G11 go in this folder, and it is committed only to the branch `2000-label`.

**Now:** the plan only ([PLAN.md](PLAN.md)). No code has been written or run.

**Running it later:** the code will import parts of the project that exist on `main` but not on `2000-label`. Work from a checkout of `main`, and bring the folder in with:

```powershell
git restore --source=origin/2000-label --worktree 2000_label
```

**Publishing:** `bash 2000_label/publish.sh "message"` commits this folder to `2000-label` and pushes it. It does not touch the checked-out branch.

`data/` stays on this computer.
