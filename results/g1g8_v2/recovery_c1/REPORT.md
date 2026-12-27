# G1 and G8 recovery campaign c1

Run on 27 December 2026 on CIC-IDS2017 and UNSW-NB15, open flow groups only. Rules: `research/g1_g8_v2/config/`.

**Both development gates failed. G1 and G8 stay open, and the new network stays sealed.**

## What was run
Target flows in time order. The first 100,000 are watched but not scored; scoring goes in blocks of 100,000.
A label can be asked only for a finished flow in a 10% annotation lane, arrives one hour later, and at most 500 are
given per run. Scored flows are never labelled. 12 runs: two directions, six seeds. Old 13 features, random forest.

## G1 (every run: recall >= 0.80, false alarms <= 0.05, macro-F1 above source only)

| Arm | Runs passed | Lowest recall | Highest false alarms | Passed without near copies |
|---|---|---|---|---|
| A0 source only | 0 | 0.056 | 0.811 | 0 |
| A1 one early batch of 500 | 6 | 0.017 | 0.102 | 5 |
| A2 10 batches of 50 | 4 | 0.251 | 0.126 | 0 |
| A2 5 batches of 100 | 4 | 0.241 | 0.115 | 2 |
| A3 batches, cautious threshold | 6 | 0.249 | 0.123 | 1 |
| A4 correction of the source score | 0 | 0.268 | 0.429 | 0 |
| A5 30 labels in every block | 1 | 0.241 | 0.166 | 0 |
| O0 registered-style recipe, not time-ordered | 11 | 0.841 | 0.058 | 11 |

"Without near copies" drops scored flows that share packets, bytes and protocol with a labelled flow.

## Why G1 fails
- **UNSW to CIC fails in every time-ordered arm** (A3: mean recall 0.32, false alarms 0.095). CIC's attack types come on
  different days. With the source model alone, CIC recall is high but false alarms are 0.65.
- On the A3 runs, attacks whose type was not yet among the labels were 99% of CIC's scored attacks; recall on them was
  0.32. DoS recall was 0.02 and web attack recall 0.003. (`g1_misses_by_family.csv`)
- A2 to A4 used all 500 labels by CIC's Wednesday. A5 spread them over the whole stream and did worse, so that was
  not the main cause.
- In hindsight, with all labels and the best single threshold, the A3 final model reaches at least 0.779 recall at 5%
  false alarms in every run. This uses the answers and is not a result.
- CIC to UNSW passes all 6 runs in A1 and A3, but in A3 mostly not once near copies are removed.

## G8 (every run: macro-F1 gain over all 13 features > 0.01, interval above zero)

| Comparison | Best runs passed | Mean gain range over sizes |
|---|---|---|
| Chosen subset against all 13 | 1 | -0.094 to -0.003 |
| Subset of relative features against all 13 relative | 1 | -0.100 to +0.004 |
| Random subset of the same size | 1 | -0.073 to +0.000 |
| Choice by agreement with 100 labels | 0 | -0.068 |

Relative features against original ones, all 13: mean -0.018. Chosen subsets did no better than random ones.

## Earlier results, traced from saved files
- Registered 500-label G1: 11 of 12, highest false alarm rate 0.0511 (`results/xids/completion/g1.csv`).
- Registered G8: interval above zero in 9 of 12, gain above 0.01 in 6 (`completion/g8.csv`).
- Raw-capture study, labels from the earlier half: 3 and 4 of 12 (`results/g1g8_v2/step2_runs.csv`).

The completion test labels were not reopened, so their confusion counts were not recomputed.

## Checks
- All 312 saved runs: counts recomputed from the stored predictions and equal.
- 142 tests pass, 8 of them new (leakage, label broker, gate boundaries).
- 5,044 tracked and dataset files: same SHA-256 before and after. Lock files unchanged. The dashboard was not changed.

## Where this differs from the plan
- New folders in this checkout, not a separate worktree, and fewer files than the suggested layout.
- Only CIC and UNSW were used, so no third network was available for inner selection.
- The one-hour label delay is an assumption; no registered value exists. Other delays were not tried.
- A4 ran because the protocol's condition held; its form, and A5, were written after seeing earlier arms.
- G8 used the A2 label schedule and was not rerun with A5's.
- The 0.01 gain comes from the plan. The registered G8 mark asked only for an interval above zero.
- Not tried: learned encoder (needs two source networks per fold), labels picked by uncertainty, labels triggered by
  drift, other label delays, development on the other used networks. Untried does not mean they would fail.
- No freeze, rehearsal or external run, because the gates failed.

## A next study that would be valid
Several source networks instead of one, so that more attack types are seen before they appear on the target, and a
claim that states what happens on attack types that have never been labelled.

## Reproduce
```
python research/g1_g8_v2/run.py develop g1
python research/g1_g8_v2/run.py develop g8
python research/g1_g8_v2/a4.py
python research/g1_g8_v2/a5.py
python research/g1_g8_v2/diagnose.py
python research/g1_g8_v2/run.py report
python -m pytest research/g1_g8_v2/tests -q
```
Finished runs are skipped; delete `results/g1g8_v2/recovery_c1` only if you mean to repeat them. Times: G1 about 30
minutes, G8 about 80 minutes on 8 cores.

Saved predictions, per-run records, logs and file inventories are kept on this machine and not committed.
