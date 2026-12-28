# Report: step 1 of the advanced plan

28 December 2026. **The stop rule was reached. The study ends here; steps 2 to 7 were not run.**
G1 and G8 stay open. InSDN stays sealed. Nothing was installed or downloaded.

## Question
Can a detector with the 13 inputs reach 80% recall at 5% false alarms on a new network, if it gets far more labels than allowed?

## Result
Up to 40,000 labelled flows of the network itself, 100,000 other flows scored, seeds 11, 22, 42.
The threshold was picked with the scored labels known, so these values are **upper limits** for these models, not results.

| Network | Labelled flows | Random forest | LightGBM | Mark 0.75 |
|---|---|---|---|---|
| ToN-IoT | 37,842 to 38,288 | 0.997 | 0.998 | reached |
| IoT-23 | 22,380 to 22,474 | 0.815 | 0.824 | reached |
| 5G-NIDD | 26,976 to 27,679 | 0.698 | 0.700 | **too low** |
| HIKARI-2021 | 40,000 | 0.469 | 0.495 | **too low** |

Rule fixed before the run: stop if two or more networks are below 0.75. Two are.

## What is missed
- **5G-NIDD:** UDP flood, 62% of the scored attacks, is caught only about half the time. About 25% of the scored flows (seed 11) have
  inputs identical to a flow of the other class. Even the best possible rule on identical inputs would reach only 0.865.
- **HIKARI-2021:** about half of the attacks are missed. Identical inputs are not the cause there: that limit is 1.0.
  The table has no attack types, so the missed kind is unknown.
- **IoT-23:** passes, but Okiru (about 0.18), C&C (about 0.45) and heartbeat traffic (about 0.37) are mostly missed.

## What this means
- For 5G-NIDD and HIKARI, more labels are not enough with these 13 inputs and these two models: 2,000 labels are far fewer than were used here.
- TabICLv2 was **not** tried. It might do somewhat better, but the rule was fixed before the run and is kept.
- It does not prove that no model could do it. On HIKARI a much better model is possible in principle.
- The next study would need inputs that hold more information, measured alike on every network. That is a new plan, not a change to this one.

## Checks
Six checks passed, among them: groups on one side, copied formulas equal to the original, threshold search equal to a slow search.
Plan, settings and code were locked by hash before training (`lock.json`). All 8,563 project files outside this folder had the same
SHA-256 before and after. The run needs the tables in `results/g1g8_v2/c2/data`, which are not on GitHub.
