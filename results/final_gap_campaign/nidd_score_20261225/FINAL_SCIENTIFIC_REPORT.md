# One-time external test on 5G-NIDD (25 December 2026)

Protocol and lock: `configs/external_nidd/`. Scored once. Nothing was changed after the lock.

## Results
| Gap | Result | Near-copies removed (14,150 flows) | Near-copies kept (192,906 flows) |
|---|---|---|---|
| G2 | **Confirmed** | fusion wins 10 of 12; mean AURC difference -0.079 [-0.082, -0.077] | 12 of 12; -0.114 [-0.115, -0.113] |
| G1 | Not confirmed | 0 of 12 runs | 0 of 12 runs |
| G8 | Not confirmed | 0 of 12 runs | 0 of 12 runs |

An independent recount from the saved predictions gave the same G2 win counts and G1 recalls.

## What G2 does and does not show
- On a third network, a risk score combining uncertainty, novelty, disagreement and margin, fitted with 500 labelled flows, orders the network model's mistakes better than the single signal chosen on source data (always disagreement).
- Against the best single signal picked with the same 500 labels it won 11 of 12 and 12 of 12 (reported, not part of the gate).
- The detector it ranks is poor on this network: with the CIC source it misses almost all attacks. Better ranking of mistakes does not make it usable.
- It does not meet the original G2 mark: only the network model was tested, and the fusion used target labels.

## G1
Mean recall was 0.55 (CIC source) and 0.71 (UNSW source) on the smaller set, 0.47 and 0.50 on the larger. Mean false alarms stayed at or below 0.05, single runs reached 0.10. 500 labels help compared with none, but not enough. UDPFlood, the largest attack type, is mostly missed on the larger set.

## G8
With the four stable features the model either missed nearly all attacks (CIC source, smaller set) or raised false alarms on 25% to 87% of normal flows. The features that agree between CIC and UNSW do not carry over to this network.

## Limitations
Flows were rebuilt from records by an inferred rule; byte counts were corrected by 14 bytes per packet on empirical grounds; the data come from one test network; the 12 runs share the test flows.
