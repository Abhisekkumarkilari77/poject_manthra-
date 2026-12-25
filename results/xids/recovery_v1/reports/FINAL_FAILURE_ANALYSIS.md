# Recovery study: what still fails

| Gap | Open problem | What would be needed |
|---|---|---|
| G1 | False alarms from CIC to UNSW pass 5% once near copies are left out, and one in five label draws misses a limit | More than 500 labels, a lower target, and a new network for the test |
| G2 | 33 of 48 wins, 36 needed. Fusion rarely helps LightGBM within a dataset | Limit the claim to the network, or use one signal. Either needs new test data |
| G8 | Wins only against a very weak model. 8 of 13 features change direction | Features with the same meaning on both networks, which these flow records do not contain |
| G10 | No better than a fixed schedule, and 61.1% of useful moments caught | A longer stream with real changes |

Failed settings are listed in [trials.csv](../tables/trials.csv).
