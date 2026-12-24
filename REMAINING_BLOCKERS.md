# Remaining blockers

| Item | Why it is open | What would close it |
|---|---|---|
| CIC → UNSW detection | Every model fails, and several features change direction between datasets | Labelled target flows, or training data from several networks. Further tuning on these test sets would not be valid |
| Risk fusion (G2) | The learned weights do not transfer reliably | A new idea tested on an unused dataset |
| Independent confirmation | Both datasets were already used in this project | A dataset never used here |
| Uniform feature extraction from packets | The CIC captures were deleted on 24 December 2026, and the UNSW archive is incomplete | Downloading both capture sets again |
| Real network attacks | Only flow records were changed | A controlled test network |
| Novelty | A short search found close work: [Cantone et al.](https://arxiv.org/abs/2402.10974) and [Layeghy and Portmann](https://arxiv.org/abs/2205.04112) on cross-dataset failure, and [explanation-guided adversarial training](https://arxiv.org/abs/2603.01938) on joint training. Only search results were read | A full literature review |
| Paper submission | Venue, page limit, template and author list are unknown, and some references are not verified | Your decision and a reference check |
| Industrial claims | Neither dataset contains industrial traffic | An industrial dataset |
