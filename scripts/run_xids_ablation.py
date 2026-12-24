"""Robustness and explanation stability of all six loss combinations (RG06).

Added after the first transfer results were seen, because the main stage attacks only the first and last variant.
It changes no model and selects nothing.
"""
from __future__ import annotations

import argparse

from run_xids_analysis import attack, data, features, labels, load, np, pd, perturb, rowwise, shapley, LOCK


def main(seed):
    cfg, rows = data.config(), []
    strength = cfg["adversarial"]["strengths"]["strong"]
    for exp, (source, target) in cfg["experiments"].items():
        bundle, _ = load(source, seed)
        rng = np.random.default_rng(seed)
        background = features(data.flows(source)[rng.choice(data.partitions(source, seed)["train"], 200, replace=False)])
        test, flows = data.partitions(target, seed)["test"], data.flows(target)
        y = labels(target).open(LOCK)[test]
        attacks = flows[rng.choice(test[y == 1], cfg["adversarial"]["flows"], replace=False)]
        mixed = np.vstack([attacks[:50], flows[rng.choice(test[y == 0], 50, replace=False)]])
        changed = features(perturb(mixed, strength, rng))
        for variant in cfg["proposed"]["variants"]:
            d = bundle["net_" + variant]
            found = d.probability(features(attacks)) >= d.threshold
            evaded = attack(attacks, d.probability, d.threshold, strength, [50], seed)["score", 50]
            phi = [shapley(d.margin, v, background, 20, seed)[0] for v in (features(mixed), changed)]
            rows.append(dict(experiment=exp, seed=seed, model="net_" + variant, recall_before=found.mean(),
                             recall_after=(found & ~evaded).mean(), explanation_cosine=rowwise(*phi)["cosine"]))
    pd.DataFrame(rows).to_csv(data.OUT / f"ablation_{seed}.csv", index=False)
    print("ablation", seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    main(p.parse_args().seed)
