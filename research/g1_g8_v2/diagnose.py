"""Why attacks are missed: was the flow's attack family already among the released labels? Uses open labels only."""
import json

import numpy as np
import pandas as pd

import engine
import report
import run

ARM = "A3_10x50_cautious"


def main():
    rows = []
    for run_id in run.IDS:
        pair, seed = run_id.split(":")
        target = pair.split(">")[1]
        r = report.records("g1")[ARM, run_id]
        t = run.target_table(target, int(seed))
        name = run_id.replace(">", "-").replace(":", "-")
        ids_rows = np.load(run.OUT / "cohorts" / f"{target}-{seed}.npz")["rows"]
        alarm = np.unpackbits(np.load(run.OUT / "g1" / ARM / f"{name}.npz")["alarm"], count=len(ids_rows)).astype(bool)
        family = pd.read_parquet(run.ROOT / f"results/xids/data/{target}_family.parquet").iloc[:, 0].to_numpy()
        position = np.full(len(family), -1)
        position[t["row"]] = np.arange(len(t["row"]))
        ids = position[ids_rows]
        # replay the same queries to know when each family first reached the released labels
        broker = engine.Broker(t["y"], t["lane"], t["available"], 500, run.CFG["stream"]["label_delay_s"])
        spans = engine.blocks(t["start"], run.CFG["stream"]["warmup_flows"], run.CFG["stream"]["block_flows"])
        rng = np.random.default_rng([int(seed), 41])
        seen = np.zeros(len(ids), bool)
        for number, (a, b) in enumerate(spans, 1):
            now = t["start"][a]
            have, _ = broker.released(now)
            here = (ids >= a) & (ids < b)
            known = set(family[t["row"][have]]) - {"Normal"}
            seen[here] = np.isin(family[ids_rows[here]], list(known))
            count = run.CFG["g1_arms"][ARM]["queries"].get(str(number), 0)
            if count:
                low = 0 if number == 1 else spans[number - 2][0]
                pool = low + np.flatnonzero(t["lane"][low:a] & (t["available"][low:a] <= now))
                pool = pool[~np.isin(pool, broker.queried)]
                broker.request(rng.choice(pool, min(count, len(pool)), replace=False), now)
        assert len(broker.queried) == r["labels_queried"]
        attack = t["y"][ids] == 1
        for f in np.unique(family[ids_rows[attack]]):
            m = attack & (family[ids_rows] == f)
            for flag, part in (("family already labelled", m & seen), ("family not yet labelled", m & ~seen)):
                rows.append(dict(run=run_id, to=target, family=f, state=flag, attacks=int(part.sum()), caught=int(alarm[part].sum())))
    d = pd.DataFrame(rows)
    d.to_csv(run.OUT / "g1_misses_by_family.csv", index=False)
    total = d.groupby(["to", "state"])[["attacks", "caught"]].sum()
    total["recall"] = total.caught / total.attacks.clip(lower=1)
    print(total.round(3).to_string())
    by = d[d.to == "cic"].groupby("family")[["attacks", "caught"]].sum()
    by["recall"] = by.caught / by.attacks
    print(by.sort_values("attacks", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
