"""Arm A5: the same 500 labels spread over the whole stream. See config/a5.json."""
import json

from joblib import Parallel, delayed

import engine
import run

SPEC = json.loads((run.HERE / "config/a5.json").read_text(encoding="utf-8"))


def one(run_id):
    if run.done("g1", SPEC["arm"], run_id):
        return
    pair, seed = run_id.split(":")
    source, target = pair.split(">")
    seed = int(seed)
    t = run.target_table(target, seed)
    (xs, ys), valid, _ = run.source_rows(source, seed)
    cfg = run.settings(run.CFG["model"]["g1"]["trees"])
    zero = run.fit_zero(xs, ys, valid, seed, cfg["trees"], cfg["rate"], 2)
    queries, left = {}, cfg["budget"]
    for block in range(1, len(engine.blocks(t["start"], cfg["warmup"], cfg["block"])) + 1):
        queries[block] = min(SPEC["per_block"], left)
        left -= queries[block]
    out = run.replay(t, (xs, ys), queries, seed, cautious=SPEC["cautious"], zero=zero, **cfg)
    y = t["y"][out["ids"]]
    score = engine.alarm_score(out["last"][0], t["x"][out["ids"]])
    run.save("g1", SPEC["arm"], run_id, t, out,
             dict(ceiling_final_model=run.ceiling(y, score), auc_final_model=float(run.roc_auc_score(y, score))))
    print("a5", run_id, "done", flush=True)


if __name__ == "__main__":
    import a5
    Parallel(n_jobs=3)(delayed(a5.one)(i) for i in run.IDS)
