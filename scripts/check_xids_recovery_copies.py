"""Added after the outer look, changes no choice: the frozen G1 detector scored without test flows that equal a labelled flow in all but duration."""
from run_xids_recovery import CFG, CROSS, SEEDS, TABLES, cal, data, dev_labels, eval_rows, features, fit_g1, frozen, label_rows, np, pd, pool, score, torch


def one(job):
    torch.set_num_threads(1)
    (exp, seed), c, out = job, frozen("g1"), []
    source, target = CROSS[exp]
    r, p = eval_rows(target, "outer", seed), data.flows(target)
    y, key = dev_labels(target)[r], lambda i: pd.util.hash_pandas_object(pd.DataFrame(p[i, 1:]), index=False).to_numpy()
    k, x = key(r), features(p[r])
    for number in range(CFG["g1"]["draws"]):
        m, yl = fit_g1(c["method"], c["attacks"], number, source, target, seed)
        h = m.score(x) >= cal.threshold(m.oof[yl == 0], c["policy"], c["value"])
        new = ~np.isin(k, key(label_rows(target, seed, 500, c["attacks"], number)[0]))
        out.append(dict(experiment=exp, seed=seed, draw=number, copy_share=float(1 - new.mean()), attacks_left=int((y[new] == 1).sum()), **score(y[new], h[new])))
    return out


if __name__ == "__main__":
    d = pd.DataFrame([v for o in pool([(e, s) for e in CROSS for s in SEEDS], one, 6) for v in o])
    d.to_csv(TABLES / "g1_outer_without_copies.csv", index=False)
    r = d.groupby(["experiment", "seed"])[["copy_share", "attacks_left", "macro_f1", "attack_recall", "fpr"]].mean()
    print(r.round(4).to_string(), "runs passing", int(((r.attack_recall >= .8) & (r.fpr <= .05)).sum()))
