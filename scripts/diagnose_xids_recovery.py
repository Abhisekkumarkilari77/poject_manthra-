"""Diagnostics for the recovery study: feature contract (G8), label sources (G1), near copies. Uses adapt and inner groups only."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

from src.xids import data  # noqa: E402
from src.xids.features import FEATURES, features  # noqa: E402
from src.xids.final import dev_labels  # noqa: E402
from src.xids.recovery.feature_alignment import direction  # noqa: E402
from src.xids.recovery.partitions import CFG, draw, eval_rows, label_rows  # noqa: E402

OUT = data.OUT / "recovery_v1/tables"


def contract():
    x, y = {}, {}
    for n in ("cic", "unsw"):
        r = draw(n, "adapt", 0, 100000, 106)
        x[n], y[n] = features(data.flows(n)[r]), dev_labels(n)[r]
    a = {n: direction(x[n], y[n]) for n in x}
    rows = []
    for i, (name, meaning) in enumerate(FEATURES.items()):
        c, u = x["cic"][:, i], x["unsw"][:, i]
        same = np.sign(a["cic"][i]) == np.sign(a["unsw"][i])
        rows.append(dict(feature=name, meaning=meaning, median_cic=np.median(c), median_unsw=np.median(u), zero_share_cic=(c == 0).mean(), zero_share_unsw=(u == 0).mean(), missing=int((~np.isfinite(np.r_[c, u])).sum()),
                         ks_all=ks_2samp(c, u).statistic, ks_attacks=ks_2samp(c[y["cic"] == 1], u[y["unsw"] == 1]).statistic, auc_cic=a["cic"][i] + .5, auc_unsw=a["unsw"][i] + .5, same_direction=bool(same)))
    return pd.DataFrame(rows)


def near_copies():
    """Share of inner flows equal to one of the 500 labelled flows in everything but duration."""
    rows = []
    for n in ("cic", "unsw"):
        p = data.flows(n)
        for s in CFG["seeds"]:
            key = lambda r: pd.util.hash_pandas_object(pd.DataFrame(p[r, 1:]), index=False).to_numpy()
            t, lab = eval_rows(n, "inner", s), label_rows(n, s, 500, "random", 0)[0]
            rows.append(dict(target=n, seed=s, near_copy_share=float(np.isin(key(t), key(lab)).mean())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    c, n = contract(), near_copies()
    c.to_csv(OUT / "feature_contract.csv", index=False)
    n.to_csv(OUT / "near_copies.csv", index=False)
    print(c.drop(columns="meaning").round(3).to_string(), n.groupby("target").near_copy_share.mean(), sep="\n")
