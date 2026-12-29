"""Written after the lock. Prints the report tables from the saved run files. Changes nothing."""
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results"
SEEDS = (11, 22, 42, 101, 202, 303)
runs = {(n, s): json.loads((OUT / f"run_{n}_{s}.json").read_text(encoding="utf-8")) for n in ("cic", "unsw") for s in SEEDS}


def rates(c):
    tp, fp, tn, fn = c
    f = (2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fn + fp, 1)) / 2
    return tp / max(tp + fn, 1), fp / max(fp + tn, 1), f


def share(pairs):
    n, caught = map(sum, zip(*pairs))
    return f"{caught / n:.3f} ({n:,})" if n else "-"


for n in ("cic", "unsw"):
    mine = [runs[n, s] for s in SEEDS]
    print(f"\n## {n}, arm A run by run")
    print(pd.DataFrame([dict(seed=r["seed"], recall=a[0], false_alarms=a[1], f1=a[2], f1_F=rates(r["arms"]["F"]["counts"])[2], recall_clean=c[0], false_alarms_clean=c[1],
                             host_rule=r["host_rule_recall"], labels=r["arms"]["A"]["labels"], label_attacks=r["arms"]["A"]["label_attacks"], seconds=r["seconds"])
                        for r in mine for a, c in [(rates(r["arms"]["A"]["counts"]), rates(r["arms"]["A"]["without_copies"]))]]).round(4).to_string(index=False))
    print(f"\n## {n}, every arm: mean, lowest recall, highest false alarms")
    print(pd.DataFrame({arm: dict(recall=d[0].mean(), lowest=d[0].min(), false_alarms=d[1].mean(), highest=d[1].max(), f1=d[2].mean())
                        for arm in "ABCDEF" for d in [pd.DataFrame([rates(r["arms"][arm]["counts"]) for r in mine])]}).T.round(3).to_string())
    print(f"\n## {n}, recall by attack type (flows over all seeds)")
    kinds = sorted({k for r in mine for k in r["arms"]["A"]["types"]})
    print(pd.DataFrame({k: {f"{arm} {w}": share([r["arms"][arm]["types"].get(k, {w: [0, 0]})[w] for r in mine]) for arm in "ABDE" for w in ("labelled", "not_yet")} for k in kinds}).T.to_string())
    print({f"{arm} {w}": share([r["arms"][arm][w] for r in mine]) for arm in "ABDE" for w in ("type_labelled", "type_not_yet", "new_attackers")})
    print(f"\n## {n}, arms A and D by day: recall, false alarms")
    days = sorted({d for r in mine for d in r["arms"]["A"]["days"]})
    print(pd.DataFrame({d: {f"{arm} {w}": rates([sum(v) for v in zip(*(r["arms"][arm]["days"][d] for r in mine))])[i] for arm in "AD" for i, w in enumerate(("recall", "false alarms"))}
                            | dict(attacks=sum(r["arms"]["A"]["days"][d][0] + r["arms"]["A"]["days"][d][3] for r in mine) // 6) for d in days}).T.round(3).to_string())
