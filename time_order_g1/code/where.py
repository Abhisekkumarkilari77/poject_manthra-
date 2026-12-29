"""Written after the lock. Which normal flows of arm A raise false alarms. Uses the answers; a diagnosis, not a result. usage: where.py cic|unsw"""
import json
import sys

import numpy as np
import pandas as pd

import study

NAMES = ["sender_flows", "sender_receivers", "sender_ports", "sender_no_reply", "receiver_flows", "receiver_senders", "receiver_no_reply", "pair_flows",
         "pair_focus", "pair_sameness", "pair_regularity", "sender_growth"]
name = sys.argv[1]
t = study.stream_of(name, study.DATA)
y, sender, receiver = t["y"], t["sender"], t["receiver"]
attackers, victims = np.unique(sender[y == 1]), np.unique(receiver[y == 1])
minute = (t["start"] // 60).astype(int)
table = []
for seed in study.SET["seeds"]:
    r = json.loads((study.OUT / f"run_{name}_{seed}.json").read_text(encoding="utf-8"))
    with np.load(study.OUT / f"alarms_{name}_{seed}.npz") as z:
        rows, a, d = z["rows"], *(np.unpackbits(z[k], count=len(z["rows"])).astype(bool) for k in "AD")
    part = np.repeat(np.arange(len(r["arms"]["A"]["parts"])), [sum(p["counts"]) for p in r["arms"]["A"]["parts"]])
    table.append(pd.DataFrame(dict(seed=seed, row=rows, part=part, a=a, d=d))[y[rows] == 0])
f = pd.concat(table)
f["sender"], f["receiver"] = sender[f.row], receiver[f.row]
f["victim"] = np.isin(f.receiver, victims) | np.isin(f.sender, victims)
f["attacker"] = np.isin(f.sender, attackers) | np.isin(f.receiver, attackers)
print(name, "attackers", len(attackers), "victims", len(victims), "| share of attacks from the busiest sender", round(np.bincount(sender[y == 1]).max() / y.sum(), 3),
      "| busiest receiver", round(np.bincount(receiver[y == 1]).max() / y.sum(), 3))
worst = f.groupby("part").a.mean().sort_values(ascending=False).index[:3]
print("share of all false alarms that come from each part", (f[f.a].groupby("part").size() / f.a.sum()).round(3).to_dict())
for p in worst:
    q = f[f.part == p]
    alarm = q[q.a]
    x = np.asarray(t["x"][np.sort(alarm.row.unique()[:20000])])[:, 13:]
    calm = np.asarray(t["x"][np.sort(q[~q.a].row.unique()[:20000])])[:, 13:]
    print(f"part {p}: false alarms A {q.a.mean():.3f}, D {q.d.mean():.3f}; of A's false alarms: touch an attacker {alarm.attacker.mean():.2f} (all normal flows {q.attacker.mean():.2f}), touch a victim {alarm.victim.mean():.2f} ({q.victim.mean():.2f})",
          "| three busiest senders", (alarm.sender.value_counts(normalize=True).head(3).round(2)).to_dict(), "| receivers", alarm.receiver.value_counts(normalize=True).head(3).round(2).to_dict())
    print(pd.DataFrame(dict(false_alarm=np.median(x, 0), quiet=np.median(calm, 0)), index=NAMES).T.round(2).to_string())
    m = minute[alarm.row.unique()]
    print("   minutes with most", pd.Series(m).value_counts().head(5).rename(lambda v: str(pd.to_datetime(v, unit="m"))[5:16]).to_dict())
