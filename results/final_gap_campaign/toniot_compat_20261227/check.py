"""Label-free check of the ToN-IoT processed network files. Parses seven traffic columns only."""
import json, sys, zipfile
import numpy as np, pandas as pd
sys.path.append(r"D:\final_year_sample\scripts\external_iot23")
from audit import PRIMITIVES, Signatures, clean

COLS = dict(ts="ts", proto="proto", duration="duration", src_pkts="orig_pkts", src_ip_bytes="orig_ip_bytes",
            dst_pkts="resp_pkts", dst_ip_bytes="resp_ip_bytes")
total, shapes, files, days = Signatures(), Signatures(), [], {}
with zipfile.ZipFile(sys.argv[1]) as z:
    for name in sorted((n for n in z.namelist() if n.endswith(".csv")), key=lambda n: int(n.rsplit("_", 1)[1][:-4])):
        info = dict(file=name.rsplit("/", 1)[1], ts_min=None, ts_max=None)
        with z.open(name) as f:
            for c in pd.read_csv(f, usecols=list(COLS), dtype=str, chunksize=500_000, encoding="utf-8-sig"):
                d, counts, low, high = clean(c.rename(columns=COLS))
                for k, v in counts.items():
                    info[k] = info.get(k, 0) + v
                info["zero_duration"] = info.get("zero_duration", 0) + int((d.duration_s == 0).sum())
                info["no_reply"] = info.get("no_reply", 0) + int((d.bwd_packets == 0).sum())
                info["ts_min"] = min(low, info["ts_min"] or low); info["ts_max"] = max(high, info["ts_max"] or high)
                ts = pd.to_numeric(c.ts, errors="coerce").dropna()
                for day, n in pd.to_datetime(ts, unit="s").dt.date.astype(str).value_counts().items():
                    days[day] = days.get(day, 0) + int(n)
                for store, cols in ((total, PRIMITIVES), (shapes, PRIMITIVES[1:])):
                    keys, n = np.unique(pd.util.hash_pandas_object(d[cols].round(6), index=False).to_numpy(), return_counts=True)
                    store.add(keys, n)
        files.append(info)
        print(info["file"], info["rows"], info["usable"], len(total.key), len(shapes.key), flush=True)
        json.dump(dict(labels_parsed=False, files=files, days=dict(sorted(days.items())), signatures=len(total.key),
                       kept=int(total.count.sum()), signatures_ignoring_duration=len(shapes.key),
                       kept_ignoring_duration=int(shapes.count.sum())), open(sys.argv[2], "w"), indent=1, default=float)
t = pd.DataFrame(files)
print(t.drop(columns=["file", "ts_min", "ts_max"]).sum().to_string())
print("signatures", len(total.key), "kept", int(total.count.sum()), "ignoring duration", len(shapes.key))
print(dict(sorted(days.items())))
