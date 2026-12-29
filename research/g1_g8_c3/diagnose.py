"""Why the agreement check failed. Written after its result, reads no label, and does not change the decision."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D
seen = {}
real = D.compare
def keep(a, b, packets):
    seen.update(a=a, b=b, p=packets)
    return real(a, b, packets)
D.compare = keep
write = Path.write_text
Path.write_text = lambda self, *a, **k: None  # the recorded result is not written again
D.agree()
Path.write_text = write
a, b, p = seen["a"], seen["b"], seen["p"]
def show(title, a, b):
    r = pd.DataFrame(real(a, b, p)).T
    print("\n##", title, "kept", int(r.keep.sum())); print(r[["flows", "rank_correlation", "close_share", "keep"]].to_string())
    return {k: dict(rank_correlation=float(v.rank_correlation), close_share=float(v.close_share), keep=bool(v.keep)) for k, v in r.iterrows()}
# 1. CSV gaps floored to the capture's whole milliseconds
a1 = a.copy(); a1[D.GAP] = np.floor(a1[D.GAP]); b1 = b.copy(); b1[D.GAP] = np.floor(b1[D.GAP])
r1 = show("gaps in whole milliseconds on both sides", a1, b1)
# 2. gaps where the capture shows at least 1 ms
for c in D.GAP:
    side, n = D.needs(c); u = p[side] >= n
    print(c, "flows with a gap under 1 ms in the capture: %.3f" % (b[c][u] < 1).mean())
# 3. sizes and flags: how they differ
for c in ("fwd_size_min", "fwd_size_max", "bwd_size_min", "bwd_size_max"):
    u = p[c[:3]] >= 1; print(c, (b[c][u] - a[c][u]).round().value_counts(normalize=True).head(5).round(3).to_dict())
for c in D.FLAG:
    print(c, "CSV flags per flow", (a[c] * p["flow"]).round().value_counts(normalize=True).head(4).round(3).to_dict(), "| capture", (b[c] * p["flow"]).round().value_counts(normalize=True).head(5).round(3).to_dict())
(D.OUT / "diagnosis.json").write_text(json.dumps(dict(note="after the result; not a decision", whole_ms=r1), indent=1), encoding="utf-8")
