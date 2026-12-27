"""usage: guard.py before|after   'after' fails if any lock or locked file differs from 'before'."""
import json
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))
from xids2.guard import ROOT, snapshot  # noqa: E402

path = ROOT / "results/g1g8_v2/lock_state_before.json"
now = snapshot()
for name, lock in now.items():
    states = list(lock["files"].values())
    print(f"{name}: {states.count('ok')} ok, {states.count('changed')} changed, {states.count('missing')} missing")
if sys.argv[1] == "before":
    path.write_text(json.dumps(now, indent=1), encoding="utf-8")
else:
    same = json.loads(path.read_text(encoding="utf-8")) == now
    print("unchanged since before" if same else "DIFFERENT FROM BEFORE")
    sys.exit(0 if same else 1)
