"""Written after the lock. Plays arm A of one final run again and compares every alarm. usage: repeat.py NETWORK SEED"""
import sys

import numpy as np

import study

if __name__ == "__main__":
    study.locked()
    name, seed = sys.argv[1], int(sys.argv[2])
    t = study.stream_of(name, study.DATA)
    lane, every = study.lane_of(t["group"], seed), list(range(25))
    source, check = study.sources(name, seed, study.DATA)
    requests, parts = study.schedule(t, lane, seed)
    out = study.replay(t, lane, requests, parts, source, study.core.fit_zero(source, check, every, False, seed), every, False, seed)
    alarm = np.concatenate([p["alarm"] for p in out])
    with np.load(study.OUT / f"alarms_{name}_{seed}.npz") as z:
        first = np.unpackbits(z["A"], count=len(z["rows"])).astype(bool)
    print(name, seed, "alarms:", len(alarm), "different in the repeat:", int((alarm != first).sum()), "| lock intact")
