"""The 12 inputs of PLAN.md section 5. All counts use only flows that finished in the window up to the flow's own minute."""
import numpy as np
import pandas as pd

NAMES = ["sender_flows", "sender_receivers", "sender_ports", "sender_no_reply", "receiver_flows", "receiver_senders", "receiver_no_reply",
         "pair_flows", "pair_focus", "pair_sameness", "pair_regularity", "sender_growth"]
COUNTS = [0, 1, 2, 4, 5, 7]  # these get a relative form
SHORT, LONG, HOUR, STEPS, BINS = 5, 30, 60, 8, 160


def codes(*columns):
    """One integer code per distinct combination."""
    out = pd.factorize(columns[0])[0].astype(np.int64)
    for c in columns[1:]:
        second = pd.factorize(c)[0].astype(np.int64)
        out = pd.factorize(out * (second.max() + 1) + second)[0].astype(np.int64)
    return out


class Window:
    """Sums over sliding windows of whole minutes, for many keys at once."""

    def __init__(self, minute):
        self.low = int(minute.min())
        self.size = int(minute.max()) - self.low + LONG + 2
        if self.size > 400_000:
            raise ValueError("recording too long")

    def at(self, key, minute):
        return key * self.size + (minute - self.low)

    def total(self, key, minute, weight, end, ask):
        """Sum of weights whose interval [minute, end) covers the asked position."""
        place = np.concatenate([self.at(key, minute), self.at(key, end)])
        order = np.argsort(place, kind="stable")
        running = np.cumsum(np.concatenate([weight, -weight])[order])
        found = np.searchsorted(place[order], ask, side="right") - 1
        return np.where(found >= 0, running[np.maximum(found, 0)], 0)

    def flows(self, key, minute, ask, length, weight=None):
        place, inverse = np.unique(self.at(key, minute), return_inverse=True)
        w = np.bincount(inverse, weights=weight).round().astype(np.int64)
        k, m = place // self.size, place % self.size + self.low
        return self.total(k, m, w, m + length, ask)

    def distinct(self, key, other, minute, ask, length):
        """How many different `other` values each key met in the window."""
        both = codes(key, other)
        place, first = np.unique(self.at(both, minute), return_index=True)
        b, m, k = place // self.size, place % self.size + self.low, key[first]
        following = np.r_[np.where(b[1:] == b[:-1], m[1:], np.iinfo(np.int64).max), np.iinfo(np.int64).max]
        return self.total(k, m, np.ones(len(m), np.int64), np.minimum(m + length, following), ask)

    def rank(self, value, minute, weight, v, t):
        """Share of all flows of the last hour with a smaller value, plus half of those in the same step."""
        step = lambda a: np.minimum((np.log1p(a) * STEPS).astype(np.int64), BINS - 1)
        table = np.bincount((minute - self.low) * BINS + step(value), weights=weight, minlength=self.size * BINS).reshape(self.size, BINS)
        total = np.vstack([np.zeros(BINS), np.cumsum(table, axis=0)])
        t = t - self.low + 1
        rows, back = np.unique(t, return_inverse=True)
        hour = total[rows] - total[np.maximum(rows - HOUR, 0)]
        below, everything = np.cumsum(hour, axis=1) - hour, hour.sum(1)
        s = step(v)
        return (below[back, s] + 0.5 * hour[back, s]) / np.maximum(everything[back], 1)


def sameness(win, pair, minute, kind, ask_pair, ask_minute):
    """Share of the pair's flows in the window that have its most common packet and byte counts."""
    ask, back = np.unique(win.at(ask_pair, ask_minute), return_inverse=True)
    use = np.isin(pair, np.unique(ask_pair))
    d = pd.DataFrame(dict(place=win.at(pair[use], minute[use]), kind=kind[use])).value_counts().reset_index().sort_values("place", kind="stable")
    place, kind, n = d.place.to_numpy(), d.kind.to_numpy(), d["count"].to_numpy()
    floor = (ask // win.size) * win.size
    a, b = np.searchsorted(place, np.maximum(ask - SHORT + 1, floor), "left"), np.searchsorted(place, ask, "right")
    out, length = np.zeros(len(ask)), b - a
    batch = np.cumsum(length) // 5_000_000
    for i in np.unique(batch):
        q = np.flatnonzero(batch == i)
        owner = np.repeat(np.arange(len(q)), length[q])
        rows = np.arange(length[q].sum()) - np.repeat(np.cumsum(length[q]) - length[q], length[q]) + np.repeat(a[q], length[q])
        g = pd.DataFrame(dict(owner=owner, kind=kind[rows], n=n[rows])).groupby(["owner", "kind"]).n.sum().groupby("owner")
        out[q] = (g.max() / g.sum()).reindex(range(len(q))).to_numpy()
    return out[back]


def inputs(d, asked):
    """d: arrays sender, receiver, port, minute, no_reply, kind of every counted flow. asked: positions. -> (plain, relative), 12 columns each."""
    d = {k: v.astype(np.int64) for k, v in d.items()}
    win = Window(d["minute"])
    s, r, m, none = d["sender"], d["receiver"], d["minute"], d["no_reply"].astype(float)
    p = codes(s, r)
    out, ranked = np.zeros((len(asked), 12)), {}

    def sided(key, other):
        """Counts for every (key, minute) that occurs, and where the asked flows find theirs."""
        place, inverse, weight = np.unique(win.at(key, m), return_inverse=True, return_counts=True)
        when, mine = place % win.size + win.low, inverse[asked]
        n = win.flows(key, m, place, SHORT)
        return place, when, weight, mine, n

    def put(column, value, when, weight, mine):
        out[:, column] = value[mine]
        ranked[column] = win.rank(value, when, weight, value[mine], m[asked])

    place, when, weight, mine, n = sided(s, r)
    put(0, n, when, weight, mine)
    put(1, win.distinct(s, r, m, place, SHORT), when, weight, mine)
    put(2, win.distinct(s, d["port"], m, place, SHORT), when, weight, mine)
    out[:, 3] = (win.flows(s, m, place, SHORT, none) / n)[mine]
    long = win.flows(s, m, place, LONG)
    out[:, 11] = (np.log1p(n) - np.log1p(long / (LONG / SHORT)))[mine]
    sender_n = n[mine]
    place, when, weight, mine, n = sided(r, s)
    put(4, n, when, weight, mine)
    put(5, win.distinct(r, s, m, place, SHORT), when, weight, mine)
    out[:, 6] = (win.flows(r, m, place, SHORT, none) / n)[mine]
    place, when, weight, mine, n = sided(p, p)
    put(7, n, when, weight, mine)
    out[:, 8] = n[mine] / sender_n
    out[:, 10] = (win.flows(place // win.size, when, place, LONG))[mine] / LONG
    out[:, 9] = sameness(win, p, m, d["kind"], p[asked], m[asked])
    relative = out.copy()
    for c in COUNTS:
        out[:, c] = np.log1p(out[:, c])
        relative[:, c] = ranked[c]
    return out.astype(np.float32), relative.astype(np.float32)


def slow(d, i):
    """The same 12 plain inputs of one flow, counted one by one. Written separately, for checking."""
    t, s, r = d["minute"][i], d["sender"][i], d["receiver"][i]
    near = np.flatnonzero((d["minute"] <= t) & (d["minute"] > t - 30) & ((d["sender"] == s) | (d["receiver"] == r)))
    f = {k: v[near] for k, v in d.items()}
    five = f["minute"] > t - 5
    a, b = f["sender"] == s, f["receiver"] == r
    x, y, z = a & five, b & five, a & b & five
    common = pd.Series(f["kind"][z]).value_counts().iloc[0]
    return np.array([np.log(1 + x.sum()), np.log(1 + len(np.unique(f["receiver"][x]))), np.log(1 + len(np.unique(f["port"][x]))), f["no_reply"][x].mean(),
                     np.log(1 + y.sum()), np.log(1 + len(np.unique(f["sender"][y]))), f["no_reply"][y].mean(), np.log(1 + z.sum()),
                     z.sum() / x.sum(), common / z.sum(), len(np.unique(f["minute"][a & b])) / 30, np.log(1 + x.sum()) - np.log(1 + a.sum() / 6)])


def inputs_in_slices(d, asked, most=2_500_000, recount=0, seed=0):
    """`inputs`, slice by slice in time to save memory. Each slice also holds the 65 minutes before it, so the numbers are the same.

    Returns (plain, relative, recounted flows, largest difference to the slow count)."""
    order = np.argsort(d["minute"], kind="stable")
    d = {k: v[order] for k, v in d.items()}
    where = np.empty(len(order), np.int64)
    where[order] = np.arange(len(order))
    asked = where[asked]
    minute = d["minute"]
    plain, relative = np.zeros((len(asked), 12), np.float32), np.zeros((len(asked), 12), np.float32)
    test = np.zeros(len(asked), bool)
    test[np.random.default_rng([seed, 5]).choice(len(asked), min(recount, len(asked)), replace=False)] = True
    a, worst = 0, 0.0
    while a < len(minute):
        b = len(minute) if a + most >= len(minute) else np.searchsorted(minute, minute[a + most], "left")
        if b <= a:  # one minute holds more than a slice
            b = np.searchsorted(minute, minute[a], "right")
        before = np.searchsorted(minute, minute[a] - HOUR - SHORT + 1, "left")  # an hour of counts, each with its own window
        mine = np.flatnonzero((asked >= a) & (asked < b))
        if len(mine):
            part = {k: v[before:b] for k, v in d.items()}
            plain[mine], relative[mine] = inputs(part, asked[mine] - before)
            for j in mine[test[mine]]:
                worst = max(worst, float(np.abs(slow(part, asked[j] - before) - plain[j]).max()))
        a = b
    return plain, relative, int(test.sum()), worst
