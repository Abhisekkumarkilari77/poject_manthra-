"""Split and label choice of PLAN.md. Nothing in this file ever receives a label."""
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler


def blocks(sender, minute):
    """(shifted minute, function giving the block number of every flow at a given minute). A block is one sender and ten minutes."""
    m = minute.astype(np.int64) - int(minute.min()) + 10
    return m, lambda when: sender.astype(np.int64) * 10_000_000 + when // 10


def halves(sender, minute, group, seed):
    """(labelling rows, scoring rows). They share no block and no copy, and are 5 minutes apart for every sender."""
    m, block = blocks(sender, minute)
    here = block(m)
    units = np.unique(here)
    order = np.argsort(pd.util.hash_array(units.astype(np.uint64) ^ np.uint64(seed * 7919 + 1)), kind="stable")
    ours = units[order[:len(units) // 2]]
    lane = np.isin(here, ours)
    near = np.isin(block(m + 5), ours) | np.isin(block(m - 5), ours)
    return np.flatnonzero(lane), np.flatnonzero(~lane & ~near & ~np.isin(group, group[lane]))


def random_choice(pool, budget, seed):
    return np.random.default_rng([seed, 301]).choice(pool, min(budget, len(pool)), replace=False)


def turn(keys, first):
    """Place of every row within its key, when rows are taken in the order `first`."""
    order = np.argsort(first, kind="stable")
    out = np.empty(len(order), np.int64)
    out[order] = pd.Series(np.arange(len(order))).groupby(keys[order]).cumcount().to_numpy()
    return out


def deal(groups, sender, block, budget, rng):
    """Positions of `budget` rows, dealt in rounds over groups, then senders of a group, then blocks of a sender."""
    luck = rng.permutation(len(groups))
    in_sender = pd.factorize(pd.MultiIndex.from_arrays([groups, sender]))[0]
    in_block = pd.factorize(pd.MultiIndex.from_arrays([groups, block]))[0]  # a block belongs to one sender
    n = len(groups)
    a = turn(in_block, luck)
    b = turn(in_sender, a * n + luck)
    c = turn(groups, b * n + luck)
    return np.argsort(c * n + luck)[:budget]


def spread_choice(pool, x, sender, minute, budget, groups, seed):
    """x: inputs of all flows. Only the rows in `pool` are used."""
    if len(pool) <= budget:
        return pool
    z = StandardScaler().fit_transform(x[pool].astype(np.float64))
    found = MiniBatchKMeans(min(groups, len(pool)), batch_size=4096, n_init=3, random_state=seed).fit_predict(z)
    m, block = blocks(sender, minute)
    return pool[deal(found, sender[pool], block(m)[pool], budget, np.random.default_rng([seed, 302]))]
