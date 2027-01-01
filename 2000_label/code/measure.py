"""Counting that several gaps share."""
import numpy as np

from paths import load as load_file


def counts(y, alarm):
    """[tp, fp, tn, fn]"""
    return list(load_file("engine", "research/g1_g8_v2/engine.py").confusion(np.asarray(y), np.asarray(alarm, bool)))


def _keys(p):
    return np.c_[p[:, 1:6], np.round(np.log1p(p[:, 0]), 2)]


def near_copy(p_scored, p_labelled):
    """True for a scored flow with the packets, bytes, protocol and (about) the duration of a labelled one."""
    k = np.r_[_keys(p_labelled), _keys(p_scored)]
    code = np.unique(k, axis=0, return_inverse=True)[1].ravel()
    return np.isin(code[len(p_labelled):], code[:len(p_labelled)])


def host_recall(net, labelled, scored):
    """Best recall at 5% false alarms of a rule that only remembers which hosts attacked. None without hosts."""
    if net.sender is None:
        return None
    reach = load_file("reach", "context_g1_g8/code/reach.py")
    t = dict(y=net.y, sender=net.sender, receiver=net.receiver)
    return reach.best_recall(net.y[scored], reach.name_tag(t, labelled, scored))[0]
