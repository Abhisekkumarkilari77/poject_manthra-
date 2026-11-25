"""Score-based query-limited black-box attack (Gap 4)."""

import numpy as np
from src.attacks.attack_evaluation import QueryCounter, outcome, perturb, recompute_derived


def score_attack(
    system,
    x0,
    cols: list[str],
    bounds: dict,
    validator_fn,
    budget: int,
    rng: np.random.Generator,
    scale: float = 0.2,
) -> dict:
    """Hill-climbing minimisation of P(attack) within query budget Q."""
    qc = QueryCounter(budget)
    best = x0.copy()
    best_p = 1.0
    valid = 0
    invalid = 0

    while qc.used < budget:
        cand = perturb(best, cols, bounds, scale, rng)
        cdf = recompute_derived(cand.to_frame().T)
        qc.spend()
        if not validator_fn(cdf):
            invalid += 1
            continue
        valid += 1
        lab, acc, dec = outcome(system, cdf)
        p = float(dec["p"][0])
        if p < best_p:
            best = cand
            best_p = p
        if lab == 0 and acc:
            return {
                "success": True,
                "queries": qc.used,
                "valid": valid,
                "invalid": invalid,
                "x": cand,
                "flagged_inspect": False,
            }

    _, final_acc, _ = outcome(system, recompute_derived(best.to_frame().T))
    return {
        "success": False,
        "queries": qc.used,
        "valid": valid,
        "invalid": invalid,
        "x": best,
        "flagged_inspect": not final_acc,
    }
