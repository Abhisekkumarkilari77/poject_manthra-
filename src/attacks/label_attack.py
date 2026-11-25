"""Label-only query-limited black-box attack (Gap 4)."""

import numpy as np
from src.attacks.attack_evaluation import QueryCounter, outcome, perturb, recompute_derived


def label_only_attack(
    system,
    x0,
    cols: list[str],
    bounds: dict,
    validator_fn,
    budget: int,
    rng: np.random.Generator,
    scale0: float = 0.3,
) -> dict:
    """Random local search observing only final predicted labels within query budget Q."""
    qc = QueryCounter(budget)
    best = x0.copy()
    scale = scale0
    valid_count = 0
    invalid_count = 0

    while qc.used < budget:
        cand = perturb(best, cols, bounds, scale, rng)
        cand_df = recompute_derived(cand.to_frame().T)
        qc.spend()
        if not validator_fn(cand_df):
            invalid_count += 1
            continue
        valid_count += 1
        lab, acc, _ = outcome(system, cand_df)
        if lab == 0 and acc:
            return {
                "success": True,
                "queries": qc.used,
                "valid": valid_count,
                "invalid": invalid_count,
                "x": cand,
                "flagged_inspect": False,
            }
        if lab == 0:
            best = cand
        scale = max(scale * 0.95, 0.02)

    _, final_acc, _ = outcome(system, recompute_derived(best.to_frame().T))
    return {
        "success": False,
        "queries": qc.used,
        "valid": valid_count,
        "invalid": invalid_count,
        "x": best,
        "flagged_inspect": not final_acc,
    }
