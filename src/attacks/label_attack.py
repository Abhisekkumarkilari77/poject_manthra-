"""Label-only query-limited black-box attack (Gap 4).

The attacker receives ONLY the predicted class label (0 or 1).
No probability values are exposed to the label-only attacker.

Key fix: qb.begin_attempt() called BEFORE validity check so invalid
attempts correctly consume budget.
"""

from __future__ import annotations

import numpy as np

from src.attacks.attack_evaluation import (
    is_successful_evasion,
    outcome,
    perturb,
    recompute_derived,
)
from src.attacks.query_budget import QueryBudget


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
    """Random local search observing only predicted labels within strict query budget.

    Every attempt (valid or invalid) consumes one budget slot.
    Probability values are never used to guide this attack.
    """
    qb = QueryBudget(budget)
    best = x0.copy()
    best_valid = None
    scale = scale0

    while not qb.exhausted():
        cand = perturb(best, cols, bounds, scale, rng)
        cand_df = recompute_derived(cand.to_frame().T)

        # Consume budget BEFORE validity check
        qb.begin_attempt()

        if not validator_fn(cand_df):
            qb.record_invalid()
            continue

        qb.record_valid()
        best_valid = cand
        qb.record_deployed_query()

        # Label-only: receive predicted class, NOT probability
        lab, acc, _ = outcome(system, cand_df)

        if is_successful_evasion(lab, acc):
            qb.validate()
            return {
                "success": True,
                "queries": qb.deployed_queries,
                "valid": qb.valid,
                "invalid": qb.invalid,
                "x": cand,
                "flagged_inspect": False,
                "budget_accounting": qb.to_dict(),
            }

        # Move toward boundary if label flipped to normal (even if inspected)
        if lab == 0:
            best = cand

        scale = max(scale * 0.95, 0.02)

    qb.validate()
    return {
        "success": False,
        "queries": qb.deployed_queries,
        "valid": qb.valid,
        "invalid": qb.invalid,
        "x": best_valid if best_valid is not None else best,
        "flagged_inspect": True,
        "budget_accounting": qb.to_dict(),
    }
