"""Score-based query-limited black-box attack (Gap 4).

Key fix: qb.begin_attempt() is called BEFORE the validity check so that
invalid perturbations correctly consume budget. Deployed-model queries are
tracked separately via qb.record_deployed_query().
"""

from __future__ import annotations

import numpy as np

from src.attacks.attack_evaluation import (
    is_successful_evasion,
    is_valid_flow,
    outcome,
    perturb,
    recompute_derived,
)
from src.attacks.query_budget import QueryBudget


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
    """Hill-climbing minimisation of P(attack) within strict query budget.

    Every attempt (valid or invalid) consumes one budget slot.
    The deployed model is only queried for valid perturbations.
    """
    qb = QueryBudget(budget)
    best = x0.copy()
    best_valid = None
    best_p = 1.0

    while not qb.exhausted():
        cand = perturb(best, cols, bounds, scale, rng)
        cdf = recompute_derived(cand.to_frame().T)

        # Consume budget BEFORE validity check
        qb.begin_attempt()

        if not validator_fn(cdf):
            qb.record_invalid()
            continue

        qb.record_valid()
        qb.record_deployed_query()
        best_valid = cand
        lab, acc, dec = outcome(system, cdf)
        p = float(dec["p"][0])

        if p < best_p:
            best = cand
            best_p = p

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
