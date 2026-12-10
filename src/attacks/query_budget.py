"""Strict query-budget manager for black-box attack accounting (Gap 4).

Two independent counters:
  attempted_perturbations  — every modification attempt (valid or invalid)
  deployed_model_queries   — actual queries to the deployed QACS-IDS model

Invalid attempts consume budget. Surrogate-training queries are tracked
separately and never counted as deployed-model queries.
"""

from __future__ import annotations

VALID_BUDGETS = (25, 50, 100, 250)


class QueryBudget:
    """Hard-cap query budget with separate accounting for all counter types."""

    def __init__(self, budget: int):
        if budget not in VALID_BUDGETS:
            raise ValueError(
                f"Unsupported attack budget {budget}. Must be one of {VALID_BUDGETS}."
            )
        self.budget = int(budget)
        self.attempted = 0
        self.valid = 0
        self.invalid = 0
        self.deployed_queries = 0
        self.surrogate_queries = 0  # source-only surrogate training/label costs

    # ------------------------------------------------------------------
    # Attempt accounting
    # ------------------------------------------------------------------

    def begin_attempt(self) -> None:
        """Consume one budget slot. Raises if budget is exhausted."""
        if self.attempted >= self.budget:
            raise RuntimeError(
                f"Attack budget exhausted: {self.attempted}/{self.budget} attempts used."
            )
        self.attempted += 1

    def record_valid(self) -> None:
        """Mark the current attempt as producing a valid perturbation."""
        self.valid += 1

    def record_invalid(self) -> None:
        """Mark the current attempt as producing an invalid perturbation."""
        self.invalid += 1

    # ------------------------------------------------------------------
    # Query accounting
    # ------------------------------------------------------------------

    def record_deployed_query(self) -> None:
        """Increment deployed-model query counter (target QACS-IDS only)."""
        self.deployed_queries += 1

    def record_surrogate_query(self, n: int = 1) -> None:
        """Record source-only surrogate training or label-acquisition queries."""
        self.surrogate_queries += n

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """Validate internal consistency. Call after each attack completes."""
        if self.attempted > self.budget:
            raise RuntimeError(
                f"Budget exceeded: {self.attempted} > {self.budget}"
            )
        if self.attempted != self.valid + self.invalid:
            raise RuntimeError(
                f"Accounting mismatch: attempted={self.attempted} "
                f"valid={self.valid} invalid={self.invalid}"
            )
        if self.deployed_queries > self.attempted:
            raise RuntimeError(
                f"Deployed queries ({self.deployed_queries}) exceed attempts ({self.attempted})"
            )

    def remaining(self) -> int:
        return self.budget - self.attempted

    def exhausted(self) -> bool:
        return self.attempted >= self.budget

    def to_dict(self) -> dict:
        return {
            "budget": self.budget,
            "attempted": self.attempted,
            "valid": self.valid,
            "invalid": self.invalid,
            "deployed_queries": self.deployed_queries,
            "surrogate_queries": self.surrogate_queries,
            "remaining": self.remaining(),
        }
