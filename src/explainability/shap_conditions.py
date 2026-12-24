"""Four-condition SHAP evaluation registry with matched-pair tracking (Gap 5).

Conditions:
  C1 clean_source        — baseline explanation quality on source inputs
  C2 source_perturbation — stability under small valid modifications
  C3 cross_benchmark     — explanation transfer under dataset shift
  C4 adversarial         — reliability under valid adversarial examples

A condition is 'complete' only when matched_pairs >= MIN_PAIRS.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

MIN_PAIRS = 100  # predeclared minimum matched pairs per condition

CONDITION_NAMES = ["clean_source", "small_noise", "cross_benchmark", "valid_adversarial"]


@dataclass
class ConditionRecord:
    condition: str
    experiment: str
    seed: int
    attempted: int = 0
    valid: int = 0
    matched_pairs: int = 0
    failed_shap: int = 0
    status: str = "pending"
    failure_reason: str = ""

    def mark_attempt(self) -> None:
        self.attempted += 1

    def mark_valid(self) -> None:
        self.valid += 1

    def mark_pair(self) -> None:
        self.matched_pairs += 1

    def mark_shap_failure(self, reason: str = "") -> None:
        self.failed_shap += 1
        if reason:
            self.failure_reason = reason

    def finalize(self) -> None:
        if self.matched_pairs >= MIN_PAIRS:
            self.status = "complete"
        else:
            self.status = "insufficient_samples"
            if not self.failure_reason:
                self.failure_reason = (
                    f"matched_pairs={self.matched_pairs} < required {MIN_PAIRS}"
                )

    def to_dict(self) -> dict:
        return asdict(self)


class ConditionRegistry:
    """Track all four conditions for one (experiment, seed) run."""

    def __init__(self, experiment: str, seed: int):
        self.experiment = experiment
        self.seed = seed
        self.records: dict[str, ConditionRecord] = {
            c: ConditionRecord(condition=c, experiment=experiment, seed=seed)
            for c in CONDITION_NAMES
        }

    def get(self, condition: str) -> ConditionRecord:
        if condition not in self.records:
            raise KeyError(f"Unknown condition: {condition}. Must be one of {CONDITION_NAMES}")
        return self.records[condition]

    def finalize_all(self) -> None:
        for rec in self.records.values():
            rec.finalize()

    def all_complete(self) -> bool:
        return all(r.status == "complete" for r in self.records.values())

    def summary_rows(self) -> list[dict]:
        return [r.to_dict() for r in self.records.values()]

    def missing_conditions(self) -> list[str]:
        return [c for c, r in self.records.items() if r.status != "complete"]
