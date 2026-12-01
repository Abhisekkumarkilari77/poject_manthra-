"""Tests for strict query-budget enforcement (Gap 4)."""

import pytest
from src.attacks.query_budget import QueryBudget, VALID_BUDGETS


def test_invalid_budget_rejected():
    with pytest.raises(ValueError):
        QueryBudget(30)


@pytest.mark.parametrize("budget", VALID_BUDGETS)
def test_budget_never_exceeded(budget):
    qb = QueryBudget(budget)
    for _ in range(budget):
        qb.begin_attempt()
        qb.record_valid()
    with pytest.raises(RuntimeError):
        qb.begin_attempt()


@pytest.mark.parametrize("budget", VALID_BUDGETS)
def test_invalid_attempt_consumes_budget(budget):
    qb = QueryBudget(budget)
    qb.begin_attempt()
    qb.record_invalid()
    assert qb.attempted == 1
    assert qb.invalid == 1
    assert qb.valid == 0


def test_deployed_queries_not_incremented_for_invalid():
    qb = QueryBudget(25)
    qb.begin_attempt()
    qb.record_invalid()
    assert qb.deployed_queries == 0


def test_deployed_query_recorded_separately():
    qb = QueryBudget(25)
    qb.begin_attempt()
    qb.record_valid()
    qb.record_deployed_query()
    assert qb.deployed_queries == 1
    assert qb.valid == 1


def test_surrogate_queries_separate_from_deployed():
    qb = QueryBudget(50)
    qb.record_surrogate_query(100)
    assert qb.surrogate_queries == 100
    assert qb.deployed_queries == 0
    assert qb.attempted == 0


def test_validate_passes_on_consistent_state():
    qb = QueryBudget(25)
    for _ in range(10):
        qb.begin_attempt()
        qb.record_valid()
        qb.record_deployed_query()
    for _ in range(5):
        qb.begin_attempt()
        qb.record_invalid()
    qb.validate()


def test_validate_fails_on_accounting_mismatch():
    qb = QueryBudget(25)
    qb.begin_attempt()
    # Forget to call record_valid or record_invalid
    with pytest.raises(AssertionError):
        qb.validate()


def test_exhausted_flag():
    qb = QueryBudget(25)
    assert not qb.exhausted()
    for _ in range(25):
        qb.begin_attempt()
        qb.record_valid()
    assert qb.exhausted()


def test_to_dict_contains_all_fields():
    qb = QueryBudget(50)
    d = qb.to_dict()
    for key in ("budget", "attempted", "valid", "invalid",
                "deployed_queries", "surrogate_queries", "remaining"):
        assert key in d
