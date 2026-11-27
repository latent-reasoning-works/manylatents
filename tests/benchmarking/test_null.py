"""Tests of manylatents.benchmarking.null: units, arrangement counts, plans, p, min p, the
decision."""
import numpy as np
import pytest

from manylatents.benchmarking.null import (
    DECISIONS,
    PermutationPlan,
    compute_min_attainable_p,
    count_arrangements,
    decide,
    null_summary,
    p_value,
    permutation_unit,
    plan_permutations,
)
from manylatents.utils.exceptions import MeasurementUnavailable

DECIDE_DEFAULTS = dict(primary=True, role="signal", descriptive=False, status="ok",
                       p_value=0.01, min_attainable_p=0.01, ci_high=0.5, null_mean=0.5,
                       chance=None, n_rows_unreachable=0, few_groups=False,
                       few_resamples=False, alpha=0.05, margin=0.05)


def _decide(**overrides):
    decision = decide(**{**DECIDE_DEFAULTS, **overrides})
    assert decision in DECISIONS
    return decision


def _six_groups(sizes=(4, 4, 4, 4, 4, 4)):
    group_codes = np.repeat(np.arange(len(sizes)), sizes)
    labels = np.array([0, 1, 0, 1, 0, 1])
    return labels[group_codes].astype(np.int64), group_codes


def test_permutation_unit():
    groups = np.array([0, 0, 1, 1, 2, 2])
    assert permutation_unit(np.array([0, 1, 0, 1, 1, 0]), None) == "rows"
    assert permutation_unit(np.array([0, 0, 1, 1, 0, 0]), groups) == "groups"
    assert permutation_unit(np.array([0, 1, 0, 0, 1, 1]), groups) == "within_groups"


def test_six_groups_in_two_classes_have_twenty_arrangements():
    block = np.array([0, 0, 0, 1, 1, 1])
    assert count_arrangements([block], cap=99) == 20
    assert count_arrangements([block], cap=20) == 20
    assert count_arrangements([block], cap=10) is None


def test_count_handles_large_blocks():
    # The log count of this block is about 2,000, far above log(99): None without a full count.
    big = np.random.default_rng(0).integers(0, 2, size=3000)
    assert count_arrangements([big], cap=99) is None
    block = np.array([0, 0, 0, 1, 1, 1])
    assert count_arrangements([block, block], cap=400) == 400
    assert count_arrangements([block, block], cap=399) is None


def test_exact_plan_lists_every_other_arrangement_once():
    values, group_codes = _six_groups()
    plan = plan_permutations(values, group_codes, 99, np.random.default_rng(0))
    assert isinstance(plan, PermutationPlan)
    assert plan.unit == "groups"
    assert plan.exact is True
    assert plan.n_permutations == 19
    assert plan.min_p_bound == pytest.approx(0.05)
    assert plan.note is None
    assert plan.values.shape == (19, values.size)
    vectors = {tuple(v.tolist()) for v in plan.values}
    assert len(vectors) == 19
    assert tuple(values.tolist()) not in vectors
    for v in plan.values:
        per_group = [set(v[group_codes == g].tolist()) for g in range(6)]
        assert all(len(s) == 1 for s in per_group)
        assert sum(s == {1} for s in per_group) == 3


def test_random_plan_when_arrangements_exceed_the_cap():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 2, size=200).astype(np.int64)
    plan = plan_permutations(codes, None, 99, np.random.default_rng(1))
    assert plan.unit == "rows"
    assert plan.exact is False
    assert plan.n_permutations == 99
    assert plan.min_p_bound == pytest.approx(0.01)
    assert plan.values.shape == (99, 200)
    assert plan.values.dtype == np.int32
    for v in plan.values:
        np.testing.assert_array_equal(np.sort(v), np.sort(codes))

    floats = rng.normal(size=200)
    plan = plan_permutations(floats, None, 99, np.random.default_rng(1))
    assert plan.values.dtype == np.float64
    for v in plan.values:
        np.testing.assert_array_equal(np.sort(v), np.sort(floats))


def test_within_groups_plan_keeps_each_group_multiset():
    rng = np.random.default_rng(0)
    group_codes = np.repeat(np.arange(5), 20)
    values = np.concatenate([rng.permutation([0] * 10 + [1] * 10) for _ in range(5)])
    values = values.astype(np.int64)
    plan = plan_permutations(values, group_codes, 99, np.random.default_rng(1))
    assert plan.unit == "within_groups"
    assert plan.exact is False
    assert any(not np.array_equal(v, values) for v in plan.values)
    for v in plan.values:
        for g in range(5):
            np.testing.assert_array_equal(np.sort(v[group_codes == g]),
                                          np.sort(values[group_codes == g]))


def test_group_plan_notes_unequal_sizes():
    values, group_codes = _six_groups(sizes=(3, 4, 5, 6, 7, 8))
    plan = plan_permutations(values, group_codes, 99, np.random.default_rng(0))
    assert plan.unit == "groups"
    assert plan.note == "group_sizes_unequal"
    values, group_codes = _six_groups()
    assert plan_permutations(values, group_codes, 99, np.random.default_rng(0)).note is None


def test_one_arrangement_is_unavailable():
    with pytest.raises(MeasurementUnavailable, match="only one arrangement"):
        plan_permutations(np.zeros(50, dtype=np.int64), None, 99, np.random.default_rng(0))


def test_plan_is_seeded():
    codes = np.random.default_rng(0).integers(0, 2, size=200).astype(np.int64)
    a = plan_permutations(codes, None, 99, np.random.default_rng(5))
    b = plan_permutations(codes, None, 99, np.random.default_rng(5))
    c = plan_permutations(codes, None, 99, np.random.default_rng(6))
    np.testing.assert_array_equal(a.values, b.values)
    assert not np.array_equal(a.values, c.values)


def test_p_value_formula():
    assert p_value(0.9, np.full(99, 0.1)) == pytest.approx(0.01)
    assert p_value(0.9, np.full(99, 0.95)) == pytest.approx(1.0)
    null = np.array([0.5] + [0.1] * 98)
    assert p_value(0.5, null) == pytest.approx(0.02)
    with pytest.raises(ValueError):
        p_value(0.5, np.array([]))


def test_min_attainable_p_counts_ties_in_an_exact_plan():
    null = np.array([1.0] + list(np.linspace(0.1, 0.9, 18)))
    assert null.size == 19
    assert compute_min_attainable_p(1.0, null, exact=True) == pytest.approx(0.1)
    assert compute_min_attainable_p(0.5, null, exact=True) == pytest.approx(0.05)
    assert compute_min_attainable_p(1.0, null, exact=False) == pytest.approx(1 / 20)
    assert compute_min_attainable_p(0.5, null, exact=False) == pytest.approx(1 / 20)
    with pytest.raises(ValueError):
        compute_min_attainable_p(0.5, np.array([]), exact=True)


def test_null_summary():
    null = np.random.default_rng(0).normal(size=99)
    summary = null_summary(null)
    assert set(summary) == {"null_mean", "null_sd", "null_quantile"}
    assert summary["null_mean"] == pytest.approx(null.mean())
    assert summary["null_sd"] == pytest.approx(np.std(null, ddof=1))
    assert summary["null_quantile"] == pytest.approx(np.percentile(null, 95))
    assert all(type(v) is float for v in summary.values())
    one = null_summary(np.array([0.4]))
    assert one["null_sd"] is None
    assert one["null_mean"] == pytest.approx(0.4)
    assert one["null_quantile"] == pytest.approx(0.4)


def test_decide_signal():
    assert _decide(p_value=0.01, min_attainable_p=0.01) == "above_null"
    assert _decide(p_value=0.05, alpha=0.05) == "above_null"
    assert _decide(p_value=0.2) == "not_above_null"


def test_decide_nuisance_margin():
    common = dict(role="nuisance", margin=0.125, null_mean=0.5, chance=0.5)
    assert _decide(ci_high=0.5625, **common) == "below_margin"
    assert _decide(ci_high=0.625, **common) == "not_below_margin"


def test_decide_nuisance_uses_the_lower_reference():
    def nuisance(null_mean, chance, ci_high):
        return _decide(role="nuisance", margin=0.05, null_mean=null_mean, chance=chance,
                       ci_high=ci_high)

    assert nuisance(0.958, 0.5, 1.0) == "not_below_margin"
    assert nuisance(0.49, 0.5, 0.52) == "below_margin"
    assert nuisance(0.46, 0.5, 0.53) == "not_below_margin"
    assert nuisance(0.958, None, 1.0) == "below_margin"


def test_decide_nuisance_with_few_groups_or_few_resamples_is_not_decidable():
    nuisance = dict(role="nuisance", ci_high=0.52, null_mean=0.5)
    assert _decide(**nuisance) == "below_margin"
    assert _decide(few_groups=True, **nuisance) == "not_decidable"
    assert _decide(few_resamples=True, **nuisance) == "not_decidable"
    assert _decide(role="signal", p_value=0.01, few_groups=True,
                   few_resamples=True) == "above_null"


def test_decide_min_p_above_alpha_is_not_decidable():
    assert _decide(p_value=0.1, min_attainable_p=0.1, alpha=0.05) == "not_decidable"
    assert _decide(p_value=0.05, min_attainable_p=0.05, alpha=0.05) == "above_null"


def test_decide_missing_parts_are_not_decidable():
    for role in ("signal", "nuisance"):
        for missing in ("p_value", "min_attainable_p", "ci_high", "null_mean"):
            assert _decide(role=role, **{missing: None}) == "not_decidable"
        assert _decide(role=role, status="unavailable") == "not_decidable"


def test_decide_descriptive_comes_before_not_decidable():
    everything_missing = dict(status="unavailable", p_value=None, min_attainable_p=None,
                              ci_high=None, null_mean=None, n_rows_unreachable=None)
    for role in ("signal", "nuisance"):
        assert _decide(role=role, descriptive=True, **everything_missing) == "descriptive"


def test_decide_non_primary_is_reported():
    assert _decide(primary=False) == "reported"
    assert _decide(primary=False, descriptive=True) == "reported"
    assert _decide(primary=False, status="unavailable", p_value=None) == "reported"
    assert _decide(primary=False, role="nuisance", n_rows_unreachable=5,
                   few_groups=True) == "reported"


def test_decide_nuisance_with_unreachable_rows_is_not_decidable():
    nuisance = dict(role="nuisance", ci_high=0.5, null_mean=0.5)
    assert _decide(n_rows_unreachable=5, **nuisance) == "not_decidable"
    assert _decide(n_rows_unreachable=0, **nuisance) == "below_margin"
    assert _decide(n_rows_unreachable=None, **nuisance) == "below_margin"
    assert _decide(role="signal", p_value=0.01, n_rows_unreachable=5) == "above_null"
