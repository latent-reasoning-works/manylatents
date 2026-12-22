"""Permutation plans that preserve strata and the statistics that use them."""
from itertools import permutations, product

import numpy as np
import pytest

from manylatents.benchmarking import null
from manylatents.benchmarking.inputs import rng_for
from manylatents.benchmarking.measures import get_measure, per_group
from manylatents.benchmarking.producers import GivenPredictions
from manylatents.benchmarking.scores import score
from manylatents.benchmarking.splits import external_split, group_holdout_split
from manylatents.benchmarking.stats import Primary, summarize
from manylatents.benchmarking.tasks import Task
from manylatents.utils.exceptions import MeasurementUnavailable


def _plan(values, strata, groups=None, count=99, seed=45):
    """Build a plan from a reproducible random generator."""
    return null.plan_stratum_permutations(
        values, strata, groups, count, np.random.default_rng(seed),
    )


def _crossed_arrays(n_groups, n_strata=3):
    """Return shuffled rows of a complete crossing with identifiable group values."""
    rng = np.random.default_rng(46)
    groups = np.repeat(np.arange(n_groups), n_strata)
    strata = np.tile(np.arange(n_strata), n_groups)
    values = groups * n_strata + strata
    order = rng.permutation(len(values))
    return values[order], strata[order], groups[order]


def test_within_strata_exact_plan_preserves_multisets():
    values = np.array([1, 7, 1, 8, 2])
    strata = np.array([0, 1, 0, 1, 0])
    plan = _plan(values, strata, count=6)
    expected = set()
    for first, second in product(set(permutations([1, 1, 2])), permutations([7, 8])):
        vector = values.copy()
        vector[strata == 0], vector[strata == 1] = first, second
        expected.add(tuple(vector))
    expected.remove(tuple(values))
    assert plan.unit == "within_strata"
    assert plan.exact and plan.note is None
    assert plan.values.dtype == np.int32
    assert plan.n_permutations == 5
    assert plan.min_p_bound == 1 / 6
    assert {tuple(vector) for vector in plan.values} == expected
    assert len(plan.values) == len(expected)


def test_within_strata_random_plan_preserves_multisets_and_seed():
    rng = np.random.default_rng(47)
    values = rng.normal(size=30)
    strata = np.tile(np.arange(3), 10)
    plan = _plan(values, strata)
    assert plan.unit == "within_strata"
    assert not plan.exact and plan.note is None
    assert plan.values.dtype == np.float64
    assert plan.n_permutations == 99
    np.testing.assert_array_equal(plan.values, _plan(values, strata).values)
    assert not np.array_equal(plan.values, _plan(values, strata, seed=48).values)
    for vector in plan.values:
        for stratum in range(3):
            np.testing.assert_array_equal(
                np.sort(vector[strata == stratum]), np.sort(values[strata == stratum]),
            )


@pytest.mark.parametrize("n_groups,count,exact", [(3, 6, True), (3, 5, False), (12, 99, False)])
def test_crossed_plan_moves_groups_together_in_shuffled_rows(n_groups, count, exact):
    values, strata, groups = _crossed_arrays(n_groups)
    plan = _plan(values, strata, groups, count=count)
    assert plan.unit == "groups_within_strata"
    assert plan.exact is exact and plan.note is None
    assert plan.n_permutations == (5 if exact else count)
    assert plan.min_p_bound == 1 / (plan.n_permutations + 1)
    np.testing.assert_array_equal(plan.values, _plan(values, strata, groups, count=count).values)
    observed = np.empty((n_groups, 3), dtype=int)
    observed[groups, strata] = values
    for vector in plan.values:
        matrix = np.empty_like(observed)
        matrix[groups, strata] = vector
        assert sorted(map(tuple, matrix)) == sorted(map(tuple, observed))
    if exact:
        expected = {tuple(observed[list(order)][groups, strata])
                    for order in permutations(range(n_groups))}
        expected.remove(tuple(values))
        assert {tuple(vector) for vector in plan.values} == expected
        assert len(plan.values) == len(expected)


def test_crossed_exact_plan_removes_duplicate_groups():
    values, strata, groups = _crossed_arrays(3)
    values = np.where(groups == 2, strata + 10, strata)
    plan = _plan(values, strata, groups, count=6)
    assert plan.exact
    assert plan.n_permutations == 2
    assert len({tuple(vector) for vector in plan.values}) == 2
    assert all(not np.array_equal(vector, values) for vector in plan.values)


@pytest.mark.parametrize("defect", ["missing_pair", "repeated_pair", "replaced_pair"])
def test_incomplete_crossing_is_unavailable(defect):
    values, strata, groups = _crossed_arrays(4)
    if defect == "missing_pair":
        values, strata, groups = values[:-1], strata[:-1], groups[:-1]
    elif defect == "repeated_pair":
        values, strata, groups = (np.r_[array, array[0]] for array in (values, strata, groups))
    else:
        strata[0], groups[0] = strata[1], groups[1]
    with pytest.raises(MeasurementUnavailable) as error:
        _plan(values, strata, groups)
    assert str(error.value) == "groups and strata are not completely crossed"


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("count", [1, 99])
def test_single_arrangement_is_unavailable(grouped, count):
    _, strata, groups = _crossed_arrays(3)
    with pytest.raises(MeasurementUnavailable) as error:
        _plan(strata.astype(float), strata, groups if grouped else None, count=count)
    assert str(error.value) == "the target has only one arrangement"


@pytest.mark.parametrize("values,strata,groups,count", [
    ([[1, 2]], [0, 0], None, 99),
    ([1, 2], [0], None, 99),
    ([1, 2], [[0, 0]], None, 99),
    ([1, 2], [0.0, 0.0], None, 99),
    ([1, 2], [-1, 0], None, 99),
    ([1, 2], [0, 2], None, 99),
    ([1, 2], [1, 1], None, 99),
    ([1, 2], [False, True], None, 99),
    ([1, 2], [0, 0], [0], 99),
    ([1, 2], [0, 0], [[0, 1]], 99),
    ([1, 2], [0, 0], [-1, 0], 99),
    ([1, 2], [0, 0], [0, 2], 99),
    ([1, 2], [0, 0], [0.0, 1.0], 99),
    ([1, 2], [0, 0], None, 0),
    ([1, 2], [0, 0], None, True),
    ([1, 2], [0, 0], None, 2.5),
])
def test_stratum_plan_validates_arguments(values, strata, groups, count):
    with pytest.raises(ValueError):
        _plan(values, strata, groups, count=count)


def _proportion_task(*, grouped=True, missing=False):
    """Build a shuffled crossing of 60 groups and five strata with unequal means."""
    rng = np.random.default_rng(49)
    truth = rng.dirichlet([1, 2, 4, 8, 16], size=60)
    mean = np.broadcast_to(truth.mean(axis=0), truth.shape).ravel()
    informative = truth.ravel() + rng.normal(scale=0.001, size=truth.size)
    groups = np.repeat(np.arange(60), 5)
    strata = np.tile(np.arange(5), 60)
    order = rng.permutation(truth.size)
    truth = truth.ravel()[order]
    if missing:
        truth[0] = np.nan
    task = Task("proportions", [f"i{i}" for i in range(truth.size)], truth, "continuous",
                groups=groups[order] if grouped else None, strata=strata[order])
    return task, {"mean": mean[order], "offset_mean": mean[order] + 0.01,
                  "informative": informative[order]}


def _summary(task, predictions, measure, *, split=None, primary=None):
    """Summarize fixed predictions without redundant per-stratum report rows."""
    split = external_split(task) if split is None else split
    predictions = [GivenPredictions(
        name, dict(zip(task.item_ids, values, strict=True)),
    ).produce(task, split) for name, values in predictions.items()]
    table = score(task, split, predictions, [measure])
    result = summarize(table, primary=Primary(measure.name) if primary is None else primary,
                       n_boot=200, n_permutations=99, by_stratum=False)
    return result, {row["producer"]: row for row in result.rows}


@pytest.mark.parametrize("grouped", [False, True])
def test_per_stratum_mean_has_no_skill_and_good_prediction_is_above_null(grouped):
    task, predictions = _proportion_task(grouped=grouped)
    measure = per_group("r2", by="strata")
    result, rows = _summary(task, predictions, measure,
                            primary=Primary({"continuous": measure.name}))
    unit = "groups_within_strata" if grouped else "within_strata"
    for name in ("mean", "offset_mean"):
        assert rows[name]["p_value"] == 1.0
        assert rows[name]["decision"] == "not_above_null"
        assert rows[name]["null_mean"] == pytest.approx(rows[name]["value"], abs=1e-12)
    assert rows["mean"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert rows["offset_mean"]["value"] < 0.0
    assert rows["informative"]["decision"] == "above_null"
    assert all(row["null_unit"] == unit for row in rows.values())
    assert result.manifest["tasks"][0]["null_unit"] == unit


def test_per_stratum_pearson_detects_group_effect_but_not_independent_groups():
    rng = np.random.default_rng(50)
    groups = np.repeat(np.arange(80), 10)
    strata = np.tile(np.arange(10), 80)
    effect = rng.normal(size=80)[groups]
    truth = effect + rng.normal(scale=3, size=10)[strata] + rng.normal(scale=0.2, size=800)
    predictions = {
        "group_effect": effect + rng.normal(scale=0.001, size=800),
        "independent": rng.normal(size=80)[groups],
    }
    task = Task("group_effect", [f"i{i}" for i in range(800)], truth, "continuous",
                groups=groups, strata=strata)
    _, rows = _summary(task, predictions, per_group("pearson", by="strata"))
    assert rows["group_effect"]["decision"] == "above_null"
    assert rows["independent"]["p_value"] > 0.05
    assert rows["independent"]["decision"] == "not_above_null"
    assert rows["group_effect"]["null_unit"] == "groups_within_strata"


def test_crossed_holdout_uses_scored_groups_in_fixed_plan():
    task, _ = _proportion_task()
    split = group_holdout_split(task, [str(i) for i in range(0, 60, 2)])
    prediction = np.random.default_rng(51).normal(size=300)
    measure = per_group("pearson", by="strata")
    result, rows = _summary(task, {"random": prediction}, measure, split=split)
    row = rows["random"]
    assert row["status"] == "ok"
    assert row["null_unit"] == "groups_within_strata"
    assert row["null_mean"] == pytest.approx(row["value"], abs=0.2)
    assert result.manifest["tasks"][0]["null_unit"] == "groups_within_strata"
    scored = split.scored_positions(split.seeds[0])
    rows_in_task = split.design.rows[scored]
    strata = np.unique(task.strata[rows_in_task], return_inverse=True)[1]
    groups = np.unique(split.design.groups[scored], return_inverse=True)[1]
    plan = null.plan_stratum_permutations(
        split.design.y[scored], strata, groups, 99, rng_for(0, task.name, 1),
    )
    expected = np.mean([measure.fn(values, prediction[rows_in_task], strata)
                        for values in plan.values])
    assert row["null_mean"] == pytest.approx(expected, rel=0, abs=1e-12)


def test_missing_truth_keeps_value_but_makes_crossed_null_unavailable():
    task, predictions = _proportion_task(missing=True)
    measure = per_group("r2", by="strata")
    _, rows = _summary(task, {"informative": predictions["informative"]}, measure)
    row = rows["informative"]
    kept = np.isfinite(task.truth)
    expected = measure.fn(task.truth[kept], predictions["informative"][kept], task.strata[kept])
    assert row["status"] == "ok"
    assert row["value"] == pytest.approx(expected, rel=0, abs=1e-12)
    assert row["null_note"] == (
        "null unavailable: groups and strata are not completely crossed"
    )
    assert row["decision"] == "not_decidable"


@pytest.mark.parametrize("within_groups", [False, True])
def test_other_primary_measures_keep_existing_plan(within_groups):
    task, predictions = _proportion_task()
    measure = per_group("pearson") if within_groups else get_measure("pearson")
    result, rows = _summary(task, {"informative": predictions["informative"]}, measure)
    row = rows["informative"]
    assert row["null_unit"] == "within_groups"
    assert result.manifest["tasks"][0]["null_unit"] == "within_groups"
    split = external_split(task)
    plan = null.plan_permutations(
        split.design.y, split.design.groups, 99, rng_for(0, task.name, 1),
    )
    args = (task.groups,) if within_groups else ()
    expected = np.mean([measure.fn(values, predictions["informative"], *args)
                        for values in plan.values])
    assert row["null_mean"] == pytest.approx(expected, rel=0, abs=1e-12)
