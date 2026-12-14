"""Red tests of G5c2 (the benchmarking plan, section 15): strata and item measures (D7).

The producers here are ``GivenPredictions``, whose primary rows need the ``fixed_predictions``
null of G5c3, so every call passes ``n_permutations=0``.
"""
import dataclasses

import numpy as np
import pytest

from manylatents.benchmarking.inputs import rng_for, sha12
from manylatents.benchmarking.measures import Measure, absolute_error
from manylatents.benchmarking.producers import GivenPredictions
from manylatents.benchmarking.resample import draw_bootstrap, percentile_interval
from manylatents.benchmarking.scores import SuccessRule, score
from manylatents.benchmarking.splits import external_split, make_splits
from manylatents.benchmarking.stats import Primary, summarize
from manylatents.benchmarking.tasks import Task

SIZES = {"s0": 120, "s1": 72, "s2": 8}


def _strata_task(seed=0):
    rng = np.random.default_rng(seed)
    strata = np.array([s for s, k in SIZES.items() for _ in range(k)], dtype=object)
    strata = strata[rng.permutation(len(strata))]
    truth = rng.normal(size=len(strata))
    prediction = truth + 0.4 * rng.normal(size=len(strata))
    task = Task("v", [f"i{i}" for i in range(len(strata))], truth, "continuous", strata=strata)
    return task, prediction


def _table(task, prediction, drop=(), measures=("spearman", "absolute_error"), seeds=None):
    split = external_split(task) if seeds is None else make_splits(task, folds=4, seeds=seeds)
    given = GivenPredictions("m", {item: float(p) for item, p
                                   in zip(task.item_ids, prediction, strict=True)
                                   if item not in drop})
    return score(task, split, [given.produce(task, split)], list(measures)), split


def _rows(result, measure, stratum=None):
    return [r for r in result.rows if r["measure"] == measure
            and (stratum is None or r["stratum"] == stratum)]


def test_success_rate_per_stratum():
    task, prediction = _strata_task()
    table, _ = _table(task, prediction)
    table = table.with_success(SuccessRule("success", (("absolute_error", "<", 0.5),)))
    result = summarize(table, primary=Primary("spearman"), n_boot=200, n_permutations=0)
    for measure in ("spearman", "absolute_error", "success"):
        assert [r["stratum"] for r in _rows(result, measure)] == ["all", "s0", "s1", "s2"]
    indicator = (np.abs(np.asarray(task.truth) - prediction) < 0.5).astype(float)
    assert _rows(result, "success", "all")[0]["value"] == pytest.approx(indicator.mean())
    s0 = np.asarray(task.strata) == "s0"
    assert _rows(result, "success", "s0")[0]["value"] == pytest.approx(indicator[s0].mean())
    small = _rows(result, "success", "s2")[0]
    assert small["status"] == "unavailable"
    assert small["note"] == "fewer than 10 items in the stratum (8)"
    assert small["ci_low"] is None and small["ci_high"] is None


def test_stratum_rows_use_the_task_bootstrap():
    task, prediction = _strata_task()
    table, split = _table(task, prediction, measures=("spearman", "absolute_error"))
    n_boot = 200
    result = summarize(table, primary=Primary("spearman"), n_boot=n_boot, n_permutations=0)
    errors = np.abs(np.asarray(task.truth) - prediction)
    boot = draw_bootstrap(task.n_items, None, n_boot, rng_for(0, task.name, 0))
    s_rows = np.flatnonzero(np.asarray(task.strata) == "s1")
    stats = []
    for b in range(n_boot):
        idx = boot.rows(b)
        stats.append(float(np.mean(errors[idx[np.isin(idx, s_rows)]])))
    low, high, se = percentile_interval(np.array(stats))
    row = _rows(result, "absolute_error", "s1")[0]
    assert row["value"] == pytest.approx(errors[s_rows].mean(), rel=1e-12)
    assert row["ci_low"] == pytest.approx(low, rel=1e-12)
    assert row["ci_high"] == pytest.approx(high, rel=1e-12)
    assert row["se"] == pytest.approx(se, rel=1e-12)


def test_stratum_rows_are_reported():
    task, prediction = _strata_task()
    table, _ = _table(task, prediction)
    result = summarize(table, primary=Primary("spearman"), n_boot=50, n_permutations=0)
    for measure in ("spearman", "absolute_error"):
        base = _rows(result, measure, "all")[0]["cell_id"]
        for stratum in ("s0", "s1", "s2"):
            row = _rows(result, measure, stratum)[0]
            assert row["primary"] is False
            assert row["decision"] == "reported"
            assert row["null_kind"] is None
            assert row["cell_id"] == sha12(base + "\x1f" + stratum)


def _abs0():
    return Measure("abs0", "item", frozenset({"continuous"}), False, absolute_error,
                   aggregate="mean", missing_value=0.0)


def test_missing_items_under_an_item_measure():
    rng = np.random.default_rng(1)
    truth = rng.normal(size=40)
    prediction = truth + rng.normal(size=40)
    task = Task("v", [f"i{i}" for i in range(40)], truth, "continuous")
    errors = np.abs(truth - prediction)
    table, _ = _table(task, prediction, drop=("i5",), seeds=(0, 1),
                      measures=("spearman", "absolute_error"))
    result = summarize(table, primary=Primary("spearman"), n_boot=0, n_permutations=0,
                       by_stratum=False)
    row = _rows(result, "absolute_error")[0]
    assert row["value"] == pytest.approx(np.delete(errors, 5).mean())
    assert "items_missing=2" in row["note"]
    table0, _ = _table(task, prediction, drop=("i5",), seeds=(0, 1),
                       measures=("spearman", _abs0()))
    result0 = summarize(table0, primary=Primary("spearman"), n_boot=0, n_permutations=0)
    zeroed = errors.copy()
    zeroed[5] = 0.0
    assert _rows(result0, "abs0")[0]["value"] == pytest.approx(zeroed.mean())
    none_table, _ = _table(task, prediction, drop=set(task.item_ids),
                           measures=("spearman", "absolute_error"))
    none_result = summarize(none_table, primary=Primary("spearman"), n_boot=0,
                            n_permutations=0)
    row = _rows(none_result, "absolute_error")[0]
    assert row["status"] == "unavailable" and "no scored items" in row["note"]


def test_item_values_follow_scored_order():
    task, prediction = _strata_task()
    table, _ = _table(task, prediction)
    shuffled = dataclasses.replace(
        table, rows=table.rows.sample(frac=1.0, random_state=0).reset_index(drop=True))
    a = summarize(table, primary=Primary("spearman"), n_boot=100, n_permutations=0)
    b = summarize(shuffled, primary=Primary("spearman"), n_boot=100, n_permutations=0)
    fields = ("cell_id", "value", "ci_low", "ci_high", "se", "status", "note")
    assert ([{f: r[f] for f in fields} for r in a.rows]
            == [{f: r[f] for f in fields} for r in b.rows])
