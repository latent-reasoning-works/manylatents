"""Red tests of G5c1 (the benchmarking plan, section 14): the draws of holdout and external
splits, in the index space of the predictions (D16).

Two tests spy on ``draw_bootstrap`` and ``plan_permutations`` as ``stats.py`` imports them: they
assume that ``stats.py`` calls them by those module-level names.
"""
import numpy as np
import pytest

import manylatents.benchmarking.stats as stats
from manylatents.benchmarking.inputs import Representation, rng_for
from manylatents.benchmarking.measures import balanced_accuracy
from manylatents.benchmarking.null import null_summary, plan_permutations
from manylatents.benchmarking.producers import ReaderProducer
from manylatents.benchmarking.readers import holdout_knn_predict, holdout_neighbors
from manylatents.benchmarking.resample import draw_bootstrap
from manylatents.benchmarking.scores import score
from manylatents.benchmarking.splits import holdout_split, make_splits
from manylatents.benchmarking.stats import Primary, summarize
from manylatents.benchmarking.tasks import Task

from .golden.make_golden import build_fixtures


def regroup(g):
    """Group codes re-encoded to 0..G-1 (None stays None)."""
    return None if g is None else np.unique(g, return_inverse=True)[1].astype(np.int64)


def test_fold_kinds_draws_are_unchanged():
    fixture = build_fixtures()["grouped_exact"]
    target = fixture["targets"][0]
    split = make_splits(target.as_task(), folds=5, seeds=(0, 1))
    design = split.design
    scored = split.scored_positions(0)
    np.testing.assert_array_equal(scored, np.arange(design.n_rows))
    np.testing.assert_array_equal(regroup(design.groups[scored]), design.groups)
    today = draw_bootstrap(design.n_rows, design.groups, 50, rng_for(0, target.name, 0))
    new = draw_bootstrap(len(scored), regroup(design.groups[scored]), 50,
                         rng_for(0, target.name, 0))
    for b in range(50):
        np.testing.assert_array_equal(new.rows(b), today.rows(b))
    refit = plan_permutations(design.y, design.groups, 99, rng_for(0, target.name, 1))
    fixed = plan_permutations(design.y[scored], regroup(design.groups[scored]), 99,
                              rng_for(0, target.name, 1))
    np.testing.assert_array_equal(fixed.values, refit.values)
    assert (fixed.unit, fixed.exact) == (refit.unit, refit.exact)


def _grouped_holdout(n_groups=9, per_group=20, test_groups=4, role="signal", seed=0,
                     last=False):
    rng = np.random.default_rng(seed)
    group_of_row = np.repeat(np.arange(n_groups), per_group)
    n = group_of_row.size
    codes = rng.permutation(np.arange(n) % 3)
    X = 4.0 * np.eye(3)[codes] + rng.normal(size=(n, 3))
    task = Task("y", [f"i{i}" for i in range(n)],
                np.array(["a", "b", "c"], dtype=object)[codes], "categorical", role=role,
                groups=[f"g{g}" for g in group_of_row])
    first = n_groups - test_groups if last else 0
    test = [f"i{i}" for i in range(n)
            if first <= group_of_row[i] < first + test_groups]
    return X, task, holdout_split(task, test)


def _knn_table(X, task, split):
    pred = ReaderProducer(Representation("data", X, stage="pre"), "knn").produce(task, split)
    return score(task, split, [pred], ["balanced_accuracy"])


def test_grouped_holdout_draws_use_scored_items(monkeypatch):
    # The test groups are the last 4 of 9, so their kept-row codes are 5..8, not 0..3.
    X, task, split = _grouped_holdout(last=True)
    scored = split.scored_positions(0)
    assert sorted(np.unique(split.design.groups[scored])) == [5, 6, 7, 8]
    calls = []

    def spy(n_rows, group_codes, n_boot, rng):
        calls.append((n_rows, None if group_codes is None else np.asarray(group_codes)))
        return draw_bootstrap(n_rows, group_codes, n_boot, rng)

    monkeypatch.setattr(stats, "draw_bootstrap", spy)
    result = summarize(_knn_table(X, task, split), primary=Primary("balanced_accuracy"),
                       n_boot=50, n_permutations=9)
    scored = split.scored_positions(0)
    assert calls
    n_rows, codes = calls[0]
    assert n_rows == len(scored) == 80
    assert sorted(np.unique(codes)) == [0, 1, 2, 3]
    row = next(r for r in result.rows if r["primary"])
    assert row["n_groups"] == 4
    assert row["ci_low"] is not None


def test_holdout_refit_null_permutes_kept_rows():
    X, task, split = _grouped_holdout()
    result = summarize(_knn_table(X, task, split), primary=Primary("balanced_accuracy"),
                       n_boot=0, n_permutations=19)
    row = next(r for r in result.rows if r["primary"])
    design = split.design
    scored = split.scored_positions(0)
    assignment = split.assignments[0]
    train, test = np.flatnonzero(assignment == -1), np.flatnonzero(assignment == 0)
    neighbors = holdout_neighbors(X[design.rows], train, test)
    plan = plan_permutations(design.y, design.groups, 19, rng_for(0, task.name, 1))
    null = np.array([
        balanced_accuracy(plan.values[j][scored],
                          holdout_knn_predict(neighbors, plan.values[j].astype(np.int64),
                                              "categorical", design.n_classes))
        for j in range(plan.n_permutations)])
    want = null_summary(null)
    assert row["null_kind"] == "refit"
    assert row["null_mean"] == want["null_mean"]
    assert row["null_sd"] == want["null_sd"]
    assert row["null_quantile"] == want["null_quantile"]
    assert row["n_permutations"] == plan.n_permutations and row["null_unit"] == plan.unit


def test_holdout_with_few_test_groups():
    X, task, split = _grouped_holdout(n_groups=30, per_group=10, test_groups=5,
                                      role="nuisance")
    assert split.design.n_groups == 30
    result = summarize(_knn_table(X, task, split), primary=Primary("balanced_accuracy"),
                       n_boot=200, n_permutations=19)
    row = next(r for r in result.rows if r["primary"])
    assert row["n_groups"] == 5
    assert "few_groups" in row["interval_note"]
    assert row["decision"] == "not_decidable"


def test_holdout_chance_uses_the_scored_items():
    rng = np.random.default_rng(0)
    labels = np.array(["a", "b", "c", "d"] * 20, dtype=object)
    X = rng.normal(size=(80, 3))
    task = Task("y", [f"i{i}" for i in range(80)], labels, "categorical")
    test = [f"i{i}" for i in range(80) if labels[i] in ("a", "b")][:20]
    split = holdout_split(task, test)
    assert split.design.n_classes == 4
    result = summarize(_knn_table(X, task, split), primary=Primary("balanced_accuracy"),
                       n_boot=0, n_permutations=0)
    row = next(r for r in result.rows if r["measure"] == "balanced_accuracy")
    assert row["chance"] == pytest.approx(0.5)
