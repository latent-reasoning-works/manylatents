"""Red tests of G2 (the benchmarking plan, section 4): SplitPlan and the five split kinds.

The split functions are stubs in ``folds.py`` until G2; G2 renames ``folds.py`` to ``splits.py``
and changes the import line below.
"""
import numpy as np
import pytest

from manylatents.benchmarking.inputs import Target
from manylatents.benchmarking.splits import (
    external_split,
    holdout_split,
    make_splits,
    prepare_target,
)
from manylatents.benchmarking.tasks import Task

from .conftest import golden_record
from .golden.make_golden import build_fixtures


def _golden_split_ids(name):
    return {row["target"]: row["split_id"] for row in golden_record(name)["rows"]}


@pytest.mark.parametrize("name", ["quick_start", "grouped_exact"])
def test_fold_kinds_keep_split_id(name):
    fixture = build_fixtures()[name]
    seeds = tuple(fixture["options"].get("seeds", (0,)))
    golden = _golden_split_ids(name)
    for target in fixture["targets"]:
        plan = make_splits(target.as_task(), folds=5, seeds=seeds)
        design = prepare_target(target, folds=5, seeds=seeds)
        assert plan.kind == design.fold_scheme
        assert plan.seeds == seeds
        assert len(plan.assignments) == len(design.fold_vectors)
        for got, want in zip(plan.assignments, design.fold_vectors, strict=True):
            np.testing.assert_array_equal(got, want)
        assert plan.split_ids == design.split_ids
        assert plan.split_id == "|".join(design.split_ids) == golden[target.name]
        assert plan.item_ids == tuple(str(i) for i in design.rows)


def _grouped_task(n=90, n_groups=9, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.array([f"g{i % n_groups}" for i in range(n)], dtype=object)
    truth = rng.normal(size=n)
    return Task("t", [f"i{i}" for i in range(n)], truth, "continuous", groups=groups)


def test_train_and_test_items_partition_the_kept_items():
    task = _grouped_task()
    plan = make_splits(task, folds=3, seeds=(0, 1))
    for seed in plan.seeds:
        assert plan.test_folds(seed) == (0, 1, 2)
        for fold in plan.test_folds(seed):
            train, test = set(plan.train_items(seed, fold)), set(plan.test_items(seed, fold))
            assert train and test
            assert not train & test
            assert train | test == set(plan.item_ids)
        assert plan.scored_items(seed) == plan.item_ids
        np.testing.assert_array_equal(plan.scored_positions(seed), np.arange(task.n_items))


def test_no_group_in_train_and_test():
    task = _grouped_task()
    group_of = dict(zip(task.item_ids, task.groups, strict=True))
    plan = make_splits(task, folds=3, seeds=(0, 1))
    for seed in plan.seeds:
        for fold in plan.test_folds(seed):
            train = {group_of[i] for i in plan.train_items(seed, fold)}
            test = {group_of[i] for i in plan.test_items(seed, fold)}
            assert not train & test


def _continuous_task(n=20):
    return Task("t", [f"i{i}" for i in range(n)], np.arange(n, dtype=float), "continuous")


def test_holdout_split_items():
    task = _continuous_task()
    plan = holdout_split(task, ["i9", "i2", "i5"])
    assert plan.kind == "holdout"
    assert plan.test_folds(0) == (0,)
    assert plan.test_items(0, 0) == ("i2", "i5", "i9")
    assert plan.train_items(0, 0) == tuple(f"i{i}" for i in range(20) if i not in (2, 5, 9))
    assert plan.scored_items(0) == ("i2", "i5", "i9")
    positions = plan.scored_positions(0)
    assert positions.dtype == np.int64
    np.testing.assert_array_equal(positions, [2, 5, 9])
    np.testing.assert_array_equal(plan.assignments[0][[2, 5, 9]], [0, 0, 0])
    assert (np.delete(plan.assignments[0], [2, 5, 9]) == -1).all()
    with pytest.raises(ValueError):
        holdout_split(task, ["i2", "nope"])
    with pytest.raises(ValueError):
        holdout_split(task, list(task.item_ids))


def test_external_split_has_no_train_items():
    task = _continuous_task()
    plan = external_split(task, training_cutoff="2024-01")
    assert plan.kind == "external"
    assert plan.seeds == (0,)
    assert plan.train_items(0, 0) == ()
    assert plan.test_items(0, 0) == task.item_ids
    assert plan.scored_items(0) == task.item_ids
    assert plan.training_cutoff == "2024-01"
    assert external_split(task).training_cutoff is None


def test_object_task_refuses_folds():
    task = Task("pose", [f"i{i}" for i in range(12)], [f"p{i}.pdb" for i in range(12)],
                "object")
    with pytest.raises(ValueError):
        make_splits(task, folds=3)
    plan = external_split(task)
    assert plan.scored_items(0) == task.item_ids
    assert plan.design.y is None


def test_holdout_keeps_rare_classes():
    labels = ["a", "b"] * 15 + ["r"]
    task = Task("y", [f"i{i}" for i in range(31)], labels, "categorical")
    holdout = holdout_split(task, [f"i{i}" for i in range(10)])
    assert holdout.design.unavailable is None
    assert "r" in holdout.design.classes
    folds = make_splits(task, folds=5)
    assert "r" in folds.design.removed_classes


def test_holdout_and_external_refusals():
    one_class_test = Task("y", [f"i{i}" for i in range(20)], ["a"] * 10 + ["b"] * 10,
                          "categorical")
    plan = holdout_split(one_class_test, [f"i{i}" for i in range(5)])
    assert plan.design.unavailable == "fewer than 2 classes (1)"
    one_class = Task("y", ["a", "b", "c"], ["x", "x", "x"], "categorical")
    assert external_split(one_class).design.unavailable == "fewer than 2 classes (1)"
    constant = Task("y", ["a", "b", "c"], [1.0, 1.0, 1.0], "continuous")
    assert external_split(constant).design.unavailable == "the target is constant"
    holdout_constant = Task("y", [f"i{i}" for i in range(6)], [1.0, 1.0, 1.0, 2.0, 3.0, 4.0],
                            "continuous")
    plan = holdout_split(holdout_constant, ["i0", "i1", "i2"])
    assert plan.design.unavailable == "the target is constant"
    two_groups = Task("y", [f"i{i}" for i in range(8)], np.arange(8.0), "continuous",
                      groups=["g0", "g1"] * 4)
    assert external_split(two_groups).design.unavailable == "fewer than 3 groups (2)"
    plan = holdout_split(two_groups, ["i0", "i1"])
    assert plan.design.unavailable == "fewer than 3 groups (2)"
    assert plan.assignments == ()


def test_unavailable_design_gives_a_plan_without_folds():
    target = Target("y", np.arange(12.0), kind="continuous", groups=["g0", "g1"] * 6)
    plan = make_splits(target.as_task(), folds=5)
    assert plan.design.unavailable == "fewer than 3 groups (2)"
    assert plan.assignments == ()
    assert plan.split_ids == ()
