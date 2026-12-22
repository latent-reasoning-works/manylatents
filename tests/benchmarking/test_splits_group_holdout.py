"""Whole-group holdouts and checks for labels shared by train and test items."""
from dataclasses import replace

import numpy as np
import pytest

import manylatents.benchmarking as benchmarking
from manylatents.benchmarking import splits
from manylatents.benchmarking.tasks import Task

from .test_import import PUBLIC_NAMES_G6B


def _grouped_task():
    """Build eight groups of ten items with seeded continuous truth."""
    groups = np.repeat([f"g{i}" for i in range(8)], 10)
    truth = np.random.default_rng(0).normal(size=80)
    return Task("grouped", [f"i{i}" for i in range(80)], truth, "continuous", groups=groups)


def test_group_holdout_keeps_whole_groups():
    task = _grouped_task()
    plan = splits.group_holdout_split(task, ["g0", "g1", "g2"], seeds=(3, 7))
    expected = task.item_ids[:30]
    assert plan.kind == "holdout"
    assert plan.design.unavailable is None
    assert plan.seeds == (3, 7)
    for seed in plan.seeds:
        assert plan.test_items(seed, 0) == expected
        assert plan.train_items(seed, 0) == task.item_ids[30:]
    assert plan.split_id == splits.holdout_split(task, expected, seeds=(3, 7)).split_id
    assert splits.group_leakage(task, plan) == ()


def test_holdout_can_report_or_refuse_groups_on_both_sides():
    task = _grouped_task()
    test_items = task.item_ids[:5] + task.item_ids[10:40]
    plan = splits.holdout_split(task, test_items)
    assert splits.group_leakage(task, plan) == ("g0",)
    with pytest.raises(ValueError) as error:
        splits.holdout_split(task, test_items, disjoint_groups=True)
    assert str(error.value) == "task 'grouped': groups on both sides of the holdout: g0"

    clean_items = task.item_ids[:30]
    clean = splits.holdout_split(task, clean_items, seeds=(0, 2))
    checked = splits.holdout_split(task, clean_items, seeds=(0, 2), disjoint_groups=True)
    assert checked.split_id == clean.split_id


def test_holdout_reports_at_most_five_labels_and_remaining_count():
    task = _grouped_task()
    with pytest.raises(ValueError) as error:
        splits.holdout_split(task, task.item_ids[::10], disjoint_groups=True)
    message = str(error.value)
    assert message.startswith("task 'grouped': groups on both sides of the holdout: ")
    for label in ("g0", "g1", "g2", "g3", "g4"):
        assert label in message
    for label in ("g5", "g6", "g7"):
        assert label not in message
    assert "3 more" in message


def test_disjoint_holdout_requires_task_groups():
    task = replace(_grouped_task(), groups=None)
    with pytest.raises(ValueError, match="groups"):
        splits.holdout_split(task, task.item_ids[:30], disjoint_groups=True)


@pytest.mark.parametrize("with_cell_groups", [False, True])
def test_alternate_labels_hold_out_one_donor(with_cell_groups):
    task = _grouped_task()
    cells = np.repeat([f"cell_{i}" for i in range(40)], 2)
    task = replace(task, groups=cells if with_cell_groups else None)
    donor = np.repeat([f"donor_{i}" for i in range(4)], 20)
    plan = splits.group_holdout_split(task, ["donor_2"], labels=donor)
    assert plan.design.unavailable is None
    assert plan.test_items(0, 0) == task.item_ids[40:60]
    assert splits.group_leakage(task, plan, labels=donor) == ()
    if with_cell_groups:
        assert splits.group_leakage(task, plan) == ()


def test_one_scored_task_group_remains_unavailable():
    task = _grouped_task()
    plan = splits.group_holdout_split(task, ["g0"])
    assert plan.design.unavailable == "fewer than 3 groups (1)"
    assert plan.assignments == ()
    assert splits.group_leakage(task, plan) == ()


def test_disjoint_check_does_not_change_unavailable_plan():
    task = _grouped_task()
    plan = splits.holdout_split(task, task.item_ids[:5], disjoint_groups=True)
    assert plan.design.unavailable == "fewer than 3 groups (1)"
    assert splits.group_leakage(task, plan) == ()


@pytest.mark.parametrize("test_groups, message", [
    ([], "non-empty"),
    ("g0", "collection"),
    (["unknown_group"], "unknown_group"),
    ([f"g{i}" for i in range(8)], "at least one group must stay in train"),
])
def test_group_holdout_rejects_invalid_test_groups(test_groups, message):
    with pytest.raises(ValueError, match=message):
        splits.group_holdout_split(_grouped_task(), test_groups)


@pytest.mark.parametrize("operation", ["holdout", "leakage"])
def test_group_operations_require_labels(operation):
    task = replace(_grouped_task(), groups=None)
    with pytest.raises(ValueError, match="labels|groups"):
        if operation == "holdout":
            splits.group_holdout_split(task, ["g0"])
        else:
            splits.group_leakage(task, splits.external_split(task))


@pytest.mark.parametrize("operation", ["holdout", "leakage"])
@pytest.mark.parametrize("invalid", ["short", "long", "none", "nan", "empty"])
def test_group_operations_reject_invalid_labels(operation, invalid):
    task = _grouped_task()
    labels = task.groups.tolist()
    if invalid == "short":
        labels.pop()
    elif invalid == "long":
        labels.append("extra")
    else:
        labels[0] = {"none": None, "nan": np.nan, "empty": ""}[invalid]
    with pytest.raises(ValueError, match="labels"):
        if operation == "holdout":
            splits.group_holdout_split(task, ["g0"], labels=labels)
        else:
            splits.group_leakage(task, splits.external_split(task), labels=labels)


def test_labels_and_test_groups_are_converted_to_strings():
    task = replace(_grouped_task(), groups=None)
    labels = np.repeat(np.arange(8), 10)
    plan = splits.group_holdout_split(task, iter([0, "1", 2, 2]), labels=labels)
    assert plan.test_items(0, 0) == task.item_ids[:30]
    assert splits.group_leakage(task, plan, labels=labels) == ()
    partial = splits.holdout_split(task, task.item_ids[:5])
    assert splits.group_leakage(task, partial, labels=labels) == ("0",)


def test_group_folds_have_no_leakage():
    task = _grouped_task()
    plan = splits.make_splits(task, folds=4, seeds=(0, 1))
    assert plan.design.unavailable is None
    assert splits.group_leakage(task, plan) == ()


def test_row_folds_report_split_labels():
    grouped = _grouped_task()
    task = replace(grouped, groups=None)
    plan = splits.make_splits(task, folds=4, seeds=(0, 1))
    assert splits.group_leakage(task, plan, labels=grouped.groups) == tuple(
        f"g{i}" for i in range(8)
    )


def test_leakage_includes_later_folds_and_seeds_in_sorted_order():
    task = Task("rows", [f"i{i}" for i in range(8)],
                np.random.default_rng(0).normal(size=8), "continuous")
    plan = splits.make_splits(task, folds=3, seeds=(11, 23))
    assignments = (
        np.array([0, 0, 1, 2, 1, 1, 2, 2]),
        np.array([0, 0, 1, 1, 1, 2, 2, 2]),
    )
    plan = replace(plan, assignments=assignments)
    labels = ["clean_zero", "clean_zero", "z", "z", "a", "a", "clean_two", "clean_two"]
    assert splits.group_leakage(task, plan, labels=labels) == ("a", "z")


def test_external_split_has_no_group_leakage():
    task = _grouped_task()
    plan = splits.external_split(task)
    assert plan.design.unavailable is None
    assert splits.group_leakage(task, plan) == ()


def test_group_leakage_rejects_another_task():
    task = _grouped_task()
    other = replace(task, name="other")
    with pytest.raises(ValueError, match="task"):
        splits.group_leakage(task, splits.external_split(other))


def test_missing_truth_is_ignored_on_both_sides():
    task = _grouped_task()
    truth = np.array(["a", "b"] * 40, dtype=object)
    truth[0] = None
    task = replace(task, kind="categorical", truth=truth)
    plan = splits.group_holdout_split(task, ["g0", "g1", "g2"])
    assert plan.design.unavailable is None
    assert plan.design.n_missing == 1
    assert plan.test_items(0, 0) == task.item_ids[1:30]
    assert splits.group_leakage(task, plan) == ()

    # The only item of g0 outside test has missing truth and is not a train item.
    checked = splits.holdout_split(task, task.item_ids[1:30], disjoint_groups=True)
    assert checked.split_id == plan.split_id
    assert splits.group_leakage(task, checked) == ()


def test_new_names_are_importable_without_changing_public_names():
    from manylatents.benchmarking.splits import group_holdout_split, group_leakage

    assert callable(group_holdout_split)
    assert callable(group_leakage)
    assert benchmarking.__all__ == PUBLIC_NAMES_G6B
