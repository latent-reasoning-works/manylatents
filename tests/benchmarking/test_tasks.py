"""Red tests of G2 (the benchmarking plan, section 4): Task and Target.as_task."""
import numpy as np
import pytest

from manylatents.benchmarking.inputs import Target
from manylatents.benchmarking.tasks import Task


def test_task_ids_are_unique_strings():
    task = Task("t", [1, 2, 3], [0.1, 0.2, 0.3], "continuous")
    assert task.item_ids == ("1", "2", "3")
    assert task.n_items == 3
    assert task.index == {"1": 0, "2": 1, "3": 2}
    with pytest.raises(ValueError, match="task 't': "):
        Task("t", ["a", "a", "b"], [0.1, 0.2, 0.3], "continuous")
    with pytest.raises(ValueError, match="task 't': "):
        Task("t", [], [], "continuous")


def test_truth_mapping_follows_item_order():
    task = Task("t", ["a", "b", "c"], {"c": "x", "a": "y"}, "categorical")
    assert list(task.truth) == ["y", None, "x"]
    np.testing.assert_array_equal(task.missing(), [False, True, False])
    cont = Task("t", ["a", "b", "c"], {"b": 2, "a": 1.5}, "continuous")
    np.testing.assert_array_equal(cont.truth, [1.5, 2.0, np.nan])
    with pytest.raises(ValueError, match="task 't': "):
        Task("t", ["a", "b"], {"a": "x", "z": "y"}, "categorical")


def test_object_truth_needs_every_item():
    with pytest.raises(ValueError, match="task 'pose': "):
        Task("pose", ["a", "b"], {"a": "a.pdb"}, "object")
    with pytest.raises(ValueError, match="task 'pose': "):
        Task("pose", ["a", "b"], {"a": "a.pdb", "b": None}, "object")
    task = Task("pose", ["a", "b"], ["a.pdb", "b.pdb"], "object")
    assert task.truth == ("a.pdb", "b.pdb")
    assert not task.missing().any()
    mapped = Task("pose", ["a", "b"], {"b": "b.pdb", "a": "a.pdb"}, "object")
    assert mapped.truth == ("a.pdb", "b.pdb")


def test_strata_are_checked():
    ids, truth = ["a", "b", "c"], [1.0, 2.0, 3.0]
    task = Task("t", ids, truth, "continuous", strata=["s1", "s1", "s2"])
    assert list(task.strata) == ["s1", "s1", "s2"]
    with pytest.raises(ValueError, match="task 't': "):
        Task("t", ids, truth, "continuous", strata=["s1", "s2"])
    with pytest.raises(ValueError, match="task 't': "):
        Task("t", ids, truth, "continuous", strata=["s1", None, "s2"])
    with pytest.raises(ValueError, match="task 't': "):
        Task("t", ids, truth, "continuous", strata=["s1", "all", "s2"])


def test_target_as_task_is_row_aligned():
    values = np.array(["x", "y", "x", "z"], dtype=object)
    groups = np.array(["g0", "g0", "g1", "g1"], dtype=object)
    target = Target("y", values, kind="categorical", role="nuisance", groups=groups)
    task = target.as_task()
    assert task.item_ids == ("0", "1", "2", "3")
    assert task.name == "y" and task.kind == "categorical" and task.role == "nuisance"
    assert task.source == "provided"
    assert list(task.truth) == list(target.values)
    assert list(task.groups) == list(target.groups)
    assert task.strata is None
    named = target.as_task(["r0", "r1", "r2", "r3"])
    assert named.item_ids == ("r0", "r1", "r2", "r3")


@pytest.mark.parametrize("kind,values", [
    ("categorical", [1, None, "a", float("nan"), 2]),
    ("continuous", [1, None, 2.5, float("nan"), 3]),
])
def test_task_and_target_normalize_the_same(kind, values):
    target = Target("y", values, kind=kind)
    task = Task("y", range(len(values)), values, kind)
    if kind == "categorical":
        assert list(task.truth) == list(target.values)
    else:
        np.testing.assert_array_equal(task.truth, target.values)
        assert task.truth.dtype == np.float64
    np.testing.assert_array_equal(task.missing(), target.missing())
