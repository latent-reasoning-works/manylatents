"""Tests of manylatents.benchmarking.splits: label-free folds, removed rows, split ids, unreachable
rows."""
import hashlib

import numpy as np
from sklearn.model_selection import KFold

from manylatents.benchmarking.inputs import Target
from manylatents.benchmarking.splits import group_folds, prepare_target, split_id, unreachable_rows


def _kfold_vector(n, k, seed):
    fold = np.empty(n, dtype=np.int64)
    splits = KFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros((n, 1)))
    for i, (_, test) in enumerate(splits):
        fold[test] = i
    return fold


def _block_groups(n_groups, rows_per_group):
    group_of_row = np.repeat(np.arange(n_groups), rows_per_group)
    return group_of_row, np.array([f"g{g}" for g in group_of_row], dtype=object)


def test_no_group_is_in_train_and_test(synth):
    rng = np.random.default_rng(0)
    groups = synth.groups(240, 12)
    y = rng.choice(np.array(["a", "b"], dtype=object), size=240)
    design = prepare_target(Target("y", y, kind="categorical", groups=groups),
                            folds=5, seeds=(0,))
    assert design.unavailable is None
    assert design.n_groups == 12
    assert design.n_folds == 5
    assert design.fold_scheme == "group_kfold"
    fold = design.fold_vectors[0]
    assert fold.shape == (design.n_rows,)
    assert sorted(set(fold.tolist())) == [0, 1, 2, 3, 4]
    ids = groups[design.rows]
    for f in range(5):
        assert (fold == f).sum() > 0
        assert not set(ids[fold == f]) & set(ids[fold != f])


def test_group_folds_do_not_read_labels():
    group_of_row, groups = _block_groups(12, 20)
    y_parity = np.array([f"c{g % 2}" for g in group_of_row], dtype=object)
    y_halves = np.array([f"c{g // 6}" for g in group_of_row], dtype=object)
    a = prepare_target(Target("a", y_parity, kind="categorical", groups=groups),
                       folds=5, seeds=(0, 1))
    b = prepare_target(Target("b", y_halves, kind="categorical", groups=groups),
                       folds=5, seeds=(0, 1))
    assert a.unavailable is None and b.unavailable is None
    assert a.removed_classes == () and b.removed_classes == ()
    assert len(a.fold_vectors) == 2
    for fa, fb in zip(a.fold_vectors, b.fold_vectors, strict=True):
        np.testing.assert_array_equal(fa, fb)
    assert a.split_ids == b.split_ids


def test_group_folds_balance_and_seed():
    codes = np.repeat(np.arange(10), 7)
    a0 = group_folds(codes, 5, 0)
    assert a0.dtype == np.int64
    assert a0.shape == codes.shape
    np.testing.assert_array_equal(a0, group_folds(codes, 5, 0))
    assert not np.array_equal(a0, group_folds(codes, 5, 1))

    sizes = np.array([30, 25, 20, 12, 10, 8, 5, 3, 2, 1])
    codes_unequal = np.repeat(np.arange(10), sizes)
    fold = group_folds(codes_unequal, 4, 0)
    counts = np.bincount(fold, minlength=4)
    assert (counts > 0).all()
    assert counts.max() - counts.min() <= sizes.max()
    for g in range(10):
        assert len(set(fold[codes_unequal == g].tolist())) == 1

    one_each = group_folds(np.repeat(np.arange(4), 3), 4, 0)
    assert sorted(set(one_each.tolist())) == [0, 1, 2, 3]


def test_fewer_groups_than_folds_is_leave_one_group_out():
    rng = np.random.default_rng(0)
    _, groups = _block_groups(4, 30)
    y = rng.choice(np.array(["a", "b"], dtype=object), size=120)
    design = prepare_target(Target("y", y, kind="categorical", groups=groups),
                            folds=5, seeds=(0,))
    assert design.unavailable is None
    assert design.n_folds == 4
    assert design.fold_scheme == "leave_one_group_out"
    fold = design.fold_vectors[0]
    ids = groups[design.rows]
    assert sorted(set(fold.tolist())) == [0, 1, 2, 3]
    for f in range(4):
        assert len(set(ids[fold == f])) == 1
    assert len({ids[fold == f][0] for f in range(4)}) == 4


def test_fewer_than_three_groups_is_unavailable():
    _, groups = _block_groups(2, 30)
    y = np.array(["a", "b"] * 30, dtype=object)
    design = prepare_target(Target("y", y, kind="categorical", groups=groups),
                            folds=5, seeds=(0,))
    assert design.unavailable == "fewer than 3 groups (2)"
    assert design.fold_vectors == ()
    assert design.split_ids == ()
    assert design.fold_scheme is None
    assert design.n_folds is None
    assert design.n_rows_unreachable is None
    assert design.n_groups == 2


def test_removed_rows_can_leave_too_few_groups():
    y = np.array(["a", "b"] * 10 + ["a", "b"] * 10 + ["r", "r"], dtype=object)
    groups = np.array(["g0"] * 20 + ["g1"] * 20 + ["g2"] * 2, dtype=object)
    design = prepare_target(Target("y", y, kind="categorical", groups=groups),
                            folds=5, seeds=(0,))
    assert design.removed_classes == ("r",)
    assert design.n_rows_rare == 2
    assert design.unavailable == "fewer than 3 groups (2)"
    assert design.fold_vectors == ()


def test_rare_class_is_removed_and_recorded():
    y = np.array(["a"] * 50 + ["b"] * 50 + ["r"] * 3 + [None] * 2, dtype=object)
    design = prepare_target(Target("y", y, kind="categorical"), folds=5, seeds=(0,))
    assert design.unavailable is None
    assert design.removed_classes == ("r",)
    assert design.n_rows_rare == 3
    assert design.classes == ("a", "b")
    assert "r" not in design.classes
    assert design.n_missing == 2
    assert design.n_rows_removed == design.n_missing + 3
    assert design.n_rows == 100
    np.testing.assert_array_equal(design.rows, np.arange(100))


def test_missing_rows_are_removed_for_this_target_only():
    rng = np.random.default_rng(0)
    y = rng.choice(np.array(["a", "b"], dtype=object), size=60)
    complete = Target("complete", y.copy(), kind="categorical")
    holes = np.array([3, 10, 11, 40])
    y[holes] = [None, np.nan, "", None]
    design = prepare_target(Target("y", y, kind="categorical"), folds=5, seeds=(0,))
    assert design.n_missing == 4
    assert design.rows.dtype == np.int64
    np.testing.assert_array_equal(design.rows, np.setdiff1d(np.arange(60), holes))
    assert design.n_rows == 56
    other = prepare_target(complete, folds=5, seeds=(0,))
    assert other.n_missing == 0
    np.testing.assert_array_equal(other.rows, np.arange(60))


def test_folds_without_groups_do_not_read_labels():
    rng = np.random.default_rng(0)
    y_two = np.array(["a", "b"] * 50, dtype=object)
    y_three = rng.permutation(np.array(["x", "y", "z"] * 33 + ["x"], dtype=object))
    a = prepare_target(Target("a", y_two, kind="categorical"), folds=5, seeds=(3,))
    b = prepare_target(Target("b", y_three, kind="categorical"), folds=5, seeds=(3,))
    assert a.fold_scheme == "kfold" and b.fold_scheme == "kfold"
    np.testing.assert_array_equal(a.fold_vectors[0], b.fold_vectors[0])
    np.testing.assert_array_equal(a.fold_vectors[0], _kfold_vector(100, 5, 3))
    assert a.split_ids == b.split_ids


def test_kfold_for_a_continuous_target():
    y = np.random.default_rng(0).normal(size=100)
    design = prepare_target(Target("t", y, kind="continuous"), folds=5, seeds=(3,))
    assert design.unavailable is None
    assert design.fold_scheme == "kfold"
    assert design.n_folds == 5
    np.testing.assert_array_equal(design.fold_vectors[0], _kfold_vector(100, 5, 3))
    assert design.classes is None
    assert design.y.dtype == np.float64
    assert design.n_rows_unreachable is None
    assert design.unreachable_classes == ()


def test_split_id_is_the_sha256_prefix_of_the_fold_vector():
    y = np.array(["a", "b"] * 50, dtype=object)
    design = prepare_target(Target("y", y, kind="categorical"), folds=5, seeds=(0, 1))
    assert len(design.split_ids) == 2
    for fold, sid in zip(design.fold_vectors, design.split_ids, strict=True):
        expected = hashlib.sha256(
            np.ascontiguousarray(fold, dtype=np.int64).tobytes()).hexdigest()[:12]
        assert sid == expected
        assert len(sid) == 12
        int(sid, 16)
        assert split_id(fold) == expected
    assert design.split_ids[0] != design.split_ids[1]


def test_unreachable_classes_are_classes_in_one_group():
    values, ids = [], []
    for g in range(12):
        values += ["a"] * 10 + ["b"] * 10
        ids += [f"g{g}"] * 20
    values += ["solo"] * 6
    ids += ["g0"] * 6
    target = Target("y", np.array(values, dtype=object), kind="categorical",
                    groups=np.array(ids, dtype=object))
    design = prepare_target(target, folds=5, seeds=(0,))
    assert design.unavailable is None
    assert "solo" in design.classes
    assert design.unreachable_classes == ("solo",)
    assert design.groups_per_class_min == 1
    assert design.n_rows_unreachable == 6


def test_unreachable_rows_by_fold():
    mask = unreachable_rows(np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 0, 1, 1, 1]))
    assert mask.dtype == bool
    assert mask.tolist() == [False, False, False, False, True, True]


def test_too_few_classes_is_unavailable():
    one = prepare_target(Target("y", ["a"] * 30, kind="categorical"), folds=5, seeds=(0,))
    assert one.unavailable == "fewer than 2 classes (1)"
    assert one.fold_vectors == ()
    constant = prepare_target(Target("t", [1.0] * 30, kind="continuous"), folds=5, seeds=(0,))
    assert constant.unavailable == "the target is constant"
    assert constant.fold_vectors == ()


def test_design_counts():
    labels = (["a"] * 10 + ["a"] * 10 + ["a"] * 5 + ["b"] * 5 + ["b"] * 10
              + ["c"] * 10 + ["c"] * 10)
    values = np.array(labels, dtype=object)
    values[[0, 1]] = None
    _, groups = _block_groups(6, 10)
    design = prepare_target(Target("y", values, kind="categorical", groups=groups),
                            folds=5, seeds=(0,))
    assert design.unavailable is None
    assert design.n_rows == 58
    assert design.n_missing == 2
    assert design.n_rows_removed == 2
    assert design.n_classes == 3
    assert design.classes == ("a", "b", "c")
    assert design.min_class_count == 15
    assert design.n_groups == 6
    assert design.groups_per_class_min == 2
    assert design.y.dtype == np.int64
    assert sorted(set(design.y.tolist())) == [0, 1, 2]


def test_reasons_do_not_name_the_target():
    name = "secret_name_qz"
    labels = ("label_qz_a", "label_qz_b")
    _, two_groups = _block_groups(2, 10)
    cases = [
        Target(name, np.array(list(labels) * 10, dtype=object), kind="categorical",
               groups=two_groups),
        Target(name, [labels[0]] * 30, kind="categorical"),
        Target(name, [None] * 10, kind="categorical"),
        Target(name, [1.0] * 30, kind="continuous"),
        Target(name, [1.0, 2.0, 3.0], kind="continuous"),
    ]
    for target in cases:
        design = prepare_target(target, folds=5, seeds=(0,))
        assert design.unavailable is not None
        assert name not in design.unavailable
        for label in labels:
            assert label not in design.unavailable
