"""Tests of manylatents.benchmarking.inputs: the dataclass checks, check_inputs, the subsample,
helpers."""
import dataclasses
import hashlib

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from manylatents.benchmarking.inputs import (
    Representation,
    Target,
    as_int,
    check_inputs,
    rng_for,
    sha12,
    stable_int,
    subsample_rows,
)

X3 = np.ones((3, 2))
V3 = ["a", "b", "a"]


def _rep(name="a", n=3, **kwargs):
    kwargs.setdefault("stage", "pre")
    return Representation(name, np.ones((n, 2)), **kwargs)


def _target(name="y", n=3, **kwargs):
    kwargs.setdefault("kind", "categorical")
    return Target(name, (["a", "b"] * n)[:n], **kwargs)


def test_dense_array_is_counted_and_made_float():
    rep = Representation("a", np.arange(15).reshape(5, 3), stage="pre")
    assert rep.n_rows == 5
    assert rep.dim == 3
    assert rep.sparse is False
    assert isinstance(rep.array, np.ndarray)
    assert rep.array.dtype == np.float64
    np.testing.assert_array_equal(rep.array, np.arange(15).reshape(5, 3))

    rep32 = Representation("b", np.ones((4, 2), dtype=np.float32), stage="post")
    assert rep32.array.dtype == np.float32

    rep16 = Representation("h", np.ones((4, 2), dtype=np.float16), stage="post")
    assert rep16.array.dtype == np.float64

    rep_bool = Representation("c", np.array([[True, False], [False, True]]), stage="pre")
    assert rep_bool.array.dtype == np.float64


def test_sparse_array_stays_sparse():
    dense = np.array([[0, 1.5, 0], [2.0, 0, 0], [0, 0, 3.0], [0, 0, 0]])
    for matrix in (sp.coo_matrix(dense), sp.csr_matrix(dense)):
        rep = Representation("s", matrix, stage="post")
        assert sp.issparse(rep.array)
        assert rep.array.format == "csr"
        assert rep.sparse is True
        assert rep.n_rows == 4
        assert rep.dim == 3
        np.testing.assert_array_equal(rep.array.toarray(), dense)

    int_rep = Representation("i", sp.csr_matrix(np.array([[0, 1], [2, 0]])), stage="pre")
    assert sp.issparse(int_rep.array)
    assert int_rep.array.dtype == np.float64


def test_non_finite_representation_is_refused():
    X = np.ones((3, 2))
    X[1, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        Representation("a", X, stage="pre")

    X = np.ones((3, 2))
    X[2, 1] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        Representation("a", X, stage="pre")

    S = sp.csr_matrix(np.array([[0, 1.0], [np.inf, 0]]))
    with pytest.raises(ValueError, match="non-finite"):
        Representation("s", S, stage="pre")


def test_array_must_be_two_dimensional_and_numeric():
    bad = [
        np.ones(5),
        np.ones((2, 2, 2)),
        np.array([["a", "b"], ["c", "d"]], dtype=object),
        np.ones((2, 2), dtype=complex),
    ]
    for array in bad:
        with pytest.raises(ValueError):
            Representation("a", array, stage="pre")


BAD_LABELS = {
    "representation_stage": lambda: Representation("a", X3, stage="middle"),
    "representation_fit_scope": lambda: Representation("a", X3, stage="pre", fit_scope="some"),
    "representation_empty_name": lambda: Representation("", X3, stage="pre"),
    "target_kind": lambda: Target("y", V3, kind="ordinal"),
    "target_role": lambda: Target("y", V3, kind="categorical", role="other"),
    "target_source": lambda: Target("y", V3, kind="categorical", source="guessed"),
    "target_empty_name": lambda: Target("", V3, kind="categorical"),
}


@pytest.mark.parametrize("case", list(BAD_LABELS), ids=list(BAD_LABELS))
def test_bad_labels_are_refused(case):
    with pytest.raises(ValueError):
        BAD_LABELS[case]()


def test_missing_values_are_none_nan_or_empty_string():
    t = Target("t", ["a", None, np.nan, "", "b"], kind="categorical")
    mask = t.missing()
    assert mask.dtype == bool
    assert mask.tolist() == [False, True, True, True, False]
    assert t.values.dtype == object
    assert list(t.values[~mask]) == ["a", "b"]
    assert all(v is None for v in t.values[mask])
    assert t.n_rows == 5

    t_na = Target("t", ["a", pd.NA, "b"], kind="categorical")
    assert t_na.missing().tolist() == [False, True, False]

    c = Target("c", [1.0, None, np.nan, "", 2], kind="continuous")
    assert c.missing().tolist() == [False, True, True, True, False]
    assert c.values.dtype == np.float64
    assert c.values[0] == 1.0
    assert c.values[4] == 2.0
    assert np.isnan(c.values[1:4]).all()


def test_categorical_values_are_compared_as_strings():
    t = Target("t", [1, "1", 2], kind="categorical")
    assert isinstance(t.values, np.ndarray)
    assert t.values.dtype == object
    assert list(t.values) == ["1", "1", "2"]
    assert all(type(v) is str for v in t.values)


def test_continuous_values_must_be_finite_numbers():
    with pytest.raises(ValueError, match="non-numeric"):
        Target("t", ["a", 1.0], kind="continuous")
    with pytest.raises(ValueError, match="infinite"):
        Target("t", [1.0, np.inf], kind="continuous")


def test_groups_are_checked():
    with pytest.raises(ValueError, match="one id per row"):
        Target("t", V3, kind="categorical", groups=["g0", "g1"])
    with pytest.raises(ValueError, match="missing ids"):
        Target("t", V3, kind="categorical", groups=["g0", None, "g1"])
    with pytest.raises(ValueError, match="missing ids"):
        Target("t", V3, kind="categorical", groups=["g0", "", "g1"])

    t = Target("t", V3, kind="categorical", groups=[1, 2, 1])
    assert isinstance(t.groups, np.ndarray)
    assert list(t.groups) == ["1", "2", "1"]
    assert all(type(g) is str for g in t.groups)

    assert Target("t", V3, kind="categorical").groups is None


def test_target_seen_by_pipeline_is_normalized():
    rep = Representation("a", X3, stage="pre", target_seen_by_pipeline=True)
    assert rep.target_seen_by_pipeline is True
    assert rep.saw("anything")

    rep = Representation("a", X3, stage="pre", target_seen_by_pipeline=np.True_)
    assert rep.target_seen_by_pipeline is True

    rep = Representation("a", X3, stage="pre", target_seen_by_pipeline="y")
    assert isinstance(rep.target_seen_by_pipeline, frozenset)
    assert rep.target_seen_by_pipeline == frozenset({"y"})
    assert rep.saw("y")
    assert not rep.saw("z")

    rep = Representation("a", X3, stage="pre", target_seen_by_pipeline=["y", "z"])
    assert isinstance(rep.target_seen_by_pipeline, frozenset)
    assert rep.target_seen_by_pipeline == frozenset({"y", "z"})
    assert rep.saw("z")

    for empty in (False, None):
        rep = Representation("a", X3, stage="pre", target_seen_by_pipeline=empty)
        assert rep.target_seen_by_pipeline == frozenset()
        assert isinstance(rep.target_seen_by_pipeline, frozenset)

    rep = Representation("a", X3, stage="pre")
    assert rep.target_seen_by_pipeline == frozenset()
    assert not rep.saw("y")

    with pytest.raises(ValueError):
        Representation("a", X3, stage="pre", target_seen_by_pipeline=["y", 3])


def test_meta_must_hold_scalars():
    rep = Representation("a", X3, stage="pre", meta={"algorithm": "x", "k": np.int64(15),
                                                     "scale": np.float32(0.5), "ok": None})
    assert type(rep.meta) is dict
    assert rep.meta == {"algorithm": "x", "k": 15, "scale": 0.5, "ok": None}
    assert type(rep.meta["k"]) is int
    assert type(rep.meta["scale"]) is float

    with pytest.raises(ValueError):
        Representation("a", X3, stage="pre", meta={"x": [1]})
    with pytest.raises(ValueError):
        Representation("a", X3, stage="pre", meta={"": 1})

    # A NaN parameter (an unused column of a sweep table) is a missing value: None.
    rep = Representation("a", X3, stage="pre",
                         meta={"perplexity": float("nan"), "k": np.float32("nan")})
    assert rep.meta == {"perplexity": None, "k": None}
    for value in (np.inf, -np.inf, np.float64(np.inf)):
        with pytest.raises(ValueError, match="meta value for 'scale' must be finite"):
            Representation("a", X3, stage="pre", meta={"scale": value})


def test_replace_is_idempotent():
    rng = np.random.default_rng(0)
    idx = np.array([0, 2, 5])

    X = rng.normal(size=(6, 3)).astype(np.float32)
    rep = Representation("d", X, stage="pre", target_seen_by_pipeline=["y"], meta={"k": 1})
    sub = dataclasses.replace(rep, array=rep.array[idx])
    np.testing.assert_array_equal(sub.array, X[idx])
    assert sub.array.dtype == np.float32
    assert sub.n_rows == 3
    assert sub.target_seen_by_pipeline == rep.target_seen_by_pipeline
    assert sub.meta == rep.meta

    S = sp.random(6, 4, density=0.5, format="csr", random_state=0)
    srep = Representation("s", S, stage="post")
    ssub = dataclasses.replace(srep, array=srep.array[idx])
    assert sp.issparse(ssub.array)
    assert ssub.array.format == "csr"
    np.testing.assert_array_equal(ssub.array.toarray(), S.toarray()[idx])

    t = Target("t", ["a", None, "b", "a", "", "b"], kind="categorical",
               groups=["g0", "g0", "g1", "g1", "g2", "g2"])
    tsub = dataclasses.replace(t, values=t.values[idx], groups=t.groups[idx])
    assert list(tsub.values) == list(t.values[idx])
    assert list(tsub.groups) == list(t.groups[idx])
    assert tsub.missing().tolist() == t.missing()[idx].tolist()
    assert tsub.n_rows == 3


def test_check_inputs_requires_equal_row_counts():
    reps = [_rep("a", n=10)]
    targets = [_target("y", n=9)]
    with pytest.raises(ValueError, match="row counts differ"):
        check_inputs(reps, targets)


def test_check_inputs_requires_unique_names():
    with pytest.raises(ValueError):
        check_inputs([_rep("a"), _rep("a")], [_target("y")])
    with pytest.raises(ValueError):
        check_inputs([_rep("a")], [_target("y"), _target("y")])


def test_check_inputs_refuses_an_unknown_seen_target():
    with pytest.raises(ValueError):
        check_inputs([_rep("a", target_seen_by_pipeline={"nope"})], [_target("y")])
    assert check_inputs([_rep("a", target_seen_by_pipeline={"y"})], [_target("y")]) == 3
    assert check_inputs([_rep("a", target_seen_by_pipeline=True)], [_target("y")]) == 3


def test_check_inputs_refuses_wrong_types_and_empty_lists():
    rep, target = _rep("a"), _target("y")
    with pytest.raises(TypeError):
        check_inputs([np.ones((3, 2))], [target])
    with pytest.raises(TypeError):
        check_inputs([rep], ["y"])
    with pytest.raises(ValueError):
        check_inputs([], [target])
    with pytest.raises(ValueError):
        check_inputs([rep], [])
    assert check_inputs([rep, _rep("b")], [target]) == 3


def test_subsample_rows_keeps_stratum_proportions():
    strata = np.array(["a"] * 700 + ["b"] * 300, dtype=object)
    idx = subsample_rows(1000, 100, strata, seed=0)
    assert idx.dtype == np.int64
    assert len(idx) == 100
    assert np.all(np.diff(idx) > 0)
    assert int((strata[idx] == "a").sum()) == 70
    assert int((strata[idx] == "b").sum()) == 30


def test_subsample_rows_largest_remainder():
    strata = np.array(["c", "a", "b"], dtype=object)
    idx = subsample_rows(3, 2, strata, seed=0)
    assert idx.tolist() == [1, 2]

    # Exact quotas 4/3, 1/3, 4/3: the three fractional parts are equal, so the one remaining row
    # goes to "a", the earliest stratum. In float arithmetic 4/3 - 1 < 1/3 and "b" would win.
    tied = np.array(["a"] * 4 + ["b"] + ["c"] * 4, dtype=object)
    picked = tied[subsample_rows(9, 3, tied, seed=0)]
    assert sorted(picked.tolist()) == ["a", "a", "c"]


def test_subsample_rows_missing_is_its_own_stratum():
    strata = np.array(["a"] * 60 + [None] * 40, dtype=object)
    idx = subsample_rows(100, 10, strata, seed=0)
    assert len(idx) == 10
    assert sum(strata[i] == "a" for i in idx) == 6
    assert sum(strata[i] is None for i in idx) == 4


def test_subsample_rows_is_seeded():
    a = subsample_rows(500, 50, None, seed=0)
    b = subsample_rows(500, 50, None, seed=0)
    c = subsample_rows(500, 50, None, seed=1)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)

    strata = np.array(["a", "b"] * 250, dtype=object)
    s0 = subsample_rows(500, 50, strata, seed=0)
    np.testing.assert_array_equal(s0, subsample_rows(500, 50, strata, seed=0))
    assert not np.array_equal(s0, subsample_rows(500, 50, strata, seed=1))


def test_subsample_rows_returns_none_below_the_cap():
    strata = np.array(["a", "b"] * 5, dtype=object)
    assert subsample_rows(10, 10, strata, seed=0) is None
    assert subsample_rows(5, 10, None, seed=0) is None
    assert subsample_rows(10, None, strata, seed=0) is None


def test_hash_helpers():
    assert sha12("x") == hashlib.sha256(b"x").hexdigest()[:12]
    assert len(sha12("celltype")) == 12

    expected = int(hashlib.sha256(b"abc").hexdigest()[:8], 16)
    assert stable_int("abc") == expected
    assert stable_int("abc") == stable_int("abc")
    assert type(stable_int("abc")) is int

    a = rng_for(0, "y", 1).random(5)
    b = rng_for(0, "y", 1).random(5)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, np.random.default_rng([0, stable_int("y"), 1]).random(5))
    assert not np.array_equal(a, rng_for(0, "y", 0).random(5))
    assert not np.array_equal(a, rng_for(0, "z", 1).random(5))


def test_as_int_accepts_numpy_integers():
    value = as_int(np.int64(3), "folds")
    assert value == 3
    assert type(value) is int
    assert as_int(5, "folds") == 5
    for bad in (True, 2.0, "2"):
        with pytest.raises(ValueError, match="folds"):
            as_int(bad, "folds")
    with pytest.raises(ValueError, match="folds"):
        as_int(1, "folds", minimum=2)
    assert as_int(2, "folds", minimum=2) == 2
