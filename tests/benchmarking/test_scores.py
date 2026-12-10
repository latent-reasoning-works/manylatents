"""Red tests of G4b1 (the benchmarking plan, section 8): the score table and score()."""
import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp

from manylatents.benchmarking.inputs import Representation, Target
from manylatents.benchmarking.producers import GivenPredictions, ReaderProducer
from manylatents.benchmarking.scores import SCORE_FIELDS, ScoreTable, score
from manylatents.benchmarking.splits import external_split, make_splits
from manylatents.benchmarking.tasks import Task

from .conftest import make_blobs


def _continuous_task(n=50, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=n)
    truth[0] += shift
    return Task("v", [f"i{i}" for i in range(n)], truth, "continuous",
                groups=[f"g{i % 5}" for i in range(n)], strata=[f"s{i % 2}" for i in range(n)])


def _given(task, name="m", drop=(), noise=0.1, seed=1):
    rng = np.random.default_rng(seed)
    values = np.asarray(task.truth) + noise * rng.normal(size=task.n_items)
    return GivenPredictions(name, {item: float(v) for item, v in zip(task.item_ids, values,
                                                                     strict=True)
                                   if item not in drop})


def test_item_rows_one_per_item_and_seed():
    task = _continuous_task()
    split = make_splits(task, folds=5, seeds=(0, 1))
    pred = _given(task).produce(task, split)
    table = score(task, split, [pred], ["absolute_error"])
    assert isinstance(table, ScoreTable)
    assert list(table.rows.columns) == list(SCORE_FIELDS)
    rows = table.rows
    assert len(rows) == 100
    assert set(rows["level"]) == {"item"} and set(rows["status"]) == {"ok"}
    assert rows["fold"].notna().all() and rows["group"].notna().all()
    assert rows["stratum"].notna().all()
    assert sorted(rows["seed"].unique()) == [0, 1]
    first = rows[(rows["seed"] == 0) & (rows["item_id"] == "i0")].iloc[0]
    assert first["group"] == "g0" and first["stratum"] == "s0"
    assert first["fold"] == split.assignments[0][0]
    assert first["value"] == pytest.approx(abs(task.truth[0] - pred.per_seed[0].values[0]))
    assert table.protocol_id and table.tasks["v"] is task and table.splits["v"] is split


def _categorical():
    X, y = make_blobs(n=120, n_classes=3, dim=5, seed=0)
    task = Target("y", y, kind="categorical").as_task()
    return X, task, make_splits(task, folds=3, seeds=(0, 1))


def test_set_rows_have_no_value():
    X, task, split = _categorical()
    preds = [ReaderProducer(Representation("data", X, stage="pre"), reader).produce(task, split)
             for reader in ("knn", "linear")]
    table = score(task, split, preds, ["balanced_accuracy"])
    rows = table.rows
    assert len(rows) == 4
    assert set(rows["level"]) == {"set"} and set(rows["status"]) == {"ok"}
    for field in ("value", "item_id", "fold", "group", "stratum"):
        assert rows[field].isna().all(), field
    assert set(rows["model"]) == {"data/knn", "data/linear"}


def test_failed_producer_rows_are_unavailable():
    _, task, split = _categorical()
    wide = sp.random(task.n_items, 1200, density=0.01, random_state=0, format="csr")
    pred = ReaderProducer(Representation("wide", wide, stage="pre"), "knn").produce(task, split)
    rows = score(task, split, [pred], ["balanced_accuracy", "macro_f1"]).rows
    assert set(rows["status"]) == {"unavailable"}
    assert all("more than 1,000 features" in note for note in rows["note"])


def test_score_refuses_another_split():
    X, task, split = _categorical()
    other = make_splits(task, folds=4)
    pred = ReaderProducer(Representation("data", X, stage="pre"), "knn").produce(task, other)
    with pytest.raises(ValueError, match="another split"):
        score(task, split, [pred], ["balanced_accuracy"])
    same = ReaderProducer(Representation("data", X, stage="pre"), "knn").produce(task, split)
    with pytest.raises(ValueError):
        score(task, split, [same, same], ["balanced_accuracy"])


def test_missing_prediction_is_a_status():
    task = _continuous_task()
    split = external_split(task)
    pred = _given(task, drop=("i7",)).produce(task, split)
    rows = score(task, split, [pred], ["absolute_error"]).rows
    missing = rows[rows["item_id"] == "i7"].iloc[0]
    assert missing["status"] == "missing"
    assert missing["value"] is None or np.isnan(missing["value"])
    assert (rows[rows["item_id"] != "i7"]["status"] == "ok").all()


def test_protocol_id_ignores_producers():
    task = _continuous_task()
    split = make_splits(task, folds=5)
    a = score(task, split, [_given(task, "a").produce(task, split)], ["spearman"])
    b = score(task, split, [_given(task, "b", seed=2).produce(task, split)], ["spearman"])
    assert a.protocol_id == b.protocol_id
    assert len(a.protocol_id) == 12
    changed = _continuous_task(shift=1.0)
    changed_split = make_splits(changed, folds=5)
    assert changed_split.split_id == split.split_id
    c = score(changed, changed_split, [_given(changed, "a").produce(changed, changed_split)],
              ["spearman"])
    assert c.protocol_id != a.protocol_id
    split4 = make_splits(task, folds=4)
    d = score(task, split4, [_given(task, "a").produce(task, split4)], ["spearman"])
    assert d.protocol_id != a.protocol_id
    # Without groups, 4 and 5 folds are both kfold: only the split_ids tell them apart.
    plain = Task("v", task.item_ids, task.truth, "continuous")
    plain5, plain4 = make_splits(plain, folds=5), make_splits(plain, folds=4)
    assert plain5.kind == plain4.kind == "kfold"
    f5 = score(plain, plain5, [_given(plain, "a").produce(plain, plain5)], ["spearman"])
    f4 = score(plain, plain4, [_given(plain, "a").produce(plain, plain4)], ["spearman"])
    assert f4.protocol_id != f5.protocol_id
    e = score(task, split, [_given(task, "a").produce(task, split)], ["spearman", "r2"])
    assert e.protocol_id != a.protocol_id


def test_concat_refuses_a_duplicate_model():
    task = _continuous_task()
    split = make_splits(task, folds=5)
    a = score(task, split, [_given(task, "a").produce(task, split)], ["spearman"])
    b = score(task, split, [_given(task, "b").produce(task, split)], ["spearman"])
    both = a.concat(b)
    assert set(both.rows["model"]) == {"a", "b"}
    assert set(both.predictions) == {("v", "a"), ("v", "b")}
    with pytest.raises(ValueError):
        a.concat(dataclasses.replace(a))
