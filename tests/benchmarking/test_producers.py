"""Red tests of G3a (the benchmarking plan, section 5): Producer, Predictions, ReaderProducer
and GivenPredictions."""
import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from manylatents.benchmarking.inputs import Representation, Target
from manylatents.benchmarking.producers import GivenPredictions, Predictions, ReaderProducer
from manylatents.benchmarking.readers import (
    KNN_NEIGHBORS,
    ReaderSpec,
    fit_predict_holdout,
    knn_size,
    out_of_fold,
)
from manylatents.benchmarking.splits import external_split, holdout_split, make_splits
from manylatents.benchmarking.tasks import Task

from .conftest import make_blobs

META_KEYS = {"stage", "refit", "reader", "row_fields", "fingerprint", "params_hash",
             "module_version", "training_cutoff", "seconds"}
ROW_FIELD_KEYS = {"representation", "stage", "reader", "dim", "sparse", "fit_scope",
                  "target_seen_by_pipeline", "reader_params"}


def _blobs_task(n=300, seed=0, separation=6.0):
    X, y = make_blobs(n=n, n_classes=3, dim=6, separation=separation, seed=seed)
    return X, Target("y", y, kind="categorical").as_task()


# Overlapping classes (separation 0.5): an in-sample fit then differs from the out-of-fold values.
@pytest.mark.parametrize("separation", [6.0, 0.5])
@pytest.mark.parametrize("reader", ["knn", "linear"])
def test_reader_producer_matches_out_of_fold(reader, separation):
    X, task = _blobs_task(separation=separation)
    split = make_splits(task, folds=5, seeds=(0, 1))
    pred = ReaderProducer(Representation("data", X, stage="pre"), reader).produce(task, split)
    assert isinstance(pred, Predictions)
    assert pred.error is None
    assert pred.model == f"data/{reader}" and pred.task == task.name
    assert pred.split_id == split.split_id
    design = split.design
    for seed_pred, seed, fold in zip(pred.per_seed, split.seeds, split.assignments,
                                     strict=True):
        want = out_of_fold(ReaderSpec(reader), X[design.rows], design.y, fold,
                           kind="categorical", seed=seed, n_classes=design.n_classes)
        assert seed_pred.seed == seed
        assert seed_pred.item_ids == split.scored_items(seed)
        np.testing.assert_array_equal(seed_pred.folds, fold)
        np.testing.assert_array_equal(seed_pred.values, want.values)
        assert not seed_pred.missing.any()
        got = seed_pred.fold_result
        assert got.single_class_folds == want.single_class_folds
        assert got.convergence_warning_folds == want.convergence_warning_folds


def test_reader_producer_name_and_stage():
    X, _ = _blobs_task(n=60)
    producer = ReaderProducer(Representation("data", X, stage="pre"), "knn")
    assert producer.name == "data/knn"
    assert producer.stage == "pre"
    assert producer.refit is True
    custom = ReaderProducer(Representation("emb", X, stage="post"),
                            ("ridge", lambda kind, seed: None))
    assert custom.name == "emb/ridge" and custom.stage == "post"


def test_reader_producer_meta():
    X, task = _blobs_task(n=120)
    split = make_splits(task, folds=3)
    rep = Representation("emb", X, stage="post", meta={"training_cutoff": "2024-01",
                                                       "layer": 4})
    producer = ReaderProducer(rep, "knn")
    pred = producer.produce(task, split)
    assert META_KEYS <= set(pred.meta)
    assert pred.meta["stage"] == "post" and pred.meta["refit"] is True
    assert pred.meta["reader"] == "knn"
    assert pred.meta["fingerprint"] == producer.fingerprint()
    assert pred.meta["row_fields"] == producer.row_fields(task, pred)
    assert ROW_FIELD_KEYS <= set(pred.meta["row_fields"])
    assert pred.meta["row_fields"]["layer"] == 4
    assert pred.meta["training_cutoff"] == "2024-01"
    assert isinstance(pred.meta["seconds"], float)
    plain = ReaderProducer(Representation("emb", X, stage="post"), "knn").produce(task, split)
    assert plain.meta["training_cutoff"] is None


def _n_neighbors(pred):
    return json.loads(pred.meta["row_fields"]["reader_params"])["n_neighbors"]


def test_reader_params_record_the_k_used():
    X, _ = make_blobs(n=30, n_classes=2, dim=4, seed=0)
    task = Task("y", [f"i{i}" for i in range(30)], ["a", "b"] * 15, "categorical")
    holdout = holdout_split(task, [f"i{i}" for i in range(10, 30)])
    pred = ReaderProducer(Representation("data", X, stage="pre"), "knn").produce(task, holdout)
    assert _n_neighbors(pred) == 9
    X20, _ = make_blobs(n=20, n_classes=2, dim=4, seed=1)
    task20 = Task("y", [f"i{i}" for i in range(20)], ["a"] * 10 + ["b"] * 10, "categorical")
    split = make_splits(task20, folds=4, seeds=(0, 1))
    pred = ReaderProducer(Representation("data", X20, stage="pre"), "knn").produce(task20,
                                                                                    split)
    assert _n_neighbors(pred) == 14
    assert _n_neighbors(pred) == min(knn_size(fold) for fold in split.assignments)
    assert _n_neighbors(pred) == min(sp_.fold_result.neighbors.n_neighbors
                                     for sp_ in pred.per_seed)
    wide = sp.random(20, 1200, density=0.01, random_state=0, format="csr")
    failed = ReaderProducer(Representation("wide", wide, stage="pre"), "knn").produce(task20,
                                                                                       split)
    assert failed.error is not None
    assert _n_neighbors(failed) == KNN_NEIGHBORS


def test_reader_producer_refuses_misaligned_rows():
    X, task = _blobs_task(n=60)
    split = make_splits(task, folds=3)
    with pytest.raises(ValueError):
        ReaderProducer(Representation("data", X[:-1], stage="pre"), "knn").produce(task, split)


def test_reader_producer_reports_unavailable():
    _, task = _blobs_task(n=60)
    split = make_splits(task, folds=3)
    wide = sp.random(60, 1200, density=0.01, random_state=0, format="csr")
    pred = ReaderProducer(Representation("wide", wide, stage="pre"), "knn").produce(task, split)
    assert "more than 1,000 features" in pred.error
    assert pred.per_seed == ()


def test_knn_refit_values_equal_a_refit():
    X, task = _blobs_task()
    split = make_splits(task, folds=5)
    producer = ReaderProducer(Representation("data", X, stage="pre"), "knn")
    pred = producer.produce(task, split)
    design = split.design
    y_perm = np.random.default_rng(3).permutation(design.y)
    refit = out_of_fold(ReaderSpec("knn"), X[design.rows], y_perm, split.assignments[0],
                        kind="categorical", seed=0, n_classes=design.n_classes)
    values = producer.refit_values(pred, y_perm)
    assert len(values) == 1
    np.testing.assert_array_equal(values[0], refit.values)


@pytest.mark.parametrize("reader", ["knn", "linear"])
def test_holdout_refit_values_equal_a_refit(reader):
    X, task = _blobs_task(n=200)
    split = holdout_split(task, [str(i) for i in range(0, 200, 3)])
    producer = ReaderProducer(Representation("data", X, stage="pre"), reader)
    pred = producer.produce(task, split)
    design = split.design
    y_perm = np.random.default_rng(4).permutation(design.y)
    assignment = split.assignments[0]
    train, test = np.flatnonzero(assignment == -1), np.flatnonzero(assignment == 0)
    refit = fit_predict_holdout(ReaderSpec(reader), X[design.rows], y_perm, train, test,
                                kind="categorical", seed=0, n_classes=design.n_classes)
    values = producer.refit_values(pred, y_perm)
    np.testing.assert_array_equal(values[0], refit.values)


class _Spy:
    """An estimator that records the first column (the row ids) of the rows it is fitted on."""

    seen: list = []

    def fit(self, X, y):
        _Spy.seen.append(np.asarray(X[:, 0]).astype(int))
        self.value = y[0]
        return self

    def predict(self, X):
        return np.full(X.shape[0], self.value)


def test_holdout_producer_never_sees_a_test_item():
    _Spy.seen = []
    rng = np.random.default_rng(0)
    X = np.column_stack([np.arange(60, dtype=float), rng.normal(size=60)])
    task = Task("y", [str(i) for i in range(60)], ["a", "b", "c"] * 20, "categorical")
    test_ids = [str(i) for i in range(0, 60, 4)]
    split = holdout_split(task, test_ids)
    pred = ReaderProducer(Representation("data", X, stage="pre"),
                          ("spy", lambda kind, seed: _Spy())).produce(task, split)
    assert pred.error is None
    assert _Spy.seen
    for rows in _Spy.seen:
        assert set(rows) == set(range(60)) - {int(i) for i in test_ids}


def test_external_split_refused_by_reader():
    X, task = _blobs_task(n=60)
    with pytest.raises(ValueError):
        ReaderProducer(Representation("data", X, stage="pre"), "knn").produce(
            task, external_split(task))


def _abc_task():
    return Task("y", [str(i) for i in range(6)], ["a", "b", "c", "a", "b", "c"], "categorical")


def test_given_predictions_encode_labels():
    task = _abc_task()
    given = GivenPredictions("m", {"0": "a", "1": "c", "2": "zzz", "4": None, "5": "yyy"})
    assert given.refit is False
    pred = given.produce(task, external_split(task))
    seed = pred.per_seed[0]
    assert seed.item_ids == task.item_ids
    np.testing.assert_array_equal(seed.missing, [False, False, False, True, True, False])
    assert seed.values[0] == 0 and seed.values[1] == 2
    assert seed.values[5] == 3 and seed.values[2] == 4  # unseen labels, sorted: yyy, zzz
    assert pred.model == "m" and pred.error is None


def test_given_predictions_refuse_unknown_items():
    task = _abc_task()
    with pytest.raises(ValueError):
        GivenPredictions("m", {"0": "a", "nope": "b"}).produce(task, external_split(task))
    with pytest.raises(ValueError):
        GivenPredictions("m", pd.DataFrame({"item_id": ["0", "0"], "prediction": ["a", "b"]}))


def test_given_predictions_from_a_dataframe():
    task = _abc_task()
    frame = pd.DataFrame({"task": ["y", "y", "other"], "item_id": ["0", "1", "nope"],
                          "prediction": ["b", "b", "a"]})
    pred = GivenPredictions("m", frame).produce(task, external_split(task))
    seed = pred.per_seed[0]
    np.testing.assert_array_equal(seed.missing, [False, False, True, True, True, True])
    assert seed.values[0] == 1 and seed.values[1] == 1


def test_given_predictions_external_split_sees_every_item():
    task = Task("v", [str(i) for i in range(10)], np.arange(10.0), "continuous")
    split = external_split(task)
    pred = GivenPredictions("m", {str(i): 2.0 * i for i in range(10)}).produce(task, split)
    assert split.train_items(0, 0) == ()
    assert pred.per_seed[0].item_ids == split.scored_items(0) == task.item_ids
    np.testing.assert_array_equal(pred.per_seed[0].values, 2.0 * np.arange(10))
    assert pred.meta["row_fields"]["fit_scope"] == "external"
    assert pred.meta["row_fields"]["representation"] is None


def test_fingerprint_changes_with_content():
    X = np.random.default_rng(0).normal(size=(20, 3))
    a = ReaderProducer(Representation("data", X, stage="pre"), "knn")
    b = ReaderProducer(Representation("data", X.copy(), stage="pre"), "knn")
    assert a.fingerprint() == b.fingerprint()
    changed = X.copy()
    changed[3, 1] += 1.0
    c = ReaderProducer(Representation("data", changed, stage="pre"), "knn")
    assert c.fingerprint() != a.fingerprint()
