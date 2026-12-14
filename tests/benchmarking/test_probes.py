"""Red tests of G3b (the benchmarking plan, section 6): saved linear probes and the kNN
reference."""
import json

import numpy as np
import pytest
import scipy.sparse as sp

from manylatents.benchmarking.inputs import Representation
from manylatents.benchmarking.probes import (
    LinearProbe,
    LoadedProbe,
    fit_linear_probe,
    save_knn_reference,
)
from manylatents.benchmarking.readers import make_estimator
from manylatents.benchmarking.result import MODULE_VERSION, fingerprint
from manylatents.benchmarking.splits import external_split, holdout_split
from manylatents.benchmarking.tasks import Task

from .conftest import make_blobs

TEST_EVERY = 3


def _case(kind, n=150, seed=0, sparse=False, separation=6.0):
    """A representation, a task, a holdout split, and new data of the same width."""
    n_classes = 2 if kind == "categorical-2" else 3
    X, labels = make_blobs(n=n + 40, n_classes=n_classes, dim=5, separation=separation,
                           seed=seed)
    if kind == "continuous":
        truth = X[:, 0] + 0.1 * np.random.default_rng(seed).normal(size=n + 40)
    else:
        truth = labels
    X_fit, X_new = X[:n], X[n:]
    if sparse:
        X_fit = sp.csr_matrix(np.where(np.abs(X_fit) > 1.0, X_fit, 0.0))
        X_new = sp.csr_matrix(np.where(np.abs(X_new) > 1.0, X_new, 0.0))
    task_kind = "continuous" if kind == "continuous" else "categorical"
    task = Task("y", [f"i{i}" for i in range(n)], truth[:n], task_kind)
    split = holdout_split(task, [f"i{i}" for i in range(0, n, TEST_EVERY)])
    rep = Representation("emb", X_fit, stage="post",
                         meta={"model": "m1", "layer": 3, "pooling": "mean"})
    return rep, task, split, X_new, truth


def _reference_pipeline(rep, task, split, kind, sparse=False):
    """A pipeline fitted on the train items only, as fit_linear_probe must fit it."""
    train = np.array([task.index[i] for i in split.train_items(0, 0)])
    y = split.design.y
    rows = split.design.rows
    position = {int(r): k for k, r in enumerate(rows)}
    y_train = y[[position[int(r)] for r in train]]
    pipe = make_estimator("linear", "continuous" if kind == "continuous" else "categorical", 0,
                          sparse=sparse)
    return pipe.fit(rep.array[train], y_train)


@pytest.mark.parametrize("kind", ["categorical-2", "categorical-3", "continuous"])
def test_saved_probe_gives_the_same_predictions(kind, tmp_path):
    # Overlapping classes: on separated blobs the labels do not depend on the intercept or on
    # which items the probe was fitted on, so the mutations of the plan would not fail.
    rep, task, split, X_new, _ = _case(kind, separation=0.5)
    probe = fit_linear_probe(rep, task, split)
    paths = probe.save(tmp_path / "probe")
    assert len(paths) == 2 and all(path.is_file() for path in paths.values())
    loaded = LinearProbe.load(tmp_path / "probe")
    pipe = _reference_pipeline(rep, task, split, kind)
    if kind == "continuous":
        np.testing.assert_allclose(loaded.predict(X_new), pipe.predict(X_new), rtol=1e-10,
                                   atol=1e-12)
    else:
        classes = np.array(split.design.classes, dtype=object)
        assert list(loaded.predict(X_new)) == list(classes[pipe.predict(X_new)])
        new_task = Task("y", [f"n{i}" for i in range(len(X_new))],
                        classes[pipe.predict(X_new)], "categorical")
        producer = LoadedProbe(tmp_path / "probe", Representation("new", X_new, stage="post"))
        pred = producer.produce(new_task, external_split(new_task))
        codes = pred.per_seed[0].values
        design_classes = external_split(new_task).design.classes
        assert [design_classes[c] for c in codes] == list(classes[pipe.predict(X_new)])


def _npz(path):
    return np.load(f"{path}.npz", allow_pickle=False)


def test_probe_files_hold_no_pickle(tmp_path):
    rep, task, split, _, _ = _case("categorical-3")
    fit_linear_probe(rep, task, split).save(tmp_path / "dense")
    with _npz(tmp_path / "dense") as arrays:
        assert all(arrays[key].dtype != object for key in arrays.files)
        assert "mean" in arrays.files and "classes" not in arrays.files
    record = json.loads((tmp_path / "dense.json").read_text())
    assert record["classes"] == list(split.design.classes)
    rep, task, split, _, _ = _case("categorical-3", sparse=True)
    fit_linear_probe(rep, task, split).save(tmp_path / "sparse")
    with _npz(tmp_path / "sparse") as arrays:
        assert "mean" not in arrays.files
        assert all(arrays[key].dtype != object for key in arrays.files)
    rep, task, split, _, _ = _case("continuous")
    fit_linear_probe(rep, task, split).save(tmp_path / "cont")
    assert json.loads((tmp_path / "cont.json").read_text())["classes"] is None


def test_probe_record_fields(tmp_path):
    rep, task, split, _, _ = _case("categorical-3")
    probe = fit_linear_probe(rep, task, split)
    record = probe.record
    assert record["task"] == "y" and record["split_id"] == split.split_id
    assert record["seed"] == 0 and record["fold"] == 0
    assert record["fingerprint"] == fingerprint(rep)
    assert isinstance(record["content_hash"], str)
    assert record["dim"] == rep.dim
    assert (record["model"], record["layer"], record["pooling"]) == ("m1", 3, "mean")
    assert record["measures"] == ["balanced_accuracy", "macro_f1"]
    assert record["module_version"] == MODULE_VERSION
    assert record["format"].endswith("/probe@1")
    probe.save(tmp_path / "p")
    assert LinearProbe.load(tmp_path / "p").record == record


def test_dimension_mismatch_is_refused(tmp_path):
    rep, task, split, X_new, _ = _case("categorical-3")
    fit_linear_probe(rep, task, split).save(tmp_path / "p")
    with pytest.raises(ValueError, match=r"(?s)(5.*4|4.*5)"):
        LoadedProbe(tmp_path / "p", Representation("new", X_new[:, :4], stage="post"))


def test_loaded_probe_needs_an_external_split(tmp_path):
    rep, task, split, X_new, _ = _case("categorical-3")
    fit_linear_probe(rep, task, split).save(tmp_path / "p")
    producer = LoadedProbe(tmp_path / "p", rep)
    assert producer.refit is False
    assert producer.name == "probe:m1/3"
    with pytest.raises(ValueError):
        producer.produce(task, split)
    pred = producer.produce(task, external_split(task))
    assert pred.meta["training_split_id"] == split.split_id


def test_sparse_probe_does_not_center(tmp_path):
    rep, task, split, X_new, _ = _case("categorical-3", sparse=True)
    probe = fit_linear_probe(rep, task, split)
    assert probe.with_mean is False and probe.mean is None
    probe.save(tmp_path / "p")
    loaded = LinearProbe.load(tmp_path / "p")
    assert loaded.with_mean is False and loaded.mean is None
    pipe = _reference_pipeline(rep, task, split, "categorical-3", sparse=True)
    classes = np.array(split.design.classes, dtype=object)
    assert list(loaded.predict(X_new)) == list(classes[pipe.predict(X_new)])


def test_knn_reference_holds_no_values(tmp_path):
    rep, task, split, _, _ = _case("categorical-3")
    path = save_knn_reference(tmp_path / "knn.json", representation=rep, split=split, seed=0)
    record = json.loads(path.read_text())
    assert record["format"].endswith("/knn_reference@1")
    assert record["fingerprint"] == fingerprint(rep)
    assert record["split_id"] == split.split_id
    assert record["train_items"] == list(split.train_items(0, 0))
    assert record["n_neighbors"] == 15 and record["seed"] == 0 and record["fold"] == 0

    def floats(value):
        if isinstance(value, float):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from floats(item)
        elif isinstance(value, list):
            for item in value:
                yield from floats(item)

    assert list(floats(record)) == []
