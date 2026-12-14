"""Red tests of G4b2 (the benchmarking plan, section 9): ScoreTable.write and ScoreTable.read.

``test_external_measure_round_trips`` needs ``ExternalScores`` (G4c) as well; it is the part of
the plan's round-trip test that names an external measure.
"""
import json

import numpy as np
import pandas as pd
import pytest

from manylatents.benchmarking.inputs import Representation, Target
from manylatents.benchmarking.producers import GivenPredictions, ReaderProducer
from manylatents.benchmarking.scores import (
    SCORE_SCHEMA,
    ExternalMeasure,
    ExternalScores,
    ScoreTable,
    score,
)
from manylatents.benchmarking.splits import external_split, make_splits
from manylatents.benchmarking.tasks import Task

from .conftest import make_blobs

STORED_META = ("stage", "refit", "reader", "row_fields", "fingerprint", "seconds",
               "training_cutoff")


def _table():
    X, y = make_blobs(n=120, n_classes=3, dim=5, seed=0)
    task = Target("y", y, kind="categorical",
                  groups=[f"g{i % 6}" for i in range(120)]).as_task()
    split = make_splits(task, folds=3, seeds=(0, 1))
    reps = [Representation("data", X, stage="pre"),
            Representation("emb", X[:, :2], stage="post", meta={"training_cutoff": "2024-01"})]
    preds = [ReaderProducer(rep, reader).produce(task, split)
             for rep in reps for reader in ("baseline", "knn", "linear")]
    given = GivenPredictions("given", dict(zip(task.item_ids, y, strict=True)))
    preds.append(given.produce(task, split))
    return score(task, split, preds, ["balanced_accuracy", "macro_f1", "correct"])


def _records(frame):
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
            for row in frame.to_dict("records")]


def test_write_read_round_trip(tmp_path):
    table = _table()
    paths = table.write(tmp_path / "scores")
    assert {p.name for p in paths.values()} == {"scores.csv", "predictions.csv", "tasks.json",
                                                "neighbors.npz"}
    back = ScoreTable.read(tmp_path / "scores")
    assert back.protocol_id == table.protocol_id
    assert back.producers == {}
    assert _records(back.rows) == _records(table.rows)
    for name, task in table.tasks.items():
        assert back.tasks[name].item_ids == task.item_ids
        assert list(back.tasks[name].truth) == list(task.truth)
        assert list(back.tasks[name].groups) == list(task.groups)
        for got, want in zip(back.splits[name].assignments, task_split(table, name).assignments,
                             strict=True):
            np.testing.assert_array_equal(got, want)
    assert set(back.predictions) == set(table.predictions)
    for key, pred in table.predictions.items():
        got = back.predictions[key]
        for field in STORED_META:
            assert got.meta[field] == pred.meta[field], (key, field)
        for a, b in zip(got.per_seed, pred.per_seed, strict=True):
            np.testing.assert_array_equal(a.values, b.values)
            np.testing.assert_array_equal(a.missing, b.missing)
            if b.fold_result is not None:
                assert a.fold_result.single_class_folds == b.fold_result.single_class_folds
                assert (a.fold_result.convergence_warning_folds
                        == b.fold_result.convergence_warning_folds)
            if b.fold_result is not None and b.fold_result.neighbors is not None:
                nb_a, nb_b = a.fold_result.neighbors, b.fold_result.neighbors
                assert nb_a.n_neighbors == nb_b.n_neighbors
                for x, y in zip(nb_a.test_rows + nb_a.neighbor_rows,
                                nb_b.test_rows + nb_b.neighbor_rows, strict=True):
                    np.testing.assert_array_equal(x, y)
    for name, measure in table.measures.items():
        assert back.measures[name].fn is measure.fn


def task_split(table, name):
    return table.splits[name]


def test_external_measure_round_trips(tmp_path):
    task = Task("pose", [f"i{i}" for i in range(10)], [f"p{i}.pdb" for i in range(10)],
                "object")
    split = external_split(task)
    frame = pd.DataFrame({"task": "pose", "item_id": [f"i{i}" for i in range(10)],
                          "model": "m", "measure": "rmsd", "value": np.arange(10.0) / 4,
                          "status": "ok"})
    table = ExternalScores.read(frame, task=task, split=split,
                                measures=[ExternalMeasure("rmsd", higher_is_better=False)])
    table.write(tmp_path / "ext")
    back = ScoreTable.read(tmp_path / "ext")
    assert back.measures["rmsd"].fn is None
    assert back.measures["rmsd"].higher_is_better is False
    assert _records(back.rows) == _records(table.rows)


def test_written_files_hold_no_pickle(tmp_path):
    _table().write(tmp_path / "scores")
    with np.load(tmp_path / "scores" / "neighbors.npz", allow_pickle=False) as arrays:
        assert arrays.files
        assert all(arrays[key].dtype == np.int64 for key in arrays.files)
        assert all(key.endswith(("|test", "|nb")) for key in arrays.files)
    with open(tmp_path / "scores" / "tasks.json", encoding="utf-8") as handle:
        assert isinstance(json.load(handle), dict)


def _edit_first_truth(node):
    """Change the first value of the first ``truth`` list found in the JSON tree."""
    if isinstance(node, dict):
        if isinstance(node.get("truth"), list) and node["truth"]:
            first = node["truth"][0]
            node["truth"][0] = (first + 1) if isinstance(first, (int, float)) else f"{first}x"
            return True
        return any(_edit_first_truth(value) for value in node.values())
    if isinstance(node, list):
        return any(_edit_first_truth(value) for value in node)
    return False


def _replace_string(node, old, new):
    if isinstance(node, dict):
        return {k: _replace_string(v, old, new) for k, v in node.items()}
    if isinstance(node, list):
        return [_replace_string(v, old, new) for v in node]
    return new if node == old else node


def test_read_refuses_a_changed_truth(tmp_path):
    _table().write(tmp_path / "scores")
    path = tmp_path / "scores" / "tasks.json"
    payload = json.loads(path.read_text())
    assert _edit_first_truth(payload)
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="protocol_id"):
        ScoreTable.read(tmp_path / "scores")


def test_read_refuses_another_schema(tmp_path):
    _table().write(tmp_path / "scores")
    path = tmp_path / "scores" / "tasks.json"
    payload = json.loads(path.read_text())
    edited = _replace_string(payload, SCORE_SCHEMA, "x/score@9")
    assert edited != payload
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError):
        ScoreTable.read(tmp_path / "scores")
