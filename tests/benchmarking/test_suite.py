"""Red tests of G6b (the benchmarking plan, section 19): Suite, digest and run_suite."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from manylatents.benchmarking.inputs import Representation
from manylatents.benchmarking.producers import GivenPredictions, ReaderProducer
from manylatents.benchmarking.scores import ExternalMeasure, ExternalScores, SuccessRule, score
from manylatents.benchmarking.splits import external_split, holdout_split
from manylatents.benchmarking.stats import Primary, summarize
from manylatents.benchmarking.suite import Suite, run_suite
from manylatents.benchmarking.tasks import Task

ROOT = Path(__file__).resolve().parents[2]
LABELS = np.array(["a", "b", "c"], dtype=object)


def _task(shift=False):
    rng = np.random.default_rng(0)
    labels = LABELS[rng.permutation(np.arange(90) % 3)]
    if shift:
        labels = labels.copy()
        labels[0] = "b" if labels[0] != "b" else "c"
    return Task("y", [f"i{i}" for i in range(90)], labels, "categorical")


def _array(shift=0.0):
    X = np.random.default_rng(1).normal(size=(90, 4))
    X[0, 0] += shift
    return X


def _suite(*, task_shift=False, array_shift=0.0, measures=("balanced_accuracy",),
           primary="balanced_accuracy", folds=5, n_boot=50, extra_producer=False):
    task = _task(task_shift)
    producers = [ReaderProducer(Representation("data", _array(array_shift), stage="pre"),
                                "knn")]
    if extra_producer:
        producers.append(ReaderProducer(Representation("data", _array(), stage="pre"),
                                        "linear"))
    return Suite("toy", (task,), tuple(producers), tuple(measures), Primary(primary,
                                                                            reader="knn"),
                 splits={"kind": "kfold", "folds": folds, "seeds": [0]},
                 options={"n_boot": n_boot, "n_permutations": 9})


@pytest.mark.parametrize("part", ["task", "producer", "measure", "primary", "split", "option"])
def test_digest_changes_with_each_part(part):
    changed = {"task": {"task_shift": True}, "producer": {"array_shift": 1.0},
               "measure": {"measures": ("balanced_accuracy", "macro_f1")},
               "primary": {"primary": "macro_f1",
                           "measures": ("balanced_accuracy", "macro_f1")},
               "split": {"folds": 4}, "option": {"n_boot": 60}}[part]
    base = _suite(**({"measures": ("balanced_accuracy", "macro_f1")}
                     if part == "primary" else {}))
    assert _suite(**changed).digest() != base.digest()


DIGEST_CODE = """
from tests.benchmarking.test_suite import _suite
print("DIGEST=" + _suite().digest())
"""


def test_digest_is_stable():
    assert _suite().digest() == _suite().digest()
    digests = set()
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        proc = subprocess.run([sys.executable, "-c", DIGEST_CODE], capture_output=True,
                              text=True, cwd=ROOT, env=env, timeout=120)
        assert proc.returncode == 0, proc.stderr
        digests.add(next(line for line in proc.stdout.splitlines()
                         if line.startswith("DIGEST="))[len("DIGEST="):])
    assert digests == {_suite().digest()}


def test_protocol_digest_ignores_producers():
    a, b = _suite(), _suite(extra_producer=True)
    assert a.digest() != b.digest()
    assert a.protocol_digest() == b.protocol_digest()


def _truth_noise():
    task = _task()
    noise = LABELS[np.random.default_rng(5).integers(0, 3, size=90)]
    return task, [GivenPredictions("truth", dict(zip(task.item_ids, task.truth, strict=True))),
                  GivenPredictions("noise", dict(zip(task.item_ids, noise, strict=True)))]


def test_run_suite_given_predictions():
    task, producers = _truth_noise()
    options = {"n_boot": 200, "n_permutations": 99}
    suite = Suite("truth_noise", (task,), tuple(producers), ("balanced_accuracy",),
                  Primary("balanced_accuracy"), splits={"kind": "external"}, options=options)
    result = run_suite(suite)
    split = external_split(task)
    table = score(task, split, [p.produce(task, split) for p in producers],
                  ["balanced_accuracy"])
    by_hand = summarize(table, primary=Primary("balanced_accuracy"), **options)
    fields = ("cell_id", "value", "ci_low", "ci_high", "p_value", "decision", "null_kind")
    assert ([{f: r[f] for f in fields} for r in result.rows]
            == [{f: r[f] for f in fields} for r in by_hand.rows])
    assert result.manifest["suite"] == {"name": "truth_noise", "digest": suite.digest()}
    assert result.scores.protocol_id == suite.protocol_digest()


class _Spy:
    seen: list = []

    def fit(self, X, y):
        _Spy.seen.append(np.asarray(X[:, 0]).astype(int))
        self.value = y[0]
        return self

    def predict(self, X):
        return np.full(X.shape[0], self.value)


def test_run_suite_holdout_spy():
    _Spy.seen = []
    task = _task()
    X = np.column_stack([np.arange(90, dtype=float), _array()])
    test_items = [f"i{i}" for i in range(0, 90, 3)]
    producer = ReaderProducer(Representation("data", X, stage="pre"),
                              ("spy", lambda kind, seed: _Spy()))
    suite = Suite("holdout", (task,), (producer,), ("balanced_accuracy",),
                  Primary("balanced_accuracy"),
                  splits={"kind": "holdout", "test_items": test_items},
                  options={"n_boot": 0, "n_permutations": 0})
    run_suite(suite)
    test_rows = {int(i[1:]) for i in test_items}
    assert _Spy.seen
    assert all(not set(rows) & test_rows for rows in _Spy.seen)


def test_run_suite_external_scores():
    n = 40
    task = Task("pose", [f"i{i}" for i in range(n)], [f"t{i}.pdb" for i in range(n)], "object",
                strata=["easy" if i < 20 else "hard" for i in range(n)])
    split = external_split(task, training_cutoff="2024-01")
    rng = np.random.default_rng(0)
    rmsd = rng.uniform(0, 4, size=n)
    frame = pd.DataFrame({"task": "pose", "item_id": [f"i{i}" for i in range(n)],
                          "model": "m", "measure": "rmsd", "value": rmsd, "status": "ok"})
    frame = frame[frame["item_id"] != "i3"]
    external = ExternalScores.read(frame, task=task, split=split,
                                   measures=[ExternalMeasure("rmsd", higher_is_better=False)])
    external = external.with_success(SuccessRule("success", (("rmsd", "<", 2.0),)))
    suite = Suite("poses", (task,), (), (external.measures["success"],), Primary("success"),
                  splits={"kind": "external", "training_cutoff": "2024-01"},
                  options={"n_boot": 100, "n_permutations": 0})
    result = run_suite(suite, external=external)
    rows = [r for r in result.rows if r["measure"] == "success"]
    assert [r["stratum"] for r in rows] == ["all", "easy", "hard"]
    hits = (rmsd < 2.0).astype(float)
    hits[3] = 0.0                                  # missing_value of a success rule
    assert rows[0]["value"] == pytest.approx(hits.mean())
    assert rows[1]["value"] == pytest.approx(hits[:20].mean())


def _pose_task(name="pose", n=40):
    return Task(name, [f"i{i}" for i in range(n)], [f"t{i}.pdb" for i in range(n)], "object")


SUCCESS = SuccessRule("success", (("rmsd", "<", 2.0),))


def _external_rmsd(task, split):
    frame = pd.DataFrame({"task": task.name, "item_id": list(task.item_ids), "model": "m",
                          "measure": "rmsd", "value": np.linspace(0, 4, len(task.item_ids)),
                          "status": "ok"})
    external = ExternalScores.read(frame, task=task, split=split,
                                   measures=[ExternalMeasure("rmsd", higher_is_better=False)])
    return external.with_success(SUCCESS)


def _external_suite(task):
    measure = _external_rmsd(task, external_split(task)).measures["success"]
    return Suite("poses", (task,), (), (measure,), Primary("success"),
                 splits={"kind": "external"}, options={"n_boot": 0, "n_permutations": 0})


def test_run_suite_refuses_external_scores_on_another_split():
    task = _pose_task()
    external = _external_rmsd(task, holdout_split(task, list(task.item_ids)[:10]))
    with pytest.raises(ValueError, match="different split_id"):
        run_suite(_external_suite(task), external=external)


def test_run_suite_refuses_an_external_task_not_in_the_suite():
    other = _pose_task("other")
    external = _external_rmsd(other, external_split(other))
    with pytest.raises(ValueError, match="not in the suite"):
        run_suite(_external_suite(_pose_task()), external=external)


def test_suite_refuses_unknown_options():
    task, producers = _truth_noise()
    with pytest.raises(ValueError):
        Suite("x", (task,), tuple(producers), ("balanced_accuracy",),
              Primary("balanced_accuracy"), options={"n_bootstrap": 10})


def test_suite_refuses_a_lower_is_better_primary():
    task = Task("v", [f"i{i}" for i in range(30)], np.arange(30.0), "continuous")
    given = GivenPredictions("m", {f"i{i}": float(i) for i in range(30)})
    with pytest.raises(ValueError, match="lower-is-better"):
        Suite("x", (task,), (given,), ("spearman", "absolute_error"),
              Primary("absolute_error"))
