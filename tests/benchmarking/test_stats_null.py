"""Red tests of G5c3 (the benchmarking plan, section 16): the fixed_predictions null, the rule
for external item values (D8), and the note on an external model without a training cutoff."""
import numpy as np
import pandas as pd

from manylatents.benchmarking.inputs import rng_for
from manylatents.benchmarking.measures import Measure, balanced_accuracy
from manylatents.benchmarking.null import null_summary, plan_permutations
from manylatents.benchmarking.producers import GivenPredictions
from manylatents.benchmarking.scores import ExternalMeasure, ExternalScores, score
from manylatents.benchmarking.splits import external_split, holdout_split
from manylatents.benchmarking.stats import Primary, summarize
from manylatents.benchmarking.tasks import Task

CUTOFF_NOTE = "external model without a training cutoff: it may have seen the evaluated items"
D8_NOTE = "null unavailable: item values come from an external scorer"
OBJECT_NOTE = "null unavailable: no permutation plan for object truths in v0.1"


def _labels(n, seed):
    rng = np.random.default_rng(seed)
    return np.array(["a", "b", "c"], dtype=object)[rng.permutation(np.arange(n) % 3)]


def _given_table(task, split, models):
    preds = [GivenPredictions(name, dict(zip(task.item_ids, values, strict=True)),
                              **kwargs).produce(task, split)
             for name, values, kwargs in models]
    return score(task, split, preds, ["balanced_accuracy"])


def _primary_rows(result):
    return {r["producer"]: r for r in result.rows if r["primary"]}


def test_given_predictions_truth_beats_noise():
    task = Task("y", [f"i{i}" for i in range(300)], _labels(300, 0), "categorical")
    split = external_split(task)
    table = _given_table(task, split, [("truth", task.truth, {}),
                                       ("noise", _labels(300, 1), {})])
    result = summarize(table, primary=Primary("balanced_accuracy"), n_boot=200,
                       n_permutations=99)
    rows = _primary_rows(result)
    assert rows["truth"]["decision"] == "above_null"
    assert rows["noise"]["decision"] == "not_above_null"
    assert {r["null_kind"] for r in rows.values()} == {"fixed_predictions"}


def _pose_task(n=30):
    return Task("pose", [f"i{i}" for i in range(n)], [f"t{i}.pdb" for i in range(n)], "object")


def test_external_item_measure_has_no_null():
    task = _pose_task()
    split = external_split(task, training_cutoff="2024-01")
    frame = pd.DataFrame({"task": "pose", "item_id": list(task.item_ids), "model": "m",
                          "measure": "lddt", "value": np.linspace(0.2, 0.9, 30),
                          "status": "ok"})
    table = ExternalScores.read(frame, task=task, split=split,
                                measures=[ExternalMeasure("lddt", higher_is_better=True)])
    result = summarize(table, primary=Primary("lddt"), n_boot=200, n_permutations=99)
    row = next(r for r in result.rows if r["primary"])
    assert row["null_kind"] is None
    assert row["null_note"] == D8_NOTE
    assert row["p_value"] is None
    assert row["decision"] == "not_decidable"


def test_fixed_predictions_null_uses_the_group_unit():
    groups = np.repeat([f"g{g}" for g in range(6)], 20)
    labels = np.where(np.repeat(np.arange(6) % 2, 20) == 0, "a", "b").astype(object)
    task = Task("y", [f"i{i}" for i in range(120)], labels, "categorical", groups=groups)
    split = external_split(task)
    prediction = labels.copy()
    prediction[:7] = "b"
    table = _given_table(task, split, [("m", prediction, {})])
    result = summarize(table, primary=Primary("balanced_accuracy"), n_boot=0, n_permutations=99)
    row = _primary_rows(result)["m"]
    design = split.design
    plan = plan_permutations(design.y, design.groups, 99, rng_for(0, task.name, 1))
    assert row["null_unit"] == "groups" == plan.unit
    assert row["exact"] is plan.exact
    assert row["n_permutations"] == plan.n_permutations
    codes = table.predictions[("y", "m")].per_seed[0].values
    want = null_summary(np.array([balanced_accuracy(plan.values[j], codes)
                                  for j in range(plan.n_permutations)]))
    assert row["null_mean"] == want["null_mean"]


def _notes(result):
    return {r["producer"]: (r["note"] or "") for r in result.rows if r["primary"]}


def test_external_fit_scope_without_cutoff_is_noted():
    task = Task("y", [f"i{i}" for i in range(90)], _labels(90, 0), "categorical")
    plain = summarize(_given_table(task, external_split(task), [("m", task.truth, {})]),
                      primary=Primary("balanced_accuracy"), n_boot=0, n_permutations=9)
    assert CUTOFF_NOTE in _notes(plain)["m"]
    with_cutoff = summarize(
        _given_table(task, external_split(task),
                     [("m", task.truth, {"training_cutoff": "2024-01"})]),
        primary=Primary("balanced_accuracy"), n_boot=0, n_permutations=9)
    assert CUTOFF_NOTE not in _notes(with_cutoff)["m"]
    split_cutoff = external_split(task, training_cutoff="2024-01")
    on_split = summarize(_given_table(task, split_cutoff, [("m", task.truth, {})]),
                         primary=Primary("balanced_accuracy"), n_boot=0, n_permutations=9)
    assert CUTOFF_NOTE not in _notes(on_split)["m"]


def test_holdout_fixed_predictions_permutes_test_items():
    task = Task("y", [f"i{i}" for i in range(120)], _labels(120, 2), "categorical")
    split = holdout_split(task, [f"i{i}" for i in range(0, 120, 2)])
    prediction = task.truth.copy()
    prediction[::5] = "a"
    table = _given_table(task, split, [("m", prediction, {})])
    result = summarize(table, primary=Primary("balanced_accuracy"), n_boot=0, n_permutations=49)
    row = _primary_rows(result)["m"]
    design = split.design
    scored = split.scored_positions(0)
    plan = plan_permutations(design.y[scored], None, 49, rng_for(0, task.name, 1))
    codes = table.predictions[("y", "m")].per_seed[0].values
    want = null_summary(np.array([balanced_accuracy(plan.values[j], codes)
                                  for j in range(plan.n_permutations)]))
    assert row["null_kind"] == "fixed_predictions"
    assert row["null_mean"] == want["null_mean"]
    assert row["null_sd"] == want["null_sd"]
    assert row["null_quantile"] == want["null_quantile"]


def same_path(truth, prediction):
    """1.0 when the predicted path equals the true path."""
    return float(truth == prediction)


def test_object_task_has_no_null():
    task = _pose_task()
    split = external_split(task, training_cutoff="2024-01")
    measure = Measure("same_path", "item", frozenset({"object"}), True, same_path,
                      aggregate="mean")
    prediction = list(task.truth)
    prediction[0] = "other.pdb"
    given = GivenPredictions("m", dict(zip(task.item_ids, prediction, strict=True)))
    table = score(task, split, [given.produce(task, split)], [measure])
    result = summarize(table, primary=Primary("same_path"), n_boot=0, n_permutations=99)
    row = _primary_rows(result)["m"]
    assert row["value"] == 29 / 30
    assert row["null_kind"] == "fixed_predictions"
    assert row["null_note"] == OBJECT_NOTE


def test_item_primary_with_a_reader_has_a_refit_null():
    """An item measure as primary with a fitted reader: the refit null scores one item at a time."""
    from manylatents.benchmarking.inputs import Representation, Target
    from manylatents.benchmarking.producers import ReaderProducer
    from manylatents.benchmarking.suite import Suite, run_suite

    rng = np.random.default_rng(0)
    codes = np.arange(120) // 40
    data = rng.normal(size=(120, 5)) + 4.0 * codes[:, None]
    task = Target("label", [("a", "b", "c")[c] for c in codes], kind="categorical").as_task()
    suite = Suite(name="item_primary", tasks=(task,),
                  producers=(ReaderProducer(Representation("data", data, stage="pre"), "knn"),),
                  measures=("correct",), primary=Primary("correct"),
                  options={"n_boot": 200, "n_permutations": 99})
    row = _primary_rows(run_suite(suite))["data/knn"]
    assert row["null_kind"] != "fixed_predictions"
    assert row["n_permutations"] == 99
    assert row["value"] > 0.9
    assert 0.2 < row["null_mean"] < 0.5
    assert row["decision"] == "above_null"
