"""Scores scaled between named producers, using paired bootstrap draws."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from manylatents.benchmarking.measures import per_group
from manylatents.benchmarking.producers import GivenPredictions
from manylatents.benchmarking.resample import percentile_interval
from manylatents.benchmarking.scaled import SCALED_FIELDS, scaled_scores
from manylatents.benchmarking.scores import ExternalMeasure, ExternalScores, ScoreTable, score
from manylatents.benchmarking.splits import external_split
from manylatents.benchmarking.stats import Primary, _value_rows, summarize
from manylatents.benchmarking.tasks import Task


def _given_table(task, models, measures):
    """Score predictions aligned to a task's item identifiers."""
    split = external_split(task)
    predictions = [GivenPredictions(name, dict(zip(task.item_ids, values, strict=True)))
                   .produce(task, split) for name, values in models.items()]
    return score(task, split, predictions, measures)


def _continuous_table(name="response", seed=12, measures=("spearman",), **task_options):
    """Build a seeded continuous task with four levels of prediction noise."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=200)
    models = {
        "control": rng.normal(size=200),
        "replicate": truth + rng.normal(scale=0.08, size=200),
        "model": truth + rng.normal(scale=0.5, size=200),
        "weak": truth + rng.normal(scale=2.0, size=200),
    }
    task = Task(name, [f"i{i}" for i in range(200)], truth, "continuous", **task_options)
    return _given_table(task, models, measures)


@pytest.fixture(scope="module")
def continuous_table():
    return _continuous_table()


def _scaled(table, measure="spearman", **options):
    """Scale using the usual reference producers and 200 resamples."""
    kwargs = {"measure": measure, "baseline": "control", "ceiling": "replicate",
              "n_boot": 200, **options}
    return scaled_scores(table, **kwargs)


def _pairs(table, measure="spearman", **options):
    """Get the shared value rows and bootstrap vectors for a hand calculation."""
    return _value_rows(table, primary=Primary(measure), n_boot=200, alpha=0.05,
                       margin=0.05, **options)


def _external_table(models, name="populations"):
    """Read distances for six held-out populations."""
    task = Task(name, [f"i{i}" for i in range(6)], [f"population{i}" for i in range(6)],
                "object")
    frame = pd.DataFrame([
        {"task": name, "item_id": item, "model": producer,
         "measure": "wasserstein_distance", "value": float(value), "status": "ok"}
        for producer, values in models.items()
        for item, value in zip(task.item_ids, values, strict=True)
    ])
    return ExternalScores.read(
        frame, task=task, split=external_split(task),
        measures=[ExternalMeasure("wasserstein_distance", higher_is_better=False)],
    )


def test_higher_is_better_values_fields_and_intervals(continuous_table):
    rows = _scaled(continuous_table)
    assert len(rows) == 4
    expected_fields = (
        "task", "producer", "measure", "stratum", "baseline", "ceiling", "value",
        "baseline_value", "ceiling_value", "scaled", "ci_low", "ci_high", "se", "n_boot",
        "status", "note",
    )
    assert SCALED_FIELDS == expected_fields
    for row in rows:
        assert tuple(row) == expected_fields
        assert all(type(value) in (str, float, int, bool, type(None)) for value in row.values())
        assert row["status"] == "ok"
        assert row["task"] == "response"
        assert row["measure"] == "spearman"
        assert row["stratum"] == "all"
        assert row["baseline"] == "control" and row["ceiling"] == "replicate"
        assert row["n_boot"] == 200
        assert row["ci_low"] <= row["scaled"] <= row["ci_high"]
    by_producer = {row["producer"]: row for row in rows}
    for producer, expected in (("control", 0.0), ("replicate", 1.0)):
        row = by_producer[producer]
        assert row["scaled"] == row["ci_low"] == row["ci_high"] == expected
        assert row["se"] == 0.0
    summary = summarize(continuous_table, primary=Primary("spearman"), n_boot=200,
                        n_permutations=0)
    values = {row["producer"]: row["value"] for row in summary.rows}
    model = by_producer["model"]
    assert model["scaled"] == ((values["model"] - values["control"])
                               / (values["replicate"] - values["control"]))
    assert model["value"] == values["model"]
    assert model["baseline_value"] == values["control"]
    assert model["ceiling_value"] == values["replicate"]
    assert 0 < by_producer["weak"]["scaled"] < model["scaled"] < 1
    assert model["ci_low"] > 0


def test_interval_matches_paired_hand_calculation(continuous_table):
    vectors = {row["producer"]: stats for row, stats in _pairs(continuous_table)}
    ratios = ((vectors["model"] - vectors["control"])
              / (vectors["replicate"] - vectors["control"]))
    row = next(row for row in _scaled(continuous_table) if row["producer"] == "model")
    assert (row["ci_low"], row["ci_high"], row["se"]) == pytest.approx(
        percentile_interval(ratios)
    )


def test_lower_is_better_external_measure():
    rng = np.random.default_rng(4)
    distances = {"control": rng.uniform(8, 10, 6), "replicate": rng.uniform(0.1, 0.5, 6),
                 "model": rng.uniform(2, 4, 6)}
    table = _external_table(distances)
    rows = {row["producer"]: row for row in _scaled(table, "wasserstein_distance")}
    means = {name: float(np.mean(values)) for name, values in distances.items()}
    assert rows["model"]["scaled"] == pytest.approx(
        (means["model"] - means["control"]) / (means["replicate"] - means["control"])
    )
    assert 0 < rows["model"]["scaled"] < 1
    assert rows["control"]["scaled"] == 0.0
    assert rows["replicate"]["scaled"] == 1.0
    vectors = {row["producer"]: stats for row, stats in _pairs(table, "wasserstein_distance")}
    ratios = ((vectors["model"] - vectors["control"])
              / (vectors["replicate"] - vectors["control"]))
    assert tuple(rows["model"][key] for key in ("ci_low", "ci_high", "se")) == pytest.approx(
        percentile_interval(ratios)
    )


@pytest.mark.parametrize("measure", ["squared_error", per_group("pearson")])
def test_item_function_and_measure_within_groups(measure):
    table = _continuous_table(measures=[measure], groups=np.repeat(np.arange(20), 10))
    name = measure if isinstance(measure, str) else measure.name
    values = {row["producer"]: row["value"] for row, _ in _pairs(table, name)}
    rows = {row["producer"]: row for row in _scaled(table, name)}
    assert rows["model"]["scaled"] == pytest.approx(
        (values["model"] - values["control"]) / (values["replicate"] - values["control"])
    )
    assert 0 < rows["model"]["scaled"] < 1
    assert rows["control"]["scaled"] == 0.0
    assert rows["replicate"]["scaled"] == 1.0


@pytest.mark.parametrize("ceiling", ["control", "equal"])
def test_ceiling_must_be_strictly_better(continuous_table, ceiling):
    if ceiling == "equal":
        table = _external_table({"control": np.ones(6), "replicate": np.ones(6)})
        rows = _scaled(table, "wasserstein_distance")
    else:
        rows = _scaled(continuous_table, baseline="replicate", ceiling="control")
    for row in rows:
        assert row["status"] == "unavailable"
        assert row["note"] == "the ceiling is not better than the baseline"
        assert all(row[key] is None for key in ("scaled", "ci_low", "ci_high", "se"))


def test_unstable_denominator_keeps_value_and_reports_count():
    table = _external_table({"control": np.full(6, 5.0),
                             "replicate": np.array([4, 6, 4, 6, 4, 5.9]),
                             "model": np.full(6, 4.99)})
    pairs = _pairs(table, "wasserstein_distance")
    vectors = {row["producer"]: stats for row, stats in pairs}
    count = int(np.count_nonzero(vectors["replicate"] - vectors["control"] >= 0))
    assert 0 < count < 200
    for row in _scaled(table, "wasserstein_distance"):
        assert row["status"] == "ok" and row["scaled"] is not None
        assert all(row[key] is None for key in ("ci_low", "ci_high", "se"))
        assert row["note"] == (
            "interval unavailable: the denominator changes sign or is zero "
            f"in {count} of 200 resamples"
        )


def test_interval_off(continuous_table):
    for row in _scaled(continuous_table, n_boot=0):
        assert row["status"] == "ok" and row["scaled"] is not None
        assert row["n_boot"] == 0
        assert all(row[key] is None for key in ("ci_low", "ci_high", "se"))
        assert row["note"] == "interval_off"


@pytest.mark.parametrize("options", [
    {"measure": "absent"}, {"baseline": "absent"}, {"ceiling": "absent"},
    {"baseline": "replicate"}, {"n_boot": 5},
])
def test_invalid_arguments(continuous_table, options):
    with pytest.raises(ValueError):
        _scaled(continuous_table, **options)


def test_strata_use_their_own_references():
    table = _continuous_table(strata=np.repeat(["first", "second"], 100))
    rows = _scaled(table, by_stratum=True)
    assert len(rows) == 12
    assert {row["stratum"] for row in rows} == {"all", "first", "second"}
    values = {(row["stratum"], row["producer"]): row["value"]
              for row, _ in _pairs(table, by_stratum=True)}
    for row in rows:
        stratum = row["stratum"]
        assert row["status"] == "ok"
        assert row["scaled"] == pytest.approx(
            (values[stratum, row["producer"]] - values[stratum, "control"])
            / (values[stratum, "replicate"] - values[stratum, "control"])
        )


def test_concatenated_tasks_use_their_own_references(continuous_table):
    second = _continuous_table(name="second_response", seed=23)
    rows = _scaled(ScoreTable.concat(continuous_table, second))
    assert len(rows) == 8
    assert {row["task"] for row in rows} == {"response", "second_response"}
    for table in (continuous_table, second):
        assert [row for row in rows if row["task"] in table.tasks] == _scaled(table)


@pytest.mark.parametrize("role", ["baseline", "ceiling"])
def test_missing_reference_in_one_task(continuous_table, role):
    rng = np.random.default_rng(2)
    truth = rng.normal(size=20)
    task = Task("incomplete", [f"i{i}" for i in range(20)], truth, "continuous")
    producer = "replicate" if role == "baseline" else "control"
    partial = _given_table(task, {producer: truth}, ["spearman"])
    rows = _scaled(continuous_table.concat(partial))
    row = next(row for row in rows if row["task"] == "incomplete")
    assert row["status"] == "unavailable" and row["scaled"] is None
    assert row[f"{role}_value"] is None
    assert row["note"] == f"no row for the {role}"


@pytest.mark.parametrize("role,producer", [
    ("baseline", "control"), ("ceiling", "replicate"), ("producer", "model"),
])
def test_unavailable_value_names_the_role(role, producer):
    rng = np.random.default_rng(3)
    truth = rng.normal(size=30)
    models = {"control": rng.normal(size=30), "replicate": truth,
              "model": truth + rng.normal(scale=0.4, size=30)}
    models[producer] = np.ones(30)
    task = Task("unavailable", [f"i{i}" for i in range(30)], truth, "continuous")
    table = _given_table(task, models, ["spearman"])
    source = next(row for row, _ in _pairs(table) if row["producer"] == producer)
    row = next(row for row in _scaled(table) if row["producer"] == "model")
    assert row["status"] == "unavailable" and row["scaled"] is None
    assert row["note"] == f"{role} is unavailable: {source['note']}"


def test_missing_bootstrap_vector_keeps_value():
    task = Task("small", ["a", "b", "c"], [0.0, 1.0, 2.0], "continuous")
    table = _given_table(task, {"control": [2.0, 0.0, 1.0], "replicate": [0.0, 1.0, 2.0],
                                "model": [0.0, 2.0, 1.0]}, ["spearman"])
    assert all(stats is None for _, stats in _pairs(table))
    for row in _scaled(table):
        assert row["status"] == "ok" and row["scaled"] is not None
        assert all(row[key] is None for key in ("ci_low", "ci_high", "se"))


def test_import_does_not_load_torch():
    code = ("import sys\nimport manylatents.benchmarking.scaled\n"
            "print('LOADED=' + ','.join(m for m in ('torch',) if m in sys.modules))\n")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parents[2], timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "LOADED=" in proc.stdout.splitlines()
