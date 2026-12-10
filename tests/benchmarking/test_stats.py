"""Red tests of G5b1 and G5b2 (the benchmarking plan, sections 12 and 13): Primary, the value
rows of a score table, and summarize with the refit null, the decision, the legacy comparisons
and the manifest.

The score tables of the golden fixtures come from ``conftest.fixture_table``. Their rows are
paired with the golden rows by ``cell_id`` and their comparisons by ``pair_id``, because the
order of the rows of ``summarize`` is not the order of ``run_benchmark`` (G6a reorders).
"""
import dataclasses
import json

import numpy as np
import pytest

from manylatents.benchmarking.inputs import Representation, Target, sha12
from manylatents.benchmarking.producers import GivenPredictions, ReaderProducer
from manylatents.benchmarking.scores import ScoreTable, score
from manylatents.benchmarking.splits import external_split, make_splits
from manylatents.benchmarking.stats import Primary, _value_rows, summarize
from manylatents.benchmarking.tasks import Task

from .conftest import (
    fixture_table,
    golden_record,
    make_blobs,
    run_benchmark_primary,
    skip_on_other_versions,
)

NULL_AND_DECISION_KEYS = ("null_mean", "null_sd", "null_quantile", "null_unit",
                          "n_permutations", "exact", "p_value", "min_attainable_p",
                          "null_note", "decision")
MANIFEST_TARGET_KEYS = {"name", "kind", "role", "source", "groups", "status", "note", "n_rows",
                        "n_missing", "removed_classes", "n_rows_rare", "n_groups", "n_classes",
                        "fold_scheme", "folds", "split_ids", "unreachable_classes",
                        "n_rows_unreachable", "null_unit", "exact", "n_permutations",
                        "null_note"}
DEFAULTS = {"n_boot": 1000, "n_permutations": 99, "alpha": 0.05, "margin": 0.05}


def _options(options):
    return {**DEFAULTS, **options}


def _by(items, key):
    out = {item[key]: item for item in items}
    assert len(out) == len(items), f"duplicate {key}"
    return out


def _assert_recorded_fields_equal(golden_items, live_items, key, skip):
    live = _by(live_items, key)
    assert len(live_items) == len(golden_items)
    for rec in golden_items:
        got = live[rec[key]]
        for field, value in rec.items():
            if field in skip:
                continue
            assert field in got, (rec[key], field)
            assert type(got[field]) is type(value) and got[field] == value, (
                rec[key], field, got[field], value)


# ---------------------------------------------------------------- G5b1: the value rows


@pytest.mark.parametrize("name", ["quick_start", "grouped_exact", "unavailable_paths/main"])
def test_value_rows_equal_the_current_rows(name):
    skip_on_other_versions()
    table, options = fixture_table(name)
    options = _options(options)
    pairs = _value_rows(table, primary=run_benchmark_primary(), n_boot=options["n_boot"],
                        alpha=options["alpha"], margin=options["margin"])
    rows = [row for row, _ in pairs]
    _assert_recorded_fields_equal(golden_record(name)["rows"], rows, "cell_id",
                                  skip={"benchmark_id", *NULL_AND_DECISION_KEYS})


def test_value_rows_leave_the_null_empty():
    table, options = fixture_table("grouped_exact")
    options = _options(options)
    pairs = _value_rows(table, primary=run_benchmark_primary(), n_boot=options["n_boot"],
                        alpha=options["alpha"], margin=options["margin"])
    assert pairs
    for row, stats in pairs:
        for field in (*NULL_AND_DECISION_KEYS, "null_kind"):
            assert row[field] is None, field
        assert stats is None or len(stats) == options["n_boot"]


def test_primary_by_reader_and_by_producers():
    table, options = fixture_table("grouped_exact")
    kwargs = {"n_boot": 0, "alpha": 0.05, "margin": 0.05}
    rows = [r for r, _ in _value_rows(
        table, primary=Primary("balanced_accuracy", producers=("embedding/linear",)), **kwargs)]
    marked = [r for r in rows if r["primary"]]
    assert marked and all(r["producer"] == "embedding/linear" for r in marked)
    assert all(r["measure"] == "balanced_accuracy" for r in marked)
    rows = [r for r, _ in _value_rows(table, primary=Primary("balanced_accuracy", reader="knn"),
                                      **kwargs)]
    marked = [r for r in rows if r["primary"]]
    assert {r["producer"] for r in marked} == {"data/knn", "embedding/knn"}
    rows = [r for r, _ in _value_rows(table, primary=Primary("balanced_accuracy"), **kwargs)]
    assert len([r for r in rows if r["primary"]]) == 6
    with pytest.raises(ValueError):
        Primary("balanced_accuracy", reader="knn", producers=("data/knn",))


def _labels_task(n=60, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.array(["a", "b", "c"], dtype=object)[rng.permutation(np.arange(n) % 3)]
    return Task("y", [f"i{i}" for i in range(n)], labels, "categorical")


def test_set_measure_with_a_missing_prediction_is_unavailable():
    task = _labels_task()
    split = external_split(task)
    given = GivenPredictions("m", {item: label for item, label
                                   in zip(task.item_ids, task.truth, strict=True)
                                   if item != "i3"})
    table = score(task, split, [given.produce(task, split)], ["balanced_accuracy"])
    rows = [r for r, _ in _value_rows(table, primary=Primary("balanced_accuracy"), n_boot=0,
                                      alpha=0.05, margin=0.05)]
    assert len(rows) == 1
    assert rows[0]["status"] == "unavailable"
    assert "no prediction for 1 items" in rows[0]["note"]


# ---------------------------------------------------------------- G5b2: summarize


def _summarize(table, options, **kwargs):
    options = _options(options)
    return summarize(table, primary=kwargs.pop("primary", run_benchmark_primary()),
                     n_boot=options["n_boot"], n_permutations=options["n_permutations"],
                     alpha=options["alpha"], margin=options["margin"],
                     comparisons=kwargs.pop("comparisons",
                                            ("post_minus_pre", "reader_minus_baseline")),
                     by_stratum=False, **kwargs)


@pytest.mark.parametrize("name", ["quick_start", "grouped_exact", "unavailable_paths/main"])
def test_summarize_equals_the_current_rows(name):
    skip_on_other_versions()
    table, options = fixture_table(name)
    result = _summarize(table, options)
    golden = golden_record(name)
    _assert_recorded_fields_equal(golden["rows"], result.rows, "cell_id",
                                  skip={"benchmark_id"})
    _assert_recorded_fields_equal(golden["comparisons"], result.comparisons, "pair_id",
                                  skip={"benchmark_id"})


def _continuous_given(role="signal"):
    rng = np.random.default_rng(0)
    truth = rng.normal(size=80)
    task = Task("v", [f"i{i}" for i in range(80)], truth, "continuous", role=role)
    split = external_split(task)
    given = GivenPredictions("m", {item: float(v + 0.3 * rng.normal())
                                   for item, v in zip(task.item_ids, truth, strict=True)})
    return score(task, split, [given.produce(task, split)], ["spearman", "absolute_error"])


def test_lower_is_better_primary_is_refused():
    for role in ("signal", "nuisance"):
        with pytest.raises(ValueError, match="lower-is-better"):
            summarize(_continuous_given(role), primary=Primary("absolute_error"), n_boot=0,
                      n_permutations=0)
    result = summarize(_continuous_given(), primary=Primary("spearman"), n_boot=0,
                       n_permutations=0)
    errors = [r for r in result.rows if r["measure"] == "absolute_error"]
    assert errors and all(r["decision"] == "reported" for r in errors)
    assert all(r["higher_is_better"] is False for r in errors)


def test_summarize_refuses_mixed_split_ids():
    table = _continuous_given()
    key = next(iter(table.predictions))
    table.predictions[key] = dataclasses.replace(table.predictions[key], split_id="other")
    with pytest.raises(ValueError, match="split_id"):
        summarize(table, primary=Primary("spearman"), n_boot=0, n_permutations=0)


def _comparable(rows):
    return [{k: v for k, v in row.items() if k != "seconds"} for row in rows]


@pytest.mark.parametrize("name", ["grouped_exact", "unavailable_paths/main"])
def test_read_table_gives_the_same_rows(name, tmp_path):
    table, options = fixture_table(name)
    direct = _summarize(table, options)
    table.write(tmp_path / "scores")
    read = _summarize(ScoreTable.read(tmp_path / "scores"), options)
    assert _comparable(read.rows) == _comparable(direct.rows)
    assert read.comparisons == direct.comparisons
    if name == "unavailable_paths/main":
        for result in (direct, read):
            failed = [r for r in result.rows if r["primary"] and r["producer"] == "data/knn"
                      and r["status"] == "unavailable"]
            assert failed and all(r["null_kind"] == "refit" for r in failed)


def test_null_kind_follows_meta(tmp_path):
    table, options = fixture_table("grouped_exact")
    options = {**options, "n_permutations": 0}
    primary = Primary("balanced_accuracy", reader="linear")
    direct = _summarize(table, options, primary=primary)
    table.write(tmp_path / "scores")
    read = _summarize(ScoreTable.read(tmp_path / "scores"), options, primary=primary)
    for result, kind in ((direct, "refit"), (read, "fixed_predictions")):
        marked = [r for r in result.rows if r["primary"]]
        assert marked and all(r["null_kind"] == kind for r in marked)


def _small_table(shift=0.0):
    X, y = make_blobs(n=90, n_classes=3, dim=4, seed=2)
    values = np.array(y, dtype=object)
    if shift:
        values[0] = "c1" if values[0] != "c1" else "c2"
    task = Target("y", values, kind="categorical").as_task()
    split = make_splits(task, folds=3)
    rep = Representation("data", X, stage="pre")
    preds = [ReaderProducer(rep, reader).produce(task, split) for reader in ("baseline", "knn")]
    return score(task, split, preds, ["balanced_accuracy"])


def test_summary_manifest():
    table = _small_table()
    result = summarize(table, primary=Primary("balanced_accuracy", reader="knn"), n_boot=20,
                       n_permutations=9)
    manifest = result.manifest
    assert set(manifest["schemas"]) == {"row", "comparison", "manifest", "score"}
    assert manifest["protocol_id"] == table.protocol_id
    assert {"benchmark_id", "module_version", "anonymized", "versions", "arguments", "tasks",
            "producers"} <= set(manifest)
    for entry in manifest["tasks"]:
        assert set(entry) == MANIFEST_TARGET_KEYS | {"split_kind", "training_cutoff"}
    assert all(row["benchmark_id"] == manifest["benchmark_id"] for row in result.rows)
    defining = ("module_version", "arguments", "tasks", "producers", "protocol_id")
    assert manifest["benchmark_id"] == sha12(json.dumps({key: manifest[key] for key in defining},
                                                        sort_keys=True))
    other_boot = summarize(table, primary=Primary("balanced_accuracy", reader="knn"),
                           n_boot=30, n_permutations=9)
    assert other_boot.manifest["benchmark_id"] != manifest["benchmark_id"]
    other_truth = summarize(_small_table(shift=1.0),
                            primary=Primary("balanced_accuracy", reader="knn"), n_boot=20,
                            n_permutations=9)
    assert other_truth.manifest["benchmark_id"] != manifest["benchmark_id"]
