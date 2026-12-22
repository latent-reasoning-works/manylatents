"""Measures within groups and strata, with shared bootstrap draws and permutations."""
import json
from time import perf_counter

import numpy as np
import pytest

from manylatents.benchmarking.inputs import rng_for
from manylatents.benchmarking.measures import (
    EXTENDED_MEASURES,
    MEASURES,
    Measure,
    _PER_GROUP_DEFINITIONS,
    get_measure,
    pearson,
    per_group,
    top_k_concordance_measure,
)
from manylatents.benchmarking.producers import GivenPredictions
from manylatents.benchmarking.resample import draw_bootstrap
from manylatents.benchmarking.scores import ScoreTable, score
from manylatents.benchmarking.splits import external_split, holdout_split
from manylatents.benchmarking.stats import Primary, summarize
from manylatents.benchmarking.tasks import Task
from manylatents.utils.exceptions import MeasurementUnavailable


def _weighted_pearson(truth, prediction, keys):
    """Compute the expected value directly from the rows of each key."""
    return sum(np.count_nonzero(keys == key) * pearson(
        truth[keys == key], prediction[keys == key]) for key in np.unique(keys)) / len(keys)


def _group_data(sizes=(20,) * 12):
    """Return seeded predictions with large offsets between groups."""
    rng = np.random.default_rng(18)
    groups = np.repeat([f"g{i}" for i in range(len(sizes))], sizes).astype(object)
    truth = rng.normal(size=len(groups))
    offsets = np.repeat(rng.normal(scale=30, size=len(sizes)), sizes)
    prediction = truth + rng.normal(scale=0.3, size=len(groups)) + offsets
    noise = rng.normal(size=len(groups)) + offsets
    return truth, prediction, noise, groups


def _table(task, prediction, measures, *, noise=None, split=None):
    """Score supplied predictions in the split's scored order."""
    split = external_split(task) if split is None else split
    values = {"informative": prediction}
    if noise is not None:
        values["noise"] = noise
    predictions = [GivenPredictions(
        name, dict(zip(task.item_ids, vector, strict=True)),
    ).produce(task, split) for name, vector in values.items()]
    return score(task, split, predictions, measures)


def _row(result, measure, *, producer="informative", stratum="all"):
    """Select exactly one summary row."""
    rows = [row for row in result.rows if row["measure"] == measure
            and row["producer"] == producer and row["stratum"] == stratum]
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize("level,fn,within,aggregate", [
    ("set", pearson, "rows", None),
    ("item", pearson, "groups", "mean"),
    ("set", None, "groups", None),
])
def test_measure_rejects_invalid_within(level, fn, within, aggregate):
    with pytest.raises(ValueError):
        Measure("invalid_within", level, frozenset({"continuous"}), True, fn,
                aggregate=aggregate, within=within)


def test_per_group_metadata_and_registration():
    measure = per_group("pearson")
    assert measure.name == "pearson_per_group"
    assert measure.within == "groups"
    assert measure.level == "set"
    assert measure.kinds == frozenset({"continuous"})
    assert measure.higher_is_better is True
    assert measure.chance(np.arange(10.0)) == 0.0
    assert per_group("pearson", by="strata").name == "pearson_per_stratum"
    assert per_group("pearson", by="strata").within == "strata"
    assert per_group("pearson") is measure
    assert per_group(get_measure("pearson")) is measure
    assert get_measure(measure.name) is measure
    assert EXTENDED_MEASURES[measure.name] is measure
    assert list(MEASURES) == ["balanced_accuracy", "macro_f1", "spearman", "r2"]


def test_per_group_rejects_conflicts_and_invalid_bases():
    per_group("pearson")
    for base, kwargs in [
        ("spearman", {"name": "pearson_per_group"}),
        ("pearson", {"name": "pearson_per_group", "by": "strata"}),
        ("pearson", {"name": "pearson"}),
        ("pearson", {"name": "spearman"}),
        ("pearson", {"name": "absolute_error"}),
        ("pearson", {"by": "rows"}),
        (per_group("pearson"), {}),
        ("absolute_error", {}),
        (Measure("no_function", "set", frozenset({"continuous"}), True, None), {}),
    ]:
        with pytest.raises(ValueError):
            per_group(base, **kwargs)


def test_per_group_preserves_direction_and_continuous_chance():
    for name in ("pearson", "spearman", "r2", "auroc", "average_precision"):
        base = get_measure(name)
        assert per_group(base).chance is base.chance
    assert per_group("balanced_accuracy").chance(np.array([0, 1, 1])) is None
    base = Measure("custom_loss", "set", frozenset({"continuous"}), False,
                   lambda truth, prediction: float(np.mean((truth - prediction) ** 2)))
    measure = per_group(base, name="custom_loss_within_groups")
    assert measure.higher_is_better is False
    assert measure.chance is None
    assert per_group(base, name=measure.name) is measure


@pytest.mark.parametrize("sizes", [(5, 10, 15, 20, 25, 30), (20,) * 6])
def test_per_group_value_is_weighted_by_row_count(sizes):
    truth, prediction, _, groups = _group_data(sizes)
    value = per_group("pearson").fn(truth, prediction, groups)
    assert value == pytest.approx(_weighted_pearson(truth, prediction, groups))
    if len(set(sizes)) == 1:
        assert value == pytest.approx(np.mean([
            pearson(truth[groups == key], prediction[groups == key])
            for key in np.unique(groups)
        ]))


@pytest.mark.parametrize("truth,prediction,keys", [
    ([1, 2], [1], ["a", "a"]),
    ([1, 2], [1, 2], ["a"]),
    ([[1, 2]], [1, 2], ["a", "a"]),
    ([1, 2], [[1, 2]], ["a", "a"]),
    ([1, 2], [1, 2], [["a", "a"]]),
])
def test_per_group_rejects_invalid_vectors(truth, prediction, keys):
    with pytest.raises(ValueError):
        per_group("pearson").fn(truth, prediction, keys)


def test_per_group_empty_vectors_are_unavailable():
    with pytest.raises(MeasurementUnavailable, match="no rows"):
        per_group("pearson").fn([], [], [])


@pytest.mark.parametrize("unavailable_count", [1, 2])
def test_per_group_reports_every_unavailable_group(unavailable_count):
    truth, prediction, _, groups = _group_data((20,) * 6)
    for key in np.unique(groups)[:unavailable_count]:
        prediction[groups == key] = 1.0
    with pytest.raises(MeasurementUnavailable, match=(
        f"pearson is unavailable in {unavailable_count} of 6 groups: .*constant"
    )):
        per_group("pearson").fn(truth, prediction, groups)


def test_group_summary_value_null_comparison_and_interval():
    truth, prediction, noise, groups = _group_data()
    task = Task("response", [f"i{i}" for i in range(len(truth))], truth,
                "continuous", groups=groups)
    measure = per_group("pearson")
    table = _table(task, prediction, [measure, "pearson"], noise=noise)
    result = summarize(table, primary=Primary(measure.name), n_boot=200,
                       n_permutations=99, baseline="noise")
    row = _row(result, measure.name)
    assert row["value"] == pytest.approx(_weighted_pearson(truth, prediction, groups))
    assert abs(row["value"] - _row(result, "pearson")["value"]) > 0.5
    assert row["null_unit"] == "within_groups"
    assert row["null_kind"] == "fixed_predictions"
    assert row["decision"] == "above_null"
    assert _row(result, measure.name, producer="noise")["decision"] == "not_above_null"
    comparison = [row for row in result.comparisons
                  if row["comparison"] == "model_minus_baseline"
                  and row["measure"] == measure.name]
    assert len(comparison) == 1
    assert comparison[0]["ci_low"] > 0
    group_codes = np.unique(groups, return_inverse=True)[1]
    boot = draw_bootstrap(len(truth), group_codes, 200, rng_for(0, "response", 0))
    values = []
    for draw in range(200):
        rows = boot.rows(draw)
        values.append(_weighted_pearson(truth[rows], prediction[rows], groups[rows]))
    low, high = np.percentile(values, [2.5, 97.5])
    assert row["ci_low"] == pytest.approx(low)
    assert row["ci_high"] == pytest.approx(high)


def test_crossed_strata_summary_and_shared_interval():
    rng = np.random.default_rng(20)
    groups = np.repeat([f"cell{i}" for i in range(40)], 5).astype(object)
    strata = np.tile([f"feature{i}" for i in range(5)], 40).astype(object)
    truth = (np.repeat(rng.normal(size=40), 5)
             + np.tile(rng.normal(size=5), 40) + rng.normal(scale=0.2, size=200))
    prediction = truth + rng.normal(scale=0.3, size=200)
    task = Task("crossed", [f"i{i}" for i in range(200)], truth, "continuous",
                groups=groups, strata=strata)
    measure = per_group("pearson", by="strata")
    table = _table(task, prediction, [measure, "pearson"])
    result = summarize(table, primary=Primary(measure.name), n_boot=200,
                       n_permutations=99, by_stratum=True)
    row = _row(result, measure.name)
    assert row["value"] == pytest.approx(_weighted_pearson(truth, prediction, strata))
    assert row["null_unit"] == "groups_within_strata"
    group_codes = np.unique(groups, return_inverse=True)[1]
    boot = draw_bootstrap(200, group_codes, 200, rng_for(0, "crossed", 0))
    for label in ("all", *np.unique(strata)):
        selected = np.arange(200) if label == "all" else np.flatnonzero(strata == label)
        observed = _row(result, measure.name, stratum=label)
        expected = _weighted_pearson(truth[selected], prediction[selected], strata[selected])
        assert observed["value"] == pytest.approx(expected)
        if label != "all":
            assert observed["value"] == pytest.approx(
                _row(result, "pearson", stratum=label)["value"])
        values = []
        for draw in range(200):
            rows = boot.rows(draw)
            rows = rows[np.isin(rows, selected)]
            values.append(_weighted_pearson(truth[rows], prediction[rows], strata[rows]))
        low, high = np.percentile(values, [2.5, 97.5])
        assert observed["ci_low"] == pytest.approx(low)
        assert observed["ci_high"] == pytest.approx(high)


@pytest.mark.parametrize("by", ["groups", "strata"])
def test_missing_keys_make_summary_unavailable(by):
    truth, prediction, _, _ = _group_data()
    task = Task("missing_keys", [f"i{i}" for i in range(len(truth))], truth, "continuous")
    measure = per_group("pearson", by=by)
    split = external_split(task, training_cutoff="synthetic data, no training")
    result = summarize(_table(task, prediction, [measure], split=split),
                       primary=Primary(measure.name), n_boot=200, n_permutations=99)
    row = _row(result, measure.name)
    assert row["status"] == "unavailable"
    assert row["note"] == f"measure {measure.name} needs task {by}"


def test_holdout_uses_scored_items_and_keys():
    truth, prediction, _, groups = _group_data()
    task = Task("holdout", [f"i{i}" for i in range(len(truth))], truth,
                "continuous", groups=groups)
    selected = np.flatnonzero(np.isin(groups, ["g2", "g5", "g8", "g11"]))
    split = holdout_split(task, [task.item_ids[i] for i in selected[::-1]])
    measure = per_group("pearson")
    result = summarize(_table(task, prediction, [measure], split=split),
                       primary=Primary(measure.name), n_boot=200, n_permutations=99)
    row = _row(result, measure.name)
    assert row["status"] == "ok"
    assert row["value"] == pytest.approx(
        _weighted_pearson(truth[selected], prediction[selected], groups[selected]))
    assert row["null_unit"] == "within_groups"
    assert row["null_kind"] == "fixed_predictions"


def test_group_measure_file_round_trip(tmp_path, monkeypatch):
    truth, prediction, _, groups = _group_data()
    task = Task("files", [f"i{i}" for i in range(len(truth))], truth,
                "continuous", groups=groups)
    measure = per_group("pearson")
    table = _table(task, prediction, [measure, "pearson"])
    directory = tmp_path / "scores"
    table.write(directory)
    restored = ScoreTable.read(directory)
    assert restored.measures[measure.name] is measure
    assert restored.protocol_id == table.protocol_id
    original = summarize(table, primary=Primary(measure.name), n_boot=200, n_permutations=99)
    result = summarize(restored, primary=Primary(measure.name), n_boot=200, n_permutations=99)
    for field in ("value", "ci_low", "ci_high", "p_value", "decision", "null_unit"):
        assert _row(result, measure.name)[field] == _row(original, measure.name)[field]
    payload = json.loads((directory / "tasks.json").read_text())
    entries = {entry["name"]: entry for entry in payload["measures"]}
    assert entries[measure.name]["within"] == "groups"
    assert set(entries["pearson"]) == {
        "name", "level", "kinds", "higher_is_better", "aggregate", "missing_value", "fn_is_none",
    }
    monkeypatch.delitem(EXTENDED_MEASURES, measure.name)
    restored = ScoreTable.read(directory)
    assert restored.measures[measure.name].within == "groups"


@pytest.mark.parametrize("base,by,name", [
    ("spearman", "groups", "spearman_per_group"),
    ("r2", "strata", "r2_per_stratum"),
])
def test_per_group_default_names_resolve_on_demand(monkeypatch, base, by, name):
    monkeypatch.delitem(EXTENDED_MEASURES, name, raising=False)
    monkeypatch.delitem(_PER_GROUP_DEFINITIONS, name, raising=False)
    measure = get_measure(name)
    assert measure is per_group(base, by=by)
    assert measure.within == by


@pytest.mark.parametrize("name", [
    "nonsense_per_group", "absolute_error_per_group", "pearson_per_group_per_stratum",
])
def test_invalid_per_group_factory_names_remain_unknown(name):
    with pytest.raises(KeyError, match="unknown measure"):
        get_measure(name)


def test_per_stratum_table_resolves_factory_name_after_registry_removal(tmp_path, monkeypatch):
    truth, prediction, _, strata = _group_data()
    task = Task("stored_strata", [f"i{i}" for i in range(len(truth))], truth,
                "continuous", strata=strata)
    measure = per_group("pearson", by="strata")
    table = _table(task, prediction, [measure])
    table.write(tmp_path / "scores")
    monkeypatch.delitem(EXTENDED_MEASURES, measure.name)
    monkeypatch.delitem(_PER_GROUP_DEFINITIONS, measure.name)
    restored = ScoreTable.read(tmp_path / "scores")
    assert restored.measures[measure.name] is per_group("pearson", by="strata")
    result = summarize(restored, primary=Primary(measure.name), n_boot=0, n_permutations=0)
    assert _row(result, measure.name)["value"] == pytest.approx(
        _weighted_pearson(truth, prediction, strata), rel=0, abs=1e-12,
    )


def test_registered_factory_name_wins(monkeypatch):
    name = "spearman_per_group"
    custom = Measure(name, "set", frozenset({"continuous"}), True, pearson)
    monkeypatch.setitem(EXTENDED_MEASURES, name, custom)
    assert get_measure(name) is custom


def test_per_group_large_input_groups_once():
    rng = np.random.default_rng(44)
    n_keys, group_size = 2000, 100
    truth = rng.normal(size=(n_keys, group_size))
    prediction = truth + rng.normal(size=truth.shape)
    centered_truth = truth - truth.mean(axis=1, keepdims=True)
    centered_prediction = prediction - prediction.mean(axis=1, keepdims=True)
    expected = np.mean(
        np.sum(centered_truth * centered_prediction, axis=1)
        / np.sqrt(np.sum(centered_truth ** 2, axis=1)
                  * np.sum(centered_prediction ** 2, axis=1))
    )
    order = rng.permutation(truth.size)
    keys = np.repeat([f"group_{i}" for i in range(n_keys)], group_size).astype(object)[order]
    truth, prediction = truth.ravel()[order], prediction.ravel()[order]
    measure = per_group("pearson")
    start = perf_counter()
    value = measure.fn(truth, prediction, keys)
    elapsed = perf_counter() - start
    assert value == pytest.approx(expected, rel=0, abs=1e-12)
    assert elapsed < 2.0, f"grouping took {elapsed:.3f} seconds"


def test_per_group_preserves_mixed_keys_and_row_order():
    keys = np.array(["z", 2, "z", 2.0, "a", "a", "z"], dtype=object)
    truth = np.ones(7)
    prediction = np.array([3, 1, 2, 2, 2, 1, 1], dtype=float)
    base = top_k_concordance_measure(3)
    expected = sum(np.count_nonzero(keys == key) * base.fn(
        truth[keys == key], prediction[keys == key],
    ) for key in dict.fromkeys(keys)) / len(keys)
    assert per_group(base).fn(truth, prediction, keys) == pytest.approx(
        expected, rel=0, abs=1e-12,
    )


def test_per_group_preserves_first_unavailable_reason():
    truth = np.array([1.0, np.nan, 1.0, 2.0, 2.0, 4.0])
    prediction = np.arange(6.0)
    keys = np.array(["z", 2, "z", 2, "a", "a"], dtype=object)
    with pytest.raises(MeasurementUnavailable) as error:
        per_group("pearson").fn(truth, prediction, keys)
    assert str(error.value) == (
        "pearson is unavailable in 2 of 3 groups: "
        "pearson is undefined when the truth or the prediction is constant"
    )


def _small_group_task(name, sizes, *, strata=None):
    """Return a continuous task with distinct truths and one group per size."""
    groups = np.repeat([f"g{i}" for i in range(len(sizes))], sizes).astype(object)
    rng = np.random.default_rng(31)
    truth = rng.permutation(len(groups)).astype(float)
    task = Task(name, [f"i{i}" for i in range(len(groups))], truth, "continuous",
                groups=groups, strata=strata)
    return task, truth, groups


def test_bootstrap_keeps_repeated_groups_separate():
    task, truth, _ = _small_group_task("repeated_groups", (3,) * 12)
    measure = per_group(top_k_concordance_measure(1))
    result = summarize(_table(task, truth, [measure]), primary=Primary(measure.name),
                       n_boot=200, n_permutations=0)
    row = _row(result, measure.name)
    assert row["value"] == pytest.approx(1.0)
    assert row["ci_low"] == pytest.approx(1.0)
    assert row["ci_high"] == pytest.approx(1.0)


def test_stratum_bootstrap_keeps_repeated_groups_separate():
    sizes = (4,) * 12
    strata = np.tile(["s0", "s0", "s1", "s1"], len(sizes)).astype(object)
    task, truth, _ = _small_group_task("repeated_groups_strata", sizes, strata=strata)
    measure = per_group(top_k_concordance_measure(1))
    result = summarize(_table(task, truth, [measure]), primary=Primary(measure.name),
                       n_boot=200, n_permutations=0, by_stratum=True)
    for label in ("all", "s0", "s1"):
        row = _row(result, measure.name, stratum=label)
        assert row["value"] == pytest.approx(1.0)
        assert row["ci_low"] == pytest.approx(1.0)
        assert row["ci_high"] == pytest.approx(1.0)


def test_single_item_stratum_does_not_abort_the_summary():
    rng = np.random.default_rng(32)
    strata = np.array(["large"] * 20 + ["single"], dtype=object)
    truth = rng.normal(size=21)
    task = Task("single_item_stratum", [f"i{i}" for i in range(21)], truth, "continuous",
                strata=strata)
    measure = top_k_concordance_measure(3)
    result = summarize(_table(task, truth, [measure]), primary=Primary(measure.name),
                       n_boot=0, n_permutations=0, by_stratum=True)
    assert _row(result, measure.name)["chance"] == pytest.approx(7 / 63)
    assert _row(result, measure.name, stratum="large")["chance"] == pytest.approx(7 / 60)
    row = _row(result, measure.name, stratum="single")
    assert row["status"] == "unavailable"
    assert row["chance"] is None


@pytest.mark.parametrize("sizes,expected", [
    ((3,) * 12, 1 / 3),
    ((2, 4) * 6, (2 * (3 / 6) + 4 * (3 / 12)) / 6),
])
def test_per_group_chance_is_computed_within_groups(sizes, expected):
    task, truth, _ = _small_group_task("grouped_chance", sizes)
    measure = per_group(top_k_concordance_measure(1))
    constant = np.zeros(len(truth))
    result = summarize(_table(task, constant, [measure]), primary=Primary(measure.name),
                       n_boot=0, n_permutations=0)
    row = _row(result, measure.name)
    assert row["value"] == pytest.approx(expected)
    assert row["chance"] == pytest.approx(expected)


def test_per_group_chance_is_unavailable_with_a_single_item_group():
    task, truth, _ = _small_group_task("grouped_chance_single", (3,) * 11 + (1,))
    measure = per_group(top_k_concordance_measure(1))
    result = summarize(_table(task, truth, [measure]), primary=Primary(measure.name),
                       n_boot=0, n_permutations=0)
    row = _row(result, measure.name)
    assert row["status"] == "unavailable"
    assert row["chance"] is None


def test_summary_builds_the_item_lookup_a_bounded_number_of_times(monkeypatch):
    def count_lookups(n_items):
        sizes = (n_items // 12,) * 12
        strata = np.tile(["s0", "s1"], n_items // 2).astype(object)
        task, truth, _ = _small_group_task(f"lookup_{n_items}", sizes, strata=strata)
        table = _table(task, truth, [per_group("pearson"), per_group("pearson", by="strata")])
        calls = []
        original = Task.index.fget
        monkeypatch.setattr(Task, "index", property(
            lambda self: calls.append(1) or original(self)))
        summarize(table, primary=Primary("pearson_per_group"), n_boot=0,
                  n_permutations=19, by_stratum=True)
        monkeypatch.undo()
        return len(calls)

    assert count_lookups(240) == count_lookups(120)
