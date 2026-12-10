"""Red tests of G4c (the benchmarking plan, section 10): external scores, success rules and the
reference table source."""
import numpy as np
import pandas as pd
import pytest

from manylatents.benchmarking.producers import GivenPredictions
from manylatents.benchmarking.scores import ExternalMeasure, ExternalScores, SuccessRule
from manylatents.benchmarking.sources import LoadedBenchmark, TableSource
from manylatents.benchmarking.splits import external_split
from manylatents.benchmarking.tasks import Task


def _measures():
    """The external measures rmsd (lower is better) and lddt_pli (higher is better)."""
    return [ExternalMeasure("rmsd", higher_is_better=False),
            ExternalMeasure("lddt_pli", higher_is_better=True)]


def _pose_task(n=30):
    return Task("pose", [f"i{i}" for i in range(n)], [f"truth/{i}.pdb" for i in range(n)],
                "object")


def _scores(n=30, skip=(), model="m"):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        if f"i{i}" in skip:
            continue
        rows.append({"task": "pose", "item_id": f"i{i}", "model": model, "measure": "rmsd",
                     "value": float(rng.uniform(0, 4)), "status": "ok"})
        rows.append({"task": "pose", "item_id": f"i{i}", "model": model,
                     "measure": "lddt_pli", "value": float(rng.uniform(0, 1)), "status": "ok"})
    rows.append({"task": "other", "item_id": "zzz", "model": model, "measure": "rmsd",
                 "value": 1.0, "status": "ok"})
    return pd.DataFrame(rows)


def test_external_scores_missing_item_is_a_status():
    task = _pose_task()
    table = ExternalScores.read(_scores(skip=("i4",)), task=task, split=external_split(task),
                                measures=_measures())
    rows = table.rows
    assert len(rows) == 60
    missing = rows[rows["item_id"] == "i4"]
    assert len(missing) == 2
    assert set(missing["status"]) == {"missing"}
    assert all(v is None or np.isnan(v) for v in missing["value"])
    assert set(missing["note"]) == {"no value in the external table"}
    assert table.measures["rmsd"].fn is None
    assert table.measures["rmsd"].higher_is_better is False


def test_external_scores_refuse_bad_rows():
    task = _pose_task()
    split = external_split(task)
    good = _scores()
    bad_frames = []
    unknown_item = good.copy()
    unknown_item.loc[0, "item_id"] = "nope"
    bad_frames.append(unknown_item)
    unknown_measure = good.copy()
    unknown_measure.loc[0, "measure"] = "tm_score"
    bad_frames.append(unknown_measure)
    bad_frames.append(pd.concat([good, good.iloc[[0]]], ignore_index=True))
    empty_ok = good.copy()
    empty_ok.loc[0, "value"] = np.nan
    bad_frames.append(empty_ok)
    for frame in bad_frames:
        with pytest.raises(ValueError):
            ExternalScores.read(frame, task=task, split=split, measures=_measures())
    failed = good.copy()
    failed.loc[0, "value"] = np.nan
    failed.loc[0, "status"] = "failed"
    rows = ExternalScores.read(failed, task=task, split=split, measures=_measures()).rows
    row = rows[(rows["item_id"] == "i0") & (rows["measure"] == "rmsd")].iloc[0]
    assert row["status"] == "failed" and row["note"]


def test_external_scores_placeholders_have_meta():
    task = _pose_task()
    frame = pd.concat([_scores(model="a"), _scores(model="b")], ignore_index=True)
    table = ExternalScores.read(frame, task=task, split=external_split(task),
                                measures=_measures())
    assert set(table.predictions) == {("pose", "a"), ("pose", "b")}
    for (_, model), pred in table.predictions.items():
        assert pred.model == model and pred.split_id == external_split(task).split_id
        assert pred.meta["stage"] is None and pred.meta["refit"] is False
        assert pred.meta["reader"] is None
        assert pred.meta["row_fields"] == GivenPredictions(model, {}).row_fields(task)


def test_success_rule():
    task = _pose_task(n=4)
    frame = pd.DataFrame([
        ("pose", "i0", "m", "rmsd", 1.0, "ok"), ("pose", "i0", "m", "lddt_pli", 0.9, "ok"),
        ("pose", "i1", "m", "rmsd", 3.0, "ok"), ("pose", "i1", "m", "lddt_pli", 0.9, "ok"),
        ("pose", "i2", "m", "rmsd", 1.0, "ok"), ("pose", "i2", "m", "lddt_pli", 0.5, "ok"),
        ("pose", "i3", "m", "rmsd", 1.0, "ok"),
    ], columns=["task", "item_id", "model", "measure", "value", "status"])
    table = ExternalScores.read(frame, task=task, split=external_split(task),
                                measures=_measures())
    rule = SuccessRule("success", (("rmsd", "<", 2.0), ("lddt_pli", ">", 0.8)))
    out = table.with_success(rule)
    rows = out.rows[out.rows["measure"] == "success"].set_index("item_id")
    assert rows.loc["i0", "value"] == 1.0 and rows.loc["i0", "status"] == "ok"
    assert rows.loc["i1", "value"] == 0.0 and rows.loc["i2", "value"] == 0.0
    assert rows.loc["i3", "status"] == "missing"
    measure = out.measures["success"]
    assert measure.level == "item" and measure.fn is None
    assert measure.higher_is_better is True and measure.missing_value == 0.0
    assert "success" not in table.measures


def _write_table(path, *, conflict=False):
    rows = []
    for i in range(12):
        item = f"i{i}"
        truth = f"truth/{i}.pdb"
        group, stratum = f"g{i % 4}", ("easy" if i < 6 else "hard")
        rows.append(("pose", item, truth, "", "", group, stratum))
        for model in ("m1", "m2"):
            rows.append(("pose", item, truth, model, f"{model}/{i}.pdb", group, stratum))
    if conflict:
        rows.append(("pose", "i0", "truth/other.pdb", "m3", "m3/0.pdb", "g0", "easy"))
    pd.DataFrame(rows, columns=["task", "item_id", "truth", "model", "prediction", "group",
                                "stratum"]).to_csv(path, index=False)


def test_table_source_loads_a_synthetic_benchmark(tmp_path):
    _write_table(tmp_path / "table.csv")
    scores = _scores(n=12, skip=("i5",), model="m1")
    scores.to_csv(tmp_path / "scores.csv", index=False)
    source = TableSource({"pose": "object"}, scores_path=tmp_path / "scores.csv",
                         external_measures=tuple(_measures()))
    assert source.name == "table"
    loaded = source.load(tmp_path / "table.csv")
    assert isinstance(loaded, LoadedBenchmark)
    assert len(loaded.tasks) == 1
    task = loaded.tasks[0]
    assert task.kind == "object" and task.item_ids == tuple(sorted(f"i{i}" for i in range(12)))
    assert task.truth[task.index["i3"]] == "truth/3.pdb"
    assert task.groups is not None and task.strata is not None
    assert [p.name for p in loaded.producers] == ["m1", "m2"]
    assert all(isinstance(p, GivenPredictions) for p in loaded.producers)
    assert loaded.splits["pose"].kind == "external"
    rows = loaded.external.rows
    assert set(rows[rows["item_id"] == "i5"]["status"]) == {"missing"}


def test_table_source_refuses_inconsistent_truth(tmp_path):
    _write_table(tmp_path / "table.csv", conflict=True)
    with pytest.raises(ValueError):
        TableSource({"pose": "object"}).load(tmp_path / "table.csv")


def test_table_source_needs_kinds(tmp_path):
    _write_table(tmp_path / "table.csv")
    with pytest.raises(ValueError):
        TableSource({}).load(tmp_path / "table.csv")


def test_table_source_gives_one_producer_per_model_across_tasks(tmp_path):
    """One model in two tasks with shared item ids: one producer, and each task gets its own values."""
    from manylatents.benchmarking.stats import Primary
    from manylatents.benchmarking.suite import Suite, run_suite

    rows = []
    for i in range(30):
        truth = "A" if i % 2 else "B"
        rows.append(("right", f"i{i:02d}", truth, "m1", truth, "", ""))
        rows.append(("wrong", f"i{i:02d}", truth, "m1", "B" if truth == "A" else "A", "", ""))
        rows.append(("right", f"i{i:02d}", truth, "m2", "A", "", ""))
    pd.DataFrame(rows, columns=["task", "item_id", "truth", "model", "prediction", "group",
                                "stratum"]).to_csv(tmp_path / "table.csv", index=False)
    loaded = TableSource({"right": "categorical", "wrong": "categorical"}).load(
        tmp_path / "table.csv")
    assert [p.name for p in loaded.producers] == ["m1", "m2"]
    suite = Suite(name="two_tasks", tasks=loaded.tasks, producers=loaded.producers,
                  measures=("balanced_accuracy",), primary=Primary("balanced_accuracy"),
                  splits={"kind": "external"}, options={"n_boot": 0, "n_permutations": 0})
    rows = {(r["target"], r["producer"]): r for r in run_suite(suite).rows}
    assert rows[("right", "m1")]["value"] == 1.0
    assert rows[("wrong", "m1")]["value"] == 0.0
    assert rows[("right", "m2")]["value"] == 0.5
    assert rows[("wrong", "m2")]["status"] == "unavailable"
