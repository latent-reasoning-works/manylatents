"""The score table, its files, external scores and success rules (G4b1, G4b2, G4c of the
benchmarking plan).

Score tables support protocol identifiers, file round trips, external scores, and success rules.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import operator
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

from manylatents.benchmarking.inputs import sha12
from manylatents.benchmarking.measures import Measure, get_measure
from manylatents.benchmarking.producers import (
    GivenPredictions,
    Predictions,
    Producer,
    SeedPredictions,
)
from manylatents.benchmarking.readers import FoldNeighbors, FoldPredictions
from manylatents.benchmarking.splits import SplitPlan, TargetDesign, split_id
from manylatents.benchmarking.tasks import TASK_KINDS, Task
from manylatents.utils.exceptions import MeasurementUnavailable

SCORE_SCHEMA = "manylatents.benchmarking/score@1"
SCORE_FIELDS = ("task", "split_id", "seed", "fold", "model", "item_id", "group", "stratum",
                "measure", "level", "value", "status", "note")


@dataclass(frozen=True, eq=False)
class ScoreTable:
    """Scored items and sets of one or more tasks.

    Attributes:
        rows: Object-dtype frame with columns in SCORE_FIELDS order.
        tasks: Tasks keyed by task name.
        splits: Split plans keyed by task name.
        predictions: Predictions keyed by (task name, model name).
        producers: Producer objects keyed by producer name.
        measures: Requested measures keyed by measure name.
        protocol_id: Hash of tasks, splits, and requested measure names.
    """

    rows: pd.DataFrame
    tasks: dict[str, Task]
    splits: dict[str, SplitPlan]
    predictions: dict[tuple[str, str], Predictions]
    producers: dict[str, Producer]
    measures: dict[str, Measure]
    protocol_id: str

    def with_success(self, rule: SuccessRule) -> ScoreTable:
        """Append an item indicator without changing this table.

        Args:
            rule: Threshold conditions that must all hold for success.

        Returns:
            A new table with the indicator and a recomputed protocol identifier.

        Raises:
            ValueError: The name already exists or an input is not a known item measure.
        """
        if rule.name in self.measures:
            raise ValueError(f"measure {rule.name!r} already exists")
        for name, _, _ in rule.all_of:
            if name not in self.measures:
                raise ValueError(f"unknown measure {name!r}")
            if self.measures[name].level != "item":
                raise ValueError(f"measure {name!r} must be item level")
        names = {name for name, _, _ in rule.all_of}
        key_fields = ("task", "split_id", "seed", "model", "item_id")
        inputs = {}
        records = self.rows.to_dict("records")
        for row in records:
            if row["level"] == "item" and row["measure"] in names:
                key = tuple(row[field] for field in key_fields)
                inputs.setdefault(key, {}).setdefault(row["measure"], row)
        comparisons = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
        for rows in inputs.values():
            result = dict(next(iter(rows.values())))
            result.update(measure=rule.name, level="item", value=None, status="missing", note=None)
            for name, _, _ in rule.all_of:
                status = rows[name]["status"] if name in rows else "absent"
                if status != "ok":
                    result["note"] = f"input {name} is {status}"
                    break
            else:
                result.update(value=float(all(
                    comparisons[op](rows[name]["value"], threshold)
                    for name, op, threshold in rule.all_of
                )), status="ok")
            records.append(result)
        measures = {**self.measures, rule.name: rule.measure()}
        return ScoreTable(
            rows=pd.DataFrame(records, columns=list(SCORE_FIELDS), dtype=object),
            tasks=self.tasks, splits=self.splits, predictions=self.predictions,
            producers=self.producers, measures=measures,
            protocol_id=protocol_id(self.tasks, self.splits, measures),
        )

    def write(self, folder) -> dict[str, Path]:
        """Write scores, predictions, neighbors, and the truths of every task.

        Args:
            folder: Destination directory, created with its parents if needed.

        Returns:
            Paths keyed by scores, predictions, tasks, and neighbors. The tasks.json
            file includes the truths of every task.

        Raises:
            TypeError: A metadata value cannot be serialized as JSON.
            ValueError: A JSON value is an infinite float.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        paths = {name: folder / filename for name, filename in (
            ("scores", "scores.csv"), ("predictions", "predictions.csv"),
            ("tasks", "tasks.json"), ("neighbors", "neighbors.npz"),
        )}
        with paths["scores"].open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(SCORE_FIELDS)
            for row in self.rows.loc[:, list(SCORE_FIELDS)].itertuples(index=False, name=None):
                writer.writerow([
                    repr(float(v)) if isinstance(v, (float, np.floating)) else v for v in row
                ])
        arrays = {}
        producers = []
        with paths["predictions"].open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "task", "split_id", "seed", "fold", "model", "item_id", "prediction", "missing"
            ])
            for (task, model), prediction in self.predictions.items():
                design = self.splits[task].design
                seeds = []
                for seed in prediction.per_seed:
                    for i, item in enumerate(seed.item_ids):
                        value = "" if seed.missing[i] else _prediction_text(seed.values[i], design)
                        writer.writerow([
                            task, prediction.split_id, seed.seed, seed.folds[i], model,
                            item, value, "true" if seed.missing[i] else "false",
                        ])
                    result = _fold_payload(task, model, seed, arrays)
                    seeds.append({"seed": seed.seed, "fold_result": result})
                producers.append({
                    "task": task, "model": model, "split_id": prediction.split_id,
                    "error": prediction.error, "meta": dict(prediction.meta), "per_seed": seeds,
                })
        payload = {
            "schema": SCORE_SCHEMA, "protocol_id": self.protocol_id,
            "tasks": [_task_payload(task) for task in self.tasks.values()],
            "splits": [_split_payload(self.splits[name]) for name in self.tasks],
            "measures": [_measure_payload(measure) for measure in self.measures.values()],
            "producers": producers,
        }
        with paths["tasks"].open("w", encoding="utf-8") as handle:
            json.dump(_json_value(payload), handle, allow_nan=False, indent=1)
        np.savez(paths["neighbors"], **arrays)
        return paths

    @classmethod
    def read(cls, folder) -> ScoreTable:
        """Read a score table after verifying its schema and protocol identifier.

        Args:
            folder: Directory containing the four files produced by write.

        Returns:
            A score table with restored predictions and no live producers.

        Raises:
            ValueError: The schema, protocol, measure, split, or prediction is invalid,
                or a neighbor array is absent.
        """
        folder = Path(folder)
        with (folder / "tasks.json").open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("schema") != SCORE_SCHEMA:
            raise ValueError(f"unsupported score schema {payload.get('schema')!r}")
        tasks = {entry["name"]: Task(**entry) for entry in payload["tasks"]}
        splits = {}
        for entry in payload["splits"]:
            split = _read_split(entry)
            if split.task not in tasks:
                raise ValueError(f"split task {split.task!r} is not a read task")
            splits[split.task] = split
        measures = {entry["name"]: _read_measure(entry) for entry in payload["measures"]}
        recomputed = protocol_id(tasks, splits, measures)
        stored = payload["protocol_id"]
        if recomputed != stored:
            raise ValueError(f"protocol_id mismatch: stored {stored}, recomputed {recomputed}")
        frame = pd.read_csv(folder / "scores.csv", dtype=str, keep_default_na=False)
        records = []
        for record in frame.to_dict("records"):
            row = {}
            for name in SCORE_FIELDS:
                value = record[name]
                if value == "":
                    value = None
                elif name in ("seed", "fold"):
                    value = int(value)
                elif name == "value":
                    value = float(value)
                row[name] = value
            records.append(row)
        rows = pd.DataFrame(records, columns=list(SCORE_FIELDS), dtype=object)
        frame = pd.read_csv(folder / "predictions.csv", dtype=str, keep_default_na=False)
        predictions = {}
        with np.load(folder / "neighbors.npz", allow_pickle=False) as arrays:
            for entry in payload["producers"]:
                task, model = entry["task"], entry["model"]
                split = splits[task]
                seeds = []
                for seed_entry in entry["per_seed"]:
                    seed = seed_entry["seed"]
                    selected = frame.loc[
                        (frame["task"] == task) & (frame["model"] == model)
                        & (frame["seed"] == str(seed))
                    ]
                    missing = selected["missing"].to_numpy() == "true"
                    values = _read_values(selected["prediction"], missing, split.design)
                    result = _read_fold_result(
                        seed_entry["fold_result"], values, arrays, f"{task}|{model}|{seed}"
                    )
                    seeds.append(SeedPredictions(
                        seed, tuple(selected["item_id"]),
                        selected["fold"].to_numpy(dtype=np.int64), values, missing, result,
                    ))
                predictions[task, model] = Predictions(
                    model, task, entry["split_id"], tuple(seeds), entry["error"],
                    meta=entry["meta"], _split=split,
                )
        return cls(rows, tasks, splits, predictions, {}, measures, recomputed)

    def concat(self, other: ScoreTable) -> ScoreTable:
        """Combine tables after checking shared protocols and mapping conflicts.

        Args:
            other: Table to append after this table.

        Returns:
            A new table with merged mappings and a recomputed protocol identifier.

        Raises:
            TypeError: Other is not a ScoreTable.
            ValueError: A shared protocol differs or a mapping has a conflict.
        """
        if not isinstance(other, ScoreTable):
            raise TypeError("other must be a ScoreTable")
        for name in self.tasks.keys() & other.tasks.keys():
            own = protocol_id({name: self.tasks[name]}, {name: self.splits[name]}, self.measures)
            theirs = protocol_id(
                {name: other.tasks[name]}, {name: other.splits[name]}, other.measures
            )
            if own != theirs:
                raise ValueError(f"task {name!r} has a different protocol_id")
        for key in self.predictions.keys() & other.predictions.keys():
            raise ValueError(f"duplicate predictions for {key!r}")
        for name in self.measures.keys() & other.measures.keys():
            if self.measures[name] != other.measures[name]:
                raise ValueError(f"conflicting measure {name!r}")
        for name in self.producers.keys() & other.producers.keys():
            if self.producers[name] is not other.producers[name]:
                raise ValueError(f"conflicting producer {name!r}")
        tasks = {**self.tasks, **other.tasks}
        splits = {**self.splits, **other.splits}
        measures = {**self.measures, **other.measures}
        rows = pd.concat([self.rows, other.rows], ignore_index=True)
        return ScoreTable(
            rows=rows.loc[:, list(SCORE_FIELDS)].astype(object),
            tasks=tasks, splits=splits,
            predictions={**self.predictions, **other.predictions},
            producers={**self.producers, **other.producers}, measures=measures,
            protocol_id=protocol_id(tasks, splits, measures),
        )


def _json_value(value):
    """Convert arrays, tuples, numpy scalars, and NaN to JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, dict):
        return {_json_value(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _task_payload(task: Task) -> dict:
    """Store task fields with textual object truths and labels."""
    if task.kind == "continuous":
        truth = [float(value) for value in task.truth]
    elif task.kind == "categorical":
        truth = [None if value is None else str(value) for value in task.truth]
    else:
        truth = [str(value) for value in task.truth]
    return {
        "name": task.name, "item_ids": task.item_ids, "truth": truth,
        "kind": task.kind, "role": task.role, "source": task.source,
        "groups": None if task.groups is None else [str(value) for value in task.groups],
        "strata": None if task.strata is None else [str(value) for value in task.strata],
    }


def _split_payload(split: SplitPlan) -> dict:
    """Store every split and design field without introducing another truth key."""
    result = {field.name: getattr(split, field.name) for field in fields(SplitPlan)}
    result["design"] = {
        field.name: getattr(split.design, field.name) for field in fields(TargetDesign)
    }
    return result


def _measure_payload(measure: Measure) -> dict:
    """Describe a measure without serializing its callable."""
    payload = {
        "name": measure.name, "level": measure.level, "kinds": sorted(measure.kinds),
        "higher_is_better": measure.higher_is_better, "aggregate": measure.aggregate,
        "missing_value": measure.missing_value, "fn_is_none": measure.fn is None,
    }
    if measure.within is not None:
        payload["within"] = measure.within
    return payload


def _prediction_text(value, design: TargetDesign) -> str:
    """Encode one nonmissing prediction as a label or a numeric or object string."""
    if design.kind == "categorical":
        code = int(value)
        return (design.classes[code] if code < design.n_classes
                else f"<unseen {code - design.n_classes}>")
    if design.kind == "continuous":
        return repr(float(value))
    return str(value)


def _fold_payload(task: str, model: str, seed: SeedPredictions, arrays: dict):
    """Store fold counters and collect integer neighbor arrays for one seed."""
    result = seed.fold_result
    if result is None:
        return None
    neighbors = result.neighbors
    neighbor_meta = None
    if neighbors is not None:
        neighbor_meta = {
            "n_neighbors": neighbors.n_neighbors, "n_folds": len(neighbors.test_rows),
        }
        for fold, (test, nb) in enumerate(zip(
            neighbors.test_rows, neighbors.neighbor_rows, strict=True
        )):
            prefix = f"{task}|{model}|{seed.seed}|{fold}"
            arrays[f"{prefix}|test"] = np.asarray(test, dtype=np.int64)
            arrays[f"{prefix}|nb"] = np.asarray(nb, dtype=np.int64)
    return {
        "single_class_folds": result.single_class_folds,
        "convergence_warning_folds": result.convergence_warning_folds,
        "neighbors": neighbor_meta,
    }


def _read_split(entry: dict) -> SplitPlan:
    """Restore split tuples and design arrays, checking each assignment hash."""
    values = dict(entry)
    design = dict(values["design"])
    for name in ("rows", "groups"):
        if design[name] is not None:
            design[name] = np.asarray(design[name], dtype=np.int64)
    if design["y"] is not None and design["kind"] != "object":
        dtype = np.int64 if design["kind"] == "categorical" else np.float64
        design["y"] = np.asarray(design["y"], dtype=dtype)
    else:
        design["y"] = None
    for name in ("seeds", "split_ids", "classes", "removed_classes", "unreachable_classes"):
        if design[name] is not None:
            design[name] = tuple(design[name])
    design["fold_vectors"] = tuple(
        np.asarray(v, dtype=np.int64) for v in design["fold_vectors"]
    )
    values["design"] = TargetDesign(**design)
    for name in ("item_ids", "seeds", "split_ids"):
        values[name] = tuple(values[name])
    values["assignments"] = tuple(
        np.asarray(v, dtype=np.int64) for v in values["assignments"]
    )
    for assignment, identifier in zip(values["assignments"], values["split_ids"], strict=True):
        if split_id(assignment) != identifier:
            raise ValueError(f"split_id mismatch for task {values['task']!r}")
    return SplitPlan(**values)


def _read_measure(entry: dict) -> Measure:
    """Restore external measures or validate the definition of a registered measure."""
    name = entry["name"]
    if entry["fn_is_none"]:
        return Measure(
            name, entry["level"], frozenset(entry["kinds"]), entry["higher_is_better"],
            fn=None, chance=None, aggregate=entry["aggregate"],
            missing_value=entry["missing_value"],
        )
    try:
        measure = get_measure(name)
    except KeyError as exc:
        raise ValueError(f"measure {name!r} is not registered") from exc
    if _measure_payload(measure) != entry:
        raise ValueError(f"measure {name!r} differs from its registered definition")
    return measure


def _read_values(labels, missing: np.ndarray, design: TargetDesign) -> np.ndarray:
    """Decode labels and missing entries into the prediction dtype of the task."""
    if design.kind == "continuous":
        return np.array([
            np.nan if absent else float(label)
            for label, absent in zip(labels, missing, strict=True)
        ], dtype=np.float64)
    if design.kind == "object":
        return np.array([
            None if absent else label for label, absent in zip(labels, missing, strict=True)
        ], dtype=object)
    codes = {label: code for code, label in enumerate(design.classes or ())}
    values = []
    for label, absent in zip(labels, missing, strict=True):
        if absent:
            code = 0
        elif label in codes:
            code = codes[label]
        elif label.startswith("<unseen ") and label.endswith(">") and label[8:-1].isdigit():
            code = design.n_classes + int(label[8:-1])
        else:
            raise ValueError(f"unknown categorical prediction {label!r}")
        values.append(code)
    return np.array(values, dtype=np.int64)


def _read_fold_result(entry, values: np.ndarray, arrays, prefix: str):
    """Restore fold counters and neighbors, refusing missing archive keys."""
    if entry is None:
        return None
    neighbors = None
    metadata = entry["neighbors"]
    if metadata is not None:
        tests, rows = [], []
        for fold in range(metadata["n_folds"]):
            for suffix, destination in (("test", tests), ("nb", rows)):
                key = f"{prefix}|{fold}|{suffix}"
                if key not in arrays:
                    raise ValueError(f"missing neighbor array {key!r}")
                destination.append(np.asarray(arrays[key], dtype=np.int64))
        neighbors = FoldNeighbors(tuple(tests), tuple(rows), metadata["n_neighbors"])
    return FoldPredictions(
        values, neighbors, entry["single_class_folds"], entry["convergence_warning_folds"]
    )


def _item_value(
    task: Task, split: SplitPlan, sp: SeedPredictions, i: int, pos: int,
    measure: Measure,
) -> tuple[str, float | None, str | None]:
    """Return the status, value, and note for one predicted item."""
    if sp.missing[i]:
        return "missing", None, "no prediction"
    if task.kind == "categorical":
        truth = int(split.design.y[split.scored_positions(sp.seed)[i]])
        prediction = int(sp.values[i])
    elif task.kind == "continuous":
        truth = float(task.truth[pos])
        prediction = float(sp.values[i])
    else:
        truth = task.truth[pos]
        prediction = sp.values[i]
    if measure.fn is None:
        return "missing", None, "no external value"
    try:
        result = measure.fn(truth, prediction)
    except MeasurementUnavailable as exc:
        return "unavailable", None, str(exc)
    return "ok", float(result), None


def score(
    task: Task, split: SplitPlan, predictions: Sequence[Predictions],
    measures: Sequence[str | Measure],
) -> ScoreTable:
    """Build item scores and placeholders for set measures.

    Args:
        task: Task supplying truths and item metadata.
        split: Split on which predictions were made.
        predictions: Predictions in model order, with unique model names.
        measures: Registered names or Measure objects in scoring order.

    Returns:
        An in-memory score table retaining all requested measures.

    Raises:
        ValueError: Tasks or splits differ, or model or measure names repeat.
        TypeError: A measure is neither a name nor a Measure.
    """
    if split.task != task.name:
        raise ValueError("split belongs to another task")
    models = set()
    for p in predictions:
        if p.task != task.name or p.split_id != split.split_id:
            raise ValueError("predictions were made on another split")
        if p.model in models:
            raise ValueError(f"duplicate model {p.model!r}")
        models.add(p.model)
    resolved = {}
    for measure in measures:
        if isinstance(measure, str):
            measure = get_measure(measure)
        elif not isinstance(measure, Measure):
            raise TypeError("measures must be names or Measure objects")
        if measure.name in resolved:
            raise ValueError(f"duplicate measure {measure.name!r}")
        resolved[measure.name] = measure

    records = []
    index = task.index

    def record(p, measure, seed, *, item_id=None, fold=None, status="ok", value=None,
               note=None):
        """Append one row with Python scalar cells and task metadata."""
        pos = index[item_id] if item_id is not None else None
        records.append({
            "task": str(task.name), "split_id": str(split.split_id), "seed": int(seed),
            "fold": None if fold is None else int(fold), "model": str(p.model),
            "item_id": None if item_id is None else str(item_id),
            "group": None if pos is None or task.groups is None else str(task.groups[pos]),
            "stratum": None if pos is None or task.strata is None else str(task.strata[pos]),
            "measure": str(measure.name), "level": str(measure.level), "value": value,
            "status": status, "note": None if note is None else str(note),
        })

    for p in predictions:
        for measure in resolved.values():
            if task.kind not in measure.kinds:
                continue
            if measure.level == "set":
                for seed in split.seeds:
                    record(p, measure, seed, status="unavailable" if p.error is not None else "ok",
                           note=p.error)
            elif p.error is not None:
                for k, seed in enumerate(split.seeds):
                    if not split.assignments:
                        record(p, measure, seed, status="unavailable", note=p.error)
                        continue
                    folds = split.assignments[k][split.scored_positions(seed)]
                    for item_id, fold in zip(split.scored_items(seed), folds, strict=True):
                        record(p, measure, seed, item_id=item_id, fold=fold,
                               status="unavailable", note=p.error)
            else:
                for sp in p.per_seed:
                    for i, item_id in enumerate(sp.item_ids):
                        status, value, note = _item_value(
                            task, split, sp, i, index[item_id], measure
                        )
                        record(p, measure, sp.seed, item_id=item_id, fold=sp.folds[i],
                               status=status, value=value, note=note)
    tasks = {task.name: task}
    splits = {task.name: split}
    return ScoreTable(
        rows=pd.DataFrame(records, columns=list(SCORE_FIELDS), dtype=object),
        tasks=tasks, splits=splits,
        predictions={(task.name, p.model): p for p in predictions}, producers={},
        measures=resolved, protocol_id=protocol_id(tasks, splits, resolved),
    )


def _sha256(values) -> str:
    """Return the full SHA-256 digest of JSON-serializable values."""
    return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


def protocol_id(
    tasks: Mapping[str, Task], splits: Mapping[str, SplitPlan],
    measures: Mapping[str, Measure] | Iterable[str | Measure],
) -> str:
    """Hash tasks, split plans, and requested measure names independently of models.

    Args:
        tasks: Tasks keyed by name.
        splits: Split plans with the same keys as tasks.
        measures: Mapping keyed by measure name, or an iterable of names or measures.

    Returns:
        The first twelve hexadecimal digits of the protocol hash.

    Raises:
        ValueError: Tasks and splits have different keys.
        TypeError: An iterable contains neither a name nor a Measure.
    """
    if tasks.keys() != splits.keys():
        raise ValueError("tasks and splits must have the same keys")
    names = []
    for measure in measures:
        if isinstance(measure, Measure):
            names.append(measure.name)
        elif isinstance(measure, str):
            names.append(str(measure))
        else:
            raise TypeError("measures must be names or Measure objects")
    task_payloads = []
    for name in sorted(tasks):
        task, split = tasks[name], splits[name]
        if task.kind == "categorical":
            classes = sorted({str(v) for v in task.truth if v is not None})
            codes = {label: i for i, label in enumerate(classes)}
            truth = {"classes": classes,
                     "codes": [None if v is None else codes[str(v)] for v in task.truth]}
        elif task.kind == "continuous":
            truth = [repr(float(v)) for v in task.truth]
        else:
            truth = [str(v) for v in task.truth]
        task_payloads.append({
            "name": str(name), "kind": str(task.kind), "role": str(task.role),
            "source": str(task.source), "item_ids": _sha256(list(task.item_ids)),
            "truth": _sha256(truth),
            "groups": None if task.groups is None else _sha256([str(v) for v in task.groups]),
            "strata": None if task.strata is None else _sha256([str(v) for v in task.strata]),
            "split_kind": split.kind, "split_ids": list(split.split_ids),
            "training_cutoff": split.training_cutoff,
        })
    payload = {"tasks": task_payloads, "measures": sorted(names)}
    return sha12(json.dumps(payload, sort_keys=True))


def ExternalMeasure(name, higher_is_better, missing_value=None) -> Measure:  # noqa: N802
    """Return an item measure whose values come from an external scorer.

    Args:
        name: Measure name.
        higher_is_better: Whether larger values indicate better results.
        missing_value: Optional value used for missing items during aggregation.

    Returns:
        An external measure for all task kinds, aggregated by its mean.
    """
    return Measure(
        name, "item", frozenset(TASK_KINDS), bool(higher_is_better), fn=None,
        aggregate="mean", missing_value=missing_value,
    )


class ExternalScores:
    """Read per-item scores from an external table."""

    @classmethod
    def read(cls, source, *, task, split, measures) -> ScoreTable:
        """Validate external scores and align them with the scored items.

        Args:
            source: CSV path or DataFrame containing external scores.
            task: Task supplying item identifiers and metadata.
            split: Split selecting the scored items.
            measures: External item measures in output order.

        Returns:
            A score table with explicit missing rows and prediction placeholders.

        Raises:
            ValueError: Columns, measures, split, or rows are invalid.
        """
        frame = (source if isinstance(source, pd.DataFrame)
                 else pd.read_csv(source, dtype=str, keep_default_na=False))
        required = {"task", "item_id", "model", "measure", "value", "status"}
        if not required <= set(frame.columns):
            raise ValueError(f"missing required columns: {sorted(required - set(frame.columns))}")
        if split.task != task.name:
            raise ValueError("split belongs to another task")
        resolved = {}
        for measure in measures:
            if (not isinstance(measure, Measure) or measure.fn is not None
                    or measure.level != "item"):
                raise ValueError("external measures must be item measures with fn=None")
            if measure.name in resolved:
                raise ValueError(f"duplicate measure {measure.name!r}")
            resolved[measure.name] = measure

        def empty(value):
            """Return whether a scalar cell is empty."""
            return value is None or bool(pd.isna(value)) or value == ""

        supplied = {}
        models = set()
        index = task.index
        for row in frame.to_dict("records"):
            if str(row["task"]) != task.name:
                continue
            item, name = str(row["item_id"]), str(row["measure"])
            if item not in index:
                raise ValueError(f"unknown item id {item!r}")
            if name not in resolved:
                raise ValueError(f"unknown measure {name!r}")
            if empty(row["model"]):
                raise ValueError("model must be non-empty")
            model = str(row["model"])
            key = (item, model, name)
            if key in supplied:
                raise ValueError(f"duplicate external score {key!r}")
            if empty(row["status"]):
                raise ValueError("status must be non-empty")
            status = str(row["status"])
            value = None if empty(row["value"]) else float(row["value"])
            note = None
            if status == "ok":
                if value is None or not math.isfinite(value):
                    raise ValueError("status 'ok' requires a finite value")
            else:
                if value is not None:
                    raise ValueError("a non-ok status requires an empty value")
                note = row.get("note")
                note = f"external status {status}" if empty(note) else str(note)
            supplied[key] = (value, status, note)
            models.add(model)

        records = []
        predictions = {}
        for model in sorted(models):
            predictions[task.name, model] = Predictions(
                model, task.name, split.split_id, per_seed=(), error=None,
                meta={"stage": None, "refit": False, "reader": None,
                      "row_fields": GivenPredictions(model, {}).row_fields(task)},
                _split=split,
            )
            for name in resolved:
                for k, seed in enumerate(split.seeds):
                    folds = split.assignments[k][split.scored_positions(seed)]
                    for item, fold in zip(split.scored_items(seed), folds, strict=True):
                        value, status, note = supplied.get(
                            (item, model, name), (None, "missing", "no value in the external table")
                        )
                        pos = index[item]
                        records.append({
                            "task": str(task.name), "split_id": str(split.split_id),
                            "seed": int(seed), "fold": int(fold), "model": model,
                            "item_id": str(item),
                            "group": None if task.groups is None else str(task.groups[pos]),
                            "stratum": None if task.strata is None else str(task.strata[pos]),
                            "measure": str(name), "level": "item", "value": value,
                            "status": status, "note": note,
                        })
        tasks, splits = {task.name: task}, {task.name: split}
        return ScoreTable(
            rows=pd.DataFrame(records, columns=list(SCORE_FIELDS), dtype=object),
            tasks=tasks, splits=splits, predictions=predictions, producers={},
            measures=resolved, protocol_id=protocol_id(tasks, splits, resolved),
        )


@dataclass(frozen=True)
class SuccessRule:
    """An item indicator from thresholds on other item measures.

    Attributes:
        name: Non-empty name of the resulting measure.
        all_of: Triples of measure name, comparison operator, and finite threshold.
        missing_value: Optional finite value used for missing items during aggregation.
    """

    name: str
    all_of: tuple[tuple[str, str, float], ...]
    missing_value: float | None = 0.0

    def __post_init__(self) -> None:
        """Normalize conditions and reject invalid names, operators, or numeric values.

        Raises:
            ValueError: A name, condition, threshold, or missing value is invalid.
        """
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.all_of, (tuple, list)) or not self.all_of:
            raise ValueError("all_of must be a non-empty tuple of conditions")
        conditions = []
        for condition in self.all_of:
            if not isinstance(condition, (tuple, list)) or len(condition) != 3:
                raise ValueError("each condition must be a (measure, op, threshold) triple")
            name, op, threshold = condition
            if not isinstance(name, str) or op not in ("<", "<=", ">", ">="):
                raise ValueError("condition requires a measure name and a supported operator")
            if not isinstance(threshold, Real):
                raise ValueError("threshold must be a finite real number")
            try:
                threshold = float(threshold)
            except (ValueError, OverflowError) as exc:
                raise ValueError("threshold must be a finite real number") from exc
            if not math.isfinite(threshold):
                raise ValueError("threshold must be a finite real number")
            conditions.append((name, op, threshold))
        missing = self.missing_value
        if missing is not None:
            try:
                missing = float(missing)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("missing_value must be None or a finite float") from exc
            if not math.isfinite(missing):
                raise ValueError("missing_value must be None or a finite float")
        object.__setattr__(self, "all_of", tuple(conditions))
        object.__setattr__(self, "missing_value", missing)

    def measure(self) -> Measure:
        """Return the success indicator as an external item measure."""
        return Measure(
            self.name, "item", frozenset(TASK_KINDS), higher_is_better=True, fn=None,
            aggregate="mean", missing_value=self.missing_value,
        )
