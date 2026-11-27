"""The score table, its files, external scores and success rules (G4b1, G4b2, G4c of the
benchmarking plan).

Score tables and protocol identifiers are implemented in memory. File reading (G4b2),
external scores and success rules (G4c) remain stubs.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from manylatents.benchmarking.inputs import sha12
from manylatents.benchmarking.measures import Measure, get_measure
from manylatents.benchmarking.producers import Predictions, Producer, SeedPredictions
from manylatents.benchmarking.splits import SplitPlan
from manylatents.benchmarking.tasks import Task
from manylatents.utils.exceptions import MeasurementUnavailable

SCORE_SCHEMA = "manylatents.benchmarking/score@1"
SCORE_FIELDS = ("task", "split_id", "seed", "fold", "model", "item_id", "group", "stratum",
                "measure", "level", "value", "status", "note")


def _todo(name, group):
    raise NotImplementedError(f"{name} comes in {group}")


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

    @classmethod
    def read(cls, folder):
        _todo("ScoreTable.read", "G4b2")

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


def ExternalMeasure(name, higher_is_better, missing_value=None):  # noqa: N802
    """An item measure whose values come from an external scorer (G4c)."""
    _todo("ExternalMeasure", "G4c")


class ExternalScores:
    """Per-item scores from an external table (G4c)."""

    def __init__(self, *args, **kwargs):
        _todo("ExternalScores", "G4c")

    @classmethod
    def read(cls, source, *, task, split, measures):
        _todo("ExternalScores.read", "G4c")


class SuccessRule:
    """An item indicator from thresholds on other item measures (G4c)."""

    def __init__(self, *args, **kwargs):
        _todo("SuccessRule", "G4c")
