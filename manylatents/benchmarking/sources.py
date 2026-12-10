"""Load benchmark tasks, predictions, and external scores from tables."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from os import PathLike
from typing import Protocol, runtime_checkable

import pandas as pd

from manylatents.benchmarking.measures import Measure
from manylatents.benchmarking.producers import GivenPredictions, Producer
from manylatents.benchmarking.scores import ExternalScores, ScoreTable
from manylatents.benchmarking.splits import SplitPlan, external_split
from manylatents.benchmarking.tasks import TASK_KINDS, Task


@runtime_checkable
class BenchmarkSource(Protocol):
    """Interface for named sources that load a benchmark."""

    name: str

    def load(self, path: str | PathLike[str]) -> LoadedBenchmark:
        """Return the benchmark stored at the supplied path."""
        ...


@dataclass(frozen=True, eq=False)
class LoadedBenchmark:
    """Tasks, splits, producers, external scores, and measures loaded by a source."""

    tasks: tuple[Task, ...]
    splits: dict[str, SplitPlan]
    producers: tuple[Producer, ...]
    external: ScoreTable | None
    measures: tuple[Measure, ...]


class TableSource:
    """Load tasks and predictions from one CSV, with optional external scores.

    Args:
        kinds: Task names mapped to their truth kinds.
        scores_path: Optional path to an external scores CSV.
        external_measures: Measures supplied by the external scores CSV.
        name: Source name.

    Raises:
        ValueError: External measures and a scores path are not supplied together.
    """

    def __init__(
        self,
        kinds: Mapping[str, str],
        *,
        scores_path: str | PathLike[str] | None = None,
        external_measures: Iterable[Measure] = (),
        name: str = "table",
    ) -> None:
        self.kinds = dict(kinds)
        self.scores_path = scores_path
        self.external_measures = tuple(external_measures)
        self.name = name
        if (scores_path is not None) != bool(self.external_measures):
            raise ValueError(
                "scores_path and non-empty external_measures must be supplied together"
            )

    def load(self, path: str | PathLike[str]) -> LoadedBenchmark:
        """Read and validate tasks in sorted task, item, and model order.

        Args:
            path: CSV containing task, item_id, truth, model, prediction, group, and stratum.

        Returns:
            Tasks with external splits, supplied predictions, and optional external scores.

        Raises:
            ValueError: Required columns or identifiers are missing, kinds are invalid,
                item metadata conflicts, or model predictions repeat.
        """
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = {"task", "item_id", "truth", "model", "prediction", "group", "stratum"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"missing required columns: {sorted(missing)}")
        for column in ("task", "item_id"):
            if (frame[column] == "").any():
                raise ValueError(f"{column} must be non-empty")
        names = sorted(frame["task"].unique())
        for name in names:
            if name not in self.kinds:
                raise ValueError(f"task {name!r} has no kind")
        for name in names:
            if self.kinds[name] not in TASK_KINDS:
                raise ValueError(f"task {name!r}: kind must be one of {TASK_KINDS}")

        tasks = []
        splits = {}
        by_model = {}
        for name in names:
            rows = frame.loc[frame["task"] == name]
            kind = self.kinds[name]
            items = tuple(sorted(rows["item_id"].unique()))
            metadata = {column: [] for column in ("truth", "group", "stratum")}
            for item, item_rows in rows.groupby("item_id", sort=True):
                for column, values in metadata.items():
                    distinct = item_rows[column].unique()
                    if len(distinct) != 1:
                        raise ValueError(f"task {name!r}, item {item!r}: inconsistent {column}")
                    values.append(distinct[0])
            truth = tuple(
                None if text == "" else float(text) if kind == "continuous" else text
                for text in metadata["truth"]
            )
            labels = {}
            for column in ("group", "stratum"):
                values = metadata[column]
                labels[column] = None
                if any(value != "" for value in values):
                    for item, value in zip(items, values, strict=True):
                        if value == "":
                            raise ValueError(f"task {name!r}, item {item!r}: empty {column}")
                    labels[column] = tuple(values)
            task = Task(
                name, items, truth, kind, groups=labels["group"], strata=labels["stratum"]
            )
            tasks.append(task)
            splits[name] = external_split(task)
            model_rows = rows.loc[rows["model"] != ""]
            for model, predictions in model_rows.groupby("model", sort=True):
                duplicates = predictions["item_id"].duplicated()
                if duplicates.any():
                    item = predictions.loc[duplicates, "item_id"].iloc[0]
                    raise ValueError(
                        f"task {name!r}, item {item!r}, model {model!r}: duplicate prediction"
                    )
                by_model.setdefault(model, []).extend(
                    (name, item, None if prediction == "" else prediction)
                    for item, prediction in predictions[["item_id", "prediction"]].itertuples(
                        index=False, name=None
                    )
                )
        # One producer per model: its predictions keep their task, so a model in several tasks
        # is one producer and shared item ids never mix tasks.
        producers = [
            GivenPredictions(model, pd.DataFrame(records, columns=["task", "item_id", "prediction"]))
            for model, records in sorted(by_model.items())
        ]

        external = None
        if self.scores_path is not None:
            scores = pd.read_csv(self.scores_path, dtype=str, keep_default_na=False)
            for task in tasks:
                table = ExternalScores.read(
                    scores, task=task, split=splits[task.name], measures=self.external_measures
                )
                external = table if external is None else external.concat(table)
        return LoadedBenchmark(
            tasks=tuple(tasks),
            splits=splits,
            producers=tuple(producers),
            external=external,
            measures=tuple(self.external_measures),
        )
