"""Produce aligned predictions from fitted readers or externally supplied values."""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from manylatents.benchmarking.inputs import Representation, _is_missing, sha12
from manylatents.benchmarking.readers import (
    FoldPredictions,
    ReaderSpec,
    factory_name,
    fit_predict_holdout,
    holdout_knn_predict,
    knn_predict,
    out_of_fold,
    reader_params,
    resolve_readers,
)
from manylatents.benchmarking.result import MODULE_VERSION, fingerprint
from manylatents.benchmarking.splits import FOLD_KINDS, SplitPlan
from manylatents.benchmarking.tasks import Task
from manylatents.utils.exceptions import MeasurementUnavailable


def params_hash(obj: Any) -> str:
    """Return a short hash of sorted JSON parameters."""
    return sha12(json.dumps(obj, sort_keys=True, default=str))


def content_hash(array: Any) -> str:
    """Return the full SHA-256 digest of array storage, dtype, shape, and content."""
    if issparse(array):
        csr = array.tocsr()
        parts = [b"csr", csr.data.tobytes(), str(csr.data.dtype).encode(),
                 csr.indices.tobytes(), csr.indptr.tobytes(), str(csr.shape).encode()]
    else:
        dense = np.ascontiguousarray(array)
        parts = [b"dense", dense.tobytes(), str(dense.dtype).encode(),
                 str(dense.shape).encode()]
    digest = hashlib.sha256()
    for part in parts:
        digest.update(str(len(part)).encode() + b":" + part + b"|")
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class SeedPredictions:
    """Predictions in scored item order for one seed, with optional reader internals."""

    seed: int
    item_ids: tuple[str, ...]
    folds: np.ndarray
    values: np.ndarray
    missing: np.ndarray
    fold_result: FoldPredictions | None


@dataclass(frozen=True, eq=False)
class Predictions:
    """Predictions and provenance for one model, task, and split."""

    model: str
    task: str
    split_id: str
    per_seed: tuple[SeedPredictions, ...]
    error: str | None
    meta: Mapping[str, Any]
    _split: Any = field(default=None, repr=False)


class Producer(Protocol):
    """Interface for producers that return predictions or an unavailability reason."""

    name: str
    stage: str | None
    refit: bool

    def produce(self, task: Task, split: SplitPlan) -> Predictions:
        """Return scored predictions, converting MeasurementUnavailable to an error value."""
        ...

    def fingerprint(self) -> str:
        """Return a stable identifier for the producer's inputs."""
        ...

    def row_fields(self, task: Task, predictions: Predictions | None = None) -> dict:
        """Return ordered fields describing this producer in a result row."""
        ...


def _complete(producer: Producer, task: Task, split: SplitPlan,
              per_seed: list[SeedPredictions], error: str | None, start: float,
              *, reader: str | None, training_cutoff: Any, parameters: Any = None) -> Predictions:
    """Attach provenance after predictions and their effective reader settings exist."""
    pred = Predictions(producer.name, task.name, split.split_id,
                       tuple(per_seed) if error is None else (), error, {}, split)
    fields = producer.row_fields(task, pred)
    if reader is not None:
        parameters = json.loads(fields["reader_params"])
    meta = {
        "stage": producer.stage,
        "refit": producer.refit,
        "reader": reader,
        "row_fields": fields,
        "fingerprint": producer.fingerprint(),
        "params_hash": params_hash(parameters),
        "module_version": MODULE_VERSION,
        "training_cutoff": training_cutoff,
        "seconds": float(time.perf_counter() - start),
    }
    return replace(pred, meta=meta)


class ReaderProducer:
    """Fit a built-in or custom reader on the training rows of a representation.

    Args:
        representation: Features aligned with task items.
        reader: A built-in name, a name and factory pair, or a resolved ReaderSpec.
    """

    refit = True

    def __init__(self, representation: Representation, reader: Any) -> None:
        if isinstance(reader, ReaderSpec):
            self.spec = reader
        elif isinstance(reader, str):
            self.spec = resolve_readers([reader])[0]
        elif isinstance(reader, tuple) and len(reader) == 2 and isinstance(reader[0], str):
            self.spec = resolve_readers({reader[0]: reader[1]})[0]
        else:
            raise ValueError(
                "reader must be a built-in name, a (name, factory) pair, or ReaderSpec"
            )
        self.representation = representation

    @property
    def name(self) -> str:
        """Return the representation and reader name."""
        return f"{self.representation.name}/{self.spec.name}"

    @property
    def stage(self) -> str | None:
        """Return the representation's pipeline stage."""
        return self.representation.stage

    def _fit(self, X: Any, y: np.ndarray, split: SplitPlan, seed: int,
             assignment: np.ndarray) -> FoldPredictions:
        """Fit and predict using the split's kept-row index space."""
        kwargs = {"kind": split.design.kind, "seed": seed,
                  "n_classes": split.design.n_classes}
        if split.kind in FOLD_KINDS:
            return out_of_fold(self.spec, X, y, assignment, **kwargs)
        if split.kind == "holdout":
            return fit_predict_holdout(self.spec, X, y, np.flatnonzero(assignment == -1),
                                       np.flatnonzero(assignment == 0), **kwargs)
        raise ValueError("a reader cannot predict on an external split")

    def produce(self, task: Task, split: SplitPlan) -> Predictions:
        """Fit each seed and return predictions with complete provenance.

        Raises:
            ValueError: Task kind, row alignment, or split kind is invalid.
        """
        start = time.perf_counter()
        if task.kind not in ("categorical", "continuous"):
            raise ValueError("a reader requires a categorical or continuous task")
        if self.representation.n_rows != task.n_items:
            raise ValueError("representation rows must align with task items")
        design = split.design
        error = design.unavailable
        per_seed = []
        if error is None:
            if split.kind == "external":
                raise ValueError("a reader cannot predict on an external split")
            X = self.representation.array[design.rows]
            try:
                for seed, assignment in zip(split.seeds, split.assignments, strict=True):
                    fr = self._fit(X, design.y, split, seed, assignment)
                    per_seed.append(SeedPredictions(
                        seed, split.scored_items(seed), assignment[split.scored_positions(seed)],
                        fr.values, np.zeros(len(fr.values), dtype=bool), fr,
                    ))
            except MeasurementUnavailable as exc:
                error = str(exc)
        return _complete(self, task, split, per_seed, error, start, reader=self.spec.name,
                         training_cutoff=self.representation.meta.get("training_cutoff"))

    def refit_values(self, pred: Predictions, y_permuted: np.ndarray) -> list[np.ndarray]:
        """Predict with replacement labels, reusing neighbours for built-in knn.

        Args:
            pred: Successful predictions retaining their original split.
            y_permuted: One label per kept row, including training and test rows.

        Returns:
            Prediction arrays in the order of pred.per_seed.

        Raises:
            ValueError: Predictions are unavailable or have no split, or labels are misaligned.
        """
        if pred.error is not None or pred._split is None:
            raise ValueError("refitting requires successful predictions with a split")
        split = pred._split
        design = split.design
        y_permuted = np.asarray(y_permuted)
        if y_permuted.shape != design.y.shape:
            raise ValueError("y_permuted must have one entry per kept row")
        values = []
        if self.spec.builtin and self.spec.name == "knn":
            predict = holdout_knn_predict if split.kind == "holdout" else knn_predict
            for sp in pred.per_seed:
                values.append(predict(sp.fold_result.neighbors, y_permuted, design.kind,
                                      design.n_classes))
        else:
            X = self.representation.array[design.rows]
            for sp in pred.per_seed:
                assignment = split.assignments[split.seeds.index(sp.seed)]
                values.append(self._fit(X, y_permuted, split, sp.seed, assignment).values)
        return values

    def row_fields(self, task: Task, predictions: Predictions | None = None) -> dict:
        """Return result fields, recording the smallest neighbour count actually used."""
        rep = self.representation
        k = None
        if (self.spec.builtin and self.spec.name == "knn" and predictions is not None
                and predictions.error is None and predictions.per_seed):
            k = int(min(sp.fold_result.neighbors.n_neighbors for sp in predictions.per_seed))
        fields = {
            "representation": rep.name, "stage": rep.stage, "reader": self.spec.name,
            "dim": int(rep.dim), "sparse": bool(rep.sparse), "fit_scope": rep.fit_scope,
            "target_seen_by_pipeline": bool(rep.saw(task.name)),
            "reader_params": json.dumps(reader_params(
                self.spec, task.kind, sparse=rep.sparse, n_neighbors=k,
            ), sort_keys=True),
        }
        fields.update((key, rep.meta[key]) for key in sorted(rep.meta))
        return {key: value.item() if isinstance(value, np.generic) else value
                for key, value in fields.items()}

    def fingerprint(self) -> str:
        """Hash reader identity and the representation's structure and content."""
        return sha12("|".join([
            self.spec.name, factory_name(self.spec.factory) if not self.spec.builtin else "",
            fingerprint(self.representation), content_hash(self.representation.array),
        ]))


class GivenPredictions:
    """Align predictions made elsewhere with task items.

    Args:
        name: Model name.
        predictions: Item-to-value mapping or frame with item_id and prediction columns.
        stage: Optional pipeline stage.
        training_cutoff: Optional description of the training cutoff.
        target_seen: Whether the model pipeline saw this target.
        meta: Additional result fields, copied at construction.
    """

    refit = False

    def __init__(self, name: str, predictions: Mapping | pd.DataFrame, *,
                 stage: str | None = None, training_cutoff: Any = None,
                 target_seen: bool = False, meta: Mapping | None = None) -> None:
        self.name = name
        self.stage = stage
        self.training_cutoff = training_cutoff
        self.target_seen = target_seen
        self.meta = dict(meta) if meta is not None else {}
        self._task_specific = isinstance(predictions, pd.DataFrame) and "task" in predictions
        if isinstance(predictions, pd.DataFrame):
            if not {"item_id", "prediction"} <= set(predictions.columns):
                raise ValueError("predictions frame requires item_id and prediction columns")
            if self._task_specific:
                records = predictions[["task", "item_id", "prediction"]].itertuples(
                    index=False, name=None,
                )
            else:
                records = (
                    (None, item, value) for item, value in
                    predictions[["item_id", "prediction"]].itertuples(index=False, name=None)
                )
        elif isinstance(predictions, Mapping):
            records = ((None, item, value) for item, value in predictions.items())
        else:
            raise ValueError("predictions must be a mapping or DataFrame")
        self._predictions = {}
        for task, item, value in records:
            key = (task, str(item))
            if key in self._predictions:
                raise ValueError(f"duplicate prediction for item {str(item)!r}")
            self._predictions[key] = value

    def produce(self, task: Task, split: SplitPlan) -> Predictions:
        """Align and encode predictions, marking absent and unusable values as missing.

        Raises:
            ValueError: A supplied item is unknown, or a continuous value is not numeric.
        """
        start = time.perf_counter()
        used = {item: value for (name, item), value in self._predictions.items()
                if not self._task_specific or name == task.name}
        unknown = set(used) - set(task.item_ids)
        if unknown:
            raise ValueError(f"unknown prediction item ids: {sorted(unknown)}")
        design = split.design
        error = design.unavailable
        per_seed = []
        if error is None:
            try:
                codes = {}
                if task.kind == "categorical":
                    codes = {label: i for i, label in enumerate(design.classes)}
                    unseen = sorted({str(value) for value in used.values()
                                     if not _is_missing(value)} - set(codes))
                    codes.update((label, design.n_classes + i) for i, label in enumerate(unseen))
                for seed, assignment in zip(split.seeds, split.assignments, strict=True):
                    items = split.scored_items(seed)
                    dtype = {"categorical": np.int64, "continuous": np.float64, "object": object}
                    values = np.empty(len(items), dtype=dtype[task.kind])
                    missing = np.zeros(len(items), dtype=bool)
                    for i, item in enumerate(items):
                        value = used.get(item)
                        absent = _is_missing(value)
                        if not absent and task.kind == "continuous":
                            value = float(value)
                            absent = not np.isfinite(value)
                        if absent:
                            value = {"categorical": 0, "continuous": np.nan, "object": None}[
                                task.kind
                            ]
                        elif task.kind == "categorical":
                            value = codes[str(value)]
                        values[i] = value
                        missing[i] = absent
                    per_seed.append(SeedPredictions(
                        seed, items, assignment[split.scored_positions(seed)],
                        values, missing, None,
                    ))
            except MeasurementUnavailable as exc:
                error = str(exc)
        return _complete(self, task, split, per_seed, error, start, reader=None,
                         training_cutoff=self.training_cutoff, parameters=dict(self.meta))

    def row_fields(self, task: Task, predictions: Predictions | None = None) -> dict:
        """Return fields describing externally supplied predictions."""
        fields = {
            "representation": None, "stage": self.stage, "reader": None, "dim": None,
            "sparse": None, "fit_scope": "external",
            "target_seen_by_pipeline": bool(self.target_seen), "reader_params": None,
        }
        fields.update((key, self.meta[key]) for key in sorted(self.meta))
        return fields

    def fingerprint(self) -> str:
        """Hash model name and supplied records independently of their input order."""
        records = [["" if task is None else str(task), item, value]
                   for (task, item), value in self._predictions.items()]
        records.sort(key=lambda record: (record[0], record[1]))
        return sha12(self.name + "|" + json.dumps(records, sort_keys=True, default=str))
