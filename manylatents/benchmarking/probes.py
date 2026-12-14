"""Fit, save, and apply linear probes without serializing executable estimators."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import issparse

from manylatents.benchmarking.inputs import Representation, _is_missing, sha12
from manylatents.benchmarking.measures import measures_for
from manylatents.benchmarking.producers import Predictions, SeedPredictions, _complete, content_hash
from manylatents.benchmarking.readers import make_estimator
from manylatents.benchmarking.result import MODULE_VERSION, fingerprint
from manylatents.benchmarking.splits import SplitPlan, TargetDesign
from manylatents.benchmarking.tasks import Task
from manylatents.utils.exceptions import MeasurementUnavailable

PROBE_FORMAT = "manylatents.benchmarking/probe@1"


@dataclass
class LinearProbe:
    """Hold fitted scaling and linear coefficients plus their provenance.

    Attributes:
        kind: Categorical or continuous task kind.
        classes: Labels in estimator order, or None for continuous tasks.
        with_mean: Whether the fitted scaler centers features.
        mean: Feature means when centering, otherwise None.
        scale: Feature scales.
        coef: Model coefficients, with one column per feature.
        intercept: Model intercepts.
        record: JSON-compatible training provenance.
        pipeline: Fitted estimator retained only in memory.
    """

    kind: str
    classes: tuple[str, ...] | None
    with_mean: bool
    mean: np.ndarray | None
    scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    record: dict
    pipeline: Any = field(default=None, repr=False, compare=False)

    def predict(self, X: Any) -> np.ndarray:
        """Apply the stored scaler and coefficients.

        Args:
            X: Dense or sparse feature matrix with the fitted number of columns.

        Returns:
            String class labels or continuous predictions in row order.

        Raises:
            ValueError: The feature matrix has an incompatible shape.
        """
        X = X if issparse(X) else np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.coef.shape[1]:
            raise ValueError(f"features must have {self.coef.shape[1]} columns")
        if self.mean is not None:
            dense = X.toarray() if issparse(X) else X
            scaled = (dense - self.mean) / self.scale
        elif issparse(X):
            scaled = X.multiply(1.0 / self.scale).tocsr()
        else:
            scaled = X / self.scale
        z = np.asarray(scaled @ self.coef.T + self.intercept)
        if self.kind == "categorical":
            index = np.argmax(z, axis=1) if len(self.classes) > 2 else (z[:, 0] > 0).astype(int)
            return np.array(self.classes, dtype=object)[index]
        return z[:, 0] if self.coef.shape[0] == 1 else z

    def save(self, path: str | Path) -> dict[str, Path]:
        """Write numeric arrays and a flat JSON description.

        Args:
            path: Base path without a suffix.

        Returns:
            Paths to the npz and json files.
        """
        paths = {suffix: Path(f"{path}.{suffix}") for suffix in ("npz", "json")}
        arrays = {"scale": self.scale, "coef": self.coef, "intercept": self.intercept}
        if self.mean is not None:
            arrays["mean"] = self.mean
        np.savez(paths["npz"], **arrays)
        description = {**self.record, "kind": self.kind, "with_mean": bool(self.with_mean),
                       "classes": list(self.classes) if self.classes is not None else None}
        paths["json"].write_text(
            json.dumps(description, sort_keys=True, indent=2), encoding="utf-8"
        )
        return paths

    @classmethod
    def load(cls, path: str | Path) -> LinearProbe:
        """Load a probe using numeric arrays without pickle.

        Args:
            path: Base path without a suffix.

        Returns:
            A probe with no in-memory pipeline.

        Raises:
            ValueError: The saved format is unsupported.
        """
        with open(f"{path}.json", encoding="utf-8") as handle:
            record = json.load(handle)
        if record.get("format") != PROBE_FORMAT:
            raise ValueError("unsupported probe format")
        kind = record.pop("kind")
        with_mean = record.pop("with_mean")
        classes = record.pop("classes")
        with np.load(f"{path}.npz", allow_pickle=False) as arrays:
            return cls(kind, tuple(classes) if classes is not None else None, with_mean,
                       arrays["mean"] if "mean" in arrays else None, arrays["scale"],
                       arrays["coef"], arrays["intercept"], record)


def fit_linear_probe(representation: Representation, task: Task, split: SplitPlan, *,
                     seed: int | None = None, fold: int = 0) -> LinearProbe:
    """Fit a linear probe using only the selected training items.

    Args:
        representation: Features in task order.
        task: Categorical or continuous task.
        split: Split identifying the training items.
        seed: Split seed, defaulting to its first seed.
        fold: Held-out fold.

    Returns:
        A fitted probe retaining its estimator pipeline in memory.

    Raises:
        ValueError: The split, task kind, design, or row alignment is invalid.
    """
    if split.kind == "external":
        raise ValueError("a linear probe cannot fit on an external split")
    if task.kind not in ("categorical", "continuous"):
        raise ValueError("a linear probe requires a categorical or continuous task")
    if split.design.unavailable is not None:
        raise ValueError(split.design.unavailable)
    if representation.n_rows != task.n_items:
        raise ValueError("representation rows must align with task items")
    seed = split.seeds[0] if seed is None else seed
    items = split.train_items(seed, fold)
    train_positions = [task.index[item] for item in items]
    kept_positions = {item: i for i, item in enumerate(split.item_ids)}
    design = split.design
    labels = design.y[[kept_positions[item] for item in items]]
    pipe = make_estimator("linear", task.kind, seed, sparse=representation.sparse)
    pipe.fit(representation.array[train_positions], labels)
    scaler, model = pipe.named_steps["scale"], pipe.named_steps["model"]
    with_mean = bool(scaler.with_mean)
    classes = (tuple(str(design.classes[c]) for c in model.classes_)
               if task.kind == "categorical" else None)
    record = {
        "task": task.name, "split_id": split.split_id, "seed": int(seed), "fold": int(fold),
        "fingerprint": fingerprint(representation),
        "content_hash": content_hash(representation.array), "dim": int(representation.dim),
        **{key: representation.meta.get(key) for key in ("model", "layer", "pooling")},
        "measures": [m.name for m in measures_for(task.kind)],
        "module_version": MODULE_VERSION, "format": PROBE_FORMAT,
    }
    return LinearProbe(
        task.kind, classes, with_mean,
        np.asarray(scaler.mean_, dtype=np.float64) if with_mean else None,
        np.asarray(scaler.scale_, dtype=np.float64),
        np.atleast_2d(model.coef_).astype(np.float64),
        np.atleast_1d(model.intercept_).astype(np.float64), record, pipe,
    )


def _encode(raw: np.ndarray, design: TargetDesign) -> tuple[np.ndarray, np.ndarray]:
    """Encode predicted labels or numbers and mark missing values."""
    categorical = design.kind == "categorical"
    codes = {}
    if categorical:
        codes = {label: i for i, label in enumerate(design.classes)}
        unseen = sorted({str(value) for value in raw if not _is_missing(value)} - set(codes))
        codes.update((label, design.n_classes + i) for i, label in enumerate(unseen))
    values = np.empty(len(raw), dtype=np.int64 if categorical else np.float64)
    missing = np.zeros(len(raw), dtype=bool)
    for i, value in enumerate(raw):
        absent = _is_missing(value)
        if not absent and not categorical:
            value = float(value)
            absent = not np.isfinite(value)
        if absent:
            value = 0 if categorical else np.nan
        elif categorical:
            value = codes[str(value)]
        values[i], missing[i] = value, absent
    return values, missing


class LoadedProbe:
    """Apply a saved probe to a representation without refitting.

    Args:
        path: Saved probe base path without a suffix.
        representation: Features aligned with the task to predict.
        name: Optional producer name.
    """

    refit = False

    def __init__(self, path: str | Path, representation: Representation, *,
                 name: str | None = None) -> None:
        self.path = Path(path)
        self.probe = LinearProbe.load(path)
        self.representation = representation
        record = self.probe.record
        if representation.dim != record["dim"]:
            raise ValueError(
                f"representation {representation.name!r} has dim {representation.dim}; "
                f"the probe was fitted on dim {record['dim']}"
            )
        self.name = (name if name is not None
                     else f"probe:{record['model'] or 'probe'}/{record['layer']}")

    @property
    def stage(self) -> str:
        """Return the representation's pipeline stage."""
        return self.representation.stage

    def produce(self, task: Task, split: SplitPlan) -> Predictions:
        """Predict scored items and attach training provenance.

        Args:
            task: Task defining item order and the prediction kind.
            split: External split defining scored items.

        Returns:
            Encoded predictions, or the measurement unavailability reason.

        Raises:
            ValueError: The split, task kind, or row alignment is incompatible.
        """
        start = time.perf_counter()
        if split.kind != "external":
            raise ValueError("a loaded probe predicts only on an external split")
        if task.kind != self.probe.kind:
            raise ValueError("task kind must equal the probe kind")
        rep = self.representation
        if rep.n_rows != task.n_items:
            raise ValueError("representation rows must align with task items")
        error = split.design.unavailable
        per_seed = []
        if error is None:
            try:
                for seed, assignment in zip(split.seeds, split.assignments, strict=True):
                    items = split.scored_items(seed)
                    raw = self.probe.predict(rep.array[[task.index[item] for item in items]])
                    values, missing = _encode(raw, split.design)
                    per_seed.append(SeedPredictions(
                        seed, items, assignment[split.scored_positions(seed)],
                        values, missing, None,
                    ))
            except MeasurementUnavailable as exc:
                error = str(exc)
        pred = _complete(self, task, split, per_seed, error, start, reader=None,
                         training_cutoff=rep.meta.get("training_cutoff"),
                         parameters=self.probe.record)
        return replace(pred, meta={**pred.meta, "training_split_id": self.probe.record["split_id"]})

    def row_fields(self, task: Task, predictions: Predictions | None = None) -> dict:
        """Return representation fields followed by sorted representation metadata."""
        rep = self.representation
        fields = {
            "representation": rep.name, "stage": rep.stage, "reader": None,
            "dim": int(rep.dim), "sparse": bool(rep.sparse), "fit_scope": rep.fit_scope,
            "target_seen_by_pipeline": bool(rep.saw(task.name)), "reader_params": None,
        }
        fields.update((key, rep.meta[key]) for key in sorted(rep.meta))
        return {key: value.item() if isinstance(value, np.generic) else value
                for key, value in fields.items()}

    def fingerprint(self) -> str:
        """Hash the saved record and the representation's structure and content."""
        return sha12("probe|" + json.dumps(self.probe.record, sort_keys=True, default=str)
                     + "|" + fingerprint(self.representation)
                     + "|" + content_hash(self.representation.array))


def save_knn_reference(path: str | Path, *, representation: Representation, split: SplitPlan,
                       seed: int, fold: int = 0, n_neighbors: int = 15) -> Path:
    """Write a nearest-neighbor reference without feature or target values.

    Args:
        path: Exact destination path.
        representation: Training features whose hashes will be recorded.
        split: Split identifying the training items.
        seed: Split seed.
        fold: Held-out fold.
        n_neighbors: Requested number of neighbors.

    Returns:
        The destination path.

    Raises:
        ValueError: The split is external.
    """
    if split.kind == "external":
        raise ValueError("a knn reference requires a training split")
    record = {
        "format": "manylatents.benchmarking/knn_reference@1", "task": split.task,
        "fingerprint": fingerprint(representation),
        "content_hash": content_hash(representation.array), "dim": int(representation.dim),
        "split_id": split.split_id, "seed": int(seed), "fold": int(fold),
        "train_items": list(split.train_items(seed, fold)), "n_neighbors": int(n_neighbors),
    }
    path = Path(path)
    path.write_text(json.dumps(record, sort_keys=True, indent=2), encoding="utf-8")
    return path
