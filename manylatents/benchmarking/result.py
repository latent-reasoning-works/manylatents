"""The result of ``manylatents.benchmarking``: schemas, field lists, ids, the manifest, the writer.

A benchmark gives long rows (one per representation, target, reader and measure; schema
``ROW_SCHEMA``), paired comparisons (``COMPARISON_SCHEMA``) and a manifest
(``MANIFEST_SCHEMA``). ``BenchmarkResult.write`` writes them as ``results.csv``,
``comparisons.csv`` and ``manifest.json``. ``anonymized`` replaces target names and class labels
by their sha12 and drops the representation metadata.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import scipy
import sklearn

import manylatents
from manylatents.benchmarking.inputs import Representation, sha12

if TYPE_CHECKING:
    from manylatents.benchmarking.scores import ScoreTable

MODULE_VERSION = "0.1.0"
ROW_SCHEMA = "manylatents.benchmarking/row@1"
COMPARISON_SCHEMA = "manylatents.benchmarking/comparison@1"
MANIFEST_SCHEMA = "manylatents.benchmarking/manifest@1"
ROW_FIELDS: tuple[str, ...] = (
    "benchmark_id",
    "cell_id",
    "representation",
    "stage",
    "target",
    "target_kind",
    "target_role",
    "target_source",
    "reader",
    "measure",
    "primary",
    "value",
    "ci_low",
    "ci_high",
    "se",
    "chance",
    "higher_is_better",
    "status",
    "note",
    "null_mean",
    "null_sd",
    "null_quantile",
    "null_unit",
    "n_permutations",
    "exact",
    "p_value",
    "min_attainable_p",
    "alpha",
    "margin",
    "decision",
    "null_note",
    "n_rows",
    "n_rows_removed",
    "n_groups",
    "n_classes",
    "min_class_count",
    "groups_per_class_min",
    "unreachable_classes",
    "n_rows_unreachable",
    "fold_scheme",
    "folds",
    "seeds",
    "split_id",
    "interval_note",
    "dim",
    "sparse",
    "fit_scope",
    "target_seen_by_pipeline",
    "reader_params",
    "module_version",
    "seconds",
    "producer",
    "stratum",
    "null_kind",
)
COMPARISON_FIELDS: tuple[str, ...] = (
    "benchmark_id",
    "pair_id",
    "comparison",
    "cell_id_a",
    "cell_id_b",
    "target",
    "target_kind",
    "target_role",
    "target_source",
    "measure",
    "primary",
    "representation_a",
    "stage_a",
    "reader_a",
    "descriptive_a",
    "representation_b",
    "stage_b",
    "reader_b",
    "descriptive_b",
    "value_a",
    "value_b",
    "difference",
    "ci_low",
    "ci_high",
    "se",
    "higher_is_better",
    "status",
    "note",
    "n_boot",
    "interval_note",
    "split_id",
    "module_version",
    "producer_a",
    "producer_b",
    "stratum",
)


def _plain(value: Any) -> Any:
    """Return a copy of ``value`` with plain containers and no numpy scalars.

    A mapping becomes a new dict, a list or tuple a new list, and a numpy scalar its
    ``.item()``. Other values are returned as they are.
    """
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def cell_id(representation: str, target: str, reader: str, measure: str) -> str:
    """Return a stable identifier for one evaluation cell.

    Args:
        representation: Representation name.
        target: Target name.
        reader: Reader name.
        measure: Measure name.

    Returns:
        The first 12 hexadecimal SHA-256 digits of the unit-separated names.
    """
    return sha12("\x1f".join((representation, target, reader, measure)))


def pair_id(comparison: str, cell_id_a: str, cell_id_b: str) -> str:
    """Return a stable identifier for an ordered comparison.

    Args:
        comparison: Comparison name.
        cell_id_a: Identifier of the first cell.
        cell_id_b: Identifier of the second cell.

    Returns:
        The first 12 hexadecimal SHA-256 digits of the pipe-separated inputs.
    """
    return sha12(f"{comparison}|{cell_id_a}|{cell_id_b}")


def fingerprint(rep: Representation) -> str:
    """Hash the shape, dtype, and storage format of a representation.

    Args:
        rep: Representation whose structural properties are hashed.

    Returns:
        A full hexadecimal SHA-256 digest, independent of array values.
    """
    shape = [int(size) for size in rep.array.shape]
    storage = "csr" if rep.sparse else "dense"
    return hashlib.sha256(f"{shape}|{rep.array.dtype}|{storage}".encode()).hexdigest()


def _versions() -> dict:
    """Return the package and runtime versions recorded by manifests."""
    return {
        "manylatents": manylatents.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }


_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _provenance() -> dict:
    """Return when, from which code and lock, and on what machine a benchmark ran.

    These fields do not enter the benchmark id: two runs of one benchmark share the id and
    differ here. A judge reads ``run_at`` and ``code_commit`` to check that a question was
    registered before the run.
    """
    import datetime as _dt
    import subprocess

    root = Path(manylatents.__file__).resolve().parent.parent
    commit = dirty = None
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=5, check=True).stdout.strip() or None
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain",
                                 "--untracked-files=no"], capture_output=True, text=True,
                                timeout=5, check=True).stdout
        dirty = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        commit = dirty = None
    lock = root / "uv.lock"
    return {
        "run_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "code_commit": commit,
        "code_dirty": dirty,
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        "hardware": {
            "machine": platform.machine(),
            "system": platform.system(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "threads": {name: os.environ.get(name) for name in _THREAD_VARS},
        },
    }


def build_manifest(*, arguments: dict, representations: Sequence[Representation],
                   targets: Sequence[dict], subsample: dict | None) -> dict:
    """Build a manifest with versions and a stable benchmark identifier.

    Args:
        arguments: Benchmark arguments to copy into plain types.
        representations: Representations in their input order.
        targets: Target descriptions to copy into plain types.
        subsample: Optional subsampling description to copy into plain types.

    Returns:
        A new manifest dictionary suitable for JSON serialization.
    """
    manifest = {
        "schemas": {
            "row": ROW_SCHEMA,
            "comparison": COMPARISON_SCHEMA,
            "manifest": MANIFEST_SCHEMA,
        },
        "benchmark_id": None,
        "module_version": MODULE_VERSION,
        "anonymized": False,
        "versions": _versions(),
        "provenance": _provenance(),
        "arguments": _plain(arguments),
        "representations": [
            {
                "name": rep.name,
                "stage": rep.stage,
                "shape": [int(size) for size in rep.array.shape],
                "dtype": str(rep.array.dtype),
                "sparse": bool(rep.sparse),
                "fingerprint": fingerprint(rep),
                "fit_scope": rep.fit_scope,
                "target_seen_by_pipeline": (
                    True if rep.target_seen_by_pipeline is True
                    else sorted(rep.target_seen_by_pipeline)
                ),
                "meta": dict(rep.meta),
            }
            for rep in representations
        ],
        "targets": [_plain(target) for target in targets],
        "subsample": _plain(subsample),
    }
    manifest["benchmark_id"] = benchmark_id(manifest)
    return manifest


def benchmark_id(manifest: dict) -> str:
    """Hash the defining fields of a benchmark manifest.

    Args:
        manifest: Manifest containing the five benchmark definition fields.

    Returns:
        The first 12 hexadecimal SHA-256 digits of the sorted JSON definition.
    """
    keys = ("module_version", "arguments", "representations", "targets", "subsample")
    return sha12(json.dumps({key: manifest[key] for key in keys}, sort_keys=True))


def anonymized(rows: list[dict], comparisons: list[dict],
               manifest: dict) -> tuple[list[dict], list[dict], dict]:
    """Copy results, hash target names and class labels, and remove metadata.

    Args:
        rows: Result rows whose extra metadata fields will be dropped.
        comparisons: Comparison rows whose target names will be hashed.
        manifest: Manifest to deep-copy before anonymizing its descriptions.

    Returns:
        New rows, comparisons, and manifest with the benchmark identifier unchanged.
    """
    new_rows = []
    for row in rows:
        new_row = {key: row[key] for key in ROW_FIELDS if key in row}
        if isinstance(new_row.get("target"), str):
            new_row["target"] = sha12(new_row["target"])
        labels = new_row.get("unreachable_classes")
        if isinstance(labels, str):
            new_row["unreachable_classes"] = json.dumps(
                [sha12(str(label)) for label in json.loads(labels)]
            )
        new_rows.append(new_row)

    new_comparisons = []
    for comparison in comparisons:
        new_comparison = dict(comparison)
        if isinstance(new_comparison.get("target"), str):
            new_comparison["target"] = sha12(new_comparison["target"])
        new_comparisons.append(new_comparison)

    new_manifest = copy.deepcopy(manifest)
    for target in new_manifest["targets"]:
        if isinstance(target.get("name"), str):
            target["name"] = sha12(target["name"])
        for key in ("removed_classes", "unreachable_classes"):
            if isinstance(target.get(key), list):
                target[key] = [sha12(str(label)) for label in target[key]]
    for rep in new_manifest["representations"]:
        seen = rep.get("target_seen_by_pipeline")
        if isinstance(seen, list):
            rep["target_seen_by_pipeline"] = [sha12(name) for name in seen]
        rep.pop("meta", None)
    subsample = new_manifest.get("subsample")
    if subsample is not None and isinstance(subsample.get("stratified_by"), str):
        subsample["stratified_by"] = sha12(subsample["stratified_by"])
    new_manifest["anonymized"] = True
    return new_rows, new_comparisons, new_manifest


@dataclass
class BenchmarkResult:
    """Hold the results and descriptions of one benchmark run.

    Attributes:
        rows: Evaluation result rows.
        comparisons: Comparisons between evaluation cells.
        manifest: Benchmark definition and execution descriptions.
        scores: Optional source score table. It holds the target values, so ``write`` writes it
            only with ``include_scores=True``, and never with ``anonymize=True``.
    """

    rows: list[dict]
    comparisons: list[dict]
    manifest: dict
    scores: ScoreTable | None = None

    def write(self, folder: str | os.PathLike, anonymize: bool = False,
              include_scores: bool = False) -> dict[str, Path]:
        """Write results.csv, comparisons.csv, and manifest.json, replacing existing files.

        Args:
            folder: Destination directory, created with any missing parents.
            anonymize: Whether to write anonymized copies of the results.
            include_scores: Whether to also write the score table (with the target values) to
                ``scores/``. Refused with ``anonymize=True``.

        Returns:
            Paths keyed by results, comparisons, manifest, and optionally scores.
        """
        if anonymize and include_scores:
            raise ValueError("include_scores writes the target values; it cannot anonymize")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if anonymize:
            rows, comparisons, manifest = anonymized(self.rows, self.comparisons, self.manifest)
        else:
            rows, comparisons, manifest = self.rows, self.comparisons, self.manifest
        paths = {
            "results": folder / "results.csv",
            "comparisons": folder / "comparisons.csv",
            "manifest": folder / "manifest.json",
        }
        meta_keys = {key for row in rows for key in row if key not in ROW_FIELDS}
        # dtype=object keeps each value as it is: an int column that holds None would
        # otherwise become float64 and write 19 as "19.0".
        pd.DataFrame(rows, columns=[*ROW_FIELDS, *sorted(meta_keys)], dtype=object).to_csv(
            paths["results"], index=False
        )
        pd.DataFrame(comparisons, columns=list(COMPARISON_FIELDS), dtype=object).to_csv(
            paths["comparisons"], index=False
        )
        with open(paths["manifest"], "w", encoding="utf-8") as handle:
            # allow_nan=False: a NaN or an infinity raises instead of writing a non-JSON token.
            handle.write(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
        if include_scores and self.scores is not None:
            self.scores.write(folder / "scores")
            paths["scores"] = folder / "scores"
        return paths
