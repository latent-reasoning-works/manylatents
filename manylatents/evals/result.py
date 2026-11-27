"""The result of ``manylatents.evals``: schemas, field lists, ids, the manifest, the writer.

Stub module: every function raises ``NotImplementedError`` until it is built. The two field
lists are empty placeholders until they are built.
"""
from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from manylatents.evals.inputs import Representation

MODULE_VERSION = "0.1.0"
ROW_SCHEMA = "manylatents.evals/row@1"
COMPARISON_SCHEMA = "manylatents.evals/comparison@1"
MANIFEST_SCHEMA = "manylatents.evals/manifest@1"
ROW_FIELDS: tuple[str, ...] = ()
COMPARISON_FIELDS: tuple[str, ...] = ()


def _todo(name: str) -> NotImplementedError:
    return NotImplementedError(f"manylatents.evals.result.{name} is not built yet")


def cell_id(representation: str, target: str, reader: str, measure: str) -> str:
    """sha12 of the four names joined by the unit separator."""
    raise _todo("cell_id")


def pair_id(comparison: str, cell_id_a: str, cell_id_b: str) -> str:
    """sha12 of ``f"{comparison}|{cell_id_a}|{cell_id_b}"``."""
    raise _todo("pair_id")


def fingerprint(rep: Representation) -> str:
    """The full sha256 hex of the shape, the dtype and the format of a representation."""
    raise _todo("fingerprint")


def build_manifest(*, arguments: dict, representations: Sequence[Representation],
                   targets: Sequence[dict], subsample: dict | None) -> dict:
    """The manifest dict, with plain JSON types only."""
    raise _todo("build_manifest")


def benchmark_id(manifest: dict) -> str:
    """sha12 of the JSON of the manifest definition."""
    raise _todo("benchmark_id")


def anonymized(rows: list[dict], comparisons: list[dict],
               manifest: dict) -> tuple[list[dict], list[dict], dict]:
    """New rows, comparisons and manifest with target names and class labels hashed."""
    raise _todo("anonymized")


@dataclass
class BenchmarkResult:
    """The rows, the comparisons and the manifest of one benchmark run."""

    rows: list[dict]
    comparisons: list[dict]
    manifest: dict

    def write(self, folder: str | os.PathLike, anonymize: bool = False) -> dict[str, Path]:
        """Write results.csv, comparisons.csv and manifest.json into ``folder``."""
        raise _todo("BenchmarkResult.write")
