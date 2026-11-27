"""Benchmark representations of the same rows against targets (v0.1). It imports no torch."""
from manylatents.evals.inputs import Representation, Target
from manylatents.evals.result import (
    COMPARISON_FIELDS,
    COMPARISON_SCHEMA,
    MANIFEST_SCHEMA,
    MODULE_VERSION,
    ROW_FIELDS,
    ROW_SCHEMA,
    BenchmarkResult,
)
from manylatents.evals.run import run_benchmark

__all__ = ["Representation", "Target", "run_benchmark", "BenchmarkResult", "ROW_SCHEMA",
           "COMPARISON_SCHEMA", "MANIFEST_SCHEMA", "ROW_FIELDS", "COMPARISON_FIELDS",
           "MODULE_VERSION"]
