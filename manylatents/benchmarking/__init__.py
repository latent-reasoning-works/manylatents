"""Benchmark representations of the same rows against targets (v0.1). It imports no torch."""
from __future__ import annotations

from manylatents.benchmarking.inputs import Representation, Target
from manylatents.benchmarking.probes import (
    LinearProbe,
    LoadedProbe,
    fit_linear_probe,
    save_knn_reference,
)
from manylatents.benchmarking.producers import (
    GivenPredictions,
    Predictions,
    Producer,
    ReaderProducer,
    SeedPredictions,
)
from manylatents.benchmarking.result import (
    COMPARISON_FIELDS,
    COMPARISON_SCHEMA,
    MANIFEST_SCHEMA,
    MODULE_VERSION,
    ROW_FIELDS,
    ROW_SCHEMA,
    BenchmarkResult,
)
from manylatents.benchmarking.run import run_benchmark
from manylatents.benchmarking.scores import (
    SCORE_FIELDS,
    SCORE_SCHEMA,
    ExternalMeasure,
    ExternalScores,
    ScoreTable,
    SuccessRule,
    score,
)
from manylatents.benchmarking.sources import BenchmarkSource, LoadedBenchmark, TableSource
from manylatents.benchmarking.splits import SplitPlan, external_split, holdout_split, make_splits
from manylatents.benchmarking.stats import Primary, merge_scores, summarize
from manylatents.benchmarking.suite import Suite, run_suite
from manylatents.benchmarking.tasks import Task

__all__ = ["Representation", "Target", "run_benchmark", "BenchmarkResult", "ROW_SCHEMA",
           "COMPARISON_SCHEMA", "MANIFEST_SCHEMA", "ROW_FIELDS", "COMPARISON_FIELDS",
           "MODULE_VERSION", "Task", "SplitPlan", "make_splits", "holdout_split",
           "external_split", "Producer", "Predictions", "SeedPredictions", "ReaderProducer",
           "GivenPredictions", "LinearProbe", "fit_linear_probe", "LoadedProbe",
           "save_knn_reference", "ScoreTable", "score", "SCORE_SCHEMA", "SCORE_FIELDS",
           "ExternalMeasure", "ExternalScores", "SuccessRule", "BenchmarkSource",
           "LoadedBenchmark", "TableSource", "Primary", "summarize", "merge_scores",
           "Suite", "run_suite"]
