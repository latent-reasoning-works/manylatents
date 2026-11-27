"""Benchmark sources: a reference table format (G4c of the benchmarking plan).

This module is a stub. Its names exist so that the red tests import; each raises
``NotImplementedError`` until G4c builds it.
"""
from __future__ import annotations


def _todo(name):
    raise NotImplementedError(f"{name} comes in G4c")


class BenchmarkSource:
    """The source protocol (G4c)."""

    def __init__(self, *args, **kwargs):
        _todo("BenchmarkSource")


class LoadedBenchmark:
    """Tasks, splits, producers and external scores loaded by a source (G4c)."""

    def __init__(self, *args, **kwargs):
        _todo("LoadedBenchmark")


class TableSource:
    """One CSV of tasks, items, truths and predictions (G4c)."""

    def __init__(self, *args, **kwargs):
        _todo("TableSource")
