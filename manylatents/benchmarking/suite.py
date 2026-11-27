"""Suites: plain data with a digest, and ``run_suite`` (G6b of the benchmarking plan).

This module is a stub. Its names exist so that the red tests import; each raises
``NotImplementedError`` until G6b builds it.
"""
from __future__ import annotations


class Suite:
    """Tasks, producers, measures, a primary, split specs and options (G6b)."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Suite comes in G6b")


def run_suite(suite, *, external=None):
    """Run a suite (G6b)."""
    raise NotImplementedError("run_suite comes in G6b")
