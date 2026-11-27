"""Saved linear probes and the kNN reference (G3b of the benchmarking plan).

This module is a stub. Its names exist so that the red tests import; each raises
``NotImplementedError`` until G3b builds it.
"""
from __future__ import annotations


def _todo(name):
    raise NotImplementedError(f"{name} comes in G3b")


class LinearProbe:
    """A fitted linear probe that saves as npz and json (G3b)."""

    def __init__(self, *args, **kwargs):
        _todo("LinearProbe")

    @classmethod
    def load(cls, path):
        _todo("LinearProbe.load")


def fit_linear_probe(representation, task, split, *, seed=None, fold=0):
    """Fit a linear probe on the train items of a split (G3b)."""
    _todo("fit_linear_probe")


class LoadedProbe:
    """A saved linear probe applied to a representation; a producer (G3b)."""

    def __init__(self, *args, **kwargs):
        _todo("LoadedProbe")


def save_knn_reference(path, *, representation, split, seed, fold=0, n_neighbors=15):
    """Write the JSON reference of a kNN probe (G3b)."""
    _todo("save_knn_reference")
