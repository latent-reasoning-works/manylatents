"""Producers: predictions for the test items of a split (G3a of the benchmarking plan).

This module is a stub. Its names exist so that the red tests import; each raises
``NotImplementedError`` until G3a builds it.
"""
from __future__ import annotations


def _todo(name):
    raise NotImplementedError(f"{name} comes in G3a")


class Producer:
    """The producer protocol (G3a)."""

    def __init__(self, *args, **kwargs):
        _todo("Producer")


class SeedPredictions:
    """The predictions of one seed (G3a)."""

    def __init__(self, *args, **kwargs):
        _todo("SeedPredictions")


class Predictions:
    """The predictions of one producer on one task and split (G3a)."""

    def __init__(self, *args, **kwargs):
        _todo("Predictions")


class ReaderProducer:
    """A built-in or custom reader fitted on a representation (G3a)."""

    def __init__(self, *args, **kwargs):
        _todo("ReaderProducer")


class GivenPredictions:
    """Predictions made elsewhere, by item id (G3a)."""

    def __init__(self, *args, **kwargs):
        _todo("GivenPredictions")


def params_hash(obj):
    """The hash of a parameter object (G3a)."""
    _todo("params_hash")


def content_hash(array):
    """The SHA-256 of an array's content (G3a)."""
    _todo("content_hash")
