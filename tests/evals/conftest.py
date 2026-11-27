"""Synthetic data for the manylatents.evals tests: seeded, at most 3,000 rows, no network."""
from types import SimpleNamespace

import numpy as np
import pytest


def make_blobs(n=600, n_classes=3, dim=10, separation=6.0, seed=0):
    """Gaussian classes. Returns X (n, dim) float64 and y, an object array of 'c0'..'c{K-1}'."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_classes, dim)) * separation
    codes = rng.permutation(np.arange(n) % n_classes)
    X = centers[codes] + rng.normal(size=(n, dim))
    return X, np.array([f"c{k}" for k in codes], dtype=object)


def make_noise(n=600, dim=10, seed=1):
    return np.random.default_rng(seed).normal(size=(n, dim))


def make_groups(n, n_groups, seed=2):
    """Near-equal groups 'g0'..: row i is in group i % n_groups, then the rows are shuffled."""
    ids = np.random.default_rng(seed).permutation(np.arange(n) % n_groups)
    return np.array([f"g{g}" for g in ids], dtype=object)


def make_grouped_classes(n_groups=6, rows_per_group=40, n_classes=2, dim=8, separation=6.0,
                         seed=0):
    """A target constant within each group: group g has class g % n_classes.
    Returns X, y ('c0'..), groups ('g0'..)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_classes, dim)) * separation
    group_of_row = np.repeat(np.arange(n_groups), rows_per_group)
    codes = (np.arange(n_groups) % n_classes)[group_of_row]
    offsets = 0.5 * rng.normal(size=(n_groups, dim))
    X = centers[codes] + offsets[group_of_row] + rng.normal(size=(codes.size, dim))
    y = np.array([f"c{k}" for k in codes], dtype=object)
    groups = np.array([f"g{g}" for g in group_of_row], dtype=object)
    return X, y, groups


@pytest.fixture
def synth():
    return SimpleNamespace(blobs=make_blobs, noise=make_noise, groups=make_groups,
                           grouped_classes=make_grouped_classes)
