"""scReebTower wrapper contracts and acceptance tests."""
import random
import sys
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_module
from hydra.utils import instantiate

from manylatents.algorithms import latent
from manylatents.algorithms.latent.latent_module_base import LatentModule
from manylatents.api import run


# Group A: no optional package required.
@pytest.fixture
def fake_tower(monkeypatch):
    package = ModuleType("sc_reeb_tower")

    def simplify(X, **kwargs):
        assignment = np.resize([0, 1, 0, 3, 1], len(X))
        return {"simplified": {
            "nodes": [{"id": i} for i in (0, 3, 8, 12)],
            "edges": [(0, 1), (0, 1), (1, 2)],
            "point_assignment": assignment,
            "node_points": [np.flatnonzero(assignment == i) for i in range(4)],
            "node_support_points": [[0], [1], [1, 2], [2]],
        }}

    package.scReebTower = Mock(side_effect=simplify)
    monkeypatch.setitem(sys.modules, "sc_reeb_tower", package)
    return package.scReebTower


def test_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "sc_reeb_tower", None)
    module = latent.get_algorithm("screebtower")()
    with pytest.raises(ImportError, match=(
        r"uv add git\+https://github.com/KrishnaswamyLab/scReebTower\.git"
        r"@20ef869c1996d2ff0e4849f6f63f5fd70e0b801f"
    )):
        module.fit(np.arange(5)[:, None])


@pytest.mark.parametrize("neighbors, expected", [(None, 30), (11, 11)])
def test_config_and_registry(fake_tower, neighbors, expected):
    overrides = ["algorithms/latent=screebtower", "seed=17"]
    if neighbors is not None:
        overrides.append(f"neighborhood_size={neighbors}")
    with initialize_config_module(config_module="manylatents.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=overrides)
        module = instantiate(cfg.algorithms.latent)
    assert isinstance(module, LatentModule)
    assert type(module) is latent.get_algorithm("screebtower") is latent.ScReebTowerModule
    assert "sc_reeb_tower" in latent.list_algorithms()
    assert module.init_seed == 17
    assert module.max_N == 5000
    assert module.neighborhood_size == neighbors
    x = np.arange(40)[:, None]
    module.fit(x)
    fake_tower.assert_called_once_with(
        X=x, k=expected, t=0, k_smooth=None, smoothing_mode="fixed_operator", ell=None,
        diffusion_eigen_index=1, filter_method="diffusion_eigenfunction", precision=1.0,
        return_point_assignment=True,
    )


def test_forwards_options(fake_tower):
    options = dict(t="auto", k_smooth=2, smoothing_mode="condensation", ell="auto",
                   diffusion_eigen_index=2, filter_method="rooted_potential_distance", precision=0.4)
    x = np.arange(5)[:, None]
    latent.ScReebTowerModule(neighborhood_size=2, **options).fit(x)
    fake_tower.assert_called_once_with(X=x, k=2, return_point_assignment=True, **options)


def test_membership_and_transform(fake_tower):
    x = torch.arange(10, dtype=torch.float64).reshape(5, 2)
    module = latent.ScReebTowerModule()
    with pytest.raises(RuntimeError):
        module.transform(x)
    with pytest.raises(RuntimeError):
        module.adjacency()
    membership = module.fit_transform(x)
    assert fake_tower.call_args.kwargs["k"] == 3
    np.testing.assert_array_equal(fake_tower.call_args.kwargs["X"], x.numpy())
    assert membership.dtype == x.dtype
    torch.testing.assert_close(membership, torch.eye(4, dtype=x.dtype)[[0, 1, 0, 3, 1]])
    torch.testing.assert_close(module.transform(x.clone()), membership)
    with pytest.raises(NotImplementedError, match="transductive"):
        module.transform(x.flip(0))
    np.testing.assert_array_equal(module.node_coordinates, [[2, 3], [5, 6], [3, 4], [6, 7]])
    np.testing.assert_array_equal(module.adjacency(), [
        [0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0],
    ])


def test_multigraph_through_run(fake_tower):
    result = run(input_data=np.arange(10).reshape(5, 2).astype(float), algorithm="screebtower")
    assert result["structural_summary"] == {
        "n_nodes": 4, "n_edges": 3, "n_loops": 1, "n_components": 2,
        "n_branch_points": 1, "n_endpoints": 1, "degree_sequence": [3, 2, 1, 0],
    }
    np.testing.assert_array_equal(result["subsample_indices"], np.arange(5))
    edges = result["multigraph_edges"]
    assert edges.dtype == np.int64
    np.testing.assert_array_equal(edges, [[0, 1], [0, 1], [1, 2]])
    graph = result["graph"]
    np.testing.assert_array_equal(graph["edges"], edges)
    np.testing.assert_array_equal(graph["edge_weights"], np.ones(3))
    np.testing.assert_array_equal(graph["node_ids"], np.arange(4))
    np.testing.assert_array_equal(graph["node_coordinates"], result["node_coordinates"])


def test_negative_assignment(fake_tower):
    x = np.arange(5)[:, None]
    result = fake_tower.side_effect(x)
    result["simplified"]["point_assignment"][2] = -1
    fake_tower.side_effect = None
    fake_tower.return_value = result
    with pytest.raises(ValueError, match="assignment"):
        latent.ScReebTowerModule().fit(x)


def test_minimum_rows_and_empty_edges(fake_tower):
    x = np.arange(3)[:, None]
    result = fake_tower.side_effect(x)
    result["simplified"]["edges"] = []
    fake_tower.side_effect = None
    fake_tower.return_value = result
    module = latent.ScReebTowerModule()
    module.fit(x)
    assert fake_tower.call_args.kwargs["k"] == 1
    assert module.multigraph_edges.shape == (0, 2)
    assert module.structural_summary["n_components"] == 4


@pytest.mark.parametrize("x, options, message", [
    (np.arange(2), {}, "3"),
    (np.ones(5), {}, "identical"),
    (np.arange(5), {"max_N": 2}, "max_N"),
    (np.arange(5), {"neighborhood_size": 0}, "neighborhood_size"),
    (np.arange(5), {"neighborhood_size": 4}, "neighborhood_size"),
    (np.arange(9), {"max_N": 5, "neighborhood_size": 4}, "neighborhood_size"),
])
def test_invalid_input(fake_tower, x, options, message):
    with pytest.raises(ValueError, match=message):
        latent.ScReebTowerModule(**options).fit(x[:, None])
    fake_tower.assert_not_called()


# Group B: compare with the pinned sc-reeb-tower package.
@pytest.fixture
def upstream():
    return pytest.importorskip("sc_reeb_tower")


def _directions(angles):
    return np.column_stack((np.cos(angles), np.sin(angles)))


def _torus():
    rng = np.random.default_rng(7)
    around, tube = rng.random((2, 1800)) * (2 * np.pi)
    xy = _directions(around) * (2 + 0.7 * np.cos(tube))[:, None]
    return np.c_[xy, 0.7 * np.sin(tube)] + rng.normal(0, 0.04, (1800, 3))


def _cylinder():
    rng = np.random.default_rng(11)
    wall = _directions(rng.random(4000) * (2 * np.pi))
    return np.c_[wall, rng.uniform(-1.5, 1.5, 4000)] + rng.normal(0, 0.03, (4000, 3))


def _sun():
    rng = np.random.default_rng(5)
    ring = _directions(rng.random(700) * (2 * np.pi))
    rays = rng.uniform(1, 2.4, (8, 140, 1)) * _directions(np.arange(8) * np.pi / 4)[:, None]
    return np.vstack((ring, rays.reshape(-1, 2))) + rng.normal(0, 0.035, (1820, 2))


def _y():
    arms = _directions(np.array([0, 2, 4]) * np.pi / 3)
    points = np.linspace(0.001, 1, 300)[:, None, None] * arms
    return points.reshape(-1, 2) + np.random.default_rng(0).normal(0, 0.03, (900, 2))


def _circle():
    # Noise breaks the symmetry that leaves the first eigenfunction undefined.
    rng = np.random.default_rng(1)
    return _directions(rng.random(600) * (2 * np.pi)) + rng.normal(0, 0.04, (600, 2))


def _blobs():
    offsets = np.repeat([[0, 0], [10, 0], [0, 10]], 200, axis=0)
    return offsets + np.random.default_rng(3).normal(0, 0.3, (600, 2))


@pytest.mark.parametrize("shape, n, expected", [
    (_torus, 1800, (4, 4, 1, 1, 2, 2)),
    (_cylinder, 4000, (4, 4, 1, 1, 2, 2)),
    (_sun, 1820, (16, 16, 1, 1, 8, 8)),
    (_y, 900, (4, 3, 0, 1, 1, 3)),
    (_circle, 600, (4, 4, 1, 1, 2, 2)),
    (_blobs, 600, (6, 3, 0, 3, 0, 6)),
])
def test_acceptance(upstream, shape, n, expected):
    module = latent.ScReebTowerModule()
    membership = module.fit_transform(shape())
    keys = ("n_nodes", "n_edges", "n_loops", "n_components", "n_branch_points", "n_endpoints")
    assert tuple(module.structural_summary[key] for key in keys) == expected
    assert membership.shape == (n, expected[0])
    np.testing.assert_array_equal(membership.sum(axis=1), np.ones(n))
    assert module.multigraph_edges.shape == (expected[1], 2)


def test_torus_at_15_neighbors(upstream):
    module = latent.ScReebTowerModule(neighborhood_size=15)
    module.fit(_torus())
    assert module.structural_summary["n_loops"] == 1


def test_cap_and_nearest_row_extension(upstream):
    x = _torus()
    module = latent.ScReebTowerModule(max_N=250, random_state=19)
    membership = module.fit_transform(x)
    indices = random.Random(19).sample(range(len(x)), 250)
    np.testing.assert_array_equal(module.subsample_indices, indices)
    sampled = x[indices]
    nearest = np.linalg.norm(x[:, None] - sampled, axis=2).argmin(axis=1)
    np.testing.assert_array_equal(membership, membership[indices][nearest])
    assert membership.shape == (len(x), module.structural_summary["n_nodes"])
    for column, coords in zip(membership[indices].T, module.node_coordinates):
        if column.any():
            np.testing.assert_allclose(coords, sampled[column == 1].mean(axis=0))
    repeat = latent.ScReebTowerModule(max_N=250, random_state=19)
    repeat.fit(x)
    np.testing.assert_array_equal(repeat.subsample_indices, indices)
    assert repeat.structural_summary == module.structural_summary


def test_agrees_with_upstream(upstream):
    x = _blobs()
    raw = upstream.scReebTower(X=x, k=20, return_point_assignment=True)["simplified"]
    module = latent.ScReebTowerModule(neighborhood_size=20, max_N=None)
    membership = module.fit_transform(x)
    summary = module.structural_summary
    assert summary["n_nodes"] == len(raw["nodes"])
    assert summary["n_edges"] == len(raw["edges"])
    assert summary["n_loops"] == raw["beta1"]
    assert summary["n_components"] == raw["comp_count"]
    # An eigenvector sign flip can permute nodes between fits.
    labels = raw["point_assignment"]
    np.testing.assert_array_equal(membership @ membership.T, labels[:, None] == labels)
