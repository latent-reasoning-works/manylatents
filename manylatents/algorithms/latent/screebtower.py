"""Simplified scReebTower multigraph and point membership."""
import random

import numpy as np

from manylatents.params import sources as _p

from .latent_module_base import LatentModule, _to_numpy, _to_output
from .reeb_graph import _structural_summary


class ScReebTowerModule(LatentModule):
    """Assign each fitted row to one node of the simplified scReebTower graph."""

    PARAMS = {  # noqa: RUF012
        "n_components": _p.unused("The number of simplified nodes determines the output width."),
        "neighborhood_size": _p.neighbours(
            "Neighbours per graph vertex. None uses 30 or the fitted row count minus two, whichever is smaller.",
            "More connections can close gaps.", "Fewer connections preserve finer branches.",
            also=[None], limits=[{"op": "le", "fact": "n_samples", "offset": -2}]),
        "t": {"type": "int", "min": 0, "also": ["auto"], "role": "knob",
              "meaning": "Diffusion steps before graph construction. Zero disables smoothing."},
        "k_smooth": _p.neighbours(
            "Neighbours for smoothing. None uses the rounded-up square root of the fitted row count.",
            "Smooths over larger regions.", "Keeps smoothing local.", also=[None]),
        "smoothing_mode": {"type": "choice", "choices": ["fixed_operator", "condensation"], "role": "knob",
                           "meaning": "Reuse the diffusion operator or rebuild it at each level."},
        "ell": {"type": "int", "min": 0, "also": [None, "auto"], "role": "knob",
                "meaning": "Condensation levels. Auto stops when point displacement stabilizes."},
        "diffusion_eigen_index": {"min": 1, "role": "knob",
                                  "meaning": "One-based index of the nontrivial diffusion eigenfunction."},
        "filter_method": {"type": "choice", "role": "knob",
                          "choices": ["diffusion_eigenfunction", "rooted_potential_distance",
                                      "rooted_diffusion_shortest_path"],
                          "meaning": "Method for computing the scalar filter on each connected component."},
        "precision": {"min": 0, "max": 1, "role": "knob",
                      "meaning": "Fraction of distinct filter levels to retain."},
        "max_N": {"min": 3, "also": [None], "role": "knob",
                  "meaning": "Maximum rows used to build the graph. None uses all rows."},
        "random_state": _p.seed("Seed for the max_N row sample.", numpy=False),
        "backend": _p.unused("Stored by the base class.", "str") | {"also": [None]},
        "device": _p.unused("Stored by the base class.", "str") | {"also": [None]},
    }

    def __init__(
        self,
        n_components: int = 1,
        neighborhood_size: int | None = None,
        t: int | str = 0,
        k_smooth: int | None = None,
        smoothing_mode: str = "fixed_operator",
        ell: int | str | None = None,
        diffusion_eigen_index: int = 1,
        filter_method: str = "diffusion_eigenfunction",
        precision: float = 1.0,
        max_N: int | None = 5000,
        random_state: int = 42,
        backend: str | None = None,
        device: str | None = None,
        **kwargs,
    ):
        if max_N is not None and max_N < 3:
            raise ValueError("max_N must be None or at least 3")
        super().__init__(
            n_components=n_components, init_seed=random_state, neighborhood_size=neighborhood_size,
            backend=backend, device=device, **kwargs,
        )
        self.t = t
        self.k_smooth = k_smooth
        self.smoothing_mode = smoothing_mode
        self.ell = ell
        self.diffusion_eigen_index = diffusion_eigen_index
        self.filter_method = filter_method
        self.precision = precision
        self.max_N = max_N
        self.random_state = random_state

    def fit(self, x, y=None) -> None:
        import networkx as nx

        try:
            from sc_reeb_tower import scReebTower
        except ImportError as exc:
            raise ImportError(
                "screebtower requires sc-reeb-tower. Install with "
                "uv add git+https://github.com/KrishnaswamyLab/scReebTower.git"
                "@20ef869c1996d2ff0e4849f6f63f5fd70e0b801f"
            ) from exc

        data = _to_numpy(x)
        n = len(data)
        if n < 3:
            raise ValueError("screebtower requires at least 3 rows")
        if self.max_N is not None and n > self.max_N:
            indices = np.array(random.Random(self.random_state).sample(range(n), self.max_N), dtype=np.int64)
            sample = data[indices]
        else:
            indices = np.arange(n, dtype=np.int64)
            sample = data
        if np.all(sample == sample[0]):
            raise ValueError("screebtower cannot fit identical rows")

        k = self.neighborhood_size
        if k is None:
            k = min(30, len(sample) - 2)
        elif not 1 <= k <= len(sample) - 2:
            raise ValueError(f"neighborhood_size must be between 1 and {len(sample) - 2}")

        simplified = scReebTower(
            X=sample, k=k, t=self.t, k_smooth=self.k_smooth, smoothing_mode=self.smoothing_mode,
            ell=self.ell, diffusion_eigen_index=self.diffusion_eigen_index,
            filter_method=self.filter_method, precision=self.precision, return_point_assignment=True,
        )["simplified"]

        # Edges and assignments index the simplified list. Node ids still refer to the raw graph.
        m = len(simplified["nodes"])
        assignment = np.asarray(simplified["point_assignment"])
        if np.any(assignment < 0):
            raise ValueError("scReebTower returned a negative point assignment")
        if len(sample) < n:
            from sklearn.neighbors import NearestNeighbors

            nearest = NearestNeighbors(n_neighbors=1).fit(sample).kneighbors(data, return_distance=False)
            nearest[indices, 0] = np.arange(len(sample))  # Keep sampled duplicates distinct.
            assignment = assignment[nearest[:, 0]]
        membership = np.zeros((n, m), dtype=np.float32)
        membership[np.arange(n), assignment] = 1

        graph = nx.MultiGraph()
        graph.add_nodes_from(range(m))
        graph.add_edges_from(simplified["edges"])
        self.structural_summary = _structural_summary(graph)
        self.multigraph_edges = np.asarray(simplified["edges"], dtype=np.int64).reshape(-1, 2)
        self._adjacency = nx.to_numpy_array(graph, multigraph_weight=max)
        self.node_coordinates = np.array([
            sample[points if len(points) else support].mean(axis=0)
            for points, support in zip(simplified["node_points"], simplified["node_support_points"])
        ], dtype=np.float64)
        self.subsample_indices = indices
        self._membership = membership
        self._remember_fit_input(x)
        self._is_fitted = True

    def transform(self, x):
        if not self._is_fitted:
            raise RuntimeError("ScReebTowerModule is not fitted. Call fit() first.")
        if not self._same_as_fit_input(x):
            raise NotImplementedError("ScReebTowerModule is transductive. Call fit_transform() on new rows.")
        return _to_output(self._membership, x)

    def adjacency(self, ignore_diagonal: bool = False) -> np.ndarray:
        """Binary connectivity. See multigraph_edges for repeated edges."""
        if not self._is_fitted:
            raise RuntimeError("ScReebTowerModule is not fitted. Call fit() first.")
        adjacency = self._adjacency.copy()
        if ignore_diagonal:
            np.fill_diagonal(adjacency, 0)
        return adjacency

    def extra_outputs(self) -> dict:
        if not self._is_fitted:
            return {}
        return {
            "node_coordinates": self.node_coordinates,
            "structural_summary": self.structural_summary,
            "subsample_indices": self.subsample_indices,
            "multigraph_edges": self.multigraph_edges,
        }
