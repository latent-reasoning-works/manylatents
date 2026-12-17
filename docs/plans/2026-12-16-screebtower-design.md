# scReebTower as a LatentModule: design

## Why
Skills and the manyruns `branches` recipe use a Reeb graph. The recipe cites scShapeBench (arXiv:2605.12662), but
`reeb_graph` is a different algorithm: it bins the filter and uses a radius graph. scReebTower uses a kNN graph, cuts at
every filter value, and contracts degree-2 chains.

## Approaches
1. **Wrap the `sc-reeb-tower` package (chosen).** Upstream fixes arrive as releases, and the Yale non-commercial code stays
   out of this repository. Cost: an optional dependency that is not on PyPI yet (checked 2026-12-16, HTTP 404).
2. Copy the code. Two copies of one algorithm drift, and the file needs an entry in `THIRD_PARTY_NOTICES.md`.
3. Add a backend to `ReebGraphModule`. Rejected: a backend must compute the same thing, and these two do not.

## Goals
- `ScReebTowerModule`, registry and config name `screebtower`. The import of `sc_reeb_tower` is lazy, with an `ImportError`
  that gives an install command that works today (git URL).
- `neighborhood_size` maps to upstream `k`. Default `k=30` (upstream default 80 loses the cylinder loop; the paper uses 15).
- Expose: `t`, `k_smooth`, `smoothing_mode`, `ell`, `diffusion_eigen_index`, `filter_method`, `precision`.
- Same output fields as `reeb_graph`: an (N, M) membership matrix, `adjacency()`, `node_coordinates`, `structural_summary`
  with the same keys, so a consumer of `structural_summary.n_branch_points` can read either module.
- The simplified graph is a MULTIGRAPH. A circle is 4 nodes and 4 edges, with two parallel edges. `structural_summary` must
  count edges, degrees and loops on the multigraph. A 0/1 adjacency loses the parallel edge, so the edge list is also an
  output.
- Transductive `transform`, as in `reeb_graph`.

## Non-goals
- No change to `reeb_graph` or to manyruns. No second implementation of scReebTower. No plotting. No persistence.
- No `pyproject.toml` extra until the package is on PyPI: the extra could not resolve. No git dependency in metadata.
- No vendored upstream code, including in tests.

## Acceptance
Upstream commit `20ef869`, `k=30`, nodes / edges / loops / components:

| Shape | n | Expected | Source |
|---|---|---|---|
| torus (seed 7) | 1800 | 4 / 4 / 1 / 1 | upstream tutorial notebook |
| hollow cylinder (seed 11) | 4000 | 4 / 4 / 1 / 1 | upstream tutorial notebook |
| sun, 8 rays (seed 5) | 1820 | 16 / 16 / 1 / 1 | upstream tutorial notebook |
| Y | 900 | 4 / 3 / 0 / 1 | known topology |
| circle | 600 | 4 / 4 / 1 / 1 | known topology |
| 3 blobs | 600 | 6 / 3 / 0 / 3 | known topology |

Commit 0a96f07 (before the support-induced change of 2026-09-06) gives the same counts at k=30 but not at k=15.
Tests that need the package use `importorskip`; tests of the wrapper's own logic must also run in CI without it.

Branch points / endpoints for the same rows: torus 2/2, cylinder 2/2, sun 8/8, Y 1/3, circle 2/2, 3 blobs 0/6.
The tests use their own short generators for these shapes, not upstream code and not a binary fixture.
At k=15 the torus has 1 loop on 20ef869 and 24 on 0a96f07; one test keeps the two revisions apart.

## Decisions after the audit (Codex, gpt-6.3-astra, high effort, 2026-12-16)
- **Node numbering.** Upstream `nodes[i]["id"]` is a RAW node id (five points give ids 0 and 3). Edges and assignments use
  positions `0..M-1`. The module uses positions everywhere. All nodes go into the `MultiGraph` before the edges.
- **Membership** is one-hot from `simplified["point_assignment"]`. A negative assignment raises; numpy would read `-1` as
  the last node.
- **Node coordinates** are the mean input row of `node_points`; a node that owns no point uses `node_support_points`.
- **Parallel edges.** `adjacency()` stays binary and symmetric. The module exposes `multigraph_edges`, an (E, 2) int64 array
  with repeated rows. The generic `graph` output uses it, with unit weights, when it is present, and is unchanged for every
  other algorithm.
- **Summary** reuses `_structural_summary` from `reeb_graph.py` on the multigraph.
- **Cell cap** `max_N=5000`, same draw, same nearest-row extension and same `subsample_indices` as `reeb_graph`. Measured
  with point assignment, arm64 Mac: n=5,000 in 50-D takes 5.3 s and 0.7 GB (9.7 s and 0.9 GB with `t="auto"`); n=10,000
  takes 19.2 s and 1.9 GB.
- **Small N.** At least 3 rows. The default k becomes `min(30, N-2)`; an explicit k outside `1..N-2` raises.
- **Identical rows.** A cloud in which all rows are equal raises: upstream returns a meaningless 2-node graph.
- **CI** adds `screebtower` to `OPTIONAL_ALGOS` in the smoke script.
- **Install command** in the error and docs pins commit 20ef869c1996d2ff0e4849f6f63f5fd70e0b801f until PyPI has a release.
- **Determinism.** The eigenvector sign can flip, so tests do not compare node order between separate fits.
