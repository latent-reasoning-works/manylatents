# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- Isomap no longer offers the `matching` distance for `metric` and `input_metric`: scikit-learn 1.10.0
  does not accept it.
- `ReebGraphModule.fit` builds only vertices and edges with `max_dim=1`. This avoids
  cubic memory use from unused triangles on well-separated clusters while preserving
  the fitted graph and membership. The `_vietoris_rips` default remains `max_dim=2`.

### Added
- `scaled_scores` scales each producer between a named baseline and ceiling, with paired
  bootstrap intervals for set, item, and external measures, including lower-is-better measures.
- `group_holdout_split` for whole-group holdouts, `group_leakage` to report labels on both sides,
  and `holdout_split(..., disjoint_groups=True)` to refuse groups on both sides of a holdout.
- `Measure.within` and `per_group` for set measures averaged by group or stratum size,
  with one grouping per call and aligned keys in summary values and bootstrap intervals.
  A primary measure within strata keeps truths in each stratum for its permutation null;
  completely crossed groups move together, and incomplete crossings have no null.
  Default factory names resolve on demand when reading stored tables.
- Set measures `pearson`, `auroc`, `average_precision`, `adjusted_rand_index`,
  `normalized_mutual_information`, and `top_k_concordance`, with `top_k_concordance_measure(k)`
  and the `EXTENDED_MEASURES` registry for scoring and statistics. Top-k concordance averages
  prediction ties, so constant predictions score the chance level; truth ties follow item order.
  Default top-k factory names resolve on demand when reading stored tables.
- `evaluate()` takes `targets` and `benchmark` and adds a `"benchmark"` key with the
  `BenchmarkResult`; without them nothing changes.
- Release notes: one note per release in `docs/notes/`, in the docs under Notes, and `.github/release.yml`
  to group the notes that GitHub generates.
- `manylatents.benchmarking` (v0.1): tasks and splits, producers (fitted readers, given predictions, saved linear
  probes), a score table, and statistics with paired bootstrap intervals, a permutation null and one decision on a
  primary named before the run, per stratum when strata are given. `run_benchmark` is one composition of these layers;
  `evaluate()`, `api.run` and the `benchmark` config group run it. It imports no torch. A representation's `meta` may
  no longer use the keys `producer`, `stratum` or `null_kind`, which are now row fields. See `docs/benchmarking.md`.
- Synthetic generators accept opt-in `noise_mode="relative"` to scale ambient noise
  by the clean cloud's root mean squared distance from its centroid. Noise settings
  are recorded in `generation_info`, `noise_scale`, and `noise_std` separately from labels.
- `GaussianBlobs(min_separation=...)` draws centers with an absolute minimum distance
  using bounded rejection sampling independently of cluster standard deviation.
- `DLATreeFromGraph(gt_metric="clean_length")` computes ground truth using clean
  Euclidean edge lengths, preserving graph topology and connections at shared junctions.
  Matching data modules and configs expose all options; defaults remain unchanged.
- `LeidenModule(implementation=...)`: `"leidenalg"` (the default, unchanged) or `"sknetwork"`
  (scikit-network, BSD, now a base dependency `scikit-network>=0.33.1`). leidenalg and
  python-igraph are GPL; the sknetwork path imports neither, so anyone who redistributes
  manylatents in a closed program has a permissive install path. The two implementations use
  different resolution scales, so one resolution value can give a different number of clusters.

### Changed
- Archetypal data changes for the same seed; it is now the same on every platform.
- `ReebGraphModule.fit` with the default `sparse=None` uses bin-local sparse radius
  matrices and a dense Prim traversal instead of a global NetworkX edge graph, ripser,
  and a Rips complex. The Reeb graph, the membership matrix (with its column order) and
  the transform output are unchanged. At 5,000 points in three separated blobs, the peak
  is about 0.68 GB instead of about 8.5 GB. Component index lists are now ascending;
  node coordinate means can differ in the last bits. A non-`None` `sparse` keeps the
  gudhi approximation path, with edges only.
- `scikit-network` is bounded below 0.34 (`>=0.33.1,<0.34`). The next release changes the
  Leiden move rule, so the same seed would give different labels. 0.33.x needs the `srand`
  seed workaround in `LeidenModule`; remove it when the bound is lifted.
- `umap-learn` is bounded below 0.6 (`>=0.5,<0.6`). umap-learn 0.6.0 changes the default
  `init` from `"spectral"` to `"auto"`, and its other changes are not yet checked.

## [0.1.10] - 2026-10-31

### Added
- Parameter declarations (`manylatents.params`): one plain-data document per method, in the
  format (declaration version 1) that manykinds defines in `manykinds.params`, from
  `manykinds>=0.1.2`. Every declaration that manylatents produces has `origin: manylatents` and
  passes `manykinds.params.check_declaration`. Type and default come from the constructor
  signature or the composed config, never written twice. Every latent module has a class
  attribute `PARAMS`; every Lightning config has a source file
  `configs/algorithms/lightning/domains/<config>.yaml` keyed by override paths over the module,
  network, loss, optimizer and trainer. The configs themselves do not change.
- `domain(name, group)` and `names(group)`. `check_declaration` and `check` are re-exported from
  `manykinds.params` as the same objects; manylatents has no copy of either. Reading a Lightning
  declaration imports no Lightning module. The format is documented in manykinds
  (`docs/param-declarations.md`); docs/algorithms.md, "Parameter declarations", says how
  manylatents produces its declarations.
- `python -m manylatents.params show NAME [--group G]` and `dump DIR`, with JSON output and
  documented exit codes. To check a declaration file, run `python -m manykinds.params check FILE`.

### Changed
- `manykinds>=0.1.2` is a core dependency. manykinds 0.1.2 moved its array packages to its extra
  `arrays`, so the core gains no array package. The `graph` and `cflows` extras now require
  `manykinds[arrays]>=0.1.2` (was `manykinds>=0.1.1`).
- Install text uses uv instead of pip: `uv add` in README.md, docs/testing.md, docs/extensions.md
  and the import-error messages of the POT barycenter, the TorchDR backend and geosketch
  sampling; README.md also shows `uv tool install manylatents` and `uv run --with manylatents`.
  `tests/test_install_text.py` refuses `pip install` (other than `uv pip install`) in README.md,
  docs/ and the string literals of the package.

### Fixed
- The `SparseGraph` warning in `SaveOutputs` names the missing array packages and
  `manylatents[graph]`, not a missing manykinds, which is now always installed.

## [0.1.9] - 2026-10-30

### Added
- `graph` extra: `pip install "manylatents[graph]"` installs manykinds, which `SaveOutputs` needs to
  write the `<base>_graph.npz` SparseGraph archive. `all` includes it.
- Entry-point group `manylatents.datamodules`: an extension package makes its datamodule reachable by
  name (`get_datamodule`, `run(data=...)`) with an entry point `<name> = "module:Class"`. A core name
  always wins; `list_datamodules()` includes the entry-point names; an entry point that fails to load
  raises `ImportError` that names it.
- `THIRD_PARTY_NOTICES.md`: the nine files ported from KrishnaswamyLab code (seven modules
  and the two MIOFlow configs), listed under their upstream repositories (MIOFlow, cflows,
  AAnet) with the verbatim Yale non-commercial license text and the upstream commit it was
  copied from. A separate `archetypes` section carries the BSD-3-Clause notice for the two
  functions that `aa.py` adapts. Each of the nine files now starts with
  `# SPDX-License-Identifier: LicenseRef-Yale-Non-Commercial`. `NOTICE` lists all nine files
  and names the three upstream repositories. Nothing moves: import paths, extras and the
  package license metadata are unchanged.
- `ReebGraphModule(max_N=5000)`: a cell cap. Above `max_N` rows, the Reeb graph is built on a
  `max_N`-row sample drawn with the `PersistentHomology` procedure, seeded by `random_state`.
  Rows that were not sampled take the membership of their nearest sampled row, so the
  embedding keeps one row per input row. `extra_outputs()` gains `subsample_indices`. The four
  `reeb_graph*` configs set `max_N: 5000`.
- Generic `graph` output (`manylatents.outputs.graph`): `edges`, `edge_weights`, `node_ids` and
  `node_coordinates` for any algorithm with `adjacency()` and `node_coordinates`.
- `SaveOutputs` with `save_format: csv` writes the `graph` output as `<base>_nodes.csv`,
  `<base>_edges.csv` and, with manykinds installed, a `manykinds.SparseGraph` archive
  `<base>_graph.npz`. The paths are returned as `graph_nodes_path`, `graph_edges_path` and
  `graph_npz_path`.
- `manylatents.utils.charts.ball_cover(X, m, cache=None)`: covers `X` with kNN balls of size `m`
  (the landmark counts as a member) around landmarks chosen by farthest-point sampling from row 0. Returns a
  `BallCover(landmarks, members)` NamedTuple with a 2-D member array. It is deterministic. Its `cache` goes to
  `compute_knn`, so one dict primed at the largest `m` serves every smaller `m`.
- `input_metric` (unified, like `neighborhood_size`; top-level Hydra key `input_metric=...`): routed to UMAP
  `metric`, t-SNE `metric`, PHATE `knn_dist` and Isomap `metric`. `"precomputed"` takes an `(n, n)` distance matrix.
  `None` keeps each module's default. Other modules raise for a non-Euclidean value instead of ignoring it. t-SNE
  raises for a PCA start on a precomputed input.
- `PHATEModule(knn_dist=...)`: passed to phate. `"precomputed_distance"` or `"precomputed_affinity"` take an
  `(n, n)` matrix as input and turn off the PCA step. The default `"euclidean"` keeps prior behavior.
- `IsomapModule` (`algorithms/latent=isomap`, `run(algorithm="isomap")`): Isomap through
  `sklearn.manifold.Isomap`. `neighborhood_size` maps to sklearn `n_neighbors`.
- `LocallyLinearModule` (`algorithms/latent=lle`, `run(algorithm="lle")`): locally linear
  embedding through `sklearn.manifold.LocallyLinearEmbedding`, with `method` in
  `standard`, `hessian`, `modified` and `ltsa`. `neighborhood_size` maps to sklearn
  `n_neighbors`, and `random_state` reaches the sklearn eigen solver.
- MIOFlow: optional composed GAGA (Geometry-Aware Generative Autoencoder)
  encoder (`use_gaga=True`). When enabled, a GAGA encoder/decoder is
  pretrained internally during `setup()` (two-phase: distance-preserving
  encoder against PHATE-embedding distances, then reconstruction-only
  decoder), then frozen, and the Neural ODE flow trains/integrates through
  its latent space instead of raw ambient space. Unlike upstream `mioflow`
  2.0 (which keeps GAGA and MIOFlow as two classes the caller manually
  composes), manylatents composes them into a single `MIOFlow`
  LightningModule with one Hydra catalog entry. See issue #293.
- MIOFlow: `_group_by_time` now accepts `batch["time"]` as a third alias
  alongside `"label"`/`"labels"`, matching the key `manylatents.api.run()`'s
  generic pipeline emits.
- MIOFlow: `encode()` accepts optional explicit `t_start`/`t_end` instead of
  always inferring the integration span from the datamodule.
- MIOFlow: opt-in `grad_clip` (default `None`, preserving prior behavior;
  upstream `mioflow` 2.0 defaults this to `1.0`).
- MIOFlow: `density_top_k`/`density_hinge_value` are now real constructor
  kwargs instead of hardcoded values in the density loss call sites.
- `MIOFlowODEFunc`: optional `momentum_beta` velocity smoothing (default
  `0.0`, matching upstream `mioflow` 2.0's `ODEFunc.momentum_beta`).
- New config: `algorithms/lightning/mioflow_gaga.yaml`, a demo variant with
  `use_gaga: true` preset.
- `UMAPModule(init=...)`: a string or an `(n, n_components)` array, passed to umap-learn. The default
  `'spectral'` keeps prior behavior. The torchdr backend raises a `ValueError` for any other value.

### Changed
- `ball_cover` docstring: states how exact distance ties and data far from the origin affect the
  landmarks, and that with the sklearn kNN fallback a filled cache can choose differently among
  equally near neighbours. No behaviour change.
- Relicensed from MIT to Apache-2.0. Releases up to and including 0.1.8 stay under MIT; NOTICE keeps the MIT notice and lists the MIOFlow files it does not cover.
- `run(data=..., data_kwargs={"random_state": ...})`: a `random_state` in `data_kwargs` now wins over
  `seed` without a retry. Without it, the datamodule still gets `random_state=seed`.
- A Reeb graph run on more than 5000 rows now uses a 5000-row sample by default (it used all
  rows, or ran out of memory). Pass `max_N=None` for the old behaviour.

### Fixed
- `ArchetypalAnalysisModule` (`algorithms/latent=aa`) fits again under the locked archetypes 0.6.2,
  scikit-learn 1.8 and NumPy 2. It passed the archetypes 0.11 keywords `method` and `method_kwargs`,
  so every fit raised `TypeError`. It now passes `n_archetypes`, `max_iter` and `random_state` to a
  private subclass of `archetypes.AA` that restores `_validate_data` (removed in scikit-learn 1.6)
  and avoids the `np.mat` call (removed in NumPy 2.0) in the furthest-sum start. `method` is still
  accepted and is not forwarded.
- `ArchetypalAnalysisModule` no longer raises `RuntimeError: Maximum number of iterations reached.`
  from scipy `nnls` (for example `data=swissroll` with 3 archetypes on float32 input, or 8
  archetypes on any input). It fits in float64, and its solver sends each wide subproblem (more
  unknowns than equations, as in the archetype step) to `scipy.optimize.lsq_linear(method="bvls")`,
  which solves the same problem; other subproblems use `nnls`, falling back to `bvls` at its
  iteration cap. Where plain `nnls` converged, the fit is unchanged to within round-off.

## [0.1.8] - 2026-10-01

### Added
- `grouped_average_precision_difference`: paired score comparison with row and optional cluster bootstrap confidence intervals.
- `gpd_lid` metric and `manylatents.metrics.gpd_lid`: Hill and Pickands tail-index estimators, within one cloud or against a separate reference cloud.
- `compute_knn_query`: neighbours of query points in a separate reference set.
- `manylatents.metrics.reference_geometry`: kNN distance, LOF novelty, PCA split, Mahalanobis distance, local participation ratio and standardization against a reference cloud.
- `manylatents.utils.surrogates`: row shuffle, random feature subset, covariance-matched Gaussian and within-group permutation.
- `grouped_average_precision` (bootstrap over rows or over whole groups) and `partial_spearman`.
- `UMAPModule(repulsion_strength=...)`: passed to umap-learn; `None` keeps the umap-learn default (1.0).
- `TSNEModule(late_exaggeration=..., dof=...)`: exaggeration in the late openTSNE phase (`None` = 1) and the
  degrees of freedom of the output kernel (1 = Cauchy, smaller = heavier tails), applied to both phases.
  Defaults reproduce the earlier layout. The torchdr backends raise if these are set.

## [0.1.6] - 2026-06-03

### Fixed
- `compute_geodesic_distances`: cast KNN graph index arrays to int32 before
  `scipy.sparse.csgraph.shortest_path`, which raised "Buffer dtype mismatch,
  expected 'const int' but got 'long'" on numpy>=2 / scipy 1.14. Unblocks
  manylatents-omics' `AdmixturePreservation` metric.

## [0.1.2] - 2026-02-27

### Removed
- GAGA and MIOFlow algorithms (source, configs, tests) — moved to `dev` branch for further testing

### Fixed
- Trainer default config: `gradient_clip_val: null` instead of `1.0`

### Changed
- Absorbed lightweight extras into core dependencies: `torchdiffeq`, `torchsde`, `POT`, `ripser`, `hydra-submitit-launcher`, `leidenalg`, `python-igraph`
- Renamed `mioflow-jax` extra to `jax` (bare `jax`, no `[cpu]` pin)
- Removed dead extras: `tracking`, `dynamics`, `transport`, `topology`, `cluster`, `clustering`, `mioflow`
- `all` extra now installs `manylatents[hf,torchdr,jax]`

## [0.1.0] - 2026-02-17

### Added
- Unified dimensionality reduction framework with Hydra config system
- 10 LatentModule algorithms: PCA, UMAP, t-SNE, PHATE, DiffusionMap, MDS, Archetypes, Multiscale PHATE, Classifier, NoOp
- 4 LightningModule algorithms: Autoencoder, AANet, Latent ODE, HuggingFace Trainer
- 30+ embedding/dataset/module metrics with decorator-based registry
- Python API via `manylatents.api.run()` with pipeline chaining
- Extension system via entry-point plugin discovery (`manylatents.plugins`)
- Shared kNN/SVD/eigenvalue cache infrastructure for metric computation
- Pluggable sampling strategies (random, stratified)
- Embedding callbacks: save, plot, wandb logging, loadings analysis
- CLI entry point: `manylatents` / `python -m manylatents`
- SLURM submission via `hydra-submitit-launcher`
- Optional GPU-accelerated DR via TorchDR backend
- MIT license
