# `manylatents.benchmarking` v0.1: producers, scorers and statistics (design)

Status: draft, 2026-11-27, decided with César. It replaces the architecture of `2026-11-26-evals-module-design.md`
before anything is released. The package `manylatents.evals` of that design is renamed `manylatents.benchmarking`. Every statistical rule of that design and of the code on `feat/evals-v0.1` stays: label-free folds, pooled
measures, chance levels, the permutation null and its units, exact enumeration, paired bootstrap intervals, the decision
table, descriptive rows, the row and manifest fields. What changes is where those rules sit.

## 1. Three acts, and where each lives

| Act | What is judged | Output | Home |
|---|---|---|---|
| **Measure** | an artifact: an embedding, a set of predictions | a number, no verdict | `manylatents.metrics`: the geometric registry (unchanged) and `manylatents.metrics.prediction`, the measures that compare predictions with a truth |
| **Perform** | a model or method doing a task on held-out items | a score per model, with an interval, a null and the decision on a primary named in advance | `manylatents.benchmarking` |
| **Judge** | a claim about a system: a registered question with a bar, its records over time | pass, fail, cannot tell | outside manylatents: the downstream that asks the question |

`evaluate()` is the front door. Without targets it measures, as on `main`. With targets it also runs a benchmark.

### A seam, not a host

manylatents ships the machinery to benchmark, not benchmarks: no datasets, no curated task lists, no leaderboard.
Existing benchmarks (for example Runs N' Poses, Škrinjar et al. 2025) plug in through a `BenchmarkSource`:

```python
class BenchmarkSource(Protocol):
    name: str
    def load(self, path) -> LoadedBenchmark: ...   # tasks, splits, given predictions, external scores
```

- manylatents provides the protocol and one reference format, `TableSource`: one table with the columns
  `task, item_id, truth, model, prediction, group, stratum` (truth and prediction may be paths for `object` tasks), and
  an optional second table of per-item external scores (`task, item_id, model, measure, value, status`).
- An adapter for a specific benchmark lives with whoever uses it, converts that benchmark's released files to this
  shape, and is not part of manylatents. manylatents never redistributes a benchmark's data.
- A contributor who wants to add a hosted benchmark adds an adapter downstream, not data here.

## 2. Why the revision

`evaluate()` was built for small evaluations: one output, compared with the data it came from, usually one vector against
another. The code on the branch (`run_benchmark`) goes further: it fits readers on folds and scores their predictions
against a target, with intervals and a null. But it does three jobs in one function:

1. it **produces** predictions, by fitting its own kNN and linear readers;
2. it **scores** them, with measures on arrays;
3. it does the **statistics**: pooling, bootstrap, null, strata, decisions.

A real benchmark separates them. In a structure-prediction benchmark such as Runs N' Poses (Škrinjar et al. 2025), the
predictions come from large models trained elsewhere, the truth is a set of structures with no fixed array form, and the
score of one item (ligand RMSD, LDDT-PLI) needs a domain tool that first aligns the prediction with the truth. Only the
statistics are the same as ours. And when manylatents trains models on splits, the training and the scoring must agree
on the split.

So v0.1 ships as three layers with one table between them. `run_benchmark` stays, as one composition of the layers, with
the same arguments and the same rows.

## 3. Terms

| Term | Meaning |
|---|---|
| item | One unit that is predicted and scored: a cell, a sample, a protein-ligand system. It has an id. |
| task | A set of items with their truth, kind, role, and optional groups and strata. A `Target` of the first design is a task whose items are the rows of the representations. |
| split | Which items are train and which are test, per seed: a fold assignment, a fixed holdout, or `external` (the model was trained elsewhere and every item is test). It has a hash, `split_id`. |
| producer | Anything that makes predictions for the test items of a split: a reader fitted here, a manylatents model trained on the train items, a tool run by the engine, or a file of predictions someone gives us. |
| prediction | The output for one item: a label, a number, a vector, or a reference to an object (a path to a structure file). |
| scorer | Compares a prediction with its truth. It owns any alignment between them. |
| measure | An **item measure** scores one item (RMSD of one pose). A **set measure** scores a set of items at once (balanced accuracy, Spearman). Each declares its direction and, where it has one, its chance level. |
| score table | The contract between the layers: one row per (task, split, seed, model, item, measure), with the value and its status. |
| stratum | A label on each item that the statistics report separately, such as a bin of similarity to the training set. |
| suite | A list of tasks × producers × measures, fixed and hashed before it runs. |

## 4. The layers

```
tasks + splits ──► producers ──► predictions ──► scorers ──► score table ──► statistics ──► rows, comparisons, manifest
                    (readers,                     (array      (the contract)  (pooling, bootstrap,
                     given files,                  measures,                   null, strata, decisions)
                     engine, tools)                tools)
```

### 4.1 Tasks and splits

- `Task(name, item_ids, truth, kind, role="signal", source="provided", groups=None, strata=None)`. `truth` is an array
  (one value per item) or a mapping from item id to an object. Kinds: `categorical`, `continuous`, `object` (the truth is
  an object that only a scorer can read).
- `SplitPlan`: the fold assignment per seed, made once per task, label-free, exactly as in the branch (`folds.py`).
  Kinds: `kfold`, `group_kfold`, `leave_one_group_out`, `holdout` (a fixed list of test items), `external` (all items are
  test; the producer declares its training cutoff in the manifest).
- `SplitPlan.split_id` is the hash of the assignment. A producer that trains reads `train_items(seed, fold)`; the
  statistics pair on the same `split_id`.
- The engine's `Split` from #344 (train and test arrays for metrics) is made from a `SplitPlan`, not the other way round.
  One definition of a split serves training and scoring.

### 4.2 Producers

```python
class Producer(Protocol):
    name: str
    def produce(self, task: Task, split: SplitPlan) -> Predictions: ...
```

- `Predictions`: for each seed and fold, the test item ids and their predictions, plus the producer's metadata (its
  parameters' hash, its version, its declared training cutoff for `external`).
- v0.1 producers:
  - `ReaderProducer(representation, reader)`: the `baseline`, `knn` and `linear` readers of the branch, on one
    representation (`pre` or `post`). It can refit, so it supports the refit null.
  - `GivenPredictions(name, predictions)`: a mapping or a table from item id to prediction. It cannot refit.
- Later producers, behind the same protocol: an engine producer (`api.run` in split mode, train on the train items,
  predict the test items) and a tool producer (a tool that the engine runs, such as a co-folding model).

### 4.3 Scorers and measures

```python
@dataclass(frozen=True)
class Measure:
    name: str
    level: Literal["item", "set"]
    kinds: frozenset[str]
    higher_is_better: bool
    fn: Callable          # item: (prediction, truth) -> float ; set: (predictions, truths) -> float
    chance: Callable | None = None
    aggregate: Literal["mean"] | None = None   # how item values become one number for a set
```

- The four array measures of the branch are set measures: `balanced_accuracy`, `macro_f1`, `spearman`, `r2`.
- An item measure scores one prediction against one truth; its set value is the mean over the items (for a success
  indicator, the success rate).
- A scorer that runs outside Python (a structure tool) writes one value per item to a table; `ExternalScores` reads it
  into the score table with its status. The tool itself is not part of manylatents.
- A value that cannot be measured is a status with a reason, never a number (#308, #345).

### 4.4 The score table (`manylatents.benchmarking/score@1`)

| Field | Meaning |
|---|---|
| `task`, `split_id`, `seed`, `fold` | which split |
| `model` | producer name; for a reader producer, `<representation>/<reader>` |
| `item_id`, `group`, `stratum` | the item |
| `measure`, `level` | which measure |
| `value`, `status`, `note` | item measures: the item's value. Set measures: empty (computed by the statistics) |

- Set measures need the predictions and the truths, not per-item values. The table keeps a reference to the
  `Predictions` and the task, so the statistics can recompute a set measure on any resample.
- Written as CSV in v0.1 (no new dependency). Parquet is later, behind an optional extra.

### 4.5 Statistics

`summarize(table, *, primary, n_boot, n_permutations, alpha, margin, by_stratum=True)` returns the rows, the comparisons
and the manifest, with every rule of the branch:

- Pooled out-of-fold values per seed, mean over seeds; one bootstrap index matrix per task (rows, or groups), shared by
  every model, so differences are paired.
- Strata: every row is reported for all items (`stratum = "all"`) and for each stratum. The bootstrap resamples within
  the task, and a stratum's value is computed on the resampled items of that stratum. A stratum with fewer than 10 items
  is `unavailable`.
- The null, two kinds, recorded in a new field `null_kind`:
  - `refit`: the producer is refitted on permuted truths (reader producers; the rule of the branch).
  - `fixed_predictions`: the truths are permuted against fixed predictions, over the same unit (groups, within groups,
    or items). It tests whether the predictions go with the truth at all. It is the only null for given predictions.
- Comparisons: `post_minus_pre` (as before), `model_minus_baseline` (was `reader_minus_baseline`), and
  `model_minus_model` for every pair of producers on the same task and split.
- Decisions: unchanged, on the primary (model, measure) named before the run. For a given-predictions suite, the suite
  names its primary measure.

### 4.6 Suites

`Suite(tasks, producers, measures, primary, options)` is plain data. `suite.digest()` hashes it, and the manifest records
the digest, so a result names the suite it ran. `run_suite(suite)` makes the splits, calls the producers, scores, and
summarizes. A Hydra config group comes later.

## 5. The compositions

| Call | What it composes |
|---|---|
| `run_benchmark(representations, targets, ...)` | one task per target; one `ReaderProducer` per representation × reader; the array measures; `summarize`. Same arguments, same rows as the branch today. |
| `evaluate(embeddings, dataset=..., targets=...)` | `run_benchmark` with the dataset as `pre` and the embeddings as `post` (built on 2026-11-27). |
| A structure benchmark | an `object` task with strata (similarity bins) and groups (clusters); an `external` split; one `GivenPredictions` per model; `ExternalScores` from a structure tool (item measures: RMSD, LDDT-PLI, and success = RMSD < 2 Å and LDDT-PLI > 0.8); `summarize` with the `fixed_predictions` null. |

`run_benchmark` must give the same rows as the code on the branch today. A regression test freezes the current rows of
the guide's quick start and of three test fixtures, and compares them field by field.

### 5.1 Wiring into `main.py` and `api.run`

The split between `main.py` (builds everything from the Hydra config) and `api.run` (resolves the same things from Python
arguments), both handing off to `run_experiment`, does not change. Evals join it like metrics do:

- A config group `configs/evals/` (`default.yaml`, and suites under `configs/evals/suite/`).
- `main.py`: `_instantiate_evals(cfg)`, beside `_instantiate_sampling`; `run_experiment(..., evals=...)`.
- `api.run(..., evals=None)`: an explicit argument, resolved like `_resolve_metrics`. `api.run` already takes `**kwargs`,
  so `evals` must be named.
- `run_experiment` passes `targets` and `benchmark` to the `evaluate()` call it already makes. The datamodule's data is
  `pre`; the fitted algorithm's output is `post`.

```yaml
# configs/evals/default.yaml
targets:
  - {from: labels, kind: categorical, role: signal}
  - {from: metadata.batch, kind: categorical, role: nuisance}
groups: metadata.donor
benchmark: {folds: 5, n_permutations: 99}
```

`main` and `api.run` fit one algorithm per run; a suite compares many. The score table bridges them: each Hydra multirun
job writes its rows, and `summarize` reads them all after the sweep. `summarize` refuses rows whose `split_id` or suite
digest differ.

### 5.2 Trained and pretrained models

| Case | `post` | `pre` | `fit_scope` |
|---|---|---|---|
| A `LatentModule` fitted on all rows | the output | `dataset.data` | `all_rows` |
| A Lightning model trained on the train split | `encode()` of the test rows | `dataset.data` of the same rows | `train_rows` |
| A pretrained encoder (the omics foundation encoders, an LLM) | its embeddings, one representation per layer | a numeric baseline the caller names (k-mer counts, one-hot), or none | `external` |

- `pre` is built only from a numeric matrix. A dataset whose data are sequences or strings gives `post` only, unless the
  caller names a `pre` representation.
- `fit_scope="external"` is new. Its row metadata records the model's training cutoff or data source when known. A
  pretrained model may have seen the evaluated items; with `external` and no cutoff, the primary row's note says so.
- Labels in split mode need #344 phase 0 (labels reach the module in split mode). When it lands, its engine `Split` is made
  from a `SplitPlan`, so the training split and the eval folds are one split.
- Several layers: `evaluate()` accepts a mapping of layer name to array as `embeddings` when targets are passed; each
  becomes a `post` representation, so layers are compared with paired differences.

### 5.3 Sources of representations, and loaded probes

Every component that makes activations is a source of representations; a probe is a reader.

| Source | Where | Representations |
|---|---|---|
| Algorithms | manylatents | the output of a `LatentModule` or Lightning model |
| Training hooks (`lightning/hooks.py`) | manylatents | activations per (layer, epoch): a probe curve over training |
| Foundation encoders | manylatents-omics | one per layer, `fit_scope="external"` |
| Hidden states of a language model | manyagents (`inference.py`, `TraceStore`) | one per layer, with the pooling recorded; the targets are the trace's `success` or `score`; the groups are problem ids |

- Metadata conventions on a representation: `model`, `layer`, `epoch`, `pooling`.
- The adapter from `TraceStore` to tasks and representations lives in manyagents, which already imports manylatents.
  manylatents never imports manyagents.
- **Saved probes.** A linear probe is saved as numpy arrays (the scaler and the coefficients, `.npz`) and a JSON record:
  the `split_id` it was trained on, the source representation's fingerprint and dimension, `model`, `layer`, `pooling`,
  the measure names and the module version. No pickle. A kNN probe is saved as a reference to its training
  representation and items, not as a copy.
- **`LoadedProbe(path)`** is a producer: it applies a saved probe to a new representation with an `external` split,
  after it checks the dimension. It covers transfer, for example a probe trained on one model's layer 12 and tested on
  another model or on new data. Its null is `fixed_predictions`.

## 6. Where the current code goes

| Branch module (`manylatents/evals/`) | `manylatents/benchmarking/` |
|---|---|
| `inputs.py` | `tasks.py` (Task, the checks) and `inputs.py` (Representation, kept) |
| `folds.py` | `splits.py` (SplitPlan, `holdout` and `external` added) |
| `readers.py` | `producers.py` (Producer protocol, ReaderProducer, GivenPredictions) |
| `measures.py` | `manylatents/metrics/prediction.py` (Measure gains `level` and `aggregate`) |
| `resample.py`, `null.py` | `stats.py` (summarize; strata; `null_kind`) |
| `run.py` | `run.py` (run_benchmark and run_suite as compositions) |
| `result.py` | `result.py` (score table schema added) |

The public names `Representation`, `Target`, `run_benchmark` and `BenchmarkResult` stay. `Target` becomes a thin
constructor of a row-aligned `Task`.

## 7. Tests

- The regression test of section 4: `run_benchmark` rows unchanged.
- A given-predictions suite on synthetic items: a model that predicts the truth beats one that predicts noise; the
  `fixed_predictions` null gives `above_null` and `not_above_null`; `model_minus_model` has a paired interval.
- An item measure with a threshold: the success rate and its interval per stratum; a stratum under 10 items is
  `unavailable`.
- An `object` task with a fake external scorer (a table of per-item values with one missing item): the missing item is a
  status, not a number.
- `external` and `holdout` splits: the producer never sees a test item in training (a spy producer).
- `Suite.digest()` changes when any task, producer, measure or option changes, and not otherwise.
- `fit_scope="external"`, a sequence dataset (post only), a named numeric `pre`, and a mapping of layers in `evaluate()`.
- Save a linear probe, load it with `LoadedProbe`, and get the same predictions; a dimension mismatch is refused; the
  file holds no pickle.
- Wiring: `api.run(evals=...)` and `main.py` with `evals=default` give the same benchmark rows as a direct call; two
  multirun jobs' score tables merge, and tables with different `split_id` or suite digest are refused.
- Every rule test of the branch keeps passing.
- `TableSource` loads a synthetic benchmark (an `object` task, two given-prediction models, strata, external scores with
  one missing item) and `summarize` gives per-stratum rows and `model_minus_model`.
- No file under `manylatents/` imports `manylatents.evals`, and the package does not exist.

## 8. Not in v0.1

- The engine producer and the tool producer (the protocol is in; the implementations wait for #344 and the engine's tool
  seam).
- A structure scorer. The interface reads its per-item table; running the tool is the engine's job.
- Parquet, a Hydra config group, ranking measures.

## 9. Calls taken by default (César can overrule)

1. The `fixed_predictions` null is reported for given predictions and loaded probes, named as such in `null_kind`.
2. The name is "producer".
3. With strata, the bootstrap resamples the whole task, and each stratum is computed on its resampled items.

## 10. Names (César, 2026-11-27)

- `manylatents.metrics`: every measure. The four array measures and the item measures of this design move from
  `evals/measures.py` to `manylatents/metrics/prediction.py`, a registry beside the geometric one. They share the package,
  not the protocol: a prediction measure is `(predictions, truths) -> float` or `(prediction, truth) -> float`.
- `manylatents.benchmarking`: the machinery of this design. No package is called `evals`.
- `evaluate()` keeps its name.
- Schema names change with the package: `manylatents.benchmarking/row@1`, `comparison@1`, `score@1`.
