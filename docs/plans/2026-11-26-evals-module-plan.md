# `manylatents.evals` v0.1: implementation plan

Status: draft, 2026-11-26. Branch `feat/evals-v0.1`. Base: `main` c594bc4 (0.1.10).
Contract: `docs/plans/2026-11-26-evals-module-design.md` (the design). Where this plan and the
design differ, the design wins, except for the decisions in section 1. They are deliberate and
are listed for review.

## 0. Order and shared rules

| Group | Builds | Needs |
|---|---|---|
| G1 | `inputs.py`, `folds.py`, the test package and its synthetic data | nothing |
| G2 | `measures.py`, `readers.py` | G1 (the test package only) |
| G3 | `resample.py`, `null.py` | G1 (the test package only) |
| G4 | `run.py`, `result.py`, `__init__.py` exports | G1, G2, G3 |
| G5 | `docs/evals.md`, the mkdocs nav entry, a CHANGELOG line, the torch-free import check | G4 |

G2 and G3 touch different files. They can run at the same time after G1.

Shared rules (each brief repeats them):

- Work in `/Users/cmvcordova/code/lrw/manylatents-evals`, branch `feat/evals-v0.1`. The env
  `.venv` is ready. Use `uv run --frozen ...`. Never pip, never `uv pip install`, never `uv add`.
  Do not change `pyproject.toml` dependencies, `uv.lock` or any pin.
- Test command: `uv run --frozen pytest tests/evals -q`.
- Package code imports only the standard library, numpy, scipy, pandas, scikit-learn, and
  `manylatents.utils.exceptions`. It never imports torch, lightning, hydra, `manylatents.metrics`,
  `manylatents.api`, `manylatents.evaluate` or `manylatents.experiment`.
- Style: `from __future__ import annotations`, a module docstring, Google-style docstrings, lines
  of at most 100 characters (no linter is configured in `pyproject.toml`).
- Only `MeasurementUnavailable` (`manylatents/utils/exceptions.py`, a `ValueError` subclass)
  becomes `status = "unavailable"`. Every other exception propagates.
- Tests: plain pytest functions, `np.random.default_rng(seed)`, synthetic data of at most 3,000
  rows, no network, each test under 5 s.
- Mutation check: for each new test, break the code once on purpose, see that test fail, and
  restore the code. Name the mutations in the commit body.
- One commit per group (G5 may use two), on `feat/evals-v0.1` only. The body says what ran
  (command and pass counts). It ends with the two trailer lines of the task brief.
- Local work only: never push, merge, open a pull request or write to GitHub. Never `git add -f`.
  Never commit data files (`.h5ad`, `.npy`, `.csv` outputs, workspaces).
- This repository is public. Name no downstream project, private repository, app or person in any
  file. The task brief lists the forbidden words. Check the staged diff for them before each
  commit.
- If a rule is unclear or the work keeps growing, stop and report. Do not guess.

## 1. Decisions on points the design leaves open (review these)

| # | Point | Decision | Reason |
|---|---|---|---|
| D1 | **Conflict.** §4.6 says `not_decidable` if `min_attainable_p > alpha`. §5 says six groups in two classes of three give `min_attainable_p = 0.05` and `not_decidable` at `alpha = 0.05`. Both cannot hold. | The rule is `min_attainable_p >= alpha`. Confirm before merge. | It keeps the design's test. A test whose smallest p equals alpha can reject only at its single most extreme arrangement. In the six-group case, the label swap of the observed arrangement ties it, so p is at least 0.1. |
| D2 | `pair_id` "links the two rows", but a row has no key. | Each row gets `cell_id`. A comparison carries `cell_id_a` and `cell_id_b`. | One added row field. |
| D3 | `anonymize` and class labels. `unreachable_classes` and the removed classes hold class labels. | `anonymize=True` also replaces each class label by its sha12. | A class label can name a thing as much as a target name does. |
| D4 | "GroupKFold, with the group order shuffled by the seed". scikit-learn has `GroupKFold(shuffle=True)` only from 1.6, with a different rule. `pyproject.toml` allows scikit-learn 1.2 and later. | An in-house `group_folds`: the GroupKFold rule (largest group first, into the fold with the fewest rows), with ties in size broken by a seeded shuffle of the groups. | The same folds on every scikit-learn version. It never reads the labels. |
| D5 | The cost of the null. The design counts one refit per permutation. | The primary reader is `knn`. Its scaler and its neighbour search do not read the labels. So the neighbours of each test row are fixed per fold, and the null re-votes them with the permuted labels. A test checks that this equals a refit. | 99 permutations cost 99 votes, not 99 × folds fits. |
| D6 | `n_permutations` in a row for an exact test. | It is m, the arrangements scored other than the observed one. Exact: m = count − 1 (19 for 20 arrangements). Then p = (b + 1)/(m + 1) is the exact p, and `min_attainable_p` = 1/(m + 1) = 1/count. | The p formula of the design stays as it is. |
| D7 | List-valued row fields. | Rows hold scalars only. `seeds` and `split_id` are joined by `\|` in seed order. `unreachable_classes` is a JSON list. `reader_params` is a JSON object with sorted keys. | One row is one CSV line. |
| D8 | `null_quantile` for a `nuisance` target. | The 95th percentile of the null, for both roles. | The design names it for `signal` only. A nuisance decision uses the margin. |
| D9 | `n_boot = 0`. | Allowed: the interval is off, `interval_note` holds `interval_off`, and every primary row is `not_decidable`. Values 1 to 9 are a `ValueError`. | It mirrors `n_permutations = 0`. `bootstrap_ci` also needs at least 10. |
| D10 | Precedence of the decision rules. | `reported` (not primary), then `descriptive`, then `not_decidable`, then the rule of the role. | A target that the pipeline saw supports no decision. |
| D11 | A missing group id. | `ValueError`. | Dropping the row silently changes the grouped design. |
| D12 | `target_seen_by_pipeline` names a target that is not in the call. | `ValueError`. | A typo would make a descriptive row decidable. |
| D13 | A training fold with one class. | Every reader predicts that class for the fold. `note` counts these folds. | `LogisticRegression` cannot fit one class. |
| D14 | Rare classes when groups are given. | Removed with and without groups (rows of the class < fold count). | The design states the rule without a condition. |
| D15 | `module_version`. | `manylatents.evals.__version__ = "0.1.0"`. The manifest also records the manylatents version. | The module has its own schemas. |
| D16 | The interval of (value − null_mean). | `[ci_low − null_mean, ci_high − null_mean]`: `null_mean` is held fixed. `below_margin` iff `ci_high − null_mean < margin` (strict). | The design does not resample the null. |
| D17 | Categorical labels of mixed types. | Compared as `str(value)`. `1` and `"1"` are one class. | Mixed types cannot be sorted. |
| D18 | When comparisons exist. | `post_minus_pre` needs at least one `pre` and one `post` representation. `reader_minus_baseline` needs `baseline` in the readers. Otherwise there are none of that kind. | |
| D19 | Custom reader names. | A custom factory cannot use a built-in name. Primary is the built-in `knn` only. | |
| D20 | `max_rows` strata. | A missing value is its own stratum. The allocation is proportional, by largest remainder. | `train_test_split` fails on a class of one row. |
| D21 | `ConvergenceWarning`. | Caught per fold and counted in `note` (`convergence_warning_folds=N`). | Cheap, and it says when a linear reader did not converge. |
| D22 | Random streams. | Folds use `random_state=seed`. The bootstrap and the permutations use `default_rng([seeds[0], stable_int(target name), stream])`, stream 0 for the bootstrap and 1 for the permutations. One bootstrap and one permutation plan per target, shared by all representations and readers. | The same draws for every cell of a target, and no dependence on the order of the targets. |
| D23 | Notes and target names. | No note or message from this module contains a target name or a class label. | `anonymize` does not rewrite notes. |

## 2. Public API (exact)

```python
from manylatents.evals import (
    Representation, Target, run_benchmark, BenchmarkResult,
    ROW_SCHEMA, COMPARISON_SCHEMA, MANIFEST_SCHEMA, ROW_FIELDS, COMPARISON_FIELDS, __version__,
)
```

### 2.1 `Representation` (`manylatents/evals/inputs.py`)

```python
@dataclass(frozen=True, eq=False)
class Representation:
    name: str
    array: Any                        # dense (n, d) array-like, or a scipy sparse (n, d) matrix
    stage: str                        # "pre" | "post"; required
    fit_scope: str = "unknown"        # "all_rows" | "train_rows" | "unknown"
    target_seen_by_pipeline: bool | str | Iterable[str] = frozenset()
    meta: Mapping[str, Any] = field(default_factory=dict)

    n_rows: int      # property
    dim: int         # property
    sparse: bool     # property
    def saw(self, target_name: str) -> bool: ...
```

After `__post_init__`: `array` is a floating ndarray (float32 and float64 kept, other numeric
types become float64), or a CSR sparse matrix with floating data. `target_seen_by_pipeline` is
`True` or a `frozenset[str]`. `meta` is a plain dict of scalars.

### 2.2 `Target` (`manylatents/evals/inputs.py`)

```python
@dataclass(frozen=True, eq=False)
class Target:
    name: str
    values: Any                       # n values
    kind: str                         # "categorical" | "continuous"; required
    role: str = "signal"              # "signal" | "nuisance"
    source: str = "provided"          # "provided" | "derived"
    groups: Any = None                # n group ids, or None

    n_rows: int                       # property
    def missing(self) -> np.ndarray: ...   # bool mask, one per row
```

After `__post_init__`: `values` is an object array of `str` labels with `None` where missing
(categorical), or a float64 array with NaN where missing (continuous). `groups` is `None` or an
object array of `str` ids.

### 2.3 `run_benchmark` (`manylatents/evals/run.py`)

```python
ReaderFactory = Callable[[str, int], Any]   # factory(kind, seed) -> a new estimator

def run_benchmark(
    representations: Sequence[Representation],
    targets: Sequence[Target],
    *,
    readers: Sequence[str] | Mapping[str, ReaderFactory | None] = ("baseline", "knn", "linear"),
    folds: int = 5,
    seeds: Sequence[int] = (0,),
    n_boot: int = 1000,
    n_permutations: int = 99,
    alpha: float = 0.05,
    margin: float = 0.05,
    max_rows: int | None = 50_000,
) -> BenchmarkResult: ...
```

### 2.4 `BenchmarkResult` (`manylatents/evals/result.py`)

```python
@dataclass
class BenchmarkResult:
    rows: list[dict]           # schema manylatents.evals/row@1
    comparisons: list[dict]    # schema manylatents.evals/comparison@1
    manifest: dict             # schema manylatents.evals/manifest@1

    def write(self, folder: str | os.PathLike, anonymize: bool = False) -> dict[str, Path]: ...
```

`write` makes `folder` (with parents), and writes or overwrites `results.csv`, `comparisons.csv`
and `manifest.json`. It returns `{"results": path, "comparisons": path, "manifest": path}`.

### 2.5 Constants

| Name | Value |
|---|---|
| `__version__`, `MODULE_VERSION` | `"0.1.0"` |
| `ROW_SCHEMA` | `"manylatents.evals/row@1"` |
| `COMPARISON_SCHEMA` | `"manylatents.evals/comparison@1"` |
| `MANIFEST_SCHEMA` | `"manylatents.evals/manifest@1"` |

### 2.6 The row (`ROW_FIELDS`, in this order; then the `meta` keys of the representation, sorted)

| Group | Field | Type | Value |
|---|---|---|---|
| Identity | `benchmark_id` | str | sha12 of the manifest definition (section 2.8) |
| | `cell_id` | str | sha12 of `representation`, `target`, `reader`, `measure` joined by `"\x1f"` (D2) |
| | `representation` | str | |
| | `stage` | str | `pre` \| `post` |
| | `target` | str | |
| | `target_kind` | str | `categorical` \| `continuous` |
| | `target_role` | str | `signal` \| `nuisance` |
| | `target_source` | str | `provided` \| `derived` |
| | `reader` | str | |
| | `measure` | str | |
| | `primary` | bool | (reader, measure) is the primary pair of the kind |
| Value | `value` | float \| None | the mean over seeds of the pooled out-of-fold measure |
| | `ci_low`, `ci_high` | float \| None | 2.5th and 97.5th percentile of the resamples |
| | `se` | float \| None | standard deviation (ddof 1) of the resamples |
| | `chance` | float \| None | 1/K, 0.0 or None (section G2) |
| | `higher_is_better` | bool | `False` for a `nuisance` target |
| | `status` | str | `ok` \| `unavailable` |
| | `note` | str \| None | the reason when unavailable; else fold counters or None |
| Null | `null_mean`, `null_sd`, `null_quantile` | float \| None | primary rows only; quantile = 95th percentile (D8) |
| | `null_unit` | str \| None | `groups` \| `within_groups` \| `rows` |
| | `n_permutations` | int \| None | m (D6) |
| | `exact` | bool \| None | |
| | `p_value` | float \| None | (b + 1)/(m + 1) |
| | `min_attainable_p` | float \| None | 1/(m + 1) |
| | `alpha`, `margin` | float \| None | primary rows only |
| | `decision` | str | section G3 |
| | `null_note` | str \| None | `group_sizes_unequal`, `null_off`, `null unavailable: <reason>` |
| Design | `n_rows` | int | rows that this target keeps |
| | `n_rows_removed` | int | missing rows plus rows of removed classes |
| | `n_groups` | int \| None | |
| | `n_classes` | int \| None | K after removal |
| | `min_class_count` | int \| None | |
| | `groups_per_class_min` | int \| None | |
| | `unreachable_classes` | str | JSON list of class labels, sorted (`"[]"` when none) |
| | `fold_scheme` | str \| None | `group_kfold` \| `leave_one_group_out` \| `stratified_kfold` \| `kfold` |
| | `folds` | int \| None | the fold count used |
| | `seeds` | str | seeds joined by `\|` |
| | `split_id` | str \| None | split ids joined by `\|`, in seed order |
| | `interval_note` | str \| None | `few_groups`, `interval_off`, `unavailable: <reason>`, joined by `"; "` |
| Representation | `dim` | int | |
| | `sparse` | bool | |
| | `fit_scope` | str | |
| | `target_seen_by_pipeline` | bool | `rep.saw(target)` |
| Reader | `reader_params` | str | JSON object, sorted keys |
| Run | `module_version` | str | `"0.1.0"` |
| | `seconds` | float | wall time of the (representation, target, reader) block of the row |

### 2.7 The comparison (`COMPARISON_FIELDS`, in this order)

| Field | Type | Value |
|---|---|---|
| `benchmark_id` | str | as in the rows |
| `pair_id` | str | sha12 of `f"{comparison}\|{cell_id_a}\|{cell_id_b}"` |
| `comparison` | str | `post_minus_pre` \| `reader_minus_baseline` |
| `cell_id_a`, `cell_id_b` | str | the two rows; the difference is a − b |
| `target`, `target_kind`, `target_role`, `target_source` | str | |
| `measure` | str | |
| `primary` | bool | row a is primary |
| `representation_a`, `stage_a`, `reader_a` | str | |
| `representation_b`, `stage_b`, `reader_b` | str | |
| `value_a`, `value_b`, `difference` | float \| None | |
| `ci_low`, `ci_high`, `se` | float \| None | paired: percentiles of (resample a − resample b) |
| `higher_is_better` | bool | `False` for a `nuisance` target |
| `status` | str | `ok` only when both rows are `ok` |
| `note` | str \| None | `a unavailable: <note>` and/or `b unavailable: <note>` |
| `n_boot` | int | |
| `interval_note` | str \| None | as in the rows |
| `split_id` | str \| None | as in the rows |
| `module_version` | str | |

### 2.8 The manifest

```text
schemas          {"row": ROW_SCHEMA, "comparison": COMPARISON_SCHEMA, "manifest": MANIFEST_SCHEMA}
benchmark_id     sha12 of json.dumps({module_version, arguments, representations, targets,
                 subsample}, sort_keys=True)
module_version   "0.1.0"
anonymized       false (true in a file written with anonymize=True)
versions         {"manylatents", "python", "numpy", "scipy", "pandas", "scikit-learn"}
arguments        {"readers": [{"name", "builtin", "factory"}], "folds", "seeds", "n_boot",
                 "n_permutations", "alpha", "margin", "max_rows"}
representations  [{"name", "stage", "shape", "dtype", "sparse", "fingerprint", "fit_scope",
                 "target_seen_by_pipeline", "meta"}]
                 fingerprint = full sha256 hex of f"{shape}|{dtype}|{'csr' or 'dense'}"
                 target_seen_by_pipeline = true, or a sorted list of names
targets          [{"name", "kind", "role", "source", "groups", "status", "note", "n_rows",
                 "n_missing", "removed_classes", "n_rows_rare", "n_groups", "n_classes",
                 "fold_scheme", "folds", "split_ids", "unreachable_classes", "null_unit",
                 "exact", "n_permutations", "null_note"}]
                 split_ids = {"<seed>": "<split_id>"}
subsample        null, or {"n_rows_input", "n_rows_used", "max_rows", "seed", "stratified_by",
                 "rows_sha256"}
```

## 3. Build groups

Each brief below is complete. A coding agent can build its group from the brief alone.

### G1. `inputs.py`, `folds.py`, the test package

**Context.** `manylatents` is a public Python library for dimensionality reduction. You build the
first part of a new subpackage, `manylatents.evals` v0.1. It benchmarks representations of the same
rows (a data matrix, a reduced matrix, an embedding) against targets: how well does a reader
fitted on a representation predict the target on held-out rows? Later groups build the measures,
the readers, the resampling, the null, the run loop and the result. You build the input
dataclasses, their checks, the row subsample, and the fold assignment.

**Environment and rules.**
- Repo `/Users/cmvcordova/code/lrw/manylatents-evals`, branch `feat/evals-v0.1` (already checked
  out). The env `.venv` is ready. Run Python with `uv run --frozen ...`. Never pip, never
  `uv pip install`, never `uv add`. Do not change `pyproject.toml`, `uv.lock` or any pin.
- Package code imports only the standard library, numpy, scipy, pandas, scikit-learn, and
  `manylatents.utils.exceptions`. Never torch, lightning, hydra, `manylatents.metrics`,
  `manylatents.api`, `manylatents.evaluate`.
- `from __future__ import annotations`; module docstrings; Google-style docstrings; lines of at
  most 100 characters.
- Tests: plain pytest functions, `np.random.default_rng(seed)`, at most 3,000 rows, no network.
- Mutation check: for each new test, break the code once on purpose, see the test fail, restore.
- Local work only. Never push, merge or open a pull request. Never `git add -f`. Never commit data
  files. The repo is public: name no downstream project, app or person in any file.
- If something is unclear or keeps growing, stop and report it. Do not guess.

**Files.**

| Action | Path |
|---|---|
| create | `manylatents/evals/__init__.py`: only the docstring `"""Benchmark representations of the same rows against targets (v0.1). It imports no torch."""` (G4 adds the exports) |
| create | `manylatents/evals/inputs.py` |
| create | `manylatents/evals/folds.py` |
| create | `tests/evals/__init__.py` (empty; the same pattern as `tests/algorithms/__init__.py`) |
| create | `tests/evals/conftest.py` |
| create | `tests/evals/test_inputs.py`, `tests/evals/test_folds.py` |

**`inputs.py`.**

```python
STAGES = ("pre", "post")
FIT_SCOPES = ("all_rows", "train_rows", "unknown")
TARGET_KINDS = ("categorical", "continuous")
TARGET_ROLES = ("signal", "nuisance")
TARGET_SOURCES = ("provided", "derived")

def sha12(text: str) -> str
    # hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
def stable_int(text: str) -> int
    # int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16); no PYTHONHASHSEED dependence
def rng_for(seed: int, name: str, stream: int) -> np.random.Generator
    # np.random.default_rng([int(seed), stable_int(name), int(stream)])

@dataclass(frozen=True, eq=False)
class Representation:
    name: str
    array: Any
    stage: str
    fit_scope: str = "unknown"
    target_seen_by_pipeline: bool | str | Iterable[str] = frozenset()
    meta: Mapping[str, Any] = field(default_factory=dict)
    # properties n_rows, dim, sparse; method saw(target_name) -> bool

@dataclass(frozen=True, eq=False)
class Target:
    name: str
    values: Any
    kind: str
    role: str = "signal"
    source: str = "provided"
    groups: Any = None
    # property n_rows; method missing() -> np.ndarray[bool]

def check_inputs(representations: Sequence[Representation], targets: Sequence[Target]) -> int
def subsample_rows(n_rows: int, max_rows: int | None, strata: np.ndarray | None,
                   seed: int) -> np.ndarray | None
```

Rules for `Representation.__post_init__` (set fields with `object.__setattr__`; every failure is a
`ValueError` whose message names the representation):
1. `name` is a non-empty `str`. `stage` is in `STAGES`. `fit_scope` is in `FIT_SCOPES`.
2. Sparse input (`scipy.sparse.issparse`): `X = array.tocsr()`. It must be 2-D with at least one
   row and one column. If its dtype is not floating, `X = X.astype(np.float64)`. If
   `np.isfinite(X.data)` is not all true: "has non-finite values". Never call `toarray`,
   `todense` or `.A`. A sparse matrix stays sparse.
3. Dense input: `X = np.asarray(array)`. It must be 2-D, at least 1 × 1, with a real numeric or
   bool dtype (complex and object are refused). If the dtype is not floating, `X =
   X.astype(np.float64)`. All values must be finite.
4. `target_seen_by_pipeline`: `True` (also `np.True_`) stays `True`. `False` or `None` becomes
   `frozenset()`. A `str` becomes `frozenset({value})`. Any other iterable becomes a frozenset of
   its items, and each item must be a `str`.
5. `meta`: a Mapping with non-empty `str` keys and scalar values (`None`, `bool`, `int`, `float`,
   `str`; numpy scalars become Python scalars with `.item()`). Stored as a new `dict`.
6. Properties: `n_rows = array.shape[0]`, `dim = array.shape[1]`, `sparse =
   scipy.sparse.issparse(array)`. `saw(name)` is true when `target_seen_by_pipeline is True` or
   `name in target_seen_by_pipeline`.
7. Normalization is idempotent: `dataclasses.replace(rep, array=rep.array[idx])` must work.

Rules for `Target.__post_init__` (every failure is a `ValueError` naming the target):
1. `name` is a non-empty `str`. `kind`, `role`, `source` are in their tuples.
2. `values`: `raw = np.asarray(values, dtype=object)`. It must be 1-D with at least one value.
3. Missing: `pd.isna(raw)` (None, NaN, pd.NA, NaT), or a `str` equal to `""`.
4. Categorical: an object array where each kept value is `str(v)` and each missing value is
   `None` (D17).
5. Continuous: a float64 array with NaN where missing. A kept value that `float()` cannot convert:
   "is continuous but has non-numeric values". A kept value that is infinite: "has infinite
   values".
6. `groups`: `None`, or 1-D with one id per value ("groups must have one id per row"). A missing
   id (`pd.isna` or `""`): "groups contain missing ids" (D11). Stored as an object array of
   `str(v)`.
7. `missing()`: categorical `np.array([v is None for v in values], dtype=bool)`; continuous
   `np.isnan(values)`.
8. Normalization is idempotent: `dataclasses.replace(t, values=t.values[idx], groups=...)` works.

Rules for `check_inputs`:
- An item that is not a `Representation` (or not a `Target`): `TypeError`.
- Empty `representations` or empty `targets`: `ValueError`.
- Duplicate representation names, or duplicate target names: `ValueError`.
- Every representation and every target has the same `n_rows`, or `ValueError` with the counts
  ("row counts differ: representation 'a' has 10 rows, target 'y' has 9 rows").
- Each name in a representation's `target_seen_by_pipeline` (when it is not `True`) is a target
  name, or `ValueError` (D12).
- Returns n.

Rules for `subsample_rows` (design §4.8, D20):
- Returns `None` when `max_rows is None` or `n_rows <= max_rows`.
- `rng = np.random.default_rng(seed)`.
- `strata is None`: `np.sort(rng.choice(n_rows, size=max_rows, replace=False))`.
- Otherwise the key of row i is `"\x00missing"` when `strata[i] is None`, else `str(strata[i])`.
  Strata are taken in sorted key order. The quota of stratum s is `max_rows * c_s / n_rows`. Each
  stratum gets `floor(quota)`. The remaining rows go one each to the strata with the largest
  fractional parts (ties: the earlier stratum in sorted order; use a stable sort). Rows of each
  stratum are drawn with `rng.choice(rows_s, size=alloc_s, replace=False)`, stratum by stratum in
  sorted order.
- Returns the sorted int64 row indices.

**`folds.py`.**

```python
MIN_GROUPS = 3

@dataclass(frozen=True, eq=False)
class TargetDesign:
    name: str
    kind: str
    role: str
    source: str
    rows: np.ndarray                      # int64 indices of the rows the target keeps, ascending
    y: np.ndarray                         # categorical: int64 codes 0..K-1; continuous: float64
    classes: tuple[str, ...] | None       # classes[code] is the label; sorted; None if continuous
    groups: np.ndarray | None             # int64 group codes 0..G-1 of the kept rows, or None
    n_rows: int                           # len(rows)
    n_missing: int
    removed_classes: tuple[str, ...]      # sorted
    n_rows_rare: int                      # rows of the removed classes
    n_rows_removed: int                   # n_missing + n_rows_rare
    n_groups: int | None
    n_classes: int | None
    min_class_count: int | None
    groups_per_class_min: int | None
    unreachable_classes: tuple[str, ...]  # sorted
    fold_scheme: str | None
    n_folds: int | None
    seeds: tuple[int, ...]
    fold_vectors: tuple[np.ndarray, ...]  # one int64 vector of length n_rows per seed
    split_ids: tuple[str, ...]            # one per seed
    unavailable: str | None               # the reason when every cell of this target is unavailable

def prepare_target(target: Target, *, folds: int, seeds: Sequence[int]) -> TargetDesign
def group_folds(group_codes: np.ndarray, n_folds: int, seed: int) -> np.ndarray
def split_id(fold: np.ndarray) -> str
def find_unreachable_classes(y: np.ndarray, group_codes: np.ndarray,
                             classes: Sequence[str]) -> tuple[str, ...]
```

Rules for `prepare_target`, in this order (design §4.2):
1. `keep = ~target.missing()`. `n_missing` = rows removed here. Missing rows leave this target only.
2. With groups: G = distinct group ids among the kept rows. If G < 3: unavailable,
   `"fewer than 3 groups (G)"`. The fold count k = `min(folds, G)`. Without groups: k = `folds`.
3. Categorical: a class with fewer kept rows than k is removed. Record `removed_classes` (sorted)
   and `n_rows_rare` (D14). Then, with groups, recount G on the remaining rows. If G < 3:
   unavailable, as in step 2. Set k = `min(k, G)`.
4. Checks on the remaining rows: none left: unavailable `"no rows left"`. Categorical with fewer
   than 2 classes: unavailable `"fewer than 2 classes (K)"`. Continuous with fewer than 2 distinct
   values: unavailable `"the target is constant"`. Without groups and fewer rows than k:
   unavailable `"fewer rows (n) than folds (k)"`.
5. Encode. `classes` = sorted remaining labels. `y` = their int64 codes. Continuous `y` = float64.
   Group codes = position of `str(id)` in the sorted distinct ids of the remaining rows.
6. One fold vector per seed. It is made once and reused by every representation, reader and
   permutation.
   - With groups: `group_folds(groups, k, seed)`. `fold_scheme = "leave_one_group_out"` when
     k == G, else `"group_kfold"`.
   - Categorical, no groups: `StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)`.
     For each `(i, (_, test))` of `split(np.zeros((n, 1)), y)`, set `fold[test] = i`.
     `fold_scheme = "stratified_kfold"`.
   - Continuous, no groups: `KFold(n_splits=k, shuffle=True, random_state=seed)` the same way.
     `fold_scheme = "kfold"`.
7. `split_ids = tuple(split_id(f) for f in fold_vectors)`.
8. Counts: `n_groups` (None without groups), `n_classes` = K, `min_class_count`,
   `groups_per_class_min` = the smallest count of distinct groups over the classes (categorical
   with groups only), `unreachable_classes = find_unreachable_classes(...)` (categorical with
   groups only, else `()`).
9. An unavailable design keeps what is known (`rows`, `n_rows`, `n_missing`, removed classes,
   `n_groups`) and has `fold_scheme = None`, `n_folds = None`, `fold_vectors = ()`,
   `split_ids = ()`. Unknown counts are `None`.
10. Reasons never contain the target name or a class label (D23).

Rules for `group_folds` (label-free GroupKFold, D4). It has no label argument.
- G = `group_codes.max() + 1`; the codes are 0..G−1. If `n_folds > G`: `ValueError`.
- `sizes = np.bincount(group_codes, minlength=G)`.
- `order = np.random.default_rng(seed).permutation(G)`, then
  `order = order[np.argsort(-sizes[order], kind="stable")]`.
- `load = np.zeros(n_folds, np.int64)`. For each g in `order`: `f = int(np.argmin(load))`,
  `assign[g] = f`, `load[f] += sizes[g]`.
- Returns `assign[group_codes]` as int64. When `n_folds == G`, each group is its own fold.

`split_id(fold)` = `hashlib.sha256(np.ascontiguousarray(fold, dtype=np.int64).tobytes())
.hexdigest()[:12]`.

`find_unreachable_classes`: the labels of the classes whose rows lie in one group only, in code
order (the classes are sorted). A reader cannot predict such a class when its group is held out.

**`tests/evals/conftest.py`** (later groups use it; keep these names and signatures):

```python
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
```

**Tests: `tests/evals/test_inputs.py`.**

| Test | Asserts |
|---|---|
| `test_dense_array_is_counted_and_made_float` | an int (5, 3) array: `n_rows == 5`, `dim == 3`, `sparse is False`, dtype float64; a float32 array keeps float32 |
| `test_sparse_array_stays_sparse` | a COO and a CSR input both give `sp.issparse(rep.array)` and format `"csr"`; an int sparse input gets float64 data |
| `test_non_finite_representation_is_refused` | NaN in a dense array and inf in sparse data: `ValueError` matching `"non-finite"` |
| `test_array_must_be_two_dimensional_and_numeric` | 1-D, 3-D, object and complex arrays: `ValueError` |
| `test_bad_labels_are_refused` (parametrized) | a bad `stage`, `fit_scope`, `kind`, `role`, `source`, and an empty name: `ValueError` |
| `test_missing_values_are_none_nan_or_empty_string` | categorical `["a", None, nan, "", "b"]`: `missing()` is `[F, T, T, T, F]`, kept values are `"a"`, `"b"`; continuous `[1.0, None, nan, "", 2]`: the same mask, values float64 with NaN |
| `test_categorical_values_are_compared_as_strings` | `[1, "1", 2]` gives `["1", "1", "2"]` |
| `test_continuous_values_must_be_finite_numbers` | `["a", 1.0]` and `[1.0, inf]`: `ValueError` |
| `test_groups_are_checked` | a length mismatch and a `None` id: `ValueError`; valid ids are stored as `str` |
| `test_target_seen_by_pipeline_is_normalized` | `True` stays `True`; `"a"` gives `frozenset({"a"})`; `["a", "b"]` a frozenset; the default is empty; `saw` follows; a non-str item: `ValueError` |
| `test_meta_must_hold_scalars` | `{"algorithm": "x", "k": np.int64(15)}` gives Python scalars; `{"x": [1]}`: `ValueError` |
| `test_replace_is_idempotent` | `dataclasses.replace` with sliced arrays gives equal normalized fields |
| `test_check_inputs_requires_equal_row_counts` | 10 rows against 9: `ValueError` matching `"row counts differ"` |
| `test_check_inputs_requires_unique_names` | duplicate representation names and duplicate target names: `ValueError` |
| `test_check_inputs_refuses_an_unknown_seen_target` | `target_seen_by_pipeline={"nope"}`: `ValueError` |
| `test_check_inputs_refuses_wrong_types_and_empty_lists` | `TypeError` for a wrong item, `ValueError` for an empty list; a valid call returns n |
| `test_subsample_rows_keeps_stratum_proportions` | n = 1,000 with strata 700 `"a"` / 300 `"b"`, `max_rows=100`: 100 sorted unique indices, 70 and 30 per stratum |
| `test_subsample_rows_largest_remainder` | strata 1/1/1 of n = 3 with `max_rows=2`: the two earlier strata in sorted order get one row each |
| `test_subsample_rows_missing_is_its_own_stratum` | `None` values form one stratum and are sampled in proportion |
| `test_subsample_rows_is_seeded` | the same seed gives equal output; another seed differs |
| `test_subsample_rows_returns_none_below_the_cap` | `n_rows <= max_rows` and `max_rows=None` give `None` |
| `test_hash_helpers` | `sha12("x") == hashlib.sha256(b"x").hexdigest()[:12]`; `stable_int` is stable; `rng_for` with equal arguments gives equal draws |

**Tests: `tests/evals/test_folds.py`.**

| Test | Asserts |
|---|---|
| `test_no_group_is_in_train_and_test` | 12 groups, `folds=5`: for each fold, the groups of its test rows and the groups of its train rows do not intersect; folds are 0..4 and none is empty |
| `test_group_folds_do_not_read_labels` | two categorical targets with the same groups and different labels (no removal) give equal fold vectors and split ids |
| `test_group_folds_balance_and_seed` | 10 equal groups: seed 0 and seed 1 give different vectors, the same seed gives equal ones; for unequal sizes, the fold sizes differ by at most the largest group size |
| `test_fewer_groups_than_folds_is_leave_one_group_out` | 4 groups, `folds=5`: `n_folds == 4`, `fold_scheme == "leave_one_group_out"`, each fold is one group |
| `test_fewer_than_three_groups_is_unavailable` | 2 groups: `unavailable == "fewer than 3 groups (2)"`, `fold_vectors == ()` |
| `test_removed_rows_can_leave_too_few_groups` | 3 groups, where one group holds only a rare class: after removal G = 2 and the design is unavailable |
| `test_rare_class_is_removed_and_recorded` | no groups, `folds=5`, class `"r"` with 3 rows: `removed_classes == ("r",)`, `n_rows_rare == 3`, `"r" not in classes`, `n_rows_removed == n_missing + 3` |
| `test_missing_rows_are_removed_for_this_target_only` | 4 missing values: `n_missing == 4` and `rows` skips exactly those indices |
| `test_stratified_folds_without_groups` | the fold vector equals the one built from `StratifiedKFold(5, shuffle=True, random_state=seed)`; `fold_scheme == "stratified_kfold"` |
| `test_kfold_for_a_continuous_target` | equals the `KFold` vector; `fold_scheme == "kfold"`; `classes is None` |
| `test_split_id_is_the_sha256_prefix_of_the_fold_vector` | 12 hex digits, equal to the sha256 formula, one per seed, different for two seeds |
| `test_unreachable_classes_are_classes_in_one_group` | class `"solo"` only in group `g0` (with at least `folds` rows): `unreachable_classes == ("solo",)`, `groups_per_class_min == 1` |
| `test_too_few_classes_is_unavailable` | one class: `"fewer than 2 classes (1)"`; a constant continuous target: `"the target is constant"` |
| `test_design_counts` | `n_rows`, `n_classes`, `min_class_count`, `n_groups` match hand counts |
| `test_reasons_do_not_name_the_target` | the unavailable reasons do not contain the target name or a class label |

**Run.** `uv run --frozen pytest tests/evals -q`. All tests pass. Do the mutation check.

**Commit.** Stage only the seven files. Subject: `feat(evals): input dataclasses and fold
assignment`. The body says what ran (the command and the pass count) and names the mutations.
It ends with the two trailer lines of the task brief, after a blank line.

### G2. `measures.py`, `readers.py`

**Context.** `manylatents` is a public Python library. You build part of `manylatents.evals` v0.1,
which benchmarks representations of the same rows against targets. A reader is fitted on the train
rows of each fold and predicts the test rows. A measure compares the pooled out-of-fold predictions
with the truth. You build the four measures with their chance levels and the primary table, and the
three built-in readers. G1 made `manylatents/evals/__init__.py` (a docstring only),
`inputs.py`, `folds.py`, and the test package `tests/evals/` with a `synth` fixture in
`tests/evals/conftest.py`: `synth.blobs(n=600, n_classes=3, dim=10, separation=6.0, seed=0)`
returns `(X, y)` with labels `"c0"`.., `synth.noise(n=600, dim=10, seed=1)` returns X, and
`synth.groups(n, n_groups, seed=2)` returns group ids. Your modules do not import G1's modules.

**Environment and rules.** The same as G1: repo `/Users/cmvcordova/code/lrw/manylatents-evals`,
branch `feat/evals-v0.1`, `uv run --frozen`, no pip, no dependency changes. Package code imports
only the standard library, numpy, scipy, pandas, scikit-learn, and `manylatents.utils.exceptions`
(`MeasurementUnavailable`, a `ValueError` subclass). Style: `from __future__ import annotations`,
docstrings, lines of at most 100 characters. Tests: at most 3,000 rows, no network. Mutation check
per test. Local commits only, no `git add -f`, no data files, no downstream names in any file.
If something is unclear or keeps growing, stop and report it.

**Files.** Create `manylatents/evals/measures.py`, `manylatents/evals/readers.py`,
`tests/evals/test_measures.py`, `tests/evals/test_readers.py`. Touch nothing else.

**`measures.py`.**

```python
@dataclass(frozen=True)
class Measure:
    name: str
    kind: str                                          # "categorical" | "continuous"
    fn: Callable[[np.ndarray, np.ndarray], float]      # fn(y_true, y_pred)
    chance: Callable[[np.ndarray], float | None]       # chance(y_true)

def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float
def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float
def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float
def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float

MEASURES: dict[str, Measure]      # keys: balanced_accuracy, macro_f1, spearman, r2
PRIMARY: dict[str, tuple[str, str]] = {
    "categorical": ("knn", "balanced_accuracy"),
    "continuous": ("knn", "spearman"),
}
def measures_for(kind: str) -> tuple[Measure, ...]
def is_primary(kind: str, reader: str, measure: str) -> bool
```

Rules (design §4.4):
- Inputs are 1-D and of equal length, else `ValueError`. An empty input: `MeasurementUnavailable`.
  Each function returns a Python `float`.
- Categorical inputs are int codes 0..K−1. `y_pred` may hold a code that is not in `y_true` (a
  resample can lack a class).
- `balanced_accuracy`: the mean over the classes present in `y_true` of the recall of the class.
  Use `np.bincount`: `total = bincount(y_true, minlength=M)`, `hit = bincount(y_true[y_true ==
  y_pred], minlength=M)`, M = 1 + the largest code in either input; the mean of `hit/total` where
  `total > 0`. It equals `sklearn.metrics.balanced_accuracy_score`.
- `macro_f1`: the mean over the classes present in `y_true` of `2 tp / (n_true + n_pred)`. It equals
  `f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0)`.
- `spearman`: float inputs. Non-finite input: `MeasurementUnavailable`. If either input is constant
  (`np.ptp == 0`): `MeasurementUnavailable("spearman is undefined when the truth or the prediction
  is constant")`. Otherwise the Pearson correlation of `scipy.stats.rankdata` ranks (average ties),
  clipped to [−1, 1]. It equals `scipy.stats.spearmanr(a, b)[0]`.
- `r2`: float inputs. Non-finite: `MeasurementUnavailable`. If the sum of squares of `y_true`
  about its mean is 0: `MeasurementUnavailable("r2 is undefined for a constant truth")`. Otherwise
  `1 − ss_res / ss_tot`, not clipped (it can be negative). It equals `sklearn.metrics.r2_score`.
- Chance (named module-level functions, not lambdas): `balanced_accuracy` gives
  `1 / np.unique(y_true).size` (K = the classes in the scored rows); `macro_f1` gives `None`;
  `spearman` and `r2` give `0.0`.
- `measures_for("categorical")` = (balanced_accuracy, macro_f1). `measures_for("continuous")` =
  (spearman, r2). Another kind: `ValueError`.
- `is_primary(kind, reader, measure)` is `PRIMARY[kind] == (reader, measure)`.

**`readers.py`.**

```python
BUILTIN_READERS = ("baseline", "knn", "linear")
KNN_NEIGHBORS = 15
KNN_SPARSE_MAX_FEATURES = 1000
ReaderFactory = Callable[[str, int], Any]     # factory(kind, seed) -> a new estimator

@dataclass(frozen=True)
class ReaderSpec:
    name: str
    factory: ReaderFactory | None = None      # None means the built-in of that name
    @property
    def builtin(self) -> bool: ...

@dataclass(frozen=True, eq=False)
class FoldNeighbors:
    test_rows: tuple[np.ndarray, ...]         # per fold: ascending row indices of the test rows
    neighbor_rows: tuple[np.ndarray, ...]     # per fold: (n_test, k) row indices of train neighbours
    n_neighbors: int

@dataclass(frozen=True, eq=False)
class Predictions:
    values: np.ndarray                        # pooled out-of-fold predictions, one per row
    neighbors: FoldNeighbors | None           # set for the built-in knn only
    single_class_folds: int
    convergence_warning_folds: int

def resolve_readers(readers) -> tuple[ReaderSpec, ...]
def knn_size(fold: np.ndarray) -> int
def knn_neighbors(X, fold: np.ndarray) -> FoldNeighbors
def knn_predict(neighbors: FoldNeighbors, y: np.ndarray, kind: str,
                n_classes: int | None = None) -> np.ndarray
def make_estimator(name: str, kind: str, seed: int, *, sparse: bool,
                   n_neighbors: int = KNN_NEIGHBORS)
def out_of_fold(spec: ReaderSpec, X, y: np.ndarray, fold: np.ndarray, *, kind: str, seed: int,
                n_classes: int | None = None) -> Predictions
def reader_params(spec: ReaderSpec, kind: str, *, sparse: bool,
                  n_neighbors: int | None = None) -> dict
```

Rules for `resolve_readers` (design §4.3, D19):
- A bare `str`: `ValueError` (it would read as single letters).
- A Mapping: for each `(name, value)`: `name` is a non-empty `str`. `value is None`: `name` must be
  built-in. `value` callable: `name` must not be built-in ("a custom reader cannot use a built-in
  name"). Anything else: `ValueError`.
- A sequence: each item is a built-in name; duplicates are refused.
- Empty: `ValueError`. The order of the input is kept.

Rules for folds and fitting:
- `fold` is an int vector, one per row, with values 0..F−1, none empty. For fold f, train = rows
  with `fold != f` and test = rows with `fold == f`. Every row is predicted exactly once.
- `X` is a dense ndarray or a CSR sparse matrix. `sparse = scipy.sparse.issparse(X)`. Never
  densify X.
- Scaling is fitted inside each fold on its train rows: `StandardScaler(with_mean=not sparse)`.
- `knn_size(fold)` = `min(KNN_NEIGHBORS, smallest train-fold size − 1)` (one k for all folds).
- `knn` guards (`MeasurementUnavailable`): sparse with more than 1,000 columns: "knn on a sparse
  representation with more than 1,000 features; use a reduced representation". `knn_size < 1`:
  "too few training rows for knn".
- `knn_neighbors`: for each fold, fit the scaler on `X[train]`, fit
  `NearestNeighbors(n_neighbors=k)` on the scaled train rows, and take
  `kneighbors(scaled X[test], return_distance=False)`. `neighbor_rows = train[ind]`. The labels
  are not read.
- `knn_predict`: categorical: for each test row, count the codes of its neighbours
  (`counts[np.arange(n_test), y[nb[:, j]]] += 1` over j) and take `counts.argmax(axis=1)`. On a tie
  this is the smallest code, which equals `KNeighborsClassifier`. Continuous: the mean of the
  neighbour values (equals `KNeighborsRegressor`). `n_classes` defaults to `y.max() + 1`. Output
  int64 (categorical) or float64, pooled over folds.
- D5: the result of `knn_predict` with any label vector equals a refit of
  `make_estimator("knn", ...)` with those labels in every fold. The null in G4 relies on it.
- `make_estimator`:

  | Reader | Categorical | Continuous |
  |---|---|---|
  | `baseline` | `DummyClassifier(strategy="most_frequent")` | `DummyRegressor(strategy="mean")` |
  | `knn` | `Pipeline([("scale", StandardScaler(with_mean=not sparse)), ("model", KNeighborsClassifier(n_neighbors=n_neighbors))])` | the same with `KNeighborsRegressor` |
  | `linear` | `Pipeline([("scale", ...), ("model", LogisticRegression(max_iter=1000, random_state=seed))])` | the same with `Ridge(alpha=1.0)` |

- `out_of_fold`:
  - Built-in `knn`: apply the guards, then `knn_neighbors` and `knn_predict`. Count
    `single_class_folds` (folds whose train rows hold one class). `neighbors` is set.
  - Every other reader, per fold: if categorical and the train rows hold one class, predict that
    class for the test rows and count the fold (D13). Otherwise build the estimator
    (`spec.factory(kind, seed)` for a custom reader, else `make_estimator(spec.name, kind, seed,
    sparse=sparse)`), fit it on `X[train], y[train]` inside
    `warnings.catch_warnings(record=True)` with `simplefilter("always")`, count the fold if any
    caught warning is a `sklearn.exceptions.ConvergenceWarning` (D21), re-emit the other caught
    warnings with `warnings.warn(w.message, w.category)`, and predict `X[test]`.
  - A prediction must have shape `(n_test,)`, else `ValueError`. Categorical predictions become
    int64. Continuous predictions become float64; a non-finite value raises
    `MeasurementUnavailable("the reader returned non-finite predictions")`.
- `reader_params` (JSON-able; G4 dumps it with `sort_keys=True`):
  - `baseline`: `{"model": "DummyClassifier", "strategy": "most_frequent"}` or
    `{"model": "DummyRegressor", "strategy": "mean"}`.
  - `knn`: `{"model": "KNeighborsClassifier" | "KNeighborsRegressor", "n_neighbors": n_neighbors
    or 15, "weights": "uniform", "scaler": "standard" | "standard_without_mean"}`.
  - `linear`: `{"model": "LogisticRegression", "max_iter": 1000, "scaler": ...}` or
    `{"model": "Ridge", "alpha": 1.0, "scaler": ...}`.
  - custom: `{"factory": f"{module}.{qualname}"}` (fall back to `repr(factory)`).
- Messages never contain a target name or a class label (D23).

**Tests: `tests/evals/test_measures.py`.**

| Test | Asserts |
|---|---|
| `test_balanced_accuracy_matches_sklearn` | random codes over 4 classes, with some predicted codes absent from `y_true`: equal to `balanced_accuracy_score` (warnings filtered) |
| `test_macro_f1_matches_sklearn_over_the_true_classes` | equal to `f1_score(..., labels=np.unique(y_true), average="macro", zero_division=0)` |
| `test_spearman_matches_scipy_with_ties` | equal to `spearmanr(a, b)[0]` on data with ties |
| `test_r2_matches_sklearn_and_is_not_clipped` | equal to `r2_score`; a bad prediction gives a value below 0 |
| `test_constant_vectors_are_unavailable` | spearman with a constant prediction or truth, and r2 with a constant truth: `MeasurementUnavailable` |
| `test_non_finite_and_empty_inputs` | NaN in continuous input and empty input: `MeasurementUnavailable`; unequal lengths: `ValueError` |
| `test_chance_levels` | balanced accuracy chance is `1/3` for 3 classes in `y_true`; macro_f1 `None`; spearman and r2 `0.0` |
| `test_constant_predictor_scores_chance` | predicting one class gives balanced accuracy `1/K` exactly |
| `test_primary_table` | `PRIMARY` as above; `is_primary("categorical", "knn", "balanced_accuracy")` is true; `("linear", "balanced_accuracy")` and `("knn", "macro_f1")` are false |
| `test_measures_for_kind` | the order of the names per kind; an unknown kind: `ValueError` |

**Tests: `tests/evals/test_readers.py`.**

| Test | Asserts |
|---|---|
| `test_resolve_default_readers` | the default tuple gives three built-in specs in order |
| `test_resolve_refuses_bad_readers` (parametrized) | a bare `"knn"`, an unknown name, duplicates, an empty tuple, a custom factory named `"knn"`, a `None` value under an unknown name: `ValueError` |
| `test_custom_factory_gets_kind_and_seed` | a recording factory is called with `("categorical", 7)` once per fold; `builtin` is false |
| `test_knn_matches_sklearn_classifier` | blobs n = 300, a 5-fold stratified fold vector: `out_of_fold(knn)` equals the pooled per-fold `make_estimator("knn", ...).fit(...).predict(...)` |
| `test_knn_matches_sklearn_regressor` | the same for a continuous target, with `np.allclose` |
| `test_knn_revote_with_permuted_labels_equals_refit` | for 3 seeded permutations of y: `knn_predict(neighbors, y_perm, ...)` equals the refit pipeline on `y_perm` (D5) |
| `test_knn_size_is_capped` | n = 12 with 3 folds: train folds of 8 give k = 7; `n_neighbors == 7` |
| `test_knn_on_wide_sparse_is_unavailable` | a sparse 50 × 1001 matrix: `MeasurementUnavailable` matching `"reduced representation"` |
| `test_knn_sparse_equals_dense` | a sparse 200 × 50 matrix and its dense copy give equal knn predictions |
| `test_linear_accepts_sparse` | a sparse 200 × 50 matrix: `linear` runs and gives one prediction per row |
| `test_every_row_is_predicted_once` | pooled predictions have length n; the test rows of the folds cover 0..n−1 once |
| `test_single_class_training_fold_predicts_that_class` | 3 folds where fold 2 holds all rows of class B: for `linear`, fold 2 is predicted as class A and `single_class_folds == 1` |
| `test_baseline_predicts_most_frequent_and_mean` | categorical: the most frequent train class per fold; continuous: the train mean per fold |
| `test_convergence_warnings_are_counted` | a custom factory returning `LogisticRegression(max_iter=1)`: `convergence_warning_folds` equals the fold count |
| `test_reader_params_are_json` | `json.dumps` works for every reader and kind; knn holds `n_neighbors`; a custom reader holds `factory` |
| `test_sparse_input_is_not_densified` | a `scipy.sparse.csr_matrix` subclass whose `toarray` and `todense` raise `AssertionError`, through `baseline` and `linear`: no assertion fires |

**Run.** `uv run --frozen pytest tests/evals -q`. All tests pass, including G1's. Do the mutation
check.

**Commit.** Stage only the four files. Subject: `feat(evals): measures with chance levels, and the
readers`. The body says what ran (command and pass count) and names the mutations. It ends with the
two trailer lines of the task brief, after a blank line.

### G3. `resample.py`, `null.py`

**Context.** `manylatents` is a public Python library. You build part of `manylatents.evals` v0.1,
which benchmarks representations of the same rows against targets. Each cell (representation,
target, reader, measure) has a value. You build (1) the bootstrap that gives each value an interval
and gives two cells of one target a paired difference, and (2) the permutation null and the
decision of a primary cell. Both work on row indices and target vectors only; they do not fit
readers. G1 made `manylatents/evals/__init__.py` (a docstring only), `inputs.py`, `folds.py`, and
`tests/evals/` with a `synth` fixture. Your modules do not import G1's or G2's modules.

**Environment and rules.** The same as G1: repo `/Users/cmvcordova/code/lrw/manylatents-evals`,
branch `feat/evals-v0.1`, `uv run --frozen`, no pip, no dependency changes. Package code imports
only the standard library, numpy, scipy, pandas, scikit-learn, and `manylatents.utils.exceptions`
(`MeasurementUnavailable`, a `ValueError` subclass). Style: `from __future__ import annotations`,
docstrings, lines of at most 100 characters. Tests: at most 3,000 rows, no network. Mutation check
per test. Local commits only, no `git add -f`, no data files, no downstream names in any file.
If something is unclear or keeps growing, stop and report it.

**Files.** Create `manylatents/evals/resample.py`, `manylatents/evals/null.py`,
`tests/evals/test_resample.py`, `tests/evals/test_null.py`. Touch nothing else.

**`resample.py`.**

```python
FEW_GROUPS = 10

@dataclass(frozen=True, eq=False)
class Bootstrap:
    unit: str                                  # "rows" | "groups"
    draws: np.ndarray                          # (n_boot, n_units) int32 unit indices
    unit_rows: tuple[np.ndarray, ...] | None   # "groups": the rows of group g; None for "rows"
    @property
    def n_boot(self) -> int: ...
    def rows(self, b: int) -> np.ndarray: ...  # the row indices of resample b

def draw_bootstrap(n_rows: int, group_codes: np.ndarray | None, n_boot: int,
                   rng: np.random.Generator) -> Bootstrap
def resampled(stat: Callable[[np.ndarray], float], boot: Bootstrap) -> np.ndarray
def percentile_interval(stats: np.ndarray) -> tuple[float, float, float]
def paired_interval(stats_a: np.ndarray, stats_b: np.ndarray) -> tuple[float, float, float]
def interval_note(n_groups: int | None) -> str | None
```

Rules (design §4.5):
- One `Bootstrap` per target, drawn once. Every cell of the target uses it, so a difference of two
  cells is paired. The caller passes `rng`.
- `draw_bootstrap`: `n_boot` is an int of at least 10, else `ValueError`. `n_rows >= 1`.
  - Without groups: unit `"rows"`, `draws = rng.integers(0, n_rows, size=(n_boot, n_rows),
    dtype=np.int64).astype(np.int32)`, `unit_rows = None`.
  - With groups (codes 0..G−1): unit `"groups"`. `unit_rows[g] = np.flatnonzero(group_codes ==
    g)`. `draws = rng.integers(0, G, size=(n_boot, G), dtype=np.int64).astype(np.int32)`. A
    resample takes all rows of each drawn group.
  - The docstring states the memory: n_boot × n_rows × 4 bytes for unit `"rows"` (200 MB at
    1,000 × 50,000).
- `rows(b)`: `"rows"` gives `draws[b]` as int64. `"groups"` gives
  `np.concatenate([unit_rows[g] for g in draws[b]])`.
- `resampled(stat, boot)`: `stat(boot.rows(b))` for each b, as a float64 array. Every resample
  must succeed. A `MeasurementUnavailable` from `stat` becomes `MeasurementUnavailable(f"bootstrap
  resample {b} is unavailable: {exc}")` (raised `from exc`). A non-scalar or non-finite value
  becomes `MeasurementUnavailable(f"bootstrap resample {b} gave a non-finite value")`.
- `percentile_interval(stats)`: `low, high = np.percentile(stats, [2.5, 97.5])`, `se =
  np.std(stats, ddof=1)`, as Python floats. Fewer than 2 values: `ValueError`.
- `paired_interval(a, b)`: equal shapes, else `ValueError`; then `percentile_interval(a - b)`.
- `interval_note(n_groups)`: `"few_groups"` when `n_groups is not None and n_groups < 10`, else
  `None`. The interval holds the fitted readers fixed; it leaves out the training variance.

**`null.py`.**

```python
DECISIONS = ("above_null", "not_above_null", "below_margin", "not_below_margin",
             "not_decidable", "descriptive", "reported")

@dataclass(frozen=True, eq=False)
class PermutationPlan:
    unit: str                # "groups" | "within_groups" | "rows"
    exact: bool
    values: np.ndarray       # (m, n) permuted target vectors in row space, input dtype
    n_permutations: int      # m
    min_attainable_p: float  # 1 / (m + 1)
    note: str | None         # "group_sizes_unequal" or None

def permutation_unit(values: np.ndarray, group_codes: np.ndarray | None) -> str
def count_arrangements(blocks: Sequence[np.ndarray], cap: int) -> int | None
def plan_permutations(values: np.ndarray, group_codes: np.ndarray | None, n_permutations: int,
                      rng: np.random.Generator) -> PermutationPlan
def p_value(observed: float, null: np.ndarray) -> float
def null_summary(null: np.ndarray) -> dict[str, float | None]
def decide(*, primary: bool, role: str, descriptive: bool, status: str,
           p_value: float | None, min_attainable_p: float | None, ci_high: float | None,
           null_mean: float | None, alpha: float, margin: float) -> str
```

`values` is the kept target vector (int codes or floats). `group_codes` are int codes 0..G−1, or
`None`.

Rules (design §4.6):
- `permutation_unit`: no groups: `"rows"`. Groups, and every group holds one distinct value:
  `"groups"`. Groups otherwise: `"within_groups"`.
- Blocks: `"rows"`: `[values]`. `"groups"`: `[L]`, where `L[g]` is the value of group g.
  `"within_groups"`: `[values[rows_g] for g in 0..G−1]`.
- `count_arrangements(blocks, cap)`: the count of distinct arrangements is the product over the
  blocks of the multinomial `len(block)! / prod(count_v!)` over the distinct values v of the block.
  Return the exact int when it is at most `cap`, else `None`. First a cheap check with
  `math.lgamma`: if the log count exceeds `log(cap) + 1`, return `None`. Otherwise compute exact
  integers with `math.comb` and stop as soon as the product exceeds `cap`.
- `plan_permutations`:
  - `n_permutations` is an int of at least 1, else `ValueError`. (The caller handles 0.)
  - `note = "group_sizes_unequal"` when the unit is `"groups"` and the group sizes differ. With
    unequal sizes this changes the class counts by rows; that is acceptable for balanced accuracy.
  - `count = count_arrangements(blocks, cap=n_permutations)`.
  - `count == 1`: `MeasurementUnavailable("the target has only one arrangement")`.
  - Exact when `count is not None` (count at most `n_permutations`): enumerate every distinct
    arrangement of each block once (sort the block, then the next-lexicographic-permutation
    algorithm), take the Cartesian product over the blocks (`itertools.product`, the first block
    outermost), map each to row space, and skip the one arrangement equal to the observed
    vector. m = count − 1 (D6). The order is deterministic.
  - Row space: `"rows"`: the arrangement itself. `"groups"`: `arrangement[group_codes]`.
    `"within_groups"`: `out[rows_g] = arrangement_g` for each g.
  - Otherwise (not exact): m = `n_permutations` draws. `"rows"`: `values[rng.permutation(n)]`.
    `"groups"`: `L[rng.permutation(G)][group_codes]`. `"within_groups"`: a copy where, for each g
    in order, `out[rows_g] = values[rows_g][rng.permutation(len(rows_g))]`. A draw may repeat the
    observed vector; that is allowed.
  - `min_attainable_p = 1 / (m + 1)`. For an exact plan this is 1/count, the exact minimum.
- `p_value(observed, null)`: m = `len(null)` (at least 1, else `ValueError`).
  `b = int(np.sum(null >= observed - 1e-12))`, the permutations at least as good as the observed
  value. Returns `(b + 1) / (m + 1)`. The test is one-sided; larger is better for all four
  measures.
- `null_summary(null)`: `{"null_mean": mean, "null_sd": std ddof 1 (None when m < 2),
  "null_quantile": np.percentile(null, 95)}` as floats (D8).
- `decide`, in this order (D10, D1, D16):

  | Step | Condition | Decision |
  |---|---|---|
  | 1 | not `primary` | `reported` |
  | 2 | `descriptive` (the target was seen by the pipeline of the representation, or `source` is `derived`) | `descriptive` |
  | 3 | `status != "ok"`, or any of `p_value`, `min_attainable_p`, `ci_high`, `null_mean` is `None` | `not_decidable` |
  | 4 | `min_attainable_p >= alpha` | `not_decidable` |
  | 5 | role `signal` | `above_null` if `p_value <= alpha`, else `not_above_null` |
  | 6 | role `nuisance` | `below_margin` if `ci_high - null_mean < margin`, else `not_below_margin` |

  Step 4 uses `>=`, not the `>` of design §4.6. This is decision D1 of the plan: the design's
  own test (six groups, two classes of three, 20 arrangements, `min_attainable_p = 0.05`) expects
  `not_decidable` at `alpha = 0.05`. Put a comment at step 4 that says so.
- Messages never contain a target name or a class label.

**Tests: `tests/evals/test_resample.py`.**

| Test | Asserts |
|---|---|
| `test_row_bootstrap_shape_and_seed` | unit `"rows"`, `draws.shape == (n_boot, n)`, dtype int32; equal rngs give equal draws; `rows(b)` has length n |
| `test_group_bootstrap_takes_whole_groups` | unit `"groups"`, `draws.shape == (n_boot, G)`; in `rows(b)`, the count of the rows of each group is a multiple of its size |
| `test_n_boot_must_be_at_least_ten` | `n_boot=5`: `ValueError` |
| `test_percentile_interval_and_se` | equal to `np.percentile(stats, [2.5, 97.5])` and `np.std(stats, ddof=1)` |
| `test_paired_interval_is_the_interval_of_differences` | equal to `percentile_interval(a - b)`; two identical stat arrays give (0, 0, 0) |
| `test_paired_difference_is_tighter_with_shared_resamples` | two stats over the same `Bootstrap`, where b = a + a small constant shift: the paired interval width is below the width of either single interval |
| `test_failing_resample_is_unavailable` | a stat that raises `MeasurementUnavailable` on one resample, or returns NaN: `MeasurementUnavailable` matching `"bootstrap resample"` |
| `test_few_groups_note` | `interval_note(9) == "few_groups"`; `interval_note(10) is None`; `interval_note(None) is None` |

**Tests: `tests/evals/test_null.py`.**

| Test | Asserts |
|---|---|
| `test_permutation_unit` | no groups: `"rows"`; constant within each group: `"groups"`; mixed within a group: `"within_groups"` |
| `test_six_groups_in_two_classes_have_twenty_arrangements` | `count_arrangements([np.array([0, 0, 0, 1, 1, 1])], cap=99) == 20`; `cap=10` gives `None` |
| `test_count_handles_large_blocks` | 3,000 rows of 2 classes with `cap=99` returns `None` quickly |
| `test_exact_plan_lists_every_other_arrangement_once` | 6 groups × 4 rows, classes 3/3, constant within groups, `n_permutations=99`: `exact`, `n_permutations == 19`, `min_attainable_p == 0.05`, the 19 vectors are distinct, none equals the observed, each is constant within groups with 3 groups per class |
| `test_random_plan_when_arrangements_exceed_the_cap` | 200 rows without groups: not exact, `n_permutations == 99`, `min_attainable_p == 0.01`, each vector has the multiset of the observed |
| `test_within_groups_plan_keeps_each_group_multiset` | for each vector and group, the sorted values of the group equal the observed ones |
| `test_group_plan_notes_unequal_sizes` | unequal group sizes: `note == "group_sizes_unequal"`; equal sizes: `None` |
| `test_one_arrangement_is_unavailable` | all values equal: `MeasurementUnavailable` |
| `test_plan_is_seeded` | equal rngs give equal `values` |
| `test_p_value_formula` | observed 0.9 with 99 nulls of 0.1: p = 0.01; with 99 nulls of 0.95: p = 1.0; a null equal to the observed counts as at least as good |
| `test_null_summary` | mean, ddof-1 sd and 95th percentile match numpy; one value gives `null_sd is None` |
| `test_decide_signal` | p = 0.01 with min p 0.01: `above_null`; p = 0.2: `not_above_null` |
| `test_decide_nuisance_margin` | `ci_high - null_mean = 0.03`: `below_margin`; `= 0.05`: `not_below_margin` (strict) |
| `test_decide_min_p_at_alpha_is_not_decidable` | min p 0.05 with alpha 0.05: `not_decidable`; min p 0.01: decided |
| `test_decide_missing_parts_are_not_decidable` | each of `p_value`, `ci_high`, `null_mean` set to `None`, and `status="unavailable"`: `not_decidable` |
| `test_decide_descriptive_comes_before_not_decidable` | `descriptive=True` with everything missing: `descriptive` |
| `test_decide_non_primary_is_reported` | `primary=False`: `reported`, whatever the other arguments are |

**Run.** `uv run --frozen pytest tests/evals -q`. All tests pass, including G1's. Do the mutation
check.

**Commit.** Stage only the four files. Subject: `feat(evals): paired bootstrap intervals and the
permutation null`. The body says what ran (command and pass count) and names the mutations. It
ends with the two trailer lines of the task brief, after a blank line.

### G4. `run.py`, `result.py`, `__init__.py`

**Context.** `manylatents` is a public Python library. `manylatents.evals` v0.1 benchmarks
representations of the same rows against targets with one call, `run_benchmark`. G1 to G3 built
the parts. You build the loop that joins them, the result rows and comparisons, the manifest, the
writer with `anonymize`, and the package exports. The tests use the `synth` fixture of
`tests/evals/conftest.py`: `synth.blobs(n=600, n_classes=3, dim=10, separation=6.0, seed=0)` gives
`(X, y)` with labels `"c0"`..; `synth.noise(n=600, dim=10, seed=1)` gives X;
`synth.groups(n, n_groups, seed=2)` gives ids `"g0"`..; `synth.grouped_classes(n_groups=6,
rows_per_group=40, n_classes=2, dim=8, separation=6.0, seed=0)` gives `(X, y, groups)` with the
target constant within each group (group g has class g % n_classes).

**Environment and rules.** The same as G1: repo `/Users/cmvcordova/code/lrw/manylatents-evals`,
branch `feat/evals-v0.1`, `uv run --frozen`, no pip, no dependency changes. Package code imports
only the standard library, numpy, scipy, pandas, scikit-learn, `manylatents` (for
`manylatents.__version__`; its `__init__` imports no torch) and `manylatents.utils.exceptions`
(`MeasurementUnavailable`). Style: `from __future__ import annotations`, docstrings, lines of at
most 100 characters. Tests: at most 3,000 rows, no network, under 5 s each. Never run a benchmark
above 10,000 rows on this laptop. Mutation check per test. Local commits only, no `git add -f`, no
data files, no downstream names in any file. If something is unclear or keeps growing, stop and
report it.

**Files.** Create `manylatents/evals/run.py`, `manylatents/evals/result.py`,
`tests/evals/test_run.py`, `tests/evals/test_result.py`. Replace the docstring-only
`manylatents/evals/__init__.py`. Touch nothing else. If an upstream module has a bug, stop and
report it; do not fix it here.

**The upstream API you use (already built).**

```python
# manylatents/evals/inputs.py
class Representation:  # name, array (float ndarray or CSR), stage, fit_scope,
                       # target_seen_by_pipeline (True | frozenset), meta (dict)
                       # n_rows, dim, sparse; saw(target_name) -> bool
class Target:          # name, values (object str/None, or float64 with NaN), kind, role, source,
                       # groups (None | object str); n_rows; missing() -> bool array
def check_inputs(representations, targets) -> int          # ValueError/TypeError; returns n
def subsample_rows(n_rows, max_rows, strata, seed) -> np.ndarray | None
def sha12(text) -> str
def rng_for(seed, name, stream) -> np.random.Generator      # default_rng([seed, stable_int(name), stream])

# manylatents/evals/folds.py
class TargetDesign:    # name, kind, role, source, rows, y, classes, groups, n_rows, n_missing,
                       # removed_classes, n_rows_rare, n_rows_removed, n_groups, n_classes,
                       # min_class_count, groups_per_class_min, unreachable_classes, fold_scheme,
                       # n_folds, seeds, fold_vectors, split_ids, unavailable
def prepare_target(target, *, folds, seeds) -> TargetDesign

# manylatents/evals/measures.py
class Measure:         # name, kind, fn(y_true, y_pred) -> float, chance(y_true) -> float | None
def measures_for(kind) -> tuple[Measure, ...]
def is_primary(kind, reader, measure) -> bool

# manylatents/evals/readers.py
BUILTIN_READERS = ("baseline", "knn", "linear")
class ReaderSpec:      # name, factory (None for a built-in), builtin
class FoldNeighbors:   # test_rows, neighbor_rows, n_neighbors
class Predictions:     # values, neighbors (knn only), single_class_folds, convergence_warning_folds
def resolve_readers(readers) -> tuple[ReaderSpec, ...]
def out_of_fold(spec, X, y, fold, *, kind, seed, n_classes=None) -> Predictions
def knn_predict(neighbors, y, kind, n_classes=None) -> np.ndarray
def reader_params(spec, kind, *, sparse, n_neighbors=None) -> dict

# manylatents/evals/resample.py
class Bootstrap:       # unit, draws, unit_rows, n_boot, rows(b)
def draw_bootstrap(n_rows, group_codes, n_boot, rng) -> Bootstrap   # n_boot >= 10
def resampled(stat, boot) -> np.ndarray                             # MeasurementUnavailable
def percentile_interval(stats) -> (low, high, se)
def paired_interval(stats_a, stats_b) -> (low, high, se)
def interval_note(n_groups) -> "few_groups" | None

# manylatents/evals/null.py
class PermutationPlan: # unit, exact, values (m, n), n_permutations, min_attainable_p, note
def plan_permutations(values, group_codes, n_permutations, rng) -> PermutationPlan  # n >= 1
def p_value(observed, null) -> float
def null_summary(null) -> {"null_mean", "null_sd", "null_quantile"}
def decide(*, primary, role, descriptive, status, p_value, min_attainable_p, ci_high,
           null_mean, alpha, margin) -> str
```

**`result.py`.**

```python
MODULE_VERSION = "0.1.0"
ROW_SCHEMA = "manylatents.evals/row@1"
COMPARISON_SCHEMA = "manylatents.evals/comparison@1"
MANIFEST_SCHEMA = "manylatents.evals/manifest@1"
ROW_FIELDS: tuple[str, ...]          # section "Row fields" below, in order
COMPARISON_FIELDS: tuple[str, ...]   # section "Comparison fields" below, in order

def cell_id(representation: str, target: str, reader: str, measure: str) -> str
    # sha12("\x1f".join((representation, target, reader, measure)))
def pair_id(comparison: str, cell_id_a: str, cell_id_b: str) -> str
    # sha12(f"{comparison}|{cell_id_a}|{cell_id_b}")
def fingerprint(rep: Representation) -> str
    # full sha256 hex of f"{list(shape)}|{dtype}|{'csr' if sparse else 'dense'}"
def build_manifest(*, arguments: dict, representations: Sequence[Representation],
                   targets: Sequence[dict], subsample: dict | None) -> dict
def benchmark_id(manifest: dict) -> str
    # sha12(json.dumps({k: manifest[k] for k in ("module_version", "arguments",
    #       "representations", "targets", "subsample")}, sort_keys=True))
def anonymized(rows: list[dict], comparisons: list[dict],
               manifest: dict) -> tuple[list[dict], list[dict], dict]

@dataclass
class BenchmarkResult:
    rows: list[dict]
    comparisons: list[dict]
    manifest: dict
    def write(self, folder: str | os.PathLike, anonymize: bool = False) -> dict[str, Path]
```

Row fields (`ROW_FIELDS`, in this order; a row then holds the `meta` keys of its representation):

```text
benchmark_id cell_id representation stage target target_kind target_role target_source reader
measure primary
value ci_low ci_high se chance higher_is_better status note
null_mean null_sd null_quantile null_unit n_permutations exact p_value min_attainable_p alpha
margin decision null_note
n_rows n_rows_removed n_groups n_classes min_class_count groups_per_class_min unreachable_classes
fold_scheme folds seeds split_id interval_note
dim sparse fit_scope target_seen_by_pipeline
reader_params
module_version seconds
```

Comparison fields (`COMPARISON_FIELDS`, in this order):

```text
benchmark_id pair_id comparison cell_id_a cell_id_b target target_kind target_role target_source
measure primary representation_a stage_a reader_a representation_b stage_b reader_b value_a
value_b difference ci_low ci_high se higher_is_better status note n_boot interval_note split_id
module_version
```

`build_manifest` returns (all values are plain JSON types; convert numpy scalars):

```text
schemas          {"row": ROW_SCHEMA, "comparison": COMPARISON_SCHEMA, "manifest": MANIFEST_SCHEMA}
benchmark_id     benchmark_id(...) of this dict
module_version   MODULE_VERSION
anonymized       False
versions         {"manylatents": manylatents.__version__, "python": platform.python_version(),
                 "numpy", "scipy", "pandas", "scikit-learn": their __version__}
arguments        as given by run.py
representations  [{"name", "stage", "shape": [n, d], "dtype": str, "sparse", "fingerprint",
                 "fit_scope", "target_seen_by_pipeline": True or a sorted list, "meta": dict}]
targets          as given by run.py (see the loop, step 9)
subsample        as given by run.py, or None
```

`anonymized` (design §4.7, D3) returns new objects and never changes its inputs:
- rows: `target` becomes `sha12(target)`. `unreachable_classes` becomes the JSON list of the sha12
  of each label. Keys that are not in `ROW_FIELDS` (the meta keys) are dropped.
- comparisons: `target` becomes `sha12(target)`.
- manifest (a deep copy): each `targets[i]["name"]`, each label in `removed_classes` and
  `unreachable_classes`, each name in a `representations[i]["target_seen_by_pipeline"]` list, and
  `subsample["stratified_by"]` (when not `None`) become their sha12. Each
  `representations[i]["meta"]` is removed. `anonymized` becomes `True`.
- Target values never enter a row, a comparison or the manifest, anonymized or not.

`write(folder, anonymize=False)`:
- `Path(folder).mkdir(parents=True, exist_ok=True)`. Use `anonymized(...)` when asked.
- `results.csv`: `pd.DataFrame(rows, columns=[*ROW_FIELDS, *sorted(meta keys)]).to_csv(path,
  index=False)`. Meta keys are the keys of the rows that are not in `ROW_FIELDS`.
- `comparisons.csv`: `columns=list(COMPARISON_FIELDS)`. No comparisons gives a header-only file.
- `manifest.json`: `json.dumps(manifest, indent=2, sort_keys=True) + "\n"`.
- Overwrites these three files. Returns `{"results": ..., "comparisons": ..., "manifest": ...}`.

**`run.py`.**

```python
def run_benchmark(
    representations: Sequence[Representation],
    targets: Sequence[Target],
    *,
    readers: Sequence[str] | Mapping[str, ReaderFactory | None] = ("baseline", "knn", "linear"),
    folds: int = 5,
    seeds: Sequence[int] = (0,),
    n_boot: int = 1000,
    n_permutations: int = 99,
    alpha: float = 0.05,
    margin: float = 0.05,
    max_rows: int | None = 50_000,
) -> BenchmarkResult
```

The loop:
1. Arguments (`ValueError`): `folds` is an int (not bool) of at least 2. `seeds` is a non-empty
   sequence (not a str) of distinct ints (not bool) in [0, 2**32 − 1]. `n_boot` is an int, 0 or at
   least 10 (D9). `n_permutations` is an int of at least 0. `0 < alpha < 1`. `margin` is finite
   and at least 0. `max_rows` is `None` or an int of at least 1. Then
   `specs = resolve_readers(readers)` and `n = check_inputs(representations, targets)`. A `meta`
   key that is in `ROW_FIELDS`: `ValueError`.
2. Subsample (design §4.8): the strata are the `values` of the first categorical target, or `None`.
   `idx = subsample_rows(n, max_rows, strata, seeds[0])`. If `idx` is not `None`, replace each
   representation's `array` by `array[idx]` and each target's `values` and `groups` by their
   `[idx]`, with `dataclasses.replace`. Sparse stays sparse. Record `subsample = {"n_rows_input":
   n, "n_rows_used": len(idx), "max_rows": max_rows, "seed": seeds[0], "stratified_by": the name
   or None, "rows_sha256": sha256 hex of idx as int64 bytes}`.
3. Per target, once: `design = prepare_target(target, folds=folds, seeds=seeds)`. If it is
   available: `boot = draw_bootstrap(design.n_rows, design.groups, n_boot, rng_for(seeds[0],
   target.name, 0))` when `n_boot > 0`, else `None`; `plan = plan_permutations(design.y,
   design.groups, n_permutations, rng_for(seeds[0], target.name, 1))` when
   `n_permutations > 0`, else `None`. A `MeasurementUnavailable` from the plan is kept as
   `plan_error = str(exc)`. The same design, bootstrap and plan serve every representation and
   reader of the target (D22).
4. Rows, in this order: for each representation, for each target, for each reader spec, for each
   measure of `measures_for(target.kind)`. Time each (representation, target, reader) block with
   `time.perf_counter()`. Its rows all get that `seconds`.
5. A block whose design is unavailable: every row is `status = "unavailable"` with `note =
   design.unavailable`.
6. Otherwise `X = rep.array[design.rows]`, and for each seed s with fold vector `fold_s`:
   `pred_s = out_of_fold(spec, X, design.y, fold_s, kind=target.kind, seed=s,
   n_classes=design.n_classes)`. A `MeasurementUnavailable` makes every row of the block
   unavailable with `note = str(exc)`.
7. Per measure M of an available block:
   - `value = mean over s of M.fn(design.y, pred_s.values)` (design §4.4: pooled out-of-fold, then
     the mean over seeds). A `MeasurementUnavailable` makes this row unavailable.
   - Interval, when `boot` is set: `stats = resampled(lambda idx: mean over s of
     M.fn(design.y[idx], pred_s.values[idx]), boot)`, then `ci_low, ci_high, se =
     percentile_interval(stats)`. On `MeasurementUnavailable`, these are `None` and
     `interval_note` gets `"unavailable: <reason>"`. Keep `stats` for the comparisons.
   - `interval_note` joins with `"; "`: `interval_note(design.n_groups)`, `"interval_off"` when
     `n_boot == 0`, and the unavailable reason.
   - `chance = M.chance(design.y)`. `higher_is_better = target.role == "signal"`.
   - `primary = spec.builtin and is_primary(target.kind, spec.name, M.name)`.
   - `note` for an ok row joins with `"; "`: `single_class_train_folds=N` and
     `convergence_warning_folds=N` (sums over seeds) when N > 0; else `None`.
8. The null, for a primary row that is ok, when `plan` is set: for j in 0..m−1, with
   `y_j = plan.values[j]`, `null[j] = mean over s of M.fn(y_j, knn_predict(pred_s.neighbors,
   y_j, target.kind, design.n_classes))`. This re-votes the fixed neighbours (D5). The folds are
   the same as for the observed value. Then `p_value(value, null)`, `null_summary(null)`,
   `null_unit = plan.unit`, `n_permutations = plan.n_permutations`, `exact = plan.exact`,
   `min_attainable_p = plan.min_attainable_p`, `null_note = plan.note`. A
   `MeasurementUnavailable` gives null fields `None` and `null_note = "null unavailable:
   <reason>"`. `n_permutations == 0`: `null_note = "null_off"`. `plan_error`: `null_note = "null
   unavailable: <plan_error>"`. Primary rows get `alpha` and `margin`; other rows get `None` for
   every null field, `alpha` and `margin`.
9. `decision = decide(primary=..., role=target.role, descriptive=rep.saw(target.name) or
   target.source == "derived", status=..., p_value=..., min_attainable_p=..., ci_high=...,
   null_mean=..., alpha=alpha, margin=margin)`.
10. The other row fields: `cell_id(rep.name, target.name, spec.name, M.name)`; the design counts
    (`n_rows`, `n_rows_removed`, `n_groups`, `n_classes`, `min_class_count`,
    `groups_per_class_min`); `unreachable_classes = json.dumps(list(design.unreachable_classes))`;
    `fold_scheme`; `folds = design.n_folds`; `seeds = "|".join(map(str, seeds))`; `split_id =
    "|".join(design.split_ids)` or `None`; `dim`, `sparse`, `fit_scope`,
    `target_seen_by_pipeline = rep.saw(target.name)`; `reader_params = json.dumps(reader_params(
    spec, target.kind, sparse=rep.sparse, n_neighbors=...), sort_keys=True)` with the knn
    `n_neighbors` of `pred_s.neighbors` when known; `module_version = MODULE_VERSION`; then the
    `meta` items.
11. Comparisons (design §4.5, D18). For each target, reader spec and measure, for each `post`
    representation a and each `pre` representation b (in input order): `post_minus_pre` of the
    rows a and b. Then, if `"baseline"` is a reader: for each representation, target, reader
    other than `baseline`, and measure: `reader_minus_baseline` of that row (a) and the
    `baseline` row (b). A comparison is `ok` only when both rows are `ok`; then `difference =
    value_a − value_b`. With both resample arrays: `ci_low, ci_high, se = paired_interval(stats_a,
    stats_b)`; else they are `None` and `interval_note` says why (`"interval_off"`, or
    `"unavailable: ..."`). `note` holds `"a unavailable: <note a>"` and/or `"b unavailable: <note
    b>"`. `primary` is the primary flag of row a. `n_boot` is the argument.
12. Targets for the manifest, one dict per target: `name, kind, role, source, groups (bool),
    status ("ok" | "unavailable"), note, n_rows, n_missing, removed_classes (list),
    n_rows_rare, n_groups, n_classes, fold_scheme, folds, split_ids ({str(seed): split_id}),
    unreachable_classes (list), null_unit, exact, n_permutations, null_note` (the plan fields are
    `None` without a plan). Arguments: `{"readers": [{"name", "builtin", "factory": None or the
    qualified name}], "folds", "seeds": list, "n_boot", "n_permutations", "alpha", "margin",
    "max_rows"}`.
13. `manifest = build_manifest(...)`. Set `benchmark_id` in every row and comparison. Return
    `BenchmarkResult(rows, comparisons, manifest)`.
14. Log one `logger.info` line per (representation, target) block. No prints.
15. Notes and messages never contain a target name or a class label (D23).

**`__init__.py`.**

```python
"""Benchmark representations of the same rows against targets (v0.1). It imports no torch."""
from manylatents.evals.inputs import Representation, Target
from manylatents.evals.result import (
    COMPARISON_FIELDS, COMPARISON_SCHEMA, MANIFEST_SCHEMA, MODULE_VERSION as __version__,
    ROW_FIELDS, ROW_SCHEMA, BenchmarkResult,
)
from manylatents.evals.run import run_benchmark

__all__ = ["Representation", "Target", "run_benchmark", "BenchmarkResult", "ROW_SCHEMA",
           "COMPARISON_SCHEMA", "MANIFEST_SCHEMA", "ROW_FIELDS", "COMPARISON_FIELDS",
           "__version__"]
```

**Tests: `tests/evals/test_run.py`** (use the `synth` fixture; `n_boot=200`, `n_permutations=99`
unless stated; find rows by `(representation, target, reader, measure)`).

| Test | Asserts |
|---|---|
| `test_planted_signal_is_above_null` | blobs n = 600, K = 3: the primary row (knn, balanced_accuracy) has `value > chance`, `ci_low > 1/3`, `p_value == 0.01`, `decision == "above_null"` |
| `test_noise_is_at_chance_and_not_above_null` | noise with the same y: `ci_low <= 1/3 <= ci_high`, `decision == "not_above_null"`. If seed 1 gives p ≤ 0.05 (a 5% event), use the next noise seed and say so in the commit body |
| `test_group_identity_does_not_leak_into_the_held_out_score` | 12 groups × 30 rows, a target constant within groups (6 groups per class), X = a random centroid per group + small noise: with groups, the knn value is below 0.8; the same target without groups gives above 0.95 |
| `test_fewer_than_three_groups_is_unavailable` | groups of 2 ids: every row of that target is `unavailable` with note `"fewer than 3 groups (2)"`, the primary row is `not_decidable`; a second target without groups is `ok` |
| `test_class_in_one_group_is_unreachable` | class `"c2"` only in group `g0`: the rows hold `"c2"` in `json.loads(unreachable_classes)` and `groups_per_class_min == 1` |
| `test_six_groups_exact_null_is_not_decidable` | `synth.grouped_classes(n_groups=6, rows_per_group=40)`, groups given: primary row `null_unit == "groups"`, `exact is True`, `n_permutations == 19`, `min_attainable_p == 0.05`, `p_value >= 0.1`, `decision == "not_decidable"`, `interval_note` holds `"few_groups"` |
| `test_planted_batch_is_not_below_margin` | n = 2,000, a 2-level `nuisance` batch that shifts X: `higher_is_better is False`, `decision == "not_below_margin"` |
| `test_mixed_batch_is_below_margin` | n = 2,000, a batch independent of X: `decision == "below_margin"` |
| `test_post_minus_pre_detects_a_dropped_signal` | pre = blobs, post = noise: the knn balanced_accuracy `post_minus_pre` comparison has `difference < 0` and `ci_high < 0` |
| `test_reader_minus_baseline` | blobs: knn minus baseline has `ci_low > 0`; `pair_id == pair_id(comparison, cell_id_a, cell_id_b)`; both cell ids are in the rows |
| `test_same_inputs_give_identical_results` | two runs: rows equal after removing `seconds`; comparisons and manifests equal |
| `test_sparse_input_is_never_densified` | a CSR 2,000 × 10,000 matrix at density 5e-4 with a 2-class target, `folds=3`, `n_boot=50`, `n_permutations=0`: under `tracemalloc`, the peak is below 50 MB (dense would be 160 MB); knn rows are `unavailable` with `"reduced representation"` in the note; linear rows are `ok`; `rep.array` is still sparse |
| `test_descriptive_when_seen_or_derived` | `target_seen_by_pipeline={"y"}` on one representation: its primary row is `descriptive` and the other's is not; a `source="derived"` target makes every primary row `descriptive` |
| `test_continuous_target_uses_spearman` | y = X[:, 0] + noise: the primary row is (knn, spearman), `chance == 0.0`, `above_null`; the r2 row is `reported` |
| `test_missing_values_reduce_rows_for_one_target_only` | target A with 50 `None`, target B complete: A rows `n_rows == 550`, `n_rows_removed == 50`; B rows `n_rows == 600` |
| `test_several_seeds_average_the_pooled_values` | `seeds=(0, 1)`: `seeds == "0\|1"`, `split_id` has 2 parts, and a value equals the mean of the values of the runs with `(0,)` and `(1,)` |
| `test_max_rows_subsamples_once` | blobs n = 1,200, `max_rows=600`: `n_rows == 600`, manifest `subsample["n_rows_used"] == 600`, `stratified_by` is the first categorical target |
| `test_null_off_and_interval_off` | `n_permutations=0`: primary `null_note == "null_off"`, `not_decidable`; `n_boot=0`: `ci_low is None`, `"interval_off"` in `interval_note`, `not_decidable` |
| `test_custom_reader_is_reported` | `readers={"knn": None, "nearest_centroid": lambda kind, seed: NearestCentroid()}`: its rows have `primary is False`, `decision == "reported"`, `reader_params` holds `factory` |
| `test_row_fields_and_order` | the first keys of each row are `ROW_FIELDS` in order; `meta` keys follow |
| `test_invalid_arguments_are_refused` (parametrized) | `folds=1`, `seeds=()`, `seeds=(0, 0)`, `n_boot=5`, `n_permutations=-1`, `alpha=0`, `margin=-1`, `max_rows=0`, a meta key `"value"`: `ValueError` |

**Tests: `tests/evals/test_result.py`** (small runs: n = 300, `n_boot=50`, `n_permutations=19`).

| Test | Asserts |
|---|---|
| `test_write_creates_three_files` | the returned paths exist; `results.csv` columns are `ROW_FIELDS` plus the sorted meta keys; `comparisons.csv` columns are `COMPARISON_FIELDS` |
| `test_manifest_contents` | keys `schemas, benchmark_id, module_version, anonymized, versions, arguments, representations, targets, subsample`; `split_ids == {"0": <the row split_id>}`; fingerprints are 64 hex digits; every row's `benchmark_id` equals the manifest's (12 hex digits) |
| `test_anonymize_leaves_no_target_name_class_label_or_meta` | target names `"celltype_qx7"`, `"batch_qx7"`, class labels `"klass_qx7_a"`.., meta `{"algorithm": "algo_qx7"}`: none of these strings is in the text of the three files; `target` values equal `sha12(name)`; `manifest["anonymized"] is True` |
| `test_anonymize_does_not_change_the_result` | after `write(..., anonymize=True)`, `result.rows` still holds the real names and the meta keys |
| `test_target_values_never_enter_the_files` | a continuous target with values `987654.321 + i`: `"98765"` is not in any file |
| `test_no_comparisons_gives_a_header_only_file` | one representation, `readers=("knn",)`: `comparisons.csv` holds only the header line |
| `test_write_overwrites` | two writes to one folder succeed; the second content is the one on disk |

**Run.** `uv run --frozen pytest tests/evals -q`. All tests pass, including G1 to G3. Also run
`uv run --frozen pytest tests/test_bootstrap_ci.py tests/test_metric_unavailable.py -q`. Do the
mutation check.

**Commit.** Stage only the five files. Subject: `feat(evals): run_benchmark, result rows,
comparisons and manifest`. The body says what ran (commands and pass counts) and names the
mutations. It ends with the two trailer lines of the task brief, after a blank line.

### G5. `docs/evals.md`, the nav entry, the CHANGELOG line, the torch-free import check

**Context.** `manylatents` is a public Python library. `manylatents.evals` v0.1 is built (G1 to G4):
`run_benchmark(representations, targets, ...)` returns a `BenchmarkResult` with long rows,
paired comparisons and a manifest. You write the user guide, add it to the docs nav, add one
CHANGELOG line, and add the test that `import manylatents.evals` loads no torch. Read
`manylatents/evals/*.py` and `docs/plans/2026-11-26-evals-module-design.md` first. The guide must
match the code.

**Environment and rules.** The same as G1: repo `/Users/cmvcordova/code/lrw/manylatents-evals`,
branch `feat/evals-v0.1`, `uv run --frozen`, no pip, no dependency changes, no installs (do not
install mkdocs). Tests: no network, at most 3,000 rows. Mutation check per test. Local commits
only, no `git add -f`, no data files. The repo is public: name no downstream project, app or person
in any file. If something is unclear or keeps growing, stop and report it.

**Files.**

| Action | Path |
|---|---|
| create | `docs/evals.md` |
| modify | `mkdocs.yml`: add `  - Benchmarks: evals.md` on the line after `  - Evaluation: evaluation.md` |
| modify | `CHANGELOG.md`: one bullet first under `## [Unreleased]` → `### Added` |
| create | `tests/evals/test_import.py` |

**`docs/evals.md`**, in the plain style of the design (short sentences, tables), with these
sections:
1. What it answers: "For a set of (input, target) pairs, how well does each of a set of models
   predict the target from the input, by a set of quantitative measures?" It complements
   `evaluate()`, which scores one output with the geometry metrics.
2. Terms: the table of design §2 (representation, stage, target, role, groups, reader, measure,
   cell, chance, null, primary).
3. Quick start: a runnable example on synthetic numpy data (about 600 rows): one `pre` and one
   `post` representation, a signal target and a nuisance target with groups, then
   `pd.DataFrame(result.rows)` filtered to `primary`, and `result.write(folder)`. Run the example
   once in a scratch folder outside the repo to check it; do not commit its output.
4. Inputs: the fields and defaults of `Representation` and `Target`; missing values (None, NaN,
   empty string) leave that target only; equal row counts; categorical labels compared as strings.
5. Folds: one fold assignment per (target, seed), reused by every representation, reader and
   permutation; label-free grouped folds (leave one group out below `folds` groups, unavailable
   below 3 groups); stratified or plain k-fold without groups; rare classes removed; `split_id`;
   `unreachable_classes`.
6. Readers: the table of design §4.3; scaling inside each fold; the k cap; the sparse guard; custom
   readers as `{name: factory}` with `factory(kind, seed)`.
7. Measures: the table of design §4.4 (chance and primary); pooled out-of-fold, then the mean over
   seeds; why knn, balanced accuracy and spearman are primary.
8. Intervals and comparisons: one bootstrap per target, groups resampled whole, percentile
   interval, `se`, `few_groups`, `post_minus_pre` (and how to read it), `reader_minus_baseline`,
   `pair_id` and `cell_id`.
9. The null and the decision: the permutation units, exact enumeration, p = (b + 1)/(m + 1),
   `min_attainable_p`, the decision table in the order of the code (including `min_attainable_p
   >= alpha` gives `not_decidable`), `alpha` and `margin` defaults and meaning, `descriptive`,
   `reported`.
10. The result: the row field groups, the comparison fields, the manifest, `write` and
    `anonymize`.
11. Cost and memory: the fits; the null re-votes fixed knn neighbours; `max_rows`; the bootstrap
    index memory (n_boot × rows × 4 bytes); sparse input stays sparse.
12. Not in v0.1: the non-goals of design §3.

Constraints for the page: no links into `docs/plans/` (mkdocs excludes it, and `--strict` fails
on such links). No `{{`, `{%` or `{#` anywhere (the mkdocs macros plugin reads them). Only
relative links to pages that exist.

**CHANGELOG bullet** (first under `### Added`):
"- `manylatents.evals` (v0.1): `run_benchmark` scores representations of the same rows against
  targets with baseline, kNN and linear readers on fixed folds (grouped when groups are given),
  with paired bootstrap intervals, a permutation null and one decision per target on a primary
  measure named before the run. It imports no torch. See `docs/evals.md`."

**Tests: `tests/evals/test_import.py`.**

| Test | Asserts |
|---|---|
| `test_import_does_not_load_torch` | `subprocess.run([sys.executable, "-c", code])` where code imports `manylatents.evals` and prints the loaded names among `torch, lightning, pytorch_lightning, torchmetrics, hydra`: return code 0 and none loaded |
| `test_a_run_does_not_load_torch` | the same subprocess also runs `run_benchmark` on 120 rows (`n_boot=20`, `n_permutations=9`): none loaded |
| `test_public_names` | `manylatents.evals.__all__` is the list of G4; `__version__ == "0.1.0"`; `ROW_SCHEMA == "manylatents.evals/row@1"` |
| `test_docs_page_is_in_the_nav` (mark `pytest.mark.source_checkout`) | `yaml.safe_load(mkdocs.yml)["nav"]` holds `{"Benchmarks": "evals.md"}`; `docs/evals.md` exists and holds `run_benchmark` |

**Run.**
- `uv run --frozen pytest tests/evals -q`: all pass.
- `uv run --frozen pytest tests/test_docs_coverage.py tests/test_docs_macros.py -q`: all pass.
- `uv run --frozen python -c "import mkdocs"`. Only if that succeeds, run
  `uv run --frozen mkdocs build --strict --site-dir <a scratch folder outside the repo>`. If
  mkdocs is absent, do not install it; say in the commit body that the strict build did not run
  locally and that the CI docs job runs it.
- Check the whole branch diff (`git diff main...HEAD`) for the forbidden words of the task brief.

**Commit.** One or two commits: `docs(evals): user guide, nav entry and changelog line` and
`test(evals): import of manylatents.evals loads no torch`. Each body says what ran (commands and
pass counts) and names the mutations. Each ends with the two trailer lines of the task brief,
after a blank line.

## 4. Test files

| File | Group | Covers |
|---|---|---|
| `tests/evals/__init__.py`, `tests/evals/conftest.py` | G1 | the test package, the `synth` fixture |
| `tests/evals/test_inputs.py` | G1 | dataclass checks, missing values, `check_inputs`, `subsample_rows`, hash helpers |
| `tests/evals/test_folds.py` | G1 | grouped folds without leaks, label-free, fewer than 3 groups, rare classes, `split_id`, unreachable classes |
| `tests/evals/test_measures.py` | G2 | the four measures against sklearn and scipy, chance levels, the primary table |
| `tests/evals/test_readers.py` | G2 | reader resolution, knn equal to sklearn (also with permuted labels), guards, sparse, single-class folds |
| `tests/evals/test_resample.py` | G3 | row and group bootstraps, intervals, paired differences, few groups |
| `tests/evals/test_null.py` | G3 | permutation units, arrangement counts, exact enumeration, p, the decision table |
| `tests/evals/test_run.py` | G4 | end to end: the tests of design §5 and the argument checks |
| `tests/evals/test_result.py` | G4 | files, manifest, anonymize |
| `tests/evals/test_import.py` | G5 | no torch on import or on a run, public names, the nav entry |

Design §5 maps to these tests:

| Design §5 test | Test |
|---|---|
| planted class signal above null; noise contains 1/K, not above null | `test_run.py::test_planted_signal_is_above_null`, `::test_noise_is_at_chance_and_not_above_null` |
| no group in train and test; fewer than 3 groups; a class in one group | `test_folds.py::test_no_group_is_in_train_and_test`, `test_run.py::test_group_identity_does_not_leak_into_the_held_out_score`, `::test_fewer_than_three_groups_is_unavailable`, `::test_class_in_one_group_is_unreachable` |
| six groups, 20 arrangements, min p 0.05, `not_decidable` | `test_null.py::test_exact_plan_lists_every_other_arrangement_once`, `test_run.py::test_six_groups_exact_null_is_not_decidable` |
| nuisance planted and mixed | `test_run.py::test_planted_batch_is_not_below_margin`, `::test_mixed_batch_is_below_margin` |
| `post_minus_pre` below 0 | `test_run.py::test_post_minus_pre_detects_a_dropped_signal` |
| identical rows; sparse never densified | `test_run.py::test_same_inputs_give_identical_results`, `::test_sparse_input_is_never_densified`, `test_readers.py::test_sparse_input_is_not_densified` |
| no torch on import | `test_import.py::test_import_does_not_load_torch` |
| `descriptive` | `test_run.py::test_descriptive_when_seen_or_derived` |
| `anonymize` | `test_result.py::test_anonymize_leaves_no_target_name_class_label_or_meta` |
| each test fails once on purpose | the mutation check of every group |

## 5. Commands

| Where | Command |
|---|---|
| laptop, in the worktree | `uv run --frozen pytest tests/evals -q` |
| laptop, in the worktree | `uv run --frozen pytest tests/test_docs_coverage.py tests/test_docs_macros.py -q` (G5) |
