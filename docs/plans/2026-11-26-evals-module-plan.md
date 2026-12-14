# `manylatents.evals` v0.1: implementation plan

Status: draft, revised after review rounds 1 and 2, 2026-11-26. Branch `feat/evals-v0.1`. Base: c594bc4
(`origin/main`, 0.1.10). The local `main` branch is older than the base, so compare with
`c594bc4`, not with `main`.
Contract: `docs/plans/2026-11-26-evals-module-design.md` (the design). Where this plan and the
design differ, the design wins, except for the decisions in section 1. They are deliberate and
are listed for review.

## 0. Order and shared rules

| Group | Builds | Needs |
|---|---|---|
| G1a | `inputs.py`, the test package and its synthetic data | nothing |
| G1b | `folds.py` | G1a |
| G2 | `measures.py`, `readers.py` | G1a (the test package only) |
| G3 | `resample.py`, `null.py` | G1a (the test package only) |
| G4a | `result.py` | G1a |
| G4b1 | `run.py`: arguments, subsample, rows, null, decisions, manifest (no comparisons yet) | G1a, G1b, G2, G3, G4a |
| G4b2 | `run.py`: the comparisons; `__init__.py` exports | G4b1 |
| G5 | `docs/evals.md`, the mkdocs nav entry, a CHANGELOG line, the torch-free import check | G4b2 |

Run the groups one after another, in the order of the table. No two groups run at the same time.
They share one worktree, one branch and one git index, and `pytest tests/evals` collects the test
files of every group, also half-written ones.

Each brief fits a budget of about ten minutes: one module or two, about 30 unit tests or about 25
end-to-end tests or fewer (a parametrized test counts once), and 3 to 6 named mutations.

Shared rules (each brief repeats them):

- Work in the worktree root (given in the task brief), branch `feat/evals-v0.1`. The env `.venv`
  is ready. Use `uv run --frozen ...`. Never pip, never `uv pip install`, never `uv add`. Do not
  change `pyproject.toml` dependencies, `uv.lock` or any pin.
- Test commands: first the group's own test files (named in its brief), then
  `uv run --frozen pytest tests/evals -q`.
- Package code imports only the standard library, numpy, scipy, pandas, scikit-learn, and
  `manylatents.utils.exceptions`. It never imports torch, lightning, hydra, `manylatents.metrics`,
  `manylatents.api`, `manylatents.evaluate` or `manylatents.experiment`.
- Style: `from __future__ import annotations`, a module docstring, Google-style docstrings, lines
  of at most 100 characters (no linter is configured in `pyproject.toml`).
- Only `MeasurementUnavailable` (`manylatents/utils/exceptions.py`, a `ValueError` subclass)
  becomes `status = "unavailable"`. Every other exception propagates.
- Tests: plain pytest functions, `np.random.default_rng(seed)`, synthetic data of at most 3,000
  rows, no network, each test under 5 s.
- Mutation check: each brief names 3 to 6 mutations and the tests that each one must break. Every
  new test of the group is named under at least one mutation. For each mutation: copy the module
  to a scratch file outside the repo, apply the mutation, run only its named tests (`pytest ... -k
  "name_a or name_b"`), see each of them fail, copy the module back, and see the group's tests
  pass. If a named test does not fail, make the test stronger (not the mutation), or stop and
  report. The commit body lists each mutation and the tests that failed.
- One commit per group (G5 may use two), on `feat/evals-v0.1` only. The body says what ran
  (command and pass counts). It ends with the two trailer lines of the task brief.
- Local work only: never push, merge, open a pull request or write to GitHub. Never `git add -f`.
  Never commit data files (`.h5ad`, `.npy`, `.csv` outputs, workspaces).
- This repository is public. Name no downstream project, private repository, app or person in any
  file. Before each commit, read `git diff --cached` and search it for the forbidden words given in
  the task brief. The orchestrator appends that list to every brief that it sends. This plan
  cannot hold the list, because the plan is in the public repo.
- To see the whole branch, use `git diff c594bc4...HEAD`. Do not use `git diff main...HEAD`: the
  local `main` is older than the base and lists unrelated work.
- If a rule is unclear or the work keeps growing, stop and report. Do not guess.

## 1. Decisions on points the design leaves open (review these)

D1, D24, D25, D26, D29 and D30 change design §4.2, §4.6 or §5. Confirm them before merge.

| # | Point | Decision | Reason |
|---|---|---|---|
| D1 | **Conflict, and ties (changes the number in design §5).** §4.6 says `not_decidable` if `min_attainable_p > alpha`. §5 expects six groups in two classes of three to give `min_attainable_p = 0.05` and `not_decidable` at `alpha = 0.05`. Both cannot hold with `min_attainable_p` = 1/count. | Keep the rule of §4.6 (`>`). For an exact plan, `min_attainable_p` is the share of all arrangements, the observed one included, whose statistic is at least the largest one minus 1e-12. It is computed after the null is measured. For a random plan it is 1/(m + 1). The six-group case then gives 0.1, not the 0.05 of §5. Confirm the changed number before merge. | Balanced accuracy and macro F1 do not change when the class labels are swapped. With equal class counts in a block, the observed arrangement ties its relabelings, so 1/count cannot be reached. Six groups in 3 classes of 2: 90 arrangements, 6 tie the best, so the true minimum is 0.0667, not 1/90, and a perfect reader would get `not_above_null` instead of `not_decidable`. The value depends only on the set of all arrangement statistics, so a gate on it keeps the test valid. A random plan with 19 permutations stays decidable at alpha 0.05. |
| D2 | `pair_id` "links the two rows", but a row has no key. | Each row gets `cell_id`. A comparison carries `cell_id_a` and `cell_id_b`. | One added row field. |
| D3 | `anonymize` and class labels. `unreachable_classes` and the removed classes hold class labels. | `anonymize=True` also replaces each class label by its sha12. | A class label can name a thing as much as a target name does. |
| D4 | "GroupKFold, with the group order shuffled by the seed". scikit-learn has `GroupKFold(shuffle=True)` only from 1.6, with a different rule. `pyproject.toml` allows scikit-learn 1.2 and later. | An in-house `group_folds`: the GroupKFold rule (largest group first, into the fold with the fewest rows), with ties in size broken by a seeded shuffle of the groups. | The same folds on every scikit-learn version. It never reads the labels. |
| D5 | The cost of the null. The design counts one refit per permutation. | The primary reader is `knn`. Its scaler and its neighbour search do not read the labels. So the neighbours of each test row are fixed per fold, and the null re-votes them with the permuted labels. A test checks that this equals a refit. | 99 permutations cost 99 votes, not 99 × folds fits. It needs folds that do not read the labels either (D24). |
| D6 | `n_permutations` in a row for an exact test. | It is m, the arrangements scored other than the observed one. Exact: m = count − 1 (19 for 20 arrangements). Then p = (b + 1)/(m + 1) is the exact p. `PermutationPlan.min_p_bound` = 1/(m + 1) = 1/count is the bound before ties. The row's `min_attainable_p` follows D1. | The p formula of the design stays as it is. |
| D7 | List-valued row fields. | Rows hold scalars only. `seeds` and `split_id` are joined by `\|` in seed order. `unreachable_classes` is a JSON list. `reader_params` is a JSON object with sorted keys. | One row is one CSV line. |
| D8 | `null_quantile` for a `nuisance` target. | The 95th percentile of the null, for both roles. | The design names it for `signal` only. A nuisance decision uses the margin. |
| D9 | `n_boot = 0`. | Allowed: the interval is off, `interval_note` holds `interval_off`, and every primary row is `not_decidable`. Values 1 to 9 are a `ValueError`. Values 10 to 199 are allowed, with the rule of D30. | It mirrors `n_permutations = 0`. `bootstrap_ci` also needs at least 10. |
| D10 | Precedence of the decision rules. | `reported` (not primary), then `descriptive`, then `not_decidable` (a missing part, `min_attainable_p > alpha`, a nuisance row with unreachable rows (D25), or a nuisance row with `few_groups` (D26) or `few_resamples` (D30)), then the rule of the role. | A target that the pipeline saw supports no decision. |
| D11 | A missing group id. | `ValueError`. | Dropping the row silently changes the grouped design. |
| D12 | `target_seen_by_pipeline` names a target that is not in the call. | `ValueError`. | A typo would make a descriptive row decidable. |
| D13 | A training fold with one class. | Every reader predicts that class for the fold. `note` counts these folds. | `LogisticRegression` cannot fit one class. |
| D14 | Rare classes when groups are given. | Removed with and without groups (rows of the class < fold count). | The design states the rule without a condition. |
| D15 | `module_version`. | `manylatents.evals` exports `MODULE_VERSION = "0.1.0"`, and the rows and the manifest hold it as `module_version`. The subpackage defines no `__version__`. The manifest also records the manylatents version. | The module has its own schemas. By Python convention `__version__` is the version of the installed distribution (`manylatents.__version__`, 0.1.10), so a subpackage `__version__` of 0.1.0 would be read as the package version. |
| D16 | The interval of (value − reference). | The reference is the no-signal level of D29. The interval is `[ci_low − reference, ci_high − reference]`: the reference is held fixed. `below_margin` iff `ci_high − reference < margin` (strict). `ci_high` is the 97.5th percentile, so the nuisance rule uses a one-sided 97.5% upper bound whatever `alpha` is (with at least 200 resamples, D30). `alpha` changes a nuisance decision only through the `min_attainable_p` gate. | The design does not resample the null. A bound at the 100(1 − alpha) percentile would be a design change. |
| D17 | Categorical labels of mixed types. | Compared as `str(value)`. `1` and `"1"` are one class. | Mixed types cannot be sorted. |
| D18 | When comparisons exist. | `post_minus_pre` needs at least one `pre` and one `post` representation. `reader_minus_baseline` needs `baseline` in the readers. Otherwise there are none of that kind. | |
| D19 | Custom reader names. | A custom factory cannot use a built-in name. Primary is the built-in `knn` only. | |
| D20 | `max_rows` strata. | A missing value is its own stratum. The allocation is proportional, by largest remainder. | `train_test_split` fails on a class of one row. |
| D21 | `ConvergenceWarning`. | Caught per fold and counted in `note` (`convergence_warning_folds=N`). | Cheap, and it says when a linear reader did not converge. |
| D22 | Random streams. | Folds use `random_state=seed`. The bootstrap and the permutations use `default_rng([seeds[0], stable_int(target name), stream])`, stream 0 for the bootstrap and 1 for the permutations. One bootstrap and one permutation plan per target, shared by all representations and readers. | The same draws for every cell of a target, and no dependence on the order of the targets. |
| D23 | Notes and target names. | No note in a row, a comparison or the manifest, and no `MeasurementUnavailable` reason, contains a target name or a class label. A `ValueError` or `TypeError` raised to the caller may name the inputs (for example "target 'y' has 9 rows"). | `anonymize` does not rewrite notes. The caller already knows the names of its own inputs. |
| D24 | **Folds without groups (changes design §4.2).** | A categorical target without groups uses `KFold(n_splits=k, shuffle=True, random_state=seed)`, as a continuous target does (`fold_scheme = "kfold"`). No fold assignment reads the labels. Confirm before merge. | The null re-votes on the observed folds (D5). Folds stratified on the observed labels are not stratified for a permuted label vector, so the null measures another statistic. In a Monte Carlo without signal (kNN, 5 folds, 99 permutations, 1,500 data sets, n = 150 in 3 equal classes), the signal test rejected 8.1% at alpha 0.05 with stratified folds and 5.0% with KFold. The pooled measure already handles a test fold that lacks a class. Re-stratifying per permutation would lose the D5 saving. |
| D25 | **Unreachable rows (adds a rule to design §4.6).** | For a categorical target, a row is unreachable when its class has no row in its training fold. `n_rows_unreachable` is the largest count over the seeds. `unreachable_classes` are the classes with at least one unreachable row in some seed. This set contains the "classes in one group only" of design §4.2, and also a class whose groups all fall in one fold. A `nuisance` row with `n_rows_unreachable > 0` is `not_decidable`. A `signal` row keeps its rule. Confirm before merge. | A reader cannot predict an unreachable class, in the observed value or in any group permutation (a group permutation keeps the number of groups per class). So value and `null_mean` fall together and the margin passes by construction. One group per batch class with a strong batch shift gave value 0.000 and null_mean 0.000 (`below_margin`). Two groups per batch class gave 1.000 and 0.154. That is the anti-goal "a nuisance target that passes because the data set is small". A signal row only loses power. |
| D26 | **A `nuisance` row with fewer than 10 groups (changes design §4.6).** | `interval_note` holds `few_groups`, and the row is `not_decidable`. A `signal` row with `few_groups` keeps its rule, because its decision uses the p-value, not the interval. Confirm before merge; the team can relax it later. | A percentile bootstrap over 9 groups or fewer gives intervals that are too narrow, so `below_margin` would come too easily. That is the anti-goal "a nuisance target that passes because the data set is small". The design records `few_groups` as a flag only. |
| D27 | A comparison with a descriptive row. | A comparison carries `descriptive_a` and `descriptive_b`: `rep.saw(target.name) or target.source == "derived"` for the row of each side. | A `post_minus_pre` of a supervised embedding against the data is not a fair difference. |
| D28 | Integer arguments. | Any `numbers.Integral` that is not a `bool` (so `np.int64` too), converted with `int()` before it goes into the rows and the manifest. | A config or an array gives numpy integers. |
| D29 | **The no-signal level of a `nuisance` row (changes design §4.6).** | The reference is `min(null_mean, chance)` when `chance` is not `None`, else `null_mean`. `below_margin` iff `ci_high − reference < margin`. `decide` takes `chance`, and `run_benchmark` passes `M.chance(design.y)`. Confirm before merge. | A target that is not constant in every group uses the `within_groups` unit. That null keeps the link between each group and its batch, so `null_mean` rises toward `value`. Review round 2 simulated the plan's rules (12 groups of 50 rows, batch = group % 2, group 11 split half and half, X shifted 3.0 by batch, 5 label-free group folds, kNN k = 15, 99 permutations, 300 group resamples) gave value 1.000, null_mean 0.958 and ci_high 1.000, so `below_margin` for a batch that kNN predicts perfectly. With the reference 0.5 the row is `not_below_margin`. When `null_mean` is below `chance` (a leave-group-out null can be), the lower value is the stricter reference. |
| D30 | **Few resamples (changes design §4.6).** | When `0 < n_boot < 200`, `interval_note` holds `few_resamples` in every row, and a `nuisance` primary row is `not_decidable`. A `signal` row keeps its rule. | With few resamples, the 97.5th percentile is low most of the time: with 20 resamples the largest one is below the true 97.5% quantile with probability 0.6. So the nuisance bound would be weaker than stated, and `below_margin` would come too easily. A signal decision does not use the interval. |
| D31 | The neighbour search of `knn`. | `readers.py` uses scikit-learn `NearestNeighbors` and `KNeighbors*` directly, not the shared helpers of `manylatents/utils/knn.py`. The module docstring of `readers.py` says why in one sentence. | ARCHITECTURE.md asks for the shared kNN helpers. But `compute_knn_query` refuses sparse input, converts to float32, and uses FAISS when FAISS is installed. Each of these breaks the exact equality with `KNeighborsClassifier` that D5 and `test_knn_revote_with_permuted_labels_equals_refit` need. |

## 2. Public API (exact)

```python
from manylatents.evals import (
    Representation, Target, run_benchmark, BenchmarkResult,
    ROW_SCHEMA, COMPARISON_SCHEMA, MANIFEST_SCHEMA, ROW_FIELDS, COMPARISON_FIELDS, MODULE_VERSION,
)
```

The subpackage defines no `__version__` (D15).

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

The integer arguments accept any `numbers.Integral` that is not a `bool` (D28).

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
| `MODULE_VERSION` | `"0.1.0"` (no `__version__`, D15) |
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
| | `min_attainable_p` | float \| None | random plan: 1/(m + 1); exact plan: the share of all arrangements that tie the best one (D1) |
| | `alpha`, `margin` | float \| None | primary rows only; a nuisance row uses `alpha` only in the `min_attainable_p` gate (D16), and measures `margin` from `min(null_mean, chance)` (D29) |
| | `decision` | str | section G3 |
| | `null_note` | str \| None | `group_sizes_unequal`, `null_off`, `null unavailable: <reason>` |
| Design | `n_rows` | int | rows that this target keeps |
| | `n_rows_removed` | int | missing rows plus rows of removed classes |
| | `n_groups` | int \| None | |
| | `n_classes` | int \| None | K after removal |
| | `min_class_count` | int \| None | |
| | `groups_per_class_min` | int \| None | |
| | `unreachable_classes` | str | JSON list of the class labels with an unreachable row in some seed, sorted (`"[]"` when none) (D25) |
| | `n_rows_unreachable` | int \| None | categorical: the largest count over seeds of rows whose class has no row in their training fold; None for continuous (D25) |
| | `fold_scheme` | str \| None | `group_kfold` \| `leave_one_group_out` \| `kfold` |
| | `folds` | int \| None | the fold count used |
| | `seeds` | str | seeds joined by `\|` |
| | `split_id` | str \| None | split ids joined by `\|`, in seed order |
| | `interval_note` | str \| None | `few_groups`, `few_resamples`, `interval_off`, `unavailable: <reason>`, joined by `"; "` in this order (D26, D30) |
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
| `representation_a`, `stage_a`, `reader_a`, `descriptive_a` | str, str, str, bool | `descriptive_a`: row a is descriptive (D27) |
| `representation_b`, `stage_b`, `reader_b`, `descriptive_b` | str, str, str, bool | `descriptive_b`: row b is descriptive (D27) |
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
                 "fold_scheme", "folds", "split_ids", "unreachable_classes",
                 "n_rows_unreachable", "null_unit", "exact", "n_permutations", "null_note"}]
                 split_ids = {"<seed>": "<split_id>"}
subsample        null, or {"n_rows_input", "n_rows_used", "max_rows", "seed", "stratified_by",
                 "rows_sha256"}
```

## 3. Build groups

Each brief below is complete. A coding agent can build its group from the brief alone, with the
worktree root and the list of forbidden words that the task brief adds.

### G1a. `inputs.py` and the test package

**Context.** `manylatents` is a public Python library for dimensionality reduction. You build the
first part of a new subpackage, `manylatents.evals` v0.1. It benchmarks representations of the same
rows (a data matrix, a reduced matrix, an embedding) against targets: how well does a reader
fitted on a representation predict the target on held-out rows? Later groups build the fold
assignment, the measures, the readers, the resampling, the null, the result and the run loop. You
build the input dataclasses, their checks, the integer and hash helpers, the row subsample, and
the test package with its synthetic data.

**Environment and rules.**
- The worktree root (given in the task brief), branch `feat/evals-v0.1` (already checked out).
  The env `.venv` is ready. Run Python with `uv run --frozen ...`. Never pip, never
  `uv pip install`, never `uv add`. Do not change `pyproject.toml`, `uv.lock` or any pin.
- Package code imports only the standard library, numpy, scipy, pandas, scikit-learn, and
  `manylatents.utils.exceptions`. Never torch, lightning, hydra, `manylatents.metrics`,
  `manylatents.api`, `manylatents.evaluate`.
- `from __future__ import annotations`; module docstrings; Google-style docstrings; lines of at
  most 100 characters.
- Tests: plain pytest functions, `np.random.default_rng(seed)`, at most 3,000 rows, no network,
  each test under 5 s.
- Mutation check: for each mutation below, copy the module to a scratch file outside the repo,
  apply the mutation, run only its named tests with `-k`, see each of them fail, copy the module
  back, and see all tests pass. If a named test does not fail, make the test stronger, or stop and
  report. The commit body lists each mutation and the tests that failed.
- No other group runs at the same time in this worktree.
- Local work only. Never push, merge or open a pull request. Never `git add -f`. Never commit data
  files. The repo is public: name no downstream project, app or person in any file. Before the
  commit, search `git diff --cached` for the forbidden words given in the task brief.
- If something is unclear or keeps growing, stop and report it. Do not guess.

**Files.**

| Action | Path |
|---|---|
| create | `manylatents/evals/__init__.py`: only the docstring `"""Benchmark representations of the same rows against targets (v0.1). It imports no torch."""` (G4b2 adds the exports) |
| create | `manylatents/evals/inputs.py` |
| create | `tests/evals/__init__.py` (empty; the same pattern as `tests/algorithms/__init__.py`) |
| create | `tests/evals/conftest.py` |
| create | `tests/evals/test_inputs.py` |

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
def as_int(value: Any, name: str, *, minimum: int | None = None) -> int
    # a numbers.Integral that is not a bool (np.int64 is accepted); returns int(value) (D28)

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

Rules for `as_int(value, name, *, minimum=None)` (D28):
- `value` must be a `numbers.Integral` and not a `bool`. `np.int64(3)` is accepted. `True`, `2.0`
  and `"2"` are a `ValueError`.
- It returns `int(value)`. If `minimum` is set and the value is below it: `ValueError`.
- Each message names `name`.

Rules for `Representation.__post_init__` (set fields with `object.__setattr__`; every failure is a
`ValueError` whose message names the representation):
1. `name` is a non-empty `str`. `stage` is in `STAGES`. `fit_scope` is in `FIT_SCOPES`.
2. Sparse input (`scipy.sparse.issparse`): `X = array.tocsr()`. It must be 2-D with at least one
   row and one column. If its dtype is not float32 or float64, `X = X.astype(np.float64)`. If
   `np.isfinite(X.data)` is not all true: "has non-finite values". Never call `toarray`,
   `todense` or `.A`. A sparse matrix stays sparse.
3. Dense input: `X = np.asarray(array)`. It must be 2-D, at least 1 × 1, with a real numeric or
   bool dtype (complex and object are refused). If the dtype is not float32 or float64 (for
   example float16), `X = X.astype(np.float64)`. All values must be finite.
4. `target_seen_by_pipeline`: `True` (also `np.True_`) stays `True`. `False` or `None` becomes
   `frozenset()`. A `str` becomes `frozenset({value})`. Any other iterable becomes a frozenset of
   its items, and each item must be a `str`.
5. `meta`: a Mapping with non-empty `str` keys and scalar values (`None`, `bool`, `int`, `float`,
   `str`; numpy scalars become Python scalars with `.item()`). A NaN float becomes `None`; an
   infinite float raises "meta value for 'k' must be finite". Stored as a new `dict`.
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

Rules for `check_inputs` (these errors go to the caller, so they may name the inputs, D23):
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
| `test_dense_array_is_counted_and_made_float` | an int (5, 3) array: `n_rows == 5`, `dim == 3`, `sparse is False`, dtype float64; a float32 array keeps float32; a float16 array becomes float64 |
| `test_sparse_array_stays_sparse` | a COO and a CSR input both give `sp.issparse(rep.array)` and format `"csr"`; an int sparse input gets float64 data |
| `test_non_finite_representation_is_refused` | NaN in a dense array and inf in sparse data: `ValueError` matching `"non-finite"` |
| `test_array_must_be_two_dimensional_and_numeric` | 1-D, 3-D, object and complex arrays: `ValueError` |
| `test_bad_labels_are_refused` (parametrized, 7 cases) | a representation with a bad `stage`, a bad `fit_scope` or an empty name; a target with a bad `kind`, `role` or `source`, or an empty name: `ValueError` |
| `test_missing_values_are_none_nan_or_empty_string` | categorical `["a", None, nan, "", "b"]`: `missing()` is `[F, T, T, T, F]`, kept values are `"a"`, `"b"`; continuous `[1.0, None, nan, "", 2]`: the same mask, values float64 with NaN |
| `test_categorical_values_are_compared_as_strings` | `[1, "1", 2]` gives `["1", "1", "2"]` |
| `test_continuous_values_must_be_finite_numbers` | `["a", 1.0]` and `[1.0, inf]`: `ValueError` |
| `test_groups_are_checked` | a length mismatch and a `None` id: `ValueError`; valid ids are stored as `str` |
| `test_target_seen_by_pipeline_is_normalized` | `True` stays `True`; `"a"` gives `frozenset({"a"})`; `["a", "b"]` a frozenset; the default is empty; `saw` follows; a non-str item: `ValueError` |
| `test_meta_must_hold_scalars` | `{"algorithm": "x", "k": np.int64(15)}` gives Python scalars; `{"x": [1]}`: `ValueError` |
| `test_replace_is_idempotent` | `dataclasses.replace` with row-sliced arrays gives equal normalized fields, for a dense and a CSR representation, and for a categorical target with groups and missing values |
| `test_check_inputs_requires_equal_row_counts` | 10 rows against 9: `ValueError` matching `"row counts differ"` |
| `test_check_inputs_requires_unique_names` | duplicate representation names and duplicate target names: `ValueError` |
| `test_check_inputs_refuses_an_unknown_seen_target` | `target_seen_by_pipeline={"nope"}`: `ValueError` |
| `test_check_inputs_refuses_wrong_types_and_empty_lists` | `TypeError` for a wrong item, `ValueError` for an empty list; a valid call returns n |
| `test_subsample_rows_keeps_stratum_proportions` | n = 1,000 with 700 `"a"` then 300 `"b"` in row order, `max_rows=100`: 100 sorted unique indices, 70 and 30 per stratum |
| `test_subsample_rows_largest_remainder` | strata `["c", "a", "b"]` in row order, `max_rows=2`: the rows `[1, 2]` (strata `"a"` and `"b"`, the two earlier ones in sorted order) |
| `test_subsample_rows_missing_is_its_own_stratum` | 60 `"a"` then 40 `None` in row order, `max_rows=10`: 6 rows of `"a"` and 4 of `None` |
| `test_subsample_rows_is_seeded` | the same seed gives equal output; another seed differs |
| `test_subsample_rows_returns_none_below_the_cap` | `n_rows == max_rows`, `n_rows < max_rows` and `max_rows=None` give `None` |
| `test_hash_helpers` | `sha12("x") == hashlib.sha256(b"x").hexdigest()[:12]`; `stable_int` is stable; `rng_for` with equal arguments gives equal draws |
| `test_as_int_accepts_numpy_integers` | `as_int(np.int64(3), "folds") == 3` and its type is `int`; `True`, `2.0` and `"2"`: `ValueError`; `minimum=2` refuses 1 |

**Mutations.**

| Mutation | Edit | Tests that must fail |
|---|---|---|
| `representation_unchecked` | `Representation.__post_init__` returns at its first line | `test_dense_array_is_counted_and_made_float`, `test_sparse_array_stays_sparse`, `test_non_finite_representation_is_refused`, `test_array_must_be_two_dimensional_and_numeric`, the three representation cases of `test_bad_labels_are_refused`, `test_target_seen_by_pipeline_is_normalized`, `test_meta_must_hold_scalars` |
| `target_unchecked` | `Target.__post_init__` returns at its first line | the four target cases of `test_bad_labels_are_refused`, `test_missing_values_are_none_nan_or_empty_string`, `test_categorical_values_are_compared_as_strings`, `test_continuous_values_must_be_finite_numbers`, `test_groups_are_checked` |
| `sparse_as_coo` | the sparse branch stores `array.tocoo()` instead of `array.tocsr()` | `test_sparse_array_stays_sparse`, `test_replace_is_idempotent` (a COO matrix cannot be indexed by rows in scipy 1.14) |
| `check_inputs_lax` | `check_inputs` keeps the type checks, skips the others and returns `representations[0].n_rows` | `test_check_inputs_requires_equal_row_counts`, `test_check_inputs_requires_unique_names`, `test_check_inputs_refuses_an_unknown_seen_target`, `test_check_inputs_refuses_wrong_types_and_empty_lists` |
| `subsample_first_rows` | `subsample_rows` returns `np.arange(max_rows)` when `max_rows is not None and n_rows >= max_rows`, else `None` | the five `test_subsample_rows_*` tests |
| `helpers_wrong` | `sha12` keeps 16 hex digits; `as_int` accepts only `type(value) is int` | `test_hash_helpers`, `test_as_int_accepts_numpy_integers` |

**Run.**
- `uv run --frozen pytest tests/evals/test_inputs.py -q`: all pass.
- The mutation check.
- `uv run --frozen pytest tests/evals -q`: all pass.

**Commit.** Stage only the five files. Read `git diff --cached` and search it for the forbidden
words. Subject: `feat(evals): input dataclasses, the row subsample and the test package`. The body
says what ran (the commands and the pass counts) and lists each mutation with the tests that
failed. It ends with the two trailer lines of the task brief, after a blank line.

### G1b. `folds.py`

**Context.** `manylatents` is a public Python library. You build part of `manylatents.evals` v0.1,
which benchmarks representations of the same rows against targets: a reader is fitted on the train
rows of each fold and predicts the held-out rows. You build the fold assignment of a target:
missing rows and rare classes removed, labels encoded, one fold vector per seed that never reads
the labels, the split ids and the unreachable rows. G1a made `manylatents/evals/__init__.py` (a
docstring only), `manylatents/evals/inputs.py` and the test package `tests/evals/` with a `synth`
fixture in `conftest.py`. From `inputs.py` you use `Target`: its `values` are an object array of
`str` labels with `None` where missing (categorical) or float64 with NaN (continuous); its
`groups` are `None` or an object array of `str` ids; `missing()` gives a bool mask.

**Environment and rules.**
- The worktree root (given in the task brief), branch `feat/evals-v0.1` (already checked out).
  The env `.venv` is ready. Run Python with `uv run --frozen ...`. Never pip, never
  `uv pip install`, never `uv add`. Do not change `pyproject.toml`, `uv.lock` or any pin.
- Package code imports only the standard library, numpy, scipy, pandas, scikit-learn, and
  `manylatents.utils.exceptions`. Never torch, lightning, hydra, `manylatents.metrics`,
  `manylatents.api`, `manylatents.evaluate`.
- `from __future__ import annotations`; module docstrings; Google-style docstrings; lines of at
  most 100 characters.
- Tests: plain pytest functions, `np.random.default_rng(seed)`, at most 3,000 rows, no network,
  each test under 5 s.
- Mutation check: for each mutation below, copy the module to a scratch file outside the repo,
  apply the mutation, run only its named tests with `-k`, see each of them fail, copy the module
  back, and see all tests pass. If a named test does not fail, make the test stronger, or stop and
  report. The commit body lists each mutation and the tests that failed.
- No other group runs at the same time in this worktree.
- Local work only. Never push, merge or open a pull request. Never `git add -f`. Never commit data
  files. The repo is public: name no downstream project, app or person in any file. Before the
  commit, search `git diff --cached` for the forbidden words given in the task brief.
- If something is unclear or keeps growing, stop and report it. Do not guess.

**Files.** Create `manylatents/evals/folds.py` and `tests/evals/test_folds.py`. Touch nothing
else.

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
    unreachable_classes: tuple[str, ...]  # sorted; classes with an unreachable row in some seed
    n_rows_unreachable: int | None        # categorical: the max over seeds; None if continuous
    fold_scheme: str | None
    n_folds: int | None
    seeds: tuple[int, ...]
    fold_vectors: tuple[np.ndarray, ...]  # one int64 vector of length n_rows per seed
    split_ids: tuple[str, ...]            # one per seed
    unavailable: str | None               # the reason when every cell of this target is unavailable

def prepare_target(target: Target, *, folds: int, seeds: Sequence[int]) -> TargetDesign
def group_folds(group_codes: np.ndarray, n_folds: int, seed: int) -> np.ndarray
def split_id(fold: np.ndarray) -> str
def unreachable_rows(y: np.ndarray, fold: np.ndarray) -> np.ndarray
```

Rules for `prepare_target`, in this order (design §4.2, D24, D25):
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
   permutation. No fold assignment reads the labels, because the null re-votes on these folds
   with permuted labels (D24).
   - With groups: `group_folds(groups, k, seed)`. `fold_scheme = "leave_one_group_out"` when
     k == G, else `"group_kfold"`.
   - Without groups (categorical or continuous): `KFold(n_splits=k, shuffle=True,
     random_state=seed)`. For each `(i, (_, test))` of `split(np.zeros((n, 1)))`, set
     `fold[test] = i`. `fold_scheme = "kfold"`. Do not use `StratifiedKFold`.
7. `split_ids = tuple(split_id(f) for f in fold_vectors)`.
8. Counts: `n_groups` (None without groups), `n_classes` = K, `min_class_count`,
   `groups_per_class_min` = the smallest count of distinct groups over the classes (categorical
   with groups only). Categorical, with or without groups: `masks = [unreachable_rows(y, f) for f
   in fold_vectors]`, `n_rows_unreachable = max(int(m.sum()) for m in masks)`, and
   `unreachable_classes` = the labels of the codes that occur in `y[m]` for some mask, sorted.
   Continuous: `n_rows_unreachable = None`, `unreachable_classes = ()` (D25).
9. An unavailable design keeps what is known (`rows`, `n_rows`, `n_missing`, removed classes,
   `n_groups`) and has `fold_scheme = None`, `n_folds = None`, `fold_vectors = ()`,
   `split_ids = ()`, `n_rows_unreachable = None`. Unknown counts are `None`.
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

`unreachable_rows(y, fold)` (D25): `y` holds int codes 0..K−1, `fold` one fold per row. Row i is
unreachable when no row outside its fold has class `y[i]`, that is, its class is absent from its
training fold. Compute it with counts: `total = np.bincount(y, minlength=K)`; for each fold f,
`in_f = np.bincount(y[fold == f], minlength=K)`, and a row of fold f is unreachable iff
`in_f[y[i]] == total[y[i]]`. Returns a bool array of length n. It covers a class in one group and
a class whose groups all fall in one fold.

**Tests: `tests/evals/test_folds.py`.**

| Test | Asserts |
|---|---|
| `test_no_group_is_in_train_and_test` | 12 groups, `folds=5`: for each fold, the groups of its test rows and the groups of its train rows do not intersect; folds are 0..4 and none is empty |
| `test_group_folds_do_not_read_labels` | two categorical targets with the same 12 groups and different labels (class = group % 2, and class = group // 6; no removal) give equal fold vectors and split ids |
| `test_group_folds_balance_and_seed` | 10 equal groups: seed 0 and seed 1 give different vectors, the same seed gives equal ones; for unequal sizes, the fold sizes differ by at most the largest group size |
| `test_fewer_groups_than_folds_is_leave_one_group_out` | 4 groups, `folds=5`: `n_folds == 4`, `fold_scheme == "leave_one_group_out"`, each fold is one group |
| `test_fewer_than_three_groups_is_unavailable` | 2 groups: `unavailable == "fewer than 3 groups (2)"`, `fold_vectors == ()` |
| `test_removed_rows_can_leave_too_few_groups` | 3 groups, where one group holds only a rare class: after removal G = 2 and the design is unavailable |
| `test_rare_class_is_removed_and_recorded` | no groups, `folds=5`, class `"r"` with 3 rows: `removed_classes == ("r",)`, `n_rows_rare == 3`, `"r" not in classes`, `n_rows_removed == n_missing + 3` |
| `test_missing_rows_are_removed_for_this_target_only` | a categorical target with 4 missing values: `n_missing == 4` and `rows` skips exactly those indices |
| `test_folds_without_groups_do_not_read_labels` | two categorical targets without groups and with different labels, `seeds=(3,)`: equal fold vectors and split ids, equal to the vector built from `KFold(5, shuffle=True, random_state=3)`; `fold_scheme == "kfold"` |
| `test_kfold_for_a_continuous_target` | `seeds=(3,)`: equals the `KFold(5, shuffle=True, random_state=3)` vector; `fold_scheme == "kfold"`; `classes is None`; `n_rows_unreachable is None` |
| `test_split_id_is_the_sha256_prefix_of_the_fold_vector` | a target without groups, `seeds=(0, 1)`: 12 hex digits, equal to the sha256 formula, one per seed, different for the two seeds |
| `test_unreachable_classes_are_classes_in_one_group` | 12 groups; classes `"a"` and `"b"` in every group; class `"solo"` only in group `g0` (at least `folds` rows): `unreachable_classes == ("solo",)`, `groups_per_class_min == 1`, `n_rows_unreachable` equals the row count of `"solo"` |
| `test_unreachable_rows_by_fold` | `unreachable_rows(np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 0, 1, 1, 1]))` is `[F, F, F, F, T, T]` |
| `test_too_few_classes_is_unavailable` | one class: `"fewer than 2 classes (1)"`; a constant continuous target: `"the target is constant"` |
| `test_design_counts` | a grouped categorical target: `n_rows`, `n_classes`, `min_class_count`, `n_groups`, `groups_per_class_min` match hand counts |
| `test_reasons_do_not_name_the_target` | the unavailable reasons do not contain the target name or a class label |

**Mutations.**

| Mutation | Edit | Tests that must fail |
|---|---|---|
| `groups_ignored` | `prepare_target` treats every target as one without groups | `test_no_group_is_in_train_and_test`, `test_fewer_groups_than_folds_is_leave_one_group_out`, `test_fewer_than_three_groups_is_unavailable`, `test_removed_rows_can_leave_too_few_groups`, `test_unreachable_classes_are_classes_in_one_group`, `test_design_counts` |
| `folds_read_labels` | a categorical target uses `StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)` with groups and `StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)` without | `test_group_folds_do_not_read_labels`, `test_folds_without_groups_do_not_read_labels` |
| `seed_ignored` | `group_folds` skips the seeded shuffle, and the branch without groups passes `random_state=0` for every seed | `test_group_folds_balance_and_seed`, `test_folds_without_groups_do_not_read_labels`, `test_kfold_for_a_continuous_target`, `test_split_id_is_the_sha256_prefix_of_the_fold_vector` |
| `keeps_every_row` | steps 1 and 3 remove nothing: `keep` is all true, and no class is removed | `test_removed_rows_can_leave_too_few_groups`, `test_rare_class_is_removed_and_recorded`, `test_missing_rows_are_removed_for_this_target_only` |
| `reasons_name_the_target` | each unavailable reason starts with `f"{target.name}: "` | `test_fewer_than_three_groups_is_unavailable`, `test_too_few_classes_is_unavailable`, `test_reasons_do_not_name_the_target` |
| `unreachable_from_the_test_fold` | `unreachable_rows` compares the class of a row with its own test fold, not with its training fold | `test_unreachable_classes_are_classes_in_one_group`, `test_unreachable_rows_by_fold` |

**Run.**
- `uv run --frozen pytest tests/evals/test_folds.py -q`: all pass.
- The mutation check.
- `uv run --frozen pytest tests/evals -q`: all pass, including G1a's.

**Commit.** Stage only the two files. Read `git diff --cached` and search it for the forbidden
words. Subject: `feat(evals): label-free fold assignment and unreachable rows`. The body says what
ran (the commands and the pass counts) and lists each mutation with the tests that failed. It ends
with the two trailer lines of the task brief, after a blank line.

### G2. `measures.py`, `readers.py`

**Context.** `manylatents` is a public Python library. You build part of `manylatents.evals` v0.1,
which benchmarks representations of the same rows against targets. A reader is fitted on the train
rows of each fold and predicts the test rows. A measure compares the pooled out-of-fold predictions
with the truth. You build the four measures with their chance levels and the primary table, and the
three built-in readers. G1a made `manylatents/evals/__init__.py` (a docstring only), `inputs.py`,
and the test package `tests/evals/` with a `synth` fixture in `tests/evals/conftest.py`:
`synth.blobs(n=600, n_classes=3, dim=10, separation=6.0, seed=0)` returns `(X, y)` with labels
`"c0"`.., `synth.noise(n=600, dim=10, seed=1)` returns X, and `synth.groups(n, n_groups, seed=2)`
returns group ids. G1b made `folds.py`. Your modules do not import G1a's or G1b's modules.

**Environment and rules.**
- The worktree root (given in the task brief), branch `feat/evals-v0.1` (already checked out).
  The env `.venv` is ready. Run Python with `uv run --frozen ...`. Never pip, never
  `uv pip install`, never `uv add`. Do not change `pyproject.toml`, `uv.lock` or any pin.
- Package code imports only the standard library, numpy, scipy, pandas, scikit-learn, and
  `manylatents.utils.exceptions` (`MeasurementUnavailable`, a `ValueError` subclass).
- `from __future__ import annotations`; module docstrings; Google-style docstrings; lines of at
  most 100 characters.
- Tests: plain pytest functions, `np.random.default_rng(seed)`, at most 3,000 rows, no network,
  each test under 5 s.
- Expected warnings: on this machine (numpy 2.2.6, macOS), a matrix product can emit
  RuntimeWarnings ("divide by zero", "overflow" or "invalid value encountered in matmul") while
  the results are finite. A `LogisticRegression` fit can emit dozens of them. They are expected and
  are not a fault. Only `ConvergenceWarning` is counted (D21). The pytest warnings summary lists
  the re-emitted warnings; that is expected too.
- Mutation check: for each mutation below, copy the module to a scratch file outside the repo,
  apply the mutation, run only its named tests with `-k`, see each of them fail, copy the module
  back, and see all tests pass. If a named test does not fail, make the test stronger, or stop and
  report. The commit body lists each mutation and the tests that failed.
- No other group runs at the same time in this worktree.
- Local work only. Never push, merge or open a pull request. Never `git add -f`. Never commit data
  files. The repo is public: name no downstream project, app or person in any file. Before the
  commit, search `git diff --cached` for the forbidden words given in the task brief.
- If something is unclear or keeps growing, stop and report it. Do not guess.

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
def factory_name(factory: ReaderFactory) -> str
```

The module docstring of `readers.py` holds this sentence (D31): "The readers use scikit-learn
`NearestNeighbors` directly, not `manylatents.utils.knn`, because those helpers refuse sparse
input, convert to float32 and use FAISS when it is installed, and each of these breaks the exact
equality with `KNeighborsClassifier` that the permutation null relies on."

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
  neighbour values (equals `KNeighborsRegressor`). `n_classes` defaults to `y.max() + 1`. The
  output is in row order: it has one entry per row (n = the total of the test rows over the
  folds), and `out[test_rows[f]]` holds the votes of fold f. It is int64 (categorical) or float64
  (continuous). G4b1 compares it with label vectors in row order.
- D5: the result of `knn_predict` with any label vector equals a refit of
  `make_estimator("knn", ...)` with those labels in every fold. The null in G4b1 relies on it.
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
    warnings with `warnings.warn(w.message, w.category)`, and predict `X[test]`. Put the
    predictions of fold f at its test rows.
  - A prediction must have shape `(n_test,)`, else `ValueError`. Categorical predictions become
    int64. Continuous predictions become float64; a non-finite value raises
    `MeasurementUnavailable("the reader returned non-finite predictions")`.
- `reader_params` (JSON-able; G4b1 dumps it with `sort_keys=True`):
  - `baseline`: `{"model": "DummyClassifier", "strategy": "most_frequent"}` or
    `{"model": "DummyRegressor", "strategy": "mean"}`.
  - `knn`: `{"model": "KNeighborsClassifier" | "KNeighborsRegressor", "n_neighbors": n_neighbors
    or 15, "weights": "uniform", "scaler": "standard" | "standard_without_mean"}`.
  - `linear`: `{"model": "LogisticRegression", "max_iter": 1000, "scaler": ...}` or
    `{"model": "Ridge", "alpha": 1.0, "scaler": ...}`.
  - custom: `{"factory": factory_name(spec.factory)}`.
- `factory_name(factory)` = `f"{module}.{qualname}"`, where `module = getattr(factory,
  "__module__", None) or type(factory).__module__` and `qualname = getattr(factory,
  "__qualname__", None) or type(factory).__qualname__`. Never use `repr(factory)`: it holds a
  memory address, so the manifest and the `benchmark_id` would change from run to run. A
  `functools.partial` gives `"functools.partial"`; a lambda in a test gives
  `"<module>.<test>.<locals>.<lambda>"`.
- `MeasurementUnavailable` reasons never contain a target name or a class label (D23).

**Tests: `tests/evals/test_measures.py`.**

| Test | Asserts |
|---|---|
| `test_balanced_accuracy_matches_sklearn` | random codes over 4 classes, with some predicted codes absent from `y_true`: equal to `balanced_accuracy_score` (warnings filtered) |
| `test_macro_f1_matches_sklearn_over_the_true_classes` | equal to `f1_score(..., labels=np.unique(y_true), average="macro", zero_division=0)` |
| `test_spearman_matches_scipy_with_ties` | equal to `spearmanr(a, b)[0]` on data with ties |
| `test_r2_matches_sklearn_and_is_not_clipped` | equal to `r2_score`; a bad prediction gives a value below 0 |
| `test_constant_vectors_are_unavailable` | spearman with a constant prediction or truth, and r2 with a constant truth: `MeasurementUnavailable` |
| `test_non_finite_and_empty_inputs` | NaN in continuous input and empty input: `MeasurementUnavailable`; unequal lengths: `ValueError` |
| `test_chance_levels` | balanced accuracy chance is `1/3` for `y_true` with codes 0, 1 and 3 (code 2 absent); macro_f1 `None`; spearman and r2 `0.0` |
| `test_constant_predictor_scores_chance` | `y_true` with codes 0, 2 and 3 only (as in a resample that lacks code 1): predicting code 0 for every row gives balanced accuracy `1/3` exactly |
| `test_primary_table` | `PRIMARY` as above; `is_primary("categorical", "knn", "balanced_accuracy")` is true; `("linear", "balanced_accuracy")` and `("knn", "macro_f1")` are false |
| `test_measures_for_kind` | the order of the names per kind; an unknown kind: `ValueError` |

**Tests: `tests/evals/test_readers.py`.**

| Test | Asserts |
|---|---|
| `test_resolve_default_readers` | the default tuple gives three built-in specs in order; `("linear", "knn")` gives two specs in that order |
| `test_resolve_refuses_bad_readers` (parametrized) | a bare `"knn"`, an unknown name, duplicates, an empty tuple, a custom factory named `"knn"`, a `None` value under an unknown name: `ValueError` |
| `test_custom_factory_gets_kind_and_seed` | a recording factory is called with `("categorical", 7)` once per fold; `builtin` is false |
| `test_knn_matches_sklearn` (parametrized over `kind`) | blobs n = 300 with `separation=1.5` (so that votes are close), a 5-fold `KFold` vector: `out_of_fold(knn)` equals the pooled per-fold `make_estimator("knn", ...).fit(...).predict(...)`; categorical: exact equality; continuous (y = X[:, 0] + noise): `np.allclose` |
| `test_knn_revote_with_permuted_labels_equals_refit` | for 3 seeded permutations of y: `knn_predict(neighbors, y_perm, ...)` equals the refit pipeline on `y_perm` (D5) |
| `test_knn_size_is_capped` | n = 12 with 3 folds: train folds of 8 give k = 7; `n_neighbors == 7` |
| `test_knn_on_wide_sparse_is_unavailable` | a sparse 50 × 1001 matrix: `MeasurementUnavailable` matching `"reduced representation"` |
| `test_knn_sparse_equals_dense` | `Xs = sp.random(200, 50, density=0.3, format="csr", random_state=0)`; first assert that no row is all zero (`Xs.getnnz(axis=1).min() > 0`); a 2-class y from `np.random.default_rng(0).integers(0, 2, 200)` and the `KFold(5, shuffle=True, random_state=0)` fold vector: `Xs` and `Xs.toarray()` give equal knn predictions. Do not lower the density: at density 0.05 many rows tie exactly, the sparse and the dense search break the ties in different ways, and the test fails on correct code (20 of 20 label seeds at 0.05, 0 of 20 at 0.3) |
| `test_linear_accepts_sparse` | a sparse 200 × 50 matrix: `linear` runs and gives one prediction per row |
| `test_every_row_is_predicted_once` | for `baseline` and `linear` on a shuffled fold vector: pooled predictions have length n and equal the per-fold predictions put back at their test rows; the test rows of the folds cover 0..n−1 once |
| `test_single_class_training_fold_predicts_that_class` | 3 folds where fold 2 holds all rows of class B: for `linear`, fold 2 is predicted as class A and `single_class_folds == 1` |
| `test_baseline_predicts_most_frequent_and_mean` | categorical: the most frequent train class per fold; continuous: the train mean of each fold, at the test rows of that fold |
| `test_convergence_warnings_are_counted` | a custom factory returning `LogisticRegression(max_iter=1)`: `convergence_warning_folds` equals the fold count |
| `test_reader_params_are_json` | `json.dumps` works for every reader and kind; knn holds `n_neighbors`; a custom reader holds `factory`; a `functools.partial` of a module-level test function gives `{"factory": "functools.partial"}`, and no `factory` value holds `"0x"` |
| `test_sparse_input_is_not_densified` | a `scipy.sparse.csr_matrix` subclass whose `toarray` and `todense` raise `AssertionError`, through `baseline` and `linear`: no assertion fires |

**Mutations.**

| Mutation | Edit | Tests that must fail |
|---|---|---|
| `measure_formulas` | `balanced_accuracy` and `macro_f1` average over every code 0..M−1 (M = 1 + the largest code in either input), and a code absent from `y_true` counts 0; `spearman` is the Pearson correlation of the raw values; `r2` is clipped at 0 | `test_balanced_accuracy_matches_sklearn`, `test_macro_f1_matches_sklearn_over_the_true_classes`, `test_spearman_matches_scipy_with_ties`, `test_r2_matches_sklearn_and_is_not_clipped`, `test_constant_predictor_scores_chance` |
| `measure_checks_and_tables` | every input check of the four measures is removed (length, empty, non-finite, constant); the chance of `balanced_accuracy` is `1 / (int(y_true.max()) + 1)`; `PRIMARY["categorical"]` is `("linear", "balanced_accuracy")`; `measures_for` returns `()` for an unknown kind | `test_constant_vectors_are_unavailable`, `test_non_finite_and_empty_inputs`, `test_chance_levels`, `test_primary_table`, `test_measures_for_kind` |
| `reader_registry` | `resolve_readers` drops every check and sorts the specs by name; `ReaderSpec.builtin` is always true; `factory_name` returns `repr(factory)` | `test_resolve_default_readers`, `test_resolve_refuses_bad_readers`, `test_custom_factory_gets_kind_and_seed`, `test_reader_params_are_json` |
| `knn_leak` | `knn_neighbors` fits the scaler and the neighbour search on all rows, so a test row can be its own neighbour; `knn_size` returns `KNN_NEIGHBORS` without the cap | `test_knn_matches_sklearn` (both kinds), `test_knn_revote_with_permuted_labels_equals_refit`, `test_knn_size_is_capped` |
| `fold_loop` | for the readers other than `knn`, `out_of_fold` concatenates the per-fold predictions in fold order instead of putting them at their test rows; the single-class rule (D13) is removed; warnings are neither caught nor counted | `test_every_row_is_predicted_once`, `test_single_class_training_fold_predicts_that_class`, `test_baseline_predicts_most_frequent_and_mean`, `test_convergence_warnings_are_counted` |
| `sparse_scaling` | every scaler uses `with_mean=True`, and the guard for sparse input with more than 1,000 columns is removed | `test_knn_on_wide_sparse_is_unavailable`, `test_knn_sparse_equals_dense`, `test_linear_accepts_sparse`, `test_sparse_input_is_not_densified` |

**Run.**
- `uv run --frozen pytest tests/evals/test_measures.py tests/evals/test_readers.py -q`: all pass.
- The mutation check.
- `uv run --frozen pytest tests/evals -q`: all pass, including G1a's and G1b's.

**Commit.** Stage only the four files. Read `git diff --cached` and search it for the forbidden
words. Subject: `feat(evals): measures with chance levels, and the readers`. The body says what ran
(the commands and the pass counts) and lists each mutation with the tests that failed. It ends with
the two trailer lines of the task brief, after a blank line.

### G3. `resample.py`, `null.py`

**Context.** `manylatents` is a public Python library. You build part of `manylatents.evals` v0.1,
which benchmarks representations of the same rows against targets. Each cell (representation,
target, reader, measure) has a value. You build (1) the bootstrap that gives each value an interval
and gives two cells of one target a paired difference, and (2) the permutation null, the smallest
attainable p and the decision of a primary cell. Both work on row indices and target vectors only;
they do not fit readers. G1a made `manylatents/evals/__init__.py` (a docstring only), `inputs.py`,
and `tests/evals/` with a `synth` fixture. G1b and G2 made `folds.py`, `measures.py` and
`readers.py`. Your modules do not import them.

**Environment and rules.**
- The worktree root (given in the task brief), branch `feat/evals-v0.1` (already checked out).
  The env `.venv` is ready. Run Python with `uv run --frozen ...`. Never pip, never
  `uv pip install`, never `uv add`. Do not change `pyproject.toml`, `uv.lock` or any pin.
- Package code imports only the standard library, numpy, scipy, pandas, scikit-learn, and
  `manylatents.utils.exceptions` (`MeasurementUnavailable`, a `ValueError` subclass).
- `from __future__ import annotations`; module docstrings; Google-style docstrings; lines of at
  most 100 characters.
- Tests: plain pytest functions, `np.random.default_rng(seed)`, at most 3,000 rows, no network,
  each test under 5 s.
- Mutation check: for each mutation below, copy the module to a scratch file outside the repo,
  apply the mutation, run only its named tests with `-k`, see each of them fail, copy the module
  back, and see all tests pass. If a named test does not fail, make the test stronger, or stop and
  report. The commit body lists each mutation and the tests that failed.
- No other group runs at the same time in this worktree.
- Local work only. Never push, merge or open a pull request. Never `git add -f`. Never commit data
  files. The repo is public: name no downstream project, app or person in any file. Before the
  commit, search `git diff --cached` for the forbidden words given in the task brief.
- If something is unclear or keeps growing, stop and report it. Do not guess.

**Files.** Create `manylatents/evals/resample.py`, `manylatents/evals/null.py`,
`tests/evals/test_resample.py`, `tests/evals/test_null.py`. Touch nothing else.

**`resample.py`.**

```python
FEW_GROUPS = 10
FEW_RESAMPLES = 200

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
def resample_note(n_boot: int) -> str | None
```

Rules (design §4.5):
- One `Bootstrap` per target, drawn once. Every cell of the target uses it, so a difference of two
  cells is paired. The caller passes `rng`.
- `draw_bootstrap`: `n_boot` is an int of at least 10, else `ValueError`. `n_rows >= 1`.
  - Without groups: unit `"rows"`, `draws = rng.integers(0, n_rows, size=(n_boot, n_rows),
    dtype=np.int32)`, `unit_rows = None`. Draw as int32 directly; an int64 draw followed by
    `.astype` makes a copy twice the size.
  - With groups (codes 0..G−1): unit `"groups"`. `unit_rows[g] = np.flatnonzero(group_codes ==
    g)`. `draws = rng.integers(0, G, size=(n_boot, G), dtype=np.int32)`. A resample takes all rows
    of each drawn group.
  - The docstring states the memory: n_boot × n_rows × 4 bytes for unit `"rows"` (200 MB at
    1,000 × 50,000). `run_benchmark` holds one bootstrap per target for the whole run, so its total
    is targets × n_boot × n_rows × 4 bytes.
- `rows(b)`: `"rows"` gives `draws[b]` as int64. `"groups"` gives
  `np.concatenate([unit_rows[g] for g in draws[b]])`.
- `resampled(stat, boot)`: `stat(boot.rows(b))` for each b, as a float64 array. Every resample
  must succeed. A `MeasurementUnavailable` from `stat` becomes `MeasurementUnavailable(f"bootstrap
  resample {b} is unavailable: {exc}")` (raised `from exc`). A non-scalar or non-finite value
  becomes `MeasurementUnavailable(f"bootstrap resample {b} gave a non-finite value")`. Keep these
  texts and the reason of the measure unchanged; G5 quotes them. Example: for a continuous target
  that is constant within each group, a group resample that draws one group G times has a
  constant truth, so spearman raises. With 1,000 resamples this happens in about 80% of runs at
  G = 5, and almost always at G of 4 or fewer, so the interval is unavailable and the primary row
  is `not_decidable`. That is conservative and expected.
- `percentile_interval(stats)`: `low, high = np.percentile(stats, [2.5, 97.5])`, `se =
  np.std(stats, ddof=1)`, as Python floats. Fewer than 2 values: `ValueError`.
- `paired_interval(a, b)`: equal shapes, else `ValueError`; then `percentile_interval(a - b)`.
- `interval_note(n_groups)`: `"few_groups"` when `n_groups is not None and n_groups <
  FEW_GROUPS`, else `None`. The interval holds the fitted readers fixed; it leaves out the
  training variance.
- `resample_note(n_boot)`: `"few_resamples"` when `0 < n_boot < FEW_RESAMPLES`, else `None`
  (D30). With few resamples the 97.5th percentile is low most of the time, so the bound is weaker
  than its name.

**`null.py`.**

```python
DECISIONS = ("above_null", "not_above_null", "below_margin", "not_below_margin",
             "not_decidable", "descriptive", "reported")

@dataclass(frozen=True, eq=False)
class PermutationPlan:
    unit: str                # "groups" | "within_groups" | "rows"
    exact: bool
    values: np.ndarray       # (m, n) permuted target vectors in row space; int32 for class
                             # codes, float64 for a continuous target
    n_permutations: int      # m
    min_p_bound: float       # 1 / (m + 1): the smallest p before ties (D1, D6)
    note: str | None         # "group_sizes_unequal" or None

def permutation_unit(values: np.ndarray, group_codes: np.ndarray | None) -> str
def count_arrangements(blocks: Sequence[np.ndarray], cap: int) -> int | None
def plan_permutations(values: np.ndarray, group_codes: np.ndarray | None, n_permutations: int,
                      rng: np.random.Generator) -> PermutationPlan
def p_value(observed: float, null: np.ndarray) -> float
def compute_min_attainable_p(observed: float, null: np.ndarray, *, exact: bool) -> float
def null_summary(null: np.ndarray) -> dict[str, float | None]
def decide(*, primary: bool, role: str, descriptive: bool, status: str,
           p_value: float | None, min_attainable_p: float | None, ci_high: float | None,
           null_mean: float | None, chance: float | None, n_rows_unreachable: int | None,
           few_groups: bool, few_resamples: bool, alpha: float, margin: float) -> str
```

`values` is the kept target vector (int codes or floats). `group_codes` are int codes 0..G−1, or
`None`.

Rules (design §4.6, D1, D6, D10, D16, D25, D26, D29, D30):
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
  - `values` of the plan is `int32` when the input is an integer array (class codes), else
    `float64`, for an exact and for a random plan. The plan is held for the whole run, so the
    docstring states its memory: m × n × 4 bytes for class codes, m × n × 8 bytes for a
    continuous target (20 MB and 40 MB at m = 99 and n = 50,000; 2 GB and 4 GB at m = 9,999).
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
  - `min_p_bound = 1 / (m + 1)`. For an exact plan this is 1/count. It is not the smallest p that
    an arrangement can get when arrangements tie; `compute_min_attainable_p` gives that.
- `p_value(observed, null)`: m = `len(null)` (at least 1, else `ValueError`).
  `b = int(np.sum(null >= observed - 1e-12))`, the permutations at least as good as the observed
  value. Returns `(b + 1) / (m + 1)`. The test is one-sided; larger is better for all four
  measures.
- `compute_min_attainable_p(observed, null, *, exact)` (D1): m = `len(null)` (at least 1, else
  `ValueError`). Not exact: `1 / (m + 1)`. Exact: `stats = np.append(null, observed)`,
  `top = stats.max()`, and the result is `int(np.sum(stats >= top - 1e-12)) / stats.size`. For an
  exact plan, the observed value and the null together are the statistics of all arrangements, so
  this is the p of the best arrangement, the smallest p that any arrangement can get. Balanced
  accuracy does not change when class labels are swapped, so with equal class counts several
  arrangements tie the best one. The value depends only on the set of all arrangement statistics,
  so a gate on it keeps the test valid.
- `null_summary(null)`: `{"null_mean": mean, "null_sd": std ddof 1 (None when m < 2),
  "null_quantile": np.percentile(null, 95)}` as floats (D8).
- `decide`, in this order (D10):

  | Step | Condition | Decision |
  |---|---|---|
  | 1 | not `primary` | `reported` |
  | 2 | `descriptive` (the target was seen by the pipeline of the representation, or `source` is `derived`) | `descriptive` |
  | 3 | `status != "ok"`, or any of `p_value`, `min_attainable_p`, `ci_high`, `null_mean` is `None` | `not_decidable` |
  | 4 | `min_attainable_p > alpha` | `not_decidable` |
  | 5 | role `nuisance` and `n_rows_unreachable` is not `None` and above 0 | `not_decidable` |
  | 6 | role `nuisance` and (`few_groups` or `few_resamples`) | `not_decidable` |
  | 7 | role `signal` | `above_null` if `p_value <= alpha`, else `not_above_null` |
  | 8 | role `nuisance` | `reference = null_mean if chance is None else min(null_mean, chance)`; `below_margin` if `ci_high - reference < margin`, else `not_below_margin` |

  Step 4 is the rule of design §4.6. The caller passes the value of `compute_min_attainable_p`, so
  an exact plan counts ties (D1). Step 5 is D25. Step 6 is D26 and D30. Step 8 uses the 97.5th
  percentile, so it is a one-sided 97.5% bound whatever `alpha` is (D16). Its reference is the
  lower of `null_mean` and `chance` (D29), because a `within_groups` null keeps the link between
  each group and its batch, so `null_mean` can rise toward the value. A `signal` row ignores
  `chance`, `few_groups` and `few_resamples`. Put a comment at steps 4, 5, 6 and 8 that names the
  decision.
- `MeasurementUnavailable` reasons never contain a target name or a class label (D23).

**Tests: `tests/evals/test_resample.py`.**

| Test | Asserts |
|---|---|
| `test_row_bootstrap_shape_and_seed` | unit `"rows"`, `draws.shape == (n_boot, n)`, dtype int32; equal rngs give equal draws; `rows(b)` has length n |
| `test_group_bootstrap_takes_whole_groups` | unit `"groups"`, `draws.shape == (n_boot, G)`; in `rows(b)`, the count of the rows of each group is a multiple of its size |
| `test_n_boot_must_be_at_least_ten` | `n_boot=5`: `ValueError` |
| `test_percentile_and_paired_intervals` | `percentile_interval` equals `np.percentile(stats, [2.5, 97.5])` and `np.std(stats, ddof=1)`; `paired_interval(a, b)` equals `percentile_interval(a - b)`; two identical stat arrays give (0, 0, 0) |
| `test_paired_difference_is_tighter_with_shared_resamples` | two stats over the same `Bootstrap`, where b = a + a small constant shift: the paired interval width is below the width of either single interval |
| `test_failing_resample_is_unavailable` | a stat that raises `MeasurementUnavailable` on one resample, or returns NaN: `MeasurementUnavailable` matching `"bootstrap resample"` |
| `test_few_groups_and_few_resamples_notes` | `interval_note(9) == "few_groups"`; `interval_note(10) is None`; `interval_note(None) is None`; `resample_note(199) == "few_resamples"`; `resample_note(200) is None`; `resample_note(0) is None` |

**Tests: `tests/evals/test_null.py`.**

| Test | Asserts |
|---|---|
| `test_permutation_unit` | no groups: `"rows"`; constant within each group: `"groups"`; mixed within a group: `"within_groups"` |
| `test_six_groups_in_two_classes_have_twenty_arrangements` | `count_arrangements([np.array([0, 0, 0, 1, 1, 1])], cap=99) == 20`; `cap=10` gives `None` |
| `test_count_handles_large_blocks` | 3,000 rows of 2 classes with `cap=99` returns `None` in under 0.5 s; two blocks of `[0, 0, 0, 1, 1, 1]` give 400 with `cap=400` and `None` with `cap=399` |
| `test_exact_plan_lists_every_other_arrangement_once` | 6 groups × 4 rows, classes 3/3, constant within groups, `n_permutations=99`: `exact`, `n_permutations == 19`, `min_p_bound == 0.05`, the 19 vectors are distinct, none equals the observed, each is constant within groups with 3 groups per class |
| `test_random_plan_when_arrangements_exceed_the_cap` | 200 rows without groups: not exact, `n_permutations == 99`, `min_p_bound == 0.01`, each vector has the multiset of the observed; int64 class codes give `values.dtype == np.int32`, and float64 input gives `float64` |
| `test_within_groups_plan_keeps_each_group_multiset` | for each vector and group, the sorted values of the group equal the observed ones |
| `test_group_plan_notes_unequal_sizes` | unequal group sizes: `note == "group_sizes_unequal"`; equal sizes: `None` |
| `test_one_arrangement_is_unavailable` | 50 equal values without groups: `MeasurementUnavailable` |
| `test_plan_is_seeded` | equal rngs give equal `values` |
| `test_p_value_formula` | observed 0.9 with 99 nulls of 0.1: p = 0.01; with 99 nulls of 0.95: p = 1.0; a null equal to the observed counts as at least as good |
| `test_min_attainable_p_counts_ties_in_an_exact_plan` | 19 null values with one 1.0 and the rest below: observed 1.0 with `exact=True` gives 0.1 (2 of 20 tie the best); observed 0.5 with the same null and `exact=True` gives 0.05; `exact=False` gives `1/20` whatever the ties |
| `test_null_summary` | mean, ddof-1 sd and 95th percentile match numpy; one value gives `null_sd is None` |
| `test_decide_signal` | p = 0.01 with min p 0.01: `above_null`; p = 0.05 at alpha 0.05: `above_null`; p = 0.2: `not_above_null` |
| `test_decide_nuisance_margin` | values that are exact in binary: `margin=0.125`, `null_mean=0.5`, `chance=0.5`: `ci_high=0.5625` gives `below_margin`; `ci_high=0.625` gives `not_below_margin` (strict; with decimal values such as 0.55 − 0.5 the rounding hides `<=`) |
| `test_decide_nuisance_uses_the_lower_reference` | `margin=0.05`: (`null_mean` 0.958, `chance` 0.5, `ci_high` 1.0) gives `not_below_margin`; (0.49, 0.5, 0.52) gives `below_margin`; (0.46, 0.5, 0.53) gives `not_below_margin` (the reference is `null_mean` when it is lower); (0.958, `None`, 1.0) gives `below_margin` (D29) |
| `test_decide_nuisance_with_few_groups_or_few_resamples_is_not_decidable` | a nuisance row that is otherwise `below_margin`: `few_groups=True` gives `not_decidable`; `few_resamples=True` gives `not_decidable`; both false give `below_margin`; a signal row with p 0.01 and both true gives `above_null` (D26, D30) |
| `test_decide_min_p_above_alpha_is_not_decidable` | min p 0.1 with alpha 0.05: `not_decidable`; min p 0.05 with alpha 0.05: decided (the `>` of design §4.6) |
| `test_decide_missing_parts_are_not_decidable` | each of `p_value`, `ci_high`, `null_mean` set to `None`, and `status="unavailable"`: `not_decidable` |
| `test_decide_descriptive_comes_before_not_decidable` | `descriptive=True` with everything missing: `descriptive` |
| `test_decide_non_primary_is_reported` | `primary=False`: `reported`, whatever the other arguments are |
| `test_decide_nuisance_with_unreachable_rows_is_not_decidable` | role `nuisance` with `n_rows_unreachable=5` and `ci_high - null_mean = 0.0`: `not_decidable`; with 0 or `None`: `below_margin`; role `signal` with `n_rows_unreachable=5` and p 0.01: `above_null` |

Unless a `decide` test above says otherwise, it passes `chance=None`, `few_groups=False`,
`few_resamples=False`, `n_rows_unreachable=0`, `alpha=0.05` and `margin=0.05`.

**Mutations.**

| Mutation | Edit | Tests that must fail |
|---|---|---|
| `bootstrap_draws` | `draw_bootstrap` draws rows also when groups are given (unit `"rows"`), uses dtype int64, and drops the `n_boot >= 10` check | `test_row_bootstrap_shape_and_seed`, `test_group_bootstrap_takes_whole_groups`, `test_n_boot_must_be_at_least_ten` |
| `interval_rules` | `percentile_interval` uses the 5th and 95th percentiles and ddof 0; `paired_interval` returns the unpaired interval `(low_a − high_b, high_a − low_b, se_a + se_b)`; `resampled` skips a resample that raises or gives NaN; `interval_note` uses `n_groups <= 10`; `resample_note` uses `n_boot <= 200` | `test_percentile_and_paired_intervals`, `test_paired_difference_is_tighter_with_shared_resamples`, `test_failing_resample_is_unavailable`, `test_few_groups_and_few_resamples_notes` |
| `count_rules` | `count_arrangements` uses the first block only and leaves out the repeated values (the product of `len(block)!`) | `test_six_groups_in_two_classes_have_twenty_arrangements`, `test_count_handles_large_blocks`, `test_exact_plan_lists_every_other_arrangement_once`, `test_one_arrangement_is_unavailable` |
| `plan_ignores_groups_and_rng` | `permutation_unit` returns `"rows"` whatever `group_codes` is; the random plan draws from `np.random.default_rng()` instead of `rng`; `values` keeps the input dtype (int64 codes) | `test_permutation_unit`, `test_exact_plan_lists_every_other_arrangement_once`, `test_random_plan_when_arrangements_exceed_the_cap`, `test_within_groups_plan_keeps_each_group_multiset`, `test_group_plan_notes_unequal_sizes`, `test_plan_is_seeded` |
| `p_and_bounds` | `p_value` counts only strictly better permutations (`null > observed`); `min_p_bound` is `1 / m`; `null_summary` uses ddof 0; `compute_min_attainable_p` returns `1 / (m + 1)` also for an exact plan | `test_exact_plan_lists_every_other_arrangement_once`, `test_random_plan_when_arrangements_exceed_the_cap`, `test_p_value_formula`, `test_min_attainable_p_counts_ties_in_an_exact_plan`, `test_null_summary` |
| `decide_table` | in `decide`: step 1 is removed; steps 2 and 3 change places; step 3 checks only `status`; step 4 uses `>=`; step 5 is removed; step 6 is removed; step 7 uses `p_value < alpha`; step 8 uses `<=` and measures from `null_mean` only (it ignores `chance`) | the nine `test_decide_*` tests, `test_decide_nuisance_uses_the_lower_reference` among them |

**Run.**
- `uv run --frozen pytest tests/evals/test_resample.py tests/evals/test_null.py -q`: all pass.
- The mutation check.
- `uv run --frozen pytest tests/evals -q`: all pass, including the earlier groups'.

**Commit.** Stage only the four files. Read `git diff --cached` and search it for the forbidden
words. Subject: `feat(evals): paired bootstrap intervals and the permutation null`. The body says
what ran (the commands and the pass counts) and lists each mutation with the tests that failed. It
ends with the two trailer lines of the task brief, after a blank line.

### G4a. `result.py`

**Context.** `manylatents` is a public Python library. `manylatents.evals` v0.1 benchmarks
representations of the same rows against targets with one call, `run_benchmark`. Its result is a
list of long rows (one per representation, target, reader and measure), a list of paired
comparisons, and a manifest. You build `result.py`: the constants, the field lists, the ids, the
fingerprint, the manifest, `anonymized` and the writer. G4b1 and G4b2 then build the loop that
fills these rows. Your tests use hand-built rows; they do not call `run_benchmark`. G1a made `inputs.py`
(`Representation`, `sha12`) and the test package.

**Environment and rules.**
- The worktree root (given in the task brief), branch `feat/evals-v0.1` (already checked out).
  The env `.venv` is ready. Run Python with `uv run --frozen ...`. Never pip, never
  `uv pip install`, never `uv add`. Do not change `pyproject.toml`, `uv.lock` or any pin.
- Package code imports only the standard library, numpy, scipy, pandas, scikit-learn,
  `manylatents` (for `manylatents.__version__`; its `__init__` imports no torch) and
  `manylatents.utils.exceptions`. Never torch, lightning, hydra, `manylatents.metrics`,
  `manylatents.api`, `manylatents.evaluate`.
- `from __future__ import annotations`; module docstrings; Google-style docstrings; lines of at
  most 100 characters.
- Tests: plain pytest functions, at most 3,000 rows, no network, each test under 5 s. Write files
  only under pytest's `tmp_path`.
- Mutation check: for each mutation below, copy the module to a scratch file outside the repo,
  apply the mutation, run only its named tests with `-k`, see each of them fail, copy the module
  back, and see all tests pass. If a named test does not fail, make the test stronger, or stop and
  report. The commit body lists each mutation and the tests that failed.
- No other group runs at the same time in this worktree.
- Local work only. Never push, merge or open a pull request. Never `git add -f`. Never commit data
  files. The repo is public: name no downstream project, app or person in any file. Before the
  commit, search `git diff --cached` for the forbidden words given in the task brief.
- If something is unclear or keeps growing, stop and report it. Do not guess.

**Files.** Create `manylatents/evals/result.py` and `tests/evals/test_result.py`. Touch nothing
else. If an upstream module has a bug, stop and report it; do not fix it here.

**The upstream API you use (already built).**

```python
# manylatents/evals/inputs.py
class Representation:  # name, array (float ndarray or CSR), stage, fit_scope,
                       # target_seen_by_pipeline (True | frozenset), meta (dict)
                       # n_rows, dim, sparse; saw(target_name) -> bool
def sha12(text) -> str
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
n_rows_unreachable fold_scheme folds seeds split_id interval_note
dim sparse fit_scope target_seen_by_pipeline
reader_params
module_version seconds
```

Comparison fields (`COMPARISON_FIELDS`, in this order):

```text
benchmark_id pair_id comparison cell_id_a cell_id_b target target_kind target_role target_source
measure primary representation_a stage_a reader_a descriptive_a representation_b stage_b reader_b
descriptive_b value_a value_b difference ci_low ci_high se higher_is_better status note n_boot
interval_note split_id module_version
```

`build_manifest` returns (all values are plain JSON types; convert numpy scalars with `.item()`):

```text
schemas          {"row": ROW_SCHEMA, "comparison": COMPARISON_SCHEMA, "manifest": MANIFEST_SCHEMA}
benchmark_id     benchmark_id(...) of this dict
module_version   MODULE_VERSION
anonymized       False
versions         {"manylatents": manylatents.__version__, "python": platform.python_version(),
                 "numpy", "scipy", "pandas", "scikit-learn": their __version__}
arguments        as given by the caller
representations  [{"name", "stage", "shape": [n, d], "dtype": str, "sparse", "fingerprint",
                 "fit_scope", "target_seen_by_pipeline": True or a sorted list, "meta": dict}]
targets          as given by the caller: one dict per target with the keys name, kind, role,
                 source, groups, status, note, n_rows, n_missing, removed_classes, n_rows_rare,
                 n_groups, n_classes, fold_scheme, folds, split_ids, unreachable_classes,
                 n_rows_unreachable, null_unit, exact, n_permutations, null_note
subsample        as given by the caller, or None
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
- `manifest.json`: `json.dumps(manifest, indent=2, sort_keys=True) + "\n"`, written in mode `"w"`.
- Overwrites these three files. Returns `{"results": ..., "comparisons": ..., "manifest": ...}`.

**Tests: `tests/evals/test_result.py`** (hand-built rows: start each from
`{f: None for f in ROW_FIELDS}` and set the fields that the test needs).

| Test | Asserts |
|---|---|
| `test_constants_and_field_order` | `ROW_FIELDS` and `COMPARISON_FIELDS` equal the lists above, in order (also `cell_id`, `n_rows_unreachable`, `descriptive_a`, `descriptive_b`); the three schema strings; `MODULE_VERSION == "0.1.0"` |
| `test_cell_id_and_pair_id` | equal to the sha12 formulas; `cell_id("ab", "c", "r", "m") != cell_id("a", "bc", "r", "m")`; `pair_id` differs for two comparison kinds with the same cell ids |
| `test_fingerprint` | 64 hex digits; equal for two arrays of equal shape, dtype and format whatever their values; a dense and a CSR array of one shape differ; float32 and float64 differ |
| `test_build_manifest` | the keys `schemas, benchmark_id, module_version, anonymized, versions, arguments, representations, targets, subsample`; `versions` holds the six names; a representation entry holds `shape` as a list, a 64-digit `fingerprint`, and `target_seen_by_pipeline` as `True` or a sorted list; `benchmark_id` has 12 hex digits and equals `benchmark_id(manifest)`; changing `folds` in the arguments changes it; a target entry with `np.int64` counts gives plain `int` values, and `json.dumps(manifest)` works |
| `test_write_creates_three_files` | rows with the meta keys `"k"` and `"algorithm"`: the returned paths exist; `results.csv` columns are `ROW_FIELDS` then `"algorithm", "k"`; `comparisons.csv` columns are `COMPARISON_FIELDS` |
| `test_no_comparisons_gives_a_header_only_file` | an empty comparison list: `comparisons.csv` holds only the header line |
| `test_write_overwrites` | two writes of different results to one folder succeed; the three files hold the second result only |
| `test_anonymize_leaves_no_target_name_class_label_or_meta` | target names `"celltype_qx7"`, `"batch_qx7"`, class labels `"klass_qx7_a"`.. in the rows' `unreachable_classes` and the manifest's `removed_classes` and `unreachable_classes`, a `target_seen_by_pipeline` list, `stratified_by`, and meta `{"algorithm": "algo_qx7"}`: none of these strings is in the text of the three files; `target` values equal `sha12(name)`; `manifest["anonymized"] is True` |
| `test_anonymized_does_not_change_its_inputs` | after `anonymized(...)` and `write(..., anonymize=True)`, the input rows, comparisons and manifest still hold the real names, the class labels and the meta keys |

**Mutations.**

| Mutation | Edit | Tests that must fail |
|---|---|---|
| `ids_and_fields` | `ROW_FIELDS` leaves out `n_rows_unreachable`; `cell_id` joins with `""`; `pair_id` leaves out the comparison kind | `test_constants_and_field_order`, `test_cell_id_and_pair_id` |
| `fingerprint_and_id` | `fingerprint` hashes only the shape; `benchmark_id` hashes only `module_version` and `representations` | `test_fingerprint`, `test_build_manifest` |
| `write_files` | the `results.csv` columns are sorted by name; an empty comparison list writes an empty file without a header; `manifest.json` is written in append mode | `test_write_creates_three_files`, `test_no_comparisons_gives_a_header_only_file`, `test_write_overwrites` |
| `anonymize_partial` | `anonymized` keeps the meta keys and the class labels (`unreachable_classes` in the rows, `removed_classes` and `unreachable_classes` in the manifest), and changes the input rows in place | `test_anonymize_leaves_no_target_name_class_label_or_meta`, `test_anonymized_does_not_change_its_inputs` |

**Run.**
- `uv run --frozen pytest tests/evals/test_result.py -q`: all pass.
- The mutation check.
- `uv run --frozen pytest tests/evals -q`: all pass, including the earlier groups'.

**Commit.** Stage only the two files. Read `git diff --cached` and search it for the forbidden
words. Subject: `feat(evals): result rows, comparisons, manifest and the writer`. The body says
what ran (the commands and the pass counts) and lists each mutation with the tests that failed. It
ends with the two trailer lines of the task brief, after a blank line.

### G4b1. `run.py`: the rows, the null, the decisions and the manifest

**Context.** `manylatents` is a public Python library. `manylatents.evals` v0.1 benchmarks
representations of the same rows against targets with one call, `run_benchmark`. G1a to G4a built
the parts. You build the loop that joins them: the argument checks, the row subsample, the rows,
the null, the decisions and the manifest. G4b2 then adds the paired comparisons and the package
exports. In this group `run_benchmark` returns `comparisons=[]`. The tests use the `synth` fixture
of `tests/evals/conftest.py`: `synth.blobs(n=600, n_classes=3, dim=10, separation=6.0, seed=0)`
gives `(X, y)` with labels `"c0"`..; `synth.noise(n=600, dim=10, seed=1)` gives X;
`synth.groups(n, n_groups, seed=2)` gives ids `"g0"`..; `synth.grouped_classes(n_groups=6,
rows_per_group=40, n_classes=2, dim=8, separation=6.0, seed=0)` gives `(X, y, groups)` with the
target constant within each group (group g has class g % n_classes).

**Environment and rules.**
- The worktree root (given in the task brief), branch `feat/evals-v0.1` (already checked out).
  The env `.venv` is ready. Run Python with `uv run --frozen ...`. Never pip, never
  `uv pip install`, never `uv add`. Do not change `pyproject.toml`, `uv.lock` or any pin.
- Package code imports only the standard library, numpy, scipy, pandas, scikit-learn,
  `manylatents` (for `manylatents.__version__`) and `manylatents.utils.exceptions`
  (`MeasurementUnavailable`). Never torch, lightning, hydra, `manylatents.metrics`,
  `manylatents.api`, `manylatents.evaluate`.
- `from __future__ import annotations`; module docstrings; Google-style docstrings; lines of at
  most 100 characters.
- Tests: plain pytest functions, at most 3,000 rows, no network, each test under 5 s. Never run a
  benchmark above 10,000 rows on this laptop. Write files only under pytest's `tmp_path`.
- Mutation check: for each mutation below, copy the module to a scratch file outside the repo,
  apply the mutation, run only its named tests with `-k`, see each of them fail, copy the module
  back, and see all tests pass. If a named test does not fail, make the test stronger, or stop and
  report. The commit body lists each mutation and the tests that failed.
- No other group runs at the same time in this worktree.
- Local work only. Never push, merge or open a pull request. Never `git add -f`. Never commit data
  files. The repo is public: name no downstream project, app or person in any file. Before the
  commit, search `git diff --cached` for the forbidden words given in the task brief.
- If something is unclear or keeps growing, stop and report it. Do not guess.

**Files.** Create `manylatents/evals/run.py` and `tests/evals/test_run.py`. Touch nothing else.
Do not change `manylatents/evals/__init__.py` (G4b2 adds the exports). So the tests import from
the modules: `run_benchmark` from `manylatents.evals.run`, `Representation` and `Target` from
`manylatents.evals.inputs`, `ROW_FIELDS` from `manylatents.evals.result`. If an upstream module
has a bug, stop and report it; do not fix it here.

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
def as_int(value, name, *, minimum=None) -> int            # numbers.Integral, not bool (D28)

# manylatents/evals/folds.py
class TargetDesign:    # name, kind, role, source, rows, y, classes, groups, n_rows, n_missing,
                       # removed_classes, n_rows_rare, n_rows_removed, n_groups, n_classes,
                       # min_class_count, groups_per_class_min, unreachable_classes,
                       # n_rows_unreachable, fold_scheme, n_folds, seeds, fold_vectors,
                       # split_ids, unavailable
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
def knn_predict(neighbors, y, kind, n_classes=None) -> np.ndarray   # votes in row order
def reader_params(spec, kind, *, sparse, n_neighbors=None) -> dict
def factory_name(factory) -> str                                    # never repr (no address)

# manylatents/evals/resample.py
FEW_GROUPS = 10; FEW_RESAMPLES = 200
class Bootstrap:       # unit, draws, unit_rows, n_boot, rows(b)
def draw_bootstrap(n_rows, group_codes, n_boot, rng) -> Bootstrap   # n_boot >= 10
def resampled(stat, boot) -> np.ndarray                             # MeasurementUnavailable
def percentile_interval(stats) -> (low, high, se)
def paired_interval(stats_a, stats_b) -> (low, high, se)
def interval_note(n_groups) -> "few_groups" | None
def resample_note(n_boot) -> "few_resamples" | None                 # 0 < n_boot < 200 (D30)

# manylatents/evals/null.py
class PermutationPlan: # unit, exact, values (m, n; int32 codes or float64), n_permutations,
                       # min_p_bound, note
def plan_permutations(values, group_codes, n_permutations, rng) -> PermutationPlan  # n >= 1
def p_value(observed, null) -> float
def compute_min_attainable_p(observed, null, *, exact) -> float     # ties count when exact (D1)
def null_summary(null) -> {"null_mean", "null_sd", "null_quantile"}
def decide(*, primary, role, descriptive, status, p_value, min_attainable_p, ci_high,
           null_mean, chance, n_rows_unreachable, few_groups, few_resamples, alpha,
           margin) -> str

# manylatents/evals/result.py
MODULE_VERSION, ROW_SCHEMA, COMPARISON_SCHEMA, MANIFEST_SCHEMA, ROW_FIELDS, COMPARISON_FIELDS
def cell_id(representation, target, reader, measure) -> str
def pair_id(comparison, cell_id_a, cell_id_b) -> str
def build_manifest(*, arguments, representations, targets, subsample) -> dict
class BenchmarkResult: # rows, comparisons, manifest; write(folder, anonymize=False)
```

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

The loop (steps 1 to 10 and 12 to 15; step 11 is G4b2's):
1. Arguments (`ValueError`; D28). Integers go through `as_int`: `folds` at least 2; `n_boot` 0 or
   at least 10 (D9); `n_permutations` at least 0; `max_rows` `None` or at least 1. `seeds`: an
   iterable that is not a `str`, not empty, of distinct integers (each through `as_int`) in
   [0, 2**32 − 1], kept as a tuple of `int`. `alpha`: a real number that is not a `bool`, with
   `0 < alpha < 1`, kept as `float`. `margin`: a finite real number of at least 0, kept as
   `float`. Then `specs = resolve_readers(readers)` and `n = check_inputs(representations,
   targets)`. A `meta` key that is in `ROW_FIELDS`: `ValueError`. The rows and the manifest hold
   the converted Python values.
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
   reader of the target (D22). The loop takes the representations first, so every bootstrap and
   every permutation plan is held for the whole run. The docstring of `run_benchmark` states
   both terms: targets × n_boot × n_rows × 4 bytes for the bootstrap of unit `"rows"` (200 MB per
   target at the defaults), and targets × n_permutations × n_rows × 4 bytes for class codes, or
   × 8 bytes for a continuous target (20 MB or 40 MB per target at the defaults).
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
     `interval_note` gets `"unavailable: <reason>"`. Keep `stats` (or `None`) in a dict
     `stats_by_cell[cell_id]` outside the row. G4b2 uses it for the paired comparisons.
   - `interval_note` joins with `"; "`, in this order: `interval_note(design.n_groups)`,
     `resample_note(n_boot)`, `"interval_off"` when `n_boot == 0`, and the unavailable reason.
   - `chance = M.chance(design.y)`. `higher_is_better = target.role == "signal"`.
   - `primary = spec.builtin and is_primary(target.kind, spec.name, M.name)`.
   - `note` for an ok row joins with `"; "`: `single_class_train_folds=N` and
     `convergence_warning_folds=N` (sums over seeds) when N > 0; else `None`.
8. The null, for a primary row that is ok, when `plan` is set: for j in 0..m−1, with
   `y_j = plan.values[j]` (row order, like `design.y`), `null[j] = mean over s of M.fn(y_j,
   knn_predict(pred_s.neighbors, y_j, target.kind, design.n_classes))`. `knn_predict` returns its
   votes in row order, so they line up with `y_j`. This re-votes the fixed neighbours (D5). The
   folds are the same as for the observed value, and they do not read the labels (D24). Then
   `p_value(value, null)`, `null_summary(null)`, `null_unit = plan.unit`, `n_permutations =
   plan.n_permutations`, `exact = plan.exact`, `min_attainable_p =
   compute_min_attainable_p(value, null, exact=plan.exact)` (D1: an exact plan counts ties; do not
   use `plan.min_p_bound` here), `null_note = plan.note`. A `MeasurementUnavailable` gives null
   fields `None` and `null_note = "null unavailable: <reason>"`. `n_permutations == 0`:
   `null_note = "null_off"`. `plan_error`: `null_note = "null unavailable: <plan_error>"`. Primary
   rows get `alpha` and `margin`; other rows get `None` for every null field, `alpha` and `margin`.
9. `decision = decide(primary=..., role=target.role, descriptive=rep.saw(target.name) or
   target.source == "derived", status=..., p_value=..., min_attainable_p=..., ci_high=...,
   null_mean=..., chance=chance, n_rows_unreachable=design.n_rows_unreachable,
   few_groups=interval_note(design.n_groups) is not None, few_resamples=resample_note(n_boot) is
   not None, alpha=alpha, margin=margin)`. `chance` is the `M.chance(design.y)` of step 7, so a
   nuisance row measures `margin` from `min(null_mean, chance)` (D29). `few_groups` and
   `few_resamples` make a nuisance row `not_decidable` (D26, D30).
10. The other row fields: `cell_id(rep.name, target.name, spec.name, M.name)`; the design counts
    (`n_rows`, `n_rows_removed`, `n_groups`, `n_classes`, `min_class_count`,
    `groups_per_class_min`); `unreachable_classes = json.dumps(list(design.unreachable_classes))`;
    `n_rows_unreachable = design.n_rows_unreachable`; `fold_scheme`; `folds = design.n_folds`;
    `seeds = "|".join(map(str, seeds))`; `split_id = "|".join(design.split_ids)` or `None`;
    `dim`, `sparse`, `fit_scope`, `target_seen_by_pipeline = rep.saw(target.name)`;
    `reader_params = json.dumps(reader_params(spec, target.kind, sparse=rep.sparse,
    n_neighbors=k), sort_keys=True)`. For the built-in `knn`, k is the smallest
    `pred_s.neighbors.n_neighbors` over the seeds (with grouped folds k can differ between
    seeds). For the other readers, and for a block that is unavailable, k is `None`. Then
    `module_version = MODULE_VERSION`; then the `meta` items in sorted key order.
11. Comparisons: G4b2 builds them. Write a private function `_comparisons(rows, stats_by_cell, *,
    representations, targets, specs, n_boot) -> list[dict]` that returns `[]`, with a docstring
    that says that the comparisons come in the next step. Call it after all rows are made.
12. Targets for the manifest, one dict per target: `name, kind, role, source, groups (bool),
    status ("ok" | "unavailable"), note, n_rows, n_missing, removed_classes (list),
    n_rows_rare, n_groups, n_classes, fold_scheme, folds, split_ids ({str(seed): split_id}),
    unreachable_classes (list), n_rows_unreachable, null_unit, exact, n_permutations, null_note`
    (the plan fields are `None` without a plan). Arguments: `{"readers": [{"name", "builtin",
    "factory": None or factory_name(spec.factory)}], "folds", "seeds": list, "n_boot",
    "n_permutations", "alpha", "margin", "max_rows"}`.
13. `manifest = build_manifest(...)`. Set `benchmark_id` in every row and comparison. Return
    `BenchmarkResult(rows, comparisons, manifest)`.
14. Log one `logger.info` line per (representation, target) block. No prints.
15. Notes in rows, comparisons and the manifest never contain a target name or a class label
    (D23). The `ValueError`s of step 1 may name the inputs.

**Tests: `tests/evals/test_run.py`** (use the `synth` fixture; `n_boot=200`, `n_permutations=99`
unless stated; find rows by `(representation, target, reader, measure)`). Two tests have an
assertion that can fail for one seed without a bug. For those, the next-seed rule applies: if
the assertion fails, change the data seed to the next integer and run the test once more. Retry
at most once. If the second seed also fails, stop and report; do not try a third seed. The commit
body names the seed that each of these two tests uses.

| Test | Asserts |
|---|---|
| `test_planted_signal_is_above_null` | blobs n = 600, K = 3: the primary row (knn, balanced_accuracy) has `value > chance`, `ci_low > 1/3`, `p_value == 0.01`, `decision == "above_null"` |
| `test_noise_is_at_chance_and_not_above_null` | noise with the same y: `ci_low <= 1/3 <= ci_high` (about 5% of seeds fail by chance) and `decision == "not_above_null"` (p ≤ 0.05 is a 5% event). For either assertion, use the next-seed rule (one retry) |
| `test_group_identity_does_not_leak_into_the_held_out_score` | 12 groups × 30 rows, a target constant within groups (6 groups per class), X = a random centroid per group + small noise: with groups, the knn value is below 0.8 (each held-out group is all right or all wrong, so about 2% of seeds fail by chance; use the next-seed rule, one retry); the same target without groups gives above 0.95 |
| `test_fewer_than_three_groups_is_unavailable` | groups of 2 ids: every row of that target is `unavailable` with note `"fewer than 3 groups (2)"`, the primary row is `not_decidable`; a second target without groups is `ok` |
| `test_class_in_one_group_is_unreachable` | class `"c2"` only in group `g0`: the rows hold `"c2"` in `json.loads(unreachable_classes)`, `groups_per_class_min == 1`, and `n_rows_unreachable` is at least the row count of `"c2"` |
| `test_six_groups_exact_null_is_not_decidable` | `synth.grouped_classes(n_groups=6, rows_per_group=40)`, groups given: primary row `null_unit == "groups"`, `exact is True`, `n_permutations == 19`, `min_attainable_p == pytest.approx(0.1)` (the observed arrangement and its label swap tie, D1), `p_value >= 0.1`, `decision == "not_decidable"`, `interval_note` holds `"few_groups"` |
| `test_six_groups_in_three_classes_ties_raise_the_min_p` | `synth.grouped_classes(n_groups=6, n_classes=3)`, groups given: `exact is True`, `n_permutations == 89`, `min_attainable_p >= 6 / 90 - 1e-9` (the 3! relabelings tie), `decision == "not_decidable"` |
| `test_planted_batch_is_not_below_margin` | n = 2,000, a 2-level `nuisance` batch that shifts X: `higher_is_better is False`, `decision == "not_below_margin"` |
| `test_mixed_batch_is_below_margin` | n = 2,000, a batch independent of X: `decision == "below_margin"` |
| `test_batch_with_one_group_per_class_is_not_decidable` | 12 groups × 50 rows, a `nuisance` batch with 12 classes and one group per class, a strong batch shift in X (a random centroid per class, scale 6), groups given: the primary row has `n_rows_unreachable == 600`, no `"few_groups"` in `interval_note` (12 groups, so D26 does not decide it), and `decision == "not_decidable"`, not `below_margin` (D25) |
| `test_batch_mostly_constant_within_groups_is_not_below_margin` | 12 groups of 50 rows in blocks (`"g0"`..`"g11"`), a `nuisance` batch = group index % 2, except that group 11 is split half and half (25 rows of each batch), X = `rng.normal(size=(600, 8)) + 3.0 * batch[:, None]`, groups given: the primary row has `null_unit == "within_groups"`, `n_rows_unreachable == 0`, `value > 0.95`, `null_mean > 0.9` (the within-groups null keeps the link between each group and its batch) and `decision == "not_below_margin"` (D29: the reference is `chance` 0.5, not `null_mean`) |
| `test_sparse_input_is_never_densified` | a CSR 2,000 × 10,000 matrix at density 5e-4 with a 2-class target, `folds=3`, `n_boot=50`, `n_permutations=0`: under `tracemalloc`, the peak is below 50 MB (dense would be 160 MB); knn rows are `unavailable` with `"reduced representation"` in the note; linear rows are `ok`; `rep.array` is still sparse |
| `test_descriptive_when_seen_or_derived` | `target_seen_by_pipeline={"y"}` on one representation: its primary row is `descriptive` and the other's is not; a `source="derived"` target makes every primary row `descriptive`. (G4b2 tests the flags of the comparisons.) |
| `test_continuous_target_uses_spearman` | y = X[:, 0] + noise: the primary row is (knn, spearman), `chance == 0.0`, `above_null`; the r2 row is `reported` |
| `test_missing_values_reduce_rows_for_one_target_only` | target A with 50 `None`, target B complete: A rows `n_rows == 550`, `n_rows_removed == 50`; B rows `n_rows == 600` |
| `test_several_seeds_average_the_pooled_values` | blobs with `separation=1.5`, so that the seeds give different values; `seeds=(0, 1)`: `seeds == "0\|1"`, `split_id` has 2 parts; the knn balanced_accuracy values of the runs with `(0,)` and `(1,)` differ, and the value of the `(0, 1)` run equals their mean |
| `test_max_rows_subsamples_once` | blobs n = 1,200, `max_rows=600`: `n_rows == 600`, manifest `subsample["n_rows_used"] == 600`, `stratified_by` is the first categorical target |
| `test_null_off_and_interval_off` | `n_permutations=0`: primary `null_note == "null_off"`, `not_decidable`; `n_boot=0`: `ci_low is None`, `"interval_off"` in `interval_note`, `not_decidable` |
| `test_few_groups_or_few_resamples_make_a_nuisance_row_not_decidable` | (a) 9 groups × 50 rows, a `nuisance` batch = group index % 2 (constant within groups, independent of X; C(9, 4) = 126 arrangements, so the plan is random and `min_attainable_p` is 0.01): `"few_groups"` in `interval_note` and `decision == "not_decidable"`; (b) `n_boot=20`, 600 rows without groups, a `nuisance` batch independent of X: `"few_resamples"` in the `interval_note` of every row, and the primary row is `not_decidable` (D26, D30) |
| `test_custom_reader_is_reported` | `readers={"knn": None, "nearest_centroid": lambda kind, seed: NearestCentroid()}`: its rows have `primary is False`, `decision == "reported"`, `reader_params` holds `factory` |
| `test_row_fields_and_order` | the first keys of each row are `ROW_FIELDS` in order; the `meta` keys follow in sorted order; every row's `benchmark_id` equals `manifest["benchmark_id"]` and has 12 hex digits |
| `test_invalid_arguments_are_refused` (parametrized) | `folds=1`, `folds=True`, `seeds=()`, `seeds=(0, 0)`, `n_boot=5`, `n_permutations=-1`, `alpha=0`, `margin=-1`, `max_rows=0`, a meta key `"value"`: `ValueError` |
| `test_numpy_integers_are_accepted` | `folds=np.int64(3)`, `seeds=np.array([0, 1])`, `n_boot=np.int64(20)`, `n_permutations=np.int64(9)`, `max_rows=np.int64(600)`: the run works; `type(row["folds"]) is int`; `json.dumps(result.manifest)` works (D28) |

**Mutations.** Each touches `run.py` only.

| Mutation | Edit | Tests that must fail |
|---|---|---|
| `null_reads_the_observed_labels` | step 8 re-votes `design.y` for every j, not `y_j` | `test_planted_signal_is_above_null`, `test_six_groups_exact_null_is_not_decidable`, `test_continuous_target_uses_spearman` |
| `nuisance_reference_dropped` | step 9 passes `chance=None` to `decide` | `test_batch_mostly_constant_within_groups_is_not_below_margin` |
| `the_target_leaks` | step 6 fits each reader on `X` with the target codes added as one more column (`np.column_stack([X, design.y])`; a sparse X is densified first) | `test_noise_is_at_chance_and_not_above_null`, `test_mixed_batch_is_below_margin`, `test_sparse_input_is_never_densified` |
| `design_and_folds` | step 3 calls `prepare_target(dataclasses.replace(target, groups=None), ...)`; step 6 uses the fold vector of the first seed for every seed | `test_group_identity_does_not_leak_into_the_held_out_score`, `test_fewer_than_three_groups_is_unavailable`, `test_class_in_one_group_is_unreachable`, `test_six_groups_in_three_classes_ties_raise_the_min_p`, `test_batch_with_one_group_per_class_is_not_decidable`, `test_batch_mostly_constant_within_groups_is_not_below_margin`, `test_several_seeds_average_the_pooled_values`, `test_few_groups_or_few_resamples_make_a_nuisance_row_not_decidable` |
| `rows_and_flags` | rows leave out the `meta` keys; `unreachable_classes` is `str(list(...))`, not JSON; `seeds` is joined by `","`; `n_rows` is the input row count n; `benchmark_id` stays `None` in the rows; `higher_is_better` is always `True`; `primary` checks the measure only (`M.name in ("balanced_accuracy", "spearman")`); `descriptive` leaves out `source` | `test_class_in_one_group_is_unreachable`, `test_planted_batch_is_not_below_margin`, `test_descriptive_when_seen_or_derived`, `test_missing_values_reduce_rows_for_one_target_only`, `test_several_seeds_average_the_pooled_values`, `test_custom_reader_is_reported`, `test_row_fields_and_order` |
| `arguments_and_bounds` | step 1 takes an integer only when `type(x) is int`, and does not check `alpha`, `margin` or `max_rows`; `n_permutations == 0` and `n_boot == 0` leave `null_note` and `interval_note` at `None`; `resample_note` is not joined, and `few_groups` and `few_resamples` are passed to `decide` as `False`; the subsample uses no strata; step 8 uses `plan.min_p_bound` as `min_attainable_p` | `test_six_groups_exact_null_is_not_decidable`, `test_six_groups_in_three_classes_ties_raise_the_min_p`, `test_max_rows_subsamples_once`, `test_null_off_and_interval_off`, `test_few_groups_or_few_resamples_make_a_nuisance_row_not_decidable`, `test_invalid_arguments_are_refused`, `test_numpy_integers_are_accepted` |

**Run.**
- `uv run --frozen pytest tests/evals/test_run.py -q`: all pass.
- The mutation check.
- `uv run --frozen pytest tests/evals -q`: all pass, including G1a to G4a.
- `uv run --frozen pytest tests/test_bootstrap_ci.py tests/test_metric_unavailable.py -q`: all
  pass.

**Commit.** Stage only the two files. Read `git diff --cached` and search it for the forbidden
words. Subject: `feat(evals): run_benchmark rows, the null and the decisions`. The body says what
ran (the commands and the pass counts), names the seed that each next-seed test uses, and lists
each mutation with the tests that failed. It ends with the two trailer lines of the task brief,
after a blank line.

### G4b2. `run.py`: the comparisons; `__init__.py`

**Context.** `manylatents` is a public Python library. `manylatents.evals` v0.1 benchmarks
representations of the same rows against targets with one call, `run_benchmark`. G4b1 built
`manylatents/evals/run.py`: `run_benchmark` makes the rows, the null, the decisions and the
manifest, and it returns `comparisons=[]`. It keeps the resample array of each row in
`stats_by_cell[cell_id]` (`None` when the row has no interval), and it calls the private
`_comparisons(rows, stats_by_cell, *, representations, targets, specs, n_boot)`, which returns
`[]`. You fill in `_comparisons`, write the package exports, and test the comparisons, the
identity of two runs and the written files. Read `manylatents/evals/run.py`,
`manylatents/evals/result.py` and `tests/evals/test_run.py` first. The tests use the `synth`
fixture of `tests/evals/conftest.py` (`synth.blobs`, `synth.noise`, `synth.groups`, as in
G4b1).

**Environment and rules.**
- The worktree root (given in the task brief), branch `feat/evals-v0.1` (already checked out).
  The env `.venv` is ready. Run Python with `uv run --frozen ...`. Never pip, never
  `uv pip install`, never `uv add`. Do not change `pyproject.toml`, `uv.lock` or any pin.
- Package code imports only the standard library, numpy, scipy, pandas, scikit-learn,
  `manylatents` (for `manylatents.__version__`) and `manylatents.utils.exceptions`. Never torch,
  lightning, hydra, `manylatents.metrics`, `manylatents.api`, `manylatents.evaluate`.
- `from __future__ import annotations`; module docstrings; Google-style docstrings; lines of at
  most 100 characters.
- Tests: plain pytest functions, at most 3,000 rows, no network, each test under 5 s. Never run a
  benchmark above 10,000 rows on this laptop. Write files only under pytest's `tmp_path`.
- Mutation check: for each mutation below, copy the module to a scratch file outside the repo,
  apply the mutation, run only its named tests with `-k` (over `tests/evals/test_run_outputs.py`),
  see each of them fail, copy the module back, and see all tests pass. If a named test does not
  fail, make the test stronger, or stop and report. The commit body lists each mutation and the
  tests that failed.
- No other group runs at the same time in this worktree.
- Local work only. Never push, merge or open a pull request. Never `git add -f`. Never commit data
  files. The repo is public: name no downstream project, app or person in any file. Before the
  commit, search `git diff --cached` for the forbidden words given in the task brief.
- If something is unclear or keeps growing, stop and report it. Do not guess.

**Files.** Modify `manylatents/evals/run.py`: the body of `_comparisons`, and any private helper
that it needs. Replace the docstring-only `manylatents/evals/__init__.py`. Create
`tests/evals/test_run_outputs.py`. Touch nothing else. If an upstream module or G4b1's code has
a bug, stop and report it; do not fix it here.

**The upstream API you use (already built).**

```python
# manylatents/evals/result.py
MODULE_VERSION, ROW_FIELDS, COMPARISON_FIELDS
def pair_id(comparison, cell_id_a, cell_id_b) -> str
# manylatents/evals/resample.py
def paired_interval(stats_a, stats_b) -> (low, high, se)
def interval_note(n_groups) -> "few_groups" | None
def resample_note(n_boot) -> "few_resamples" | None
# manylatents/evals/run.py (G4b1)
#   rows: list of dicts with the keys of ROW_FIELDS, then the meta keys
#   stats_by_cell: {cell_id: np.ndarray of n_boot resample values, or None}
```

**`_comparisons`** (design §4.5, D18, D27). It returns a list of dicts. Each dict has the keys of
`COMPARISON_FIELDS`, in that order, and `benchmark_id = None` (step 13 of G4b1 sets it).
- `post_minus_pre`: for each target, reader spec and measure (in input order), for each `post`
  representation a and each `pre` representation b (in input order), the rows a and b. None when
  there is no `pre` or no `post` representation (D18).
- `reader_minus_baseline`: only if `"baseline"` is a reader. For each representation, target,
  reader other than `baseline`, and measure (in input order): that row (a) and the `baseline`
  row of the same representation, target and measure (b).
- `pair_id = pair_id(comparison, cell_id_a, cell_id_b)`. `target`, `target_kind`,
  `target_role`, `target_source`, `measure`, `higher_is_better` and `split_id` come from row a.
  `primary` is the `primary` flag of row a. `representation_a`, `stage_a`, `reader_a` come from
  row a, and the `_b` fields from row b.
- `descriptive_a` = `row_a["target_seen_by_pipeline"] or row_a["target_source"] == "derived"`;
  the same for `descriptive_b` with row b (D27).
- `status` is `ok` only when both rows are `ok`. Then `difference = value_a − value_b`. Else
  `difference`, `ci_low`, `ci_high` and `se` are `None`, and `note` joins with `"; "`
  `"a unavailable: <note of a>"` and/or `"b unavailable: <note of b>"`. An ok comparison has
  `note = None`.
- Interval of an ok comparison: with both resample arrays, `ci_low, ci_high, se =
  paired_interval(stats_a, stats_b)`. Both rows are of one target, so they share one bootstrap
  and the difference is paired.
- `interval_note` joins with `"; "`, in this order: `interval_note(row_a["n_groups"])`,
  `resample_note(n_boot)`, `"interval_off"` when `n_boot == 0`, and, when `n_boot > 0` and an ok
  comparison lacks a resample array, `"unavailable: no resamples for a"` and/or
  `"unavailable: no resamples for b"`. It is `None` when there is nothing to say.
- `n_boot` is the argument. `module_version = MODULE_VERSION`.
- Notes never contain a target name or a class label (D23).

**`__init__.py`.**

```python
"""Benchmark representations of the same rows against targets (v0.1). It imports no torch."""
from manylatents.evals.inputs import Representation, Target
from manylatents.evals.result import (
    COMPARISON_FIELDS, COMPARISON_SCHEMA, MANIFEST_SCHEMA, MODULE_VERSION, ROW_FIELDS, ROW_SCHEMA,
    BenchmarkResult,
)
from manylatents.evals.run import run_benchmark

__all__ = ["Representation", "Target", "run_benchmark", "BenchmarkResult", "ROW_SCHEMA",
           "COMPARISON_SCHEMA", "MANIFEST_SCHEMA", "ROW_FIELDS", "COMPARISON_FIELDS",
           "MODULE_VERSION"]
```

Do not define `__version__` (D15): by convention it is the version of the installed
distribution, `manylatents.__version__`.

**Tests: `tests/evals/test_run_outputs.py`.** Import `run_benchmark`, `Representation`, `Target`,
`ROW_FIELDS` and `COMPARISON_FIELDS` from `manylatents.evals` (this exercises the exports), and
`pair_id` from `manylatents.evals.result`. Use `n_boot=200` and `n_permutations=99` unless
stated.

| Test | Asserts |
|---|---|
| `test_post_minus_pre_detects_a_dropped_signal` | pre = blobs, post = noise: the knn balanced_accuracy `post_minus_pre` comparison has `difference < 0` and `ci_high < 0` |
| `test_reader_minus_baseline` | blobs: knn minus baseline has `ci_low > 0`; `pair_id == pair_id(comparison, cell_id_a, cell_id_b)`; both cell ids are in the rows; the keys of each comparison are `COMPARISON_FIELDS` in order |
| `test_comparison_status_follows_its_rows` | pre = blobs n = 300 (dense), post = `sp.random(300, 1001, density=0.01, format="csr", random_state=0)`, one categorical target, `n_boot=0`, `n_permutations=0`: the knn `post_minus_pre` comparison has `status == "unavailable"`, `difference is None`, and a `note` that starts with `"a unavailable: "`; the linear `post_minus_pre` comparison is `ok`, with `difference == value_a − value_b`, `ci_low is None` and `"interval_off"` in `interval_note` |
| `test_comparisons_flag_descriptive_rows` | pre = blobs, post = noise, a target `"y"` with `target_seen_by_pipeline={"y"}` on post: its `post_minus_pre` comparisons have `descriptive_a` true and `descriptive_b` false; the `reader_minus_baseline` comparisons of post have both true and those of pre both false; a second target with `source="derived"` has both flags true in every comparison (D27) |
| `test_same_inputs_give_identical_results` | n = 300, a `pre` and a `post` representation, a categorical signal target, and a `nuisance` target with 12 groups (`synth.groups(300, 12)`, batch = group index % 2, so C(12, 6) = 924 arrangements and the plan is random), `n_boot=50`, `n_permutations=19`: two runs give equal rows after removing `seconds`, equal comparisons and equal manifests |
| `test_write_round_trip` | `X, y = synth.blobs(n=300)`; relabel `y` from `"c0"`..`"c2"` to `"klass_qx7_0"`..`"klass_qx7_2"` (these letters are not hex digits; `"c0"` occurs by chance inside the hex ids of the files); set rows 0 and 1 to `"klass_qx7_rare"` (2 rows, fewer than `folds`, so the class is removed and written to the manifest `removed_classes`). One representation `"pre_data"`, a target named `"celltype_qx7"`, `n_boot=50`, `n_permutations=19`. Write to `tmp_path / "plain"`: `results.csv` has one line per row plus the header; read with `pd.read_csv(path, dtype=str)`, its `benchmark_id` column equals the manifest's; manifest `split_ids == {"0": <the row split_id>}` and `removed_classes == ["klass_qx7_rare"]`; the text of the three files holds `"celltype_qx7"` and `"klass_qx7_rare"`. Write with `anonymize=True` to `tmp_path / "anon"`: the substring `"qx7"` is in no file, so no target name and no class label |
| `test_target_values_never_enter_the_files` | a continuous target with values `987654.321 + 1e-4 * i` (i is the row index), n = 300, X = `synth.noise(n=300)`, `n_boot=50`, `n_permutations=19`, written plain and with `anonymize=True`: the substring `"987654.3"` is in no file. Every value starts with these digits, and the dot cannot occur in a hex id, so there is no chance match |

**Mutations.** Each touches `run.py` only.

| Mutation | Edit | Tests that must fail |
|---|---|---|
| `comparisons_and_flags` | `post_minus_pre` is pre minus post; `reader_minus_baseline` takes the baseline row as a; `descriptive_a` and `descriptive_b` are always false; `status` is `ok` when either row is ok; `interval_note` stays `None` | `test_post_minus_pre_detects_a_dropped_signal`, `test_reader_minus_baseline`, `test_comparison_status_follows_its_rows`, `test_comparisons_flag_descriptive_rows` |
| `streams_unseeded` | step 3 draws the bootstrap and the permutations from `np.random.default_rng()` instead of `rng_for(...)` | `test_same_inputs_give_identical_results` |
| `manifest_targets_and_values` | step 12 keys `split_ids` by the int seed; `removed_classes` is always `[]`; the manifest targets also record `value_range: [min, max]` of a continuous target | `test_write_round_trip`, `test_target_values_never_enter_the_files` |

**Run.**
- `uv run --frozen pytest tests/evals/test_run_outputs.py tests/evals/test_run.py -q`: all pass.
- The mutation check.
- `uv run --frozen pytest tests/evals -q`: all pass, including G1a to G4b1.
- `uv run --frozen pytest tests/test_bootstrap_ci.py tests/test_metric_unavailable.py -q`: all
  pass.

**Commit.** Stage only the three files. Read `git diff --cached` and search it for the forbidden
words. Subject: `feat(evals): paired comparisons and the package exports`. The body says what ran
(the commands and the pass counts) and lists each mutation with the tests that failed. It ends
with the two trailer lines of the task brief, after a blank line.

### G5. `docs/evals.md`, the nav entry, the CHANGELOG line, the torch-free import check

**Context.** `manylatents` is a public Python library. `manylatents.evals` v0.1 is built (G1a to
G4b2): `run_benchmark(representations, targets, ...)` returns a `BenchmarkResult` with long rows,
paired comparisons and a manifest. You write the user guide, add it to the docs nav, add one
CHANGELOG line, and add the test that `import manylatents.evals` loads no torch. Read
`manylatents/evals/*.py`, `docs/plans/2026-11-26-evals-module-design.md`, and section 1 of
`docs/plans/2026-11-26-evals-module-plan.md` first. Section 1 lists where the code differs from the
design (D1, D24, D25, D26, D29, D30 and others). The guide must match the code.

**Environment and rules.**
- The worktree root (given in the task brief), branch `feat/evals-v0.1` (already checked out).
  The env `.venv` is ready. Run Python with `uv run --frozen ...`. Never pip, never
  `uv pip install`, never `uv add`, no installs (do not install mkdocs). Do not change
  `pyproject.toml`, `uv.lock` or any pin.
- Tests: plain pytest functions, no network, at most 3,000 rows, each test under 5 s.
- Mutation check: for each mutation below, copy the file to a scratch file outside the repo,
  apply the mutation, run only its named tests with `-k`, see each of them fail, copy the file
  back, and see all tests pass. If a named test does not fail, make the test stronger, or stop and
  report. The commit body lists each mutation and the tests that failed.
- No other group runs at the same time in this worktree.
- Local work only. Never push, merge or open a pull request. Never `git add -f`. Never commit data
  files. The repo is public: name no downstream project, app or person in any file. Before each
  commit, search `git diff --cached` for the forbidden words given in the task brief.
- If something is unclear or keeps growing, stop and report it. Do not guess.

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
   empty string) leave that target only; equal row counts; categorical labels compared as strings;
   integer arguments accept numpy integers.
5. Folds: one fold assignment per (target, seed), reused by every representation, reader and
   permutation. No fold assignment reads the labels: label-free grouped folds (leave one group out
   below `folds` groups, unavailable below 3 groups), and plain shuffled k-fold without groups, for
   a categorical target too. Say why: the null re-votes on the same folds with permuted labels,
   and folds stratified on the observed labels would bias it. Rare classes removed; `split_id`;
   unreachable rows and classes (`n_rows_unreachable`, `unreachable_classes`).
6. Readers: the table of design §4.3; scaling inside each fold; the k cap; the sparse guard; custom
   readers as `{name: factory}` with `factory(kind, seed)`.
7. Measures: the table of design §4.4 (chance and primary); pooled out-of-fold, then the mean over
   seeds; why knn, balanced accuracy and spearman are primary.
8. Intervals and comparisons: one bootstrap per target, groups resampled whole, percentile
   interval, `se`, `few_groups` (fewer than 10 groups), `few_resamples` (`n_boot` below 200),
   `post_minus_pre` (and how to read it), `reader_minus_baseline`, `pair_id`, `cell_id`, and
   `descriptive_a` / `descriptive_b` (a difference against a descriptive row is not a fair
   difference). Say that every resample must succeed. Example: a continuous target that is
   constant within each group, with 5 groups or fewer, usually has no interval. A group resample
   that draws one group every time has a constant truth, so `interval_note` holds "spearman is
   undefined when the truth or the prediction is constant", and the primary row is
   `not_decidable`. The exact null can still be computed (24 arrangements at 4 groups).
9. The null and the decision: the permutation units; exact enumeration; p = (b + 1)/(m + 1);
   `min_attainable_p` (1/(m + 1) for a random plan; for an exact plan, the share of arrangements
   that tie the best one, because balanced accuracy does not change when class labels are
   swapped); the decision table in the order of the code (a missing part, `min_attainable_p >
   alpha`, and a nuisance row with unreachable rows, `few_groups` or `few_resamples` give
   `not_decidable`); the nuisance bound is the one-sided 97.5% upper bound and uses `alpha` only
   through the `min_attainable_p` gate; the nuisance reference is `min(null_mean, chance)` (D29);
   `alpha` and `margin` defaults and meaning; `descriptive`; `reported`. Say what a
   `within_groups` null tests: only the association inside each group. It keeps the link between
   each group and its target, so `null_mean` can rise toward the value. For a nuisance row, D29
   handles this. For a signal target that is mostly constant within groups, the null can give
   `not_above_null` even when the signal is strong. That direction is conservative.
10. The result: the row field groups, the comparison fields, the manifest, `write` and
    `anonymize`.
11. Cost and memory: the fits; the null re-votes fixed knn neighbours; `max_rows`; the memory
    held for the whole run: the bootstrap indices, targets × n_boot × n_rows × 4 bytes (200 MB per
    target at the defaults), and the permutation plans, targets × n_permutations × n_rows × 4
    bytes for a categorical target or × 8 bytes for a continuous one (20 MB or 40 MB per target
    at the defaults; 2 GB or 4 GB with `n_permutations=9999`); lower `n_boot`, `n_permutations`
    or `max_rows` on a laptop, and keep `n_boot` at 200 or more for a nuisance decision; sparse
    input stays sparse.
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
| `test_a_run_does_not_load_torch` | the same subprocess also runs `run_benchmark` on 120 rows (`n_boot=20`, `n_permutations=9`): return code 0 and none loaded |
| `test_public_names` | `manylatents.evals.__all__` is the list of G4b2; `MODULE_VERSION == "0.1.0"`; `hasattr(manylatents.evals, "__version__")` is false (D15); `ROW_SCHEMA == "manylatents.evals/row@1"` |
| `test_docs_page_is_in_the_nav` (mark `pytest.mark.source_checkout`) | `yaml.safe_load(mkdocs.yml)["nav"]` holds `{"Benchmarks": "evals.md"}`; `docs/evals.md` exists and holds `run_benchmark` |

**Mutations.**

| Mutation | Edit | Tests that must fail |
|---|---|---|
| `torch_on_import` | `manylatents/evals/__init__.py` adds `import torch` | `test_import_does_not_load_torch`, `test_a_run_does_not_load_torch` |
| `torch_in_a_run` | `run_benchmark` runs `import torch` at its start | `test_a_run_does_not_load_torch` |
| `public_names` | `__all__` leaves out `"MODULE_VERSION"`, and `__init__.py` adds `__version__ = MODULE_VERSION` | `test_public_names` |
| `nav_entry` | the `Benchmarks: evals.md` line is removed from `mkdocs.yml` | `test_docs_page_is_in_the_nav` |

**Run.**
- `uv run --frozen pytest tests/evals/test_import.py -q`: all pass.
- The mutation check.
- `uv run --frozen pytest tests/evals -q`: all pass.
- `uv run --frozen pytest tests/test_docs_coverage.py tests/test_docs_macros.py -q`: all pass.
- `uv run --frozen python -c "import mkdocs"`. Only if that succeeds, run
  `uv run --frozen mkdocs build --strict --site-dir <a scratch folder outside the repo>`. If
  mkdocs is absent, do not install it; say in the commit body that the strict build did not run
  locally and that the CI docs job runs it.
- Check the whole branch diff, `git diff c594bc4...HEAD`, for the forbidden words of the task
  brief. Do not use `git diff main...HEAD`: the local `main` is older than the base.

**Commit.** One or two commits: `docs(evals): user guide, nav entry and changelog line` and
`test(evals): import of manylatents.evals loads no torch`. Before each, read `git diff --cached` and
search it for the forbidden words. Each body says what ran (commands and pass counts) and lists
each mutation with the tests that failed. Each ends with the two trailer lines of the task brief,
after a blank line.

## 4. Test files

| File | Group | Covers |
|---|---|---|
| `tests/evals/__init__.py`, `tests/evals/conftest.py` | G1a | the test package, the `synth` fixture |
| `tests/evals/test_inputs.py` | G1a | dataclass checks, missing values, `check_inputs`, `subsample_rows`, `as_int`, hash helpers |
| `tests/evals/test_folds.py` | G1b | grouped folds without leaks, label-free folds with and without groups, fewer than 3 groups, rare classes, `split_id`, unreachable rows and classes |
| `tests/evals/test_measures.py` | G2 | the four measures against sklearn and scipy, chance levels, the primary table |
| `tests/evals/test_readers.py` | G2 | reader resolution, knn equal to sklearn (also with permuted labels), guards, sparse, single-class folds |
| `tests/evals/test_resample.py` | G3 | row and group bootstraps, intervals, paired differences, few groups, few resamples |
| `tests/evals/test_null.py` | G3 | permutation units, arrangement counts, exact enumeration, p, the smallest p with ties, the decision table (with the lower reference of D29) |
| `tests/evals/test_result.py` | G4a | constants, ids, fingerprint, manifest, files, anonymize, on hand-built rows |
| `tests/evals/test_run.py` | G4b1 | end to end: the row tests of design §5, the review cases, the argument checks |
| `tests/evals/test_run_outputs.py` | G4b2 | end to end: the comparisons, the identity of two runs, one write round trip, no target values in the files |
| `tests/evals/test_import.py` | G5 | no torch on import or on a run, public names, the nav entry |

Design §5 maps to these tests:

| Design §5 test | Test |
|---|---|
| planted class signal above null; noise contains 1/K, not above null | `test_run.py::test_planted_signal_is_above_null`, `::test_noise_is_at_chance_and_not_above_null` |
| no group in train and test; fewer than 3 groups; a class in one group | `test_folds.py::test_no_group_is_in_train_and_test`, `test_run.py::test_group_identity_does_not_leak_into_the_held_out_score`, `::test_fewer_than_three_groups_is_unavailable`, `::test_class_in_one_group_is_unreachable` |
| six groups, 20 arrangements, min p 0.05 (0.1 after D1), `not_decidable` | `test_null.py::test_exact_plan_lists_every_other_arrangement_once`, `::test_min_attainable_p_counts_ties_in_an_exact_plan`, `test_run.py::test_six_groups_exact_null_is_not_decidable`, `::test_six_groups_in_three_classes_ties_raise_the_min_p` |
| nuisance planted and mixed | `test_run.py::test_planted_batch_is_not_below_margin`, `::test_mixed_batch_is_below_margin`, `::test_batch_with_one_group_per_class_is_not_decidable` (D25), `::test_batch_mostly_constant_within_groups_is_not_below_margin` (D29), `::test_few_groups_or_few_resamples_make_a_nuisance_row_not_decidable` (D26, D30) |
| `post_minus_pre` below 0 | `test_run_outputs.py::test_post_minus_pre_detects_a_dropped_signal` |
| identical rows; sparse never densified | `test_run_outputs.py::test_same_inputs_give_identical_results`, `test_run.py::test_sparse_input_is_never_densified`, `test_readers.py::test_sparse_input_is_not_densified` |
| no torch on import | `test_import.py::test_import_does_not_load_torch` |
| `descriptive` | `test_run.py::test_descriptive_when_seen_or_derived`, `test_run_outputs.py::test_comparisons_flag_descriptive_rows` |
| `anonymize` | `test_result.py::test_anonymize_leaves_no_target_name_class_label_or_meta`, `test_run_outputs.py::test_write_round_trip` |
| each test fails once on purpose | the named mutations of every group |

## 5. Commands

| Where | Command |
|---|---|
| laptop, in the worktree | `uv run --frozen pytest <the group's test files> -q` |
| laptop, in the worktree | `uv run --frozen pytest tests/evals -q` |
| laptop, in the worktree | `uv run --frozen pytest tests/test_docs_coverage.py tests/test_docs_macros.py -q` (G5) |
| laptop, in the worktree | `git diff c594bc4...HEAD` (G5, the check of the whole branch) |

## 6. Review round 1

Every finding of review round 1 was applied. None was rejected.

| Finding | Where it is applied |
|---|---|
| Folds stratified on the observed labels bias the null | D24; G1b step 6; `test_folds_without_groups_do_not_read_labels` |
| 1/count is not the exact smallest p when arrangements tie | D1 (rewritten), D6; G3 `compute_min_attainable_p` and `min_p_bound`; G4b step 8; `test_six_groups_in_three_classes_ties_raise_the_min_p` |
| A nuisance target passes when its classes cannot be predicted | D25; G1b `unreachable_rows` and `n_rows_unreachable`; G3 `decide` step 5; `test_batch_with_one_group_per_class_is_not_decidable` |
| The G1 and G4 briefs are too big for ten minutes | G1 split into G1a and G1b, G4 into G4a and G4b; 4 to 6 named mutations per brief |
| G2 and G3 cannot run at the same time | §0: the groups run one after another |
| `git diff main...HEAD` compares with a stale branch | §0 and G5: `git diff c594bc4...HEAD`; `git diff --cached` before each commit |
| The nuisance bound does not use alpha | D16, G3 step 7, G5 §9. Applied with one correction: `alpha` does change a nuisance decision through the `min_attainable_p` gate (step 4), so the plan says "only through the gate" |
| A nuisance row with few groups | D26 (left open for a decision before merge); G5 §9 |
| A comparison has no flag for a descriptive row | D27; §2.7; G4a fields; G4b step 11 |
| `knn_predict` row order | G2 rules for `knn_predict`; G4b step 8 |
| Briefs do not point to the forbidden words | every brief, and §0 |
| Absolute paths name a local account | every brief: "the worktree root (given in the task brief)" |
| matmul RuntimeWarnings | G2 "Expected warnings" |
| Bootstrap memory | G3 `draw_bootstrap` (int32 draws); G4b step 3; G5 §11 |
| Two tests can fail for one seed | G4b: the next-seed rule for both assertions |
| D23 conflicts with G1 | D23 narrowed |
| numpy integers are refused | D28; G1a `as_int`; G4b step 1; `test_numpy_integers_are_accepted` |

Round 1 named G4b; round 2 split it into G4b1 and G4b2 (section 7). The rows above keep the
round 1 names.

## 7. Review round 2

Every important finding was applied. Every nit was applied, two of them with a narrower scope
(see "Review findings not taken").

| Finding | Where it is applied |
|---|---|
| A `within_groups` null raises `null_mean`, so a batch that kNN predicts perfectly can get `below_margin` | D29 (new; confirm before merge); D16 rewritten; §2.6 `alpha`, `margin`; G3 `decide` takes `chance`, step 8 uses `min(null_mean, chance)`; `test_decide_nuisance_uses_the_lower_reference` (with a third case, (0.46, 0.5, 0.53), that tells `min` from "chance only", and a fourth for `chance=None`), in the `decide_table` mutation; G4b1 step 9 passes `M.chance(design.y)`; `test_batch_mostly_constant_within_groups_is_not_below_margin`; mutation `nuisance_reference_dropped`; G5 §9 (what a within-groups null tests, and the conservative effect on a signal row) |
| `test_knn_sparse_equals_dense` fails on correct code at low density | G2: the data is `sp.random(200, 50, density=0.3, format="csr", random_state=0)`, with a check that no row is all zero. I re-ran the check with that exact data: 0 of 20 label seeds differ |
| `test_write_round_trip` fails by chance, because `"c0"`.. occur inside hex ids, and its label check tested nothing | G4b2 `test_write_round_trip`: labels `"klass_qx7_0"`..; a removed class `"klass_qx7_rare"` of 2 rows; the plain write must hold the name and the removed label; the anonymized write must hold no `"qx7"`. Applied with one correction: a plain write holds only the removed label, because the kept labels are written nowhere |
| G4b is too big for ten minutes | G4b split into G4b1 (steps 1 to 10 and 12 to 15, 23 tests, 6 mutations) and G4b2 (step 11 and `__init__.py`, 7 tests, 3 mutations); `_comparisons` is the seam; §0 and §4 tables; the round 1 mutation `design_and_streams` is split into `design_and_folds` (G4b1) and `streams_unseeded` (G4b2) |
| `n_boot` has no floor for a decision | D30 (new; confirm before merge); D9; G3 `FEW_RESAMPLES`, `resample_note`, `decide` step 6; G4b1 steps 7 and 9; `test_few_groups_or_few_resamples_make_a_nuisance_row_not_decidable`; G5 §8, §11 |
| D26 is permissive | D26 rewritten: a nuisance row with `few_groups` is `not_decidable` (confirm before merge); G3 `decide` step 6 and its test; G4b1 test; `test_batch_with_one_group_per_class_is_not_decidable` now uses 12 groups, so D26 does not hide D25; G5 §9 |
| The next-seed rule has no limit | G4b1: one retry at most; stop and report if the second seed fails; the commit body names the seed |
| A continuous grouped target with 5 groups or fewer has no interval, and the reason is hidden | G3 `resampled` keeps its reason texts and explains the case; G5 §8 quotes the spearman reason |
| G2 and G3 exceed the cap of section 0 | §0 cap text: about 30 unit tests or about 25 end-to-end tests; G2 merges the two knn tests into `test_knn_matches_sklearn` (25 tests); G3 merges the paired-interval test into `test_percentile_and_paired_intervals` (28 tests) |
| `__version__` would be read as the package version | D15; §2 and §2.5; G4b2 `__init__.py` exports `MODULE_VERSION` only; G5 `test_public_names` and the `public_names` mutation |
| The plan uses sklearn kNN against ARCHITECTURE.md and does not say why | D31 (new); G2 `readers.py` module docstring sentence |
| The permutation plan memory is not documented | G3 `PermutationPlan.values` is int32 for class codes, with the memory in its docstring; `test_random_plan_when_arrangements_exceed_the_cap` and the mutation `plan_ignores_groups_and_rng`; G4b1 step 3 (docstring of `run_benchmark`); G5 §11 |
| `repr(factory)` makes the `benchmark_id` change between runs; the knn `n_neighbors` seed is unstated | G2 `factory_name` (never `repr`), `test_reader_params_are_json` with a `functools.partial`, mutation `reader_registry`; G4b1 step 10 (the smallest knn `n_neighbors` over the seeds) and step 12 |
| `"98765"` can match a hex id; the meta order of step 10 is unstated | G4b2 `test_target_values_never_enter_the_files` searches `"987654.3"`, with values `987654.321 + 1e-4 * i` so that every value starts with it; G4b1 step 10: "the meta items in sorted key order" |
| Found during this revision | `test_decide_nuisance_margin` uses values that are exact in binary, because 0.55 − 0.5 rounds above 0.05 and hides a `<=`; `null_reads_the_observed_labels` no longer names `test_planted_batch_is_not_below_margin`, because D29 hides that mutation there, and `rows_and_flags` now breaks that test through `higher_is_better`; `test_several_seeds_average_the_pooled_values` uses `separation=1.5`, so that the two seeds give different values and the first-seed fold mutation is caught; the G4b1 few-groups case uses 9 groups (126 arrangements, a random plan), so that the `min_attainable_p` gate does not decide it first; G4b2 reads `results.csv` with `dtype=str`, because a 12-digit hex id can parse as a number |

### Review findings not taken

- n_boot floor (nit): applied to `nuisance` rows only, not to every primary row, because a `signal` decision uses the p-value and not the interval.
- Permutation plan memory (nit): int32 storage is applied to class codes only; a continuous target keeps float64 vectors, because its values are not codes, and lazy generation would change the plan API that G3 tests.
