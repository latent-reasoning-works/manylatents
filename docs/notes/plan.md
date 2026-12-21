# .plan

The daily log of builds, pull requests and upkeep, newest day first, in the style of the old `.plan` files.
Each session or pull request adds its lines under today's date, as the work happens.

`*` done that day. `+` done on a later day (an item from an earlier entry). `-` dropped, or decided against.
A line with none of these is still open.

```
2026-12-21
* new set measures: pearson, auroc, average_precision, adjusted_rand_index,
  normalized_mutual_information, top_k_concordance; extended_measures registry.
* measures within groups: per_group and measure.within, with shared bootstrap draws.
* group_holdout_split and group_leakage; holdout_split can require disjoint groups.
* scaled_scores: named baseline and ceiling, paired intervals, set and item measures.
* tests/benchmarking: 525 passed.
* review: a primary measure within strata keeps each truth in its stratum for the null
  (within_strata, groups_within_strata); top_k_concordance averages tied predictions;
  get_measure resolves default factory names. tests/benchmarking: 594 passed.

2026-11-27
* manylatents.evals is manylatents.benchmarking: tasks, splits, producers, scores, stats, suite, sources.
  rows identical to the frozen golden rows (29 checks). 404 benchmarking tests. full suite 2285 pass,
  the other failures are missing pyarrow and transformers. 2.05 s before and after on the timing script.
* prediction measures live in manylatents.metrics.prediction; benchmarking imports them.
* run_benchmark keeps its score table, so multirun jobs merge. write() adds scores/ only on request,
  never anonymized: the table holds the target values.
* the manifest records provenance: run time, commit, dirty tree, uv.lock hash, hardware. outside the id.
  a judge cannot show a question came before the run without it.
- zero ok items in a stratum count as 0 under a success rule. not now, it changes D7.
* evaluate() takes targets and benchmark; the metric dict gains one key, "benchmark".
* without targets the registry and hydra paths return the golden values recorded before the change.
* release notes: docs/notes/, a narrative note per release. .github/release.yml groups github's generated notes.
* full suite on feat/evals-v0.1: 2054 passed, 43 skipped. the 4 failures and 2 errors are optional packages
  missing from the venv (pyarrow, transformers), not this branch.
* evals timing: 5000 rows, 50-d pre, 3-d post, 99 permutations, 1000 bootstraps -> 1.5 s, ~200 MB.
ruff: 0 findings under 0.14, 21 under the 0.16+ defaults, 1469 in the rest of the repo. which rule set?
  6 of the 21 would turn a public ValueError into TypeError.
* manylatents.evals is now manylatents.benchmarking: tasks, splits, producers, score table, statistics.
* run_benchmark is a composition of the layers; its rows equal the golden rows field by field.
* given predictions, item measures, strata and the fixed_predictions null; model_minus_model.
* saved linear probes as npz + json, no pickle; LoadedProbe checks the dimension.
* the benchmark config group; api.run(targets=, benchmark=).
two jobs' score tables merge: not yet. run_benchmark returns scores=None, so a job writes no benchmark/scores/.
* tests/benchmarking: 390 passed.
6 red tests of earlier groups: test_multirun (3), test_run scores and protocol_id (2), test_null_kind_follows_meta.
decisions D1 to D19 of the benchmarking plan, section 1, not yet confirmed by César:
measures stay in benchmarking/measures.py, metrics.prediction re-exports them (no torch, D1).
run_benchmark keeps reader_minus_baseline; model_minus_baseline is a new kind (D2).
row fields producer, stratum, null_kind; meta may no longer use those keys (D3).
two digests: Suite.digest() for the suite, protocol_id for merging jobs (D4).
merge_scores prefixes post producers with the job label; equal pre producers kept once (D5).
ScoreTable.write saves kNN neighbours so a read table keeps the refit null (D6).
missing predictions: a set measure is unavailable; an item measure declares missing_value (D7).
external item values get no null: null_kind None, primary not_decidable (D8).
object tasks take only holdout or external splits (D9).
folds.py renamed splits.py; readers, resample, null stay internal modules (D10).
config group configs/benchmark/; api.run(targets=, benchmark=) (D11).
run_experiment stores the result at results["benchmark"] (D12).
run_benchmark comparisons=; model_minus_model needs the same stage and reader (D13).
kNN probe saved as a json reference; no loader in v0.1 (D14).
a lower-is-better measure is never a primary (D15).
holdout draws over the scored items; the refit plan over the kept rows (D16).
config node: targets and options; no nuisance target in default.yaml (D17).
comparisons enter the manifest arguments only when not the default (D18).
measure fn takes (truth, prediction), against design 4.3 (D19).

2026-11-26
* manylatents.evals v0.1 on feat/evals-v0.1: inputs, folds, readers, measures, bootstrap, null, rows, writer.
  166 tests green, no torch on import.
* red tests first: 156 red, 2 green import guards.
* folds no longer read the labels. stratified folds made the null measure a different statistic.
* float16, int and bool arrays become float64 before the readers.
* results.csv writes integer fields as integers. meta refuses nan and inf. the manifest is strict json.
- stratified folds for the null. dropped, see above.
given predictions (no reader fitted) and per-stratum results. next, for structure benchmarks.
