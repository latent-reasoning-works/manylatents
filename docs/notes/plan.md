# .plan

The daily log of builds, pull requests and upkeep, newest day first, in the style of the old `.plan` files.
Each session or pull request adds its lines under today's date, as the work happens.

`*` done that day. `+` done on a later day (an item from an earlier entry). `-` dropped, or decided against.
A line with none of these is still open.

```
2026-11-27
* evaluate() takes targets and benchmark; the metric dict gains one key, "benchmark".
* without targets the registry and hydra paths return the golden values recorded before the change.
* release notes: docs/notes/, a narrative note per release. .github/release.yml groups github's generated notes.
* full suite on feat/evals-v0.1: 2054 passed, 43 skipped. the 4 failures and 2 errors are optional packages
  missing from the venv (pyarrow, transformers), not this branch.
* evals timing: 5000 rows, 50-d pre, 3-d post, 99 permutations, 1000 bootstraps -> 1.5 s, ~200 MB.
ruff: 0 findings under 0.14, 21 under the 0.16+ defaults, 1469 in the rest of the repo. which rule set?
  6 of the 21 would turn a public ValueError into TypeError.

2026-11-26
* manylatents.evals v0.1 on feat/evals-v0.1: inputs, folds, readers, measures, bootstrap, null, rows, writer.
  166 tests green, no torch on import.
* red tests first: 156 red, 2 green import guards.
* folds no longer read the labels. stratified folds made the null measure a different statistic.
* float16, int and bool arrays become float64 before the readers.
* results.csv writes integer fields as integers. meta refuses nan and inf. the manifest is strict json.
- stratified folds for the null. dropped, see above.
given predictions (no reader fitted) and per-stratum results. next, for structure benchmarks.
