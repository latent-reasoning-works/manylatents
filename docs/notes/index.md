# Notes

Two kinds of notes, both first person.

- **[.plan](plan.md)**: the daily log of builds, pull requests and upkeep, in the style of the old `.plan` files. Terse
  dated lines: `*` done, `+` done later, `-` dropped. Each session or pull request adds its lines as the work happens.
- **Release notes**: one per release, the reasoning behind it. What changed and why, the measurement behind it, what was
  tried and wrong, what is still missing, and what comes next. It is written from the `.plan` entries since the last
  release, and every number names the test, script or run that gives it.

The [changelog](https://github.com/latent-reasoning-works/manylatents/blob/main/CHANGELOG.md) stays the record: every
change, one line each.

| Release | Note |
|---|---|
| next (draft) | [A benchmark module, deferred since #132](unreleased.md) |

## At a release

1. `CHANGELOG.md` gets its version heading.
2. The note is drafted from the `.plan` entries and the merged pull requests since the last release, and a maintainer
   edits it until it says what they would say.
3. It is saved as `docs/notes/<version>.md` and added to the table above.
4. The GitHub release body is three lines of summary, a link to the note, and the generated list of pull requests
   (grouped by `.github/release.yml`).
