# Notes

One note per release, written by a maintainer, in the first person. They follow the old `.plan` files: dated, informal,
and honest about what was tried, what was wrong and what is not done.

The [changelog](https://github.com/latent-reasoning-works/manylatents/blob/main/CHANGELOG.md) is the record: every change,
one line each. A note is the reasoning: what changed and why, the measurement behind it, what was tried and dropped, what is
still missing, and what comes next. Every number in a note names the test, script or run that gives it.

| Release | Note |
|---|---|
| next (draft) | [.plan: a benchmark module, deferred since #132](unreleased.md) |

## How a note is made

1. At the release, `CHANGELOG.md` gets its version heading, as before.
2. A draft note is written from the merged pull requests, their design documents and their review threads. A maintainer
   edits it until it says what they would say.
3. The note is saved as `docs/notes/<version>.md` and added to the table above.
4. The GitHub release body is three lines of summary, a link to the note, and the generated list of pull requests
   (grouped by `.github/release.yml`).
