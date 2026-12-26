---
title: Releasing a new version
author: Johann Rudi
date: 2026-12-10
tags:
  - release
  - tooling
---

# Releasing a new version

A release is four things produced from one commit:

1. a bumped version in `pyproject.toml`,
2. release notes in `docs/releases/v<version>.md`,
3. a git tag, and
4. a GitHub release whose body is those notes.

Publishing beyond GitHub, such as an upload to PyPI or an archive on Zenodo, is triggered by the published GitHub release and is set up per repository. Everything before publishing the GitHub release is reversible; what a publishing workflow uploads after it may not be.

> [!NOTE]
> **Before you start**
>
> Decide which branch releases come off and merge into it before you begin; nothing in the tooling enforces it. You need `gh` authenticated against the repository and permission to push tags. `[tool.uv] required-version` in `pyproject.toml` pins the supported `uv` range, and a `uv` outside it refuses to run.
>
> Targets that need a missing file, such as `CITATION.cff` for `make citation`, print `SKIPPED` and succeed: that part of the release is not set up in this repository.

## Verifying the working tree

### Step 1: Run the checks

Fix and format first, then run the read-only checks and the tests in one invocation:

```sh
make lint-fix
make check license-check testq
```

Expect clean reports from `ruff`, `ty`, and `reuse`, and a pytest summary with no failures.

### Step 2: Confirm the lock file is current

A lock file that disagrees with `pyproject.toml` fails CI when it sets `UV_LOCKED=1`. Check it before you spend a release on the discovery:

```sh
uv lock --check
```

A stale lock exits non-zero. Run `uv lock` and commit the result as an ordinary change before starting the release, so the release diff stays easy to read.

---

## Preparing the release commit

### Step 3: Bump the version

Pick the new version by what changed for people importing the package:

- `make version-patch` for bug fixes and internal changes,
- `make version-minor` for new public API, and
- `make version-major` for a breaking change to existing API.

Capture the outgoing version first, so the commit message in Step 5 can name both ends of the bump:

```sh
old=$(make version)
make version-patch
```

The target bumps `project.version`, re-locks `uv.lock` without syncing the virtual environment, and syncs `version` and `date-released` into `CITATION.cff` if it exists. `date-released` records today's UTC date; if you release on a later day, re-run `make citation` then.

### Step 4: Write the release notes

Write `docs/releases/v<version>.md` before the commit, so the tagged commit carries its own notes. Title the page `# Release v<version>`: `make release-body` prints everything after that title, and Step 7 uses it as the body of the GitHub release. Keep the notes self-contained, since the release page shows them without the rest of the docs.

### Step 5: Review and commit

Confirm the bump touched exactly what it should:

```sh
git status --short
git --no-pager diff
```

Expect `pyproject.toml`, `uv.lock`, the new release notes, and `CITATION.cff` if it exists. Validate the citation file, since an invalid one breaks GitHub's citation widget quietly:

```sh
make citation-check
```

Commit with a consistent message, so the history stays greppable:

```sh
new="$(make version)"
git add pyproject.toml uv.lock "docs/releases/v$new.md"
test ! -f CITATION.cff || git add CITATION.cff
git commit -m "Bump version $old -> $new"
```

Push the branch and **let CI confirm the bumped state is green** before you tag anything.

---

## Releasing on GitHub

### Step 6: Tag the release commit

Derive the tag from the committed version instead of retyping it:

```sh
tag="v$(make version)"
git tag -a "$tag" -m "Release $tag"
git push origin "$tag"
```

Keep that shell open, because the remaining steps refer to `$tag`. The pushed tag is the last cheap checkpoint: `git push --delete origin "$tag"` undoes it.

### Step 7: Create the GitHub release

> [!WARNING]
> Publishing the release starts any publishing workflow of the repository.

```sh
make release-body | gh release create "$tag" --verify-tag --notes-file -
```

`--verify-tag` fails if the tag is missing instead of creating one at the tip of the default branch. To review the rendered release first, add `--draft`, check it on the web, then publish it there. See the [gh release create] manual for the remaining flags.

---

## Rehearsing a release locally

Optional; read this before a release that changes packaging, licensing, or project metadata.

```sh
make build
uv run --no-sync python -m zipfile --list dist/*.whl
```

`make build` runs `uv build --no-sources`, which disables `tool.uv.sources` so the build matches what other frontends see; the [uv packaging guide] covers building and publishing in full. The wheel should contain the package, a `dist-info/METADATA` whose `License-Expression` matches `project.license`, and the license text, but not `tests/`.

---

## Recovering from a mistake

**Before the tag.** Undo an uncommitted bump with `git restore pyproject.toml uv.lock CITATION.cff` and delete the new release notes; undo a committed one with `git reset --soft HEAD~1` first. Re-run `make citation` if `CITATION.cff` ended up out of step: it reads the version from `pyproject.toml`.

**After the tag, before publishing.** `git tag -d "$tag"`, `git push --delete origin "$tag"`, fix the cause, and start again from Step 6.

**After publishing.** An uploaded version is spent wherever the upload is permanent, as on PyPI: bump to the next patch version and release again.

---

## Things worth knowing

**One version literal.** `project.version` in `pyproject.toml` is the only place the version is written. The package reads `__version__` from its installed metadata through `importlib.metadata`, so the local `__version__` reports the old number until the next `uv sync`.

<!-- REFERENCES -->

[gh release create]: https://cli.github.com/manual/gh_release_create
[uv packaging guide]: https://docs.astral.sh/uv/guides/package/
