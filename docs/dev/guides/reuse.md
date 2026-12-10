---
# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: CC-BY-4.0

Title: Keeping Files Licensed with reuse
Author: Johann Rudi
Co-Authored-By: Claude Opus 5.5
Date: 2026-10-28
tags:
  - licensing
  - reuse
  - dev
---

# Keeping Files Licensed with reuse

Every tracked file states its copyright holder and license in an SPDX header, following the [REUSE specification]. `tests/test_license.py` runs `reuse lint` and fails until every file outside `third_party/` has one. Files ignored by git are not checked. For anything not covered here, see the [reuse tool documentation].

## Licenses

| Files | License |
|---|---|
| Code: `src/` (including the factory READMEs), `tests/`, `benchmarks/`, notebooks in `examples/`; and `README.md`, `pyproject.toml` | `GPL-3.0-only` |
| Other Markdown documentation: `AGENTS.md`, `tests/README.md`, `docs/` | `CC-BY-4.0` |
| Other configuration: `.gitignore`, `Makefile`, `REUSE.toml`, `uv.lock` | `CC0-1.0` |

The test checks only that a header exists, not which license it names; this table is the rule. `LICENSE` holds the GPL text for GitHub. `LICENSES/` holds one text per identifier used in a header.

## Add a file

```sh
uv run reuse annotate -c "Johann Rudi <jrudi@vt.edu>" -y 2025-present -l <license> <files>
```

Keep the year `2025-present` on every file. Notebooks, `uv.lock`, and files without comment syntax, such as JSON, get their license from `REUSE.toml` instead of a header. For a new notebook, copy the first cell of an existing one. If `reuse annotate` writes a `.license` file, delete it and add an entry to `REUSE.toml` instead.

## Check

```sh
uv run pytest tests/test_license.py
uv run reuse lint --lines        # one problem per line
uv run reuse lint-file <files>   # only the given files
```

`reuse lint` reports the project as not compliant until `third_party/` is removed; trust the test. Once that directory is gone, remove `EXCLUDED_DIRS` from `tests/test_license.py`.

## Change a license or copyright holder

`reuse annotate` adds tag lines and never removes them, so edit the existing line by hand. A new identifier needs its text in `LICENSES/`:

```sh
uv run reuse download <identifier>
```

Remove a text from `LICENSES/` once no file uses it. When a group of files changes license, also update the table above, the `license` expression in `pyproject.toml`, and the License section of `README.md`. A new holder also goes into `REUSE.toml` and the docstring of `tests/test_license.py`.

## Why it is set up this way

**Headers instead of only a root license file.** A license file at the root stays behind when someone copies a single module out of the tree. The header travels with the file, and all three licenses require anyone who redistributes the file to keep its notice.

**GPL-3.0-only for code.** GPL-3.0 is written for software. Anyone who distributes this code, or code built from it, must publish their source under the same license and keep the notices.

**CC-BY-4.0 for documentation.** Prose is a creative work, and the GPL's terms about source and object code fit it poorly. CC-BY-4.0 allows any reuse that credits the author. The FSF lists it as compatible with GPLv3, so a snippet copied from the docs into the code causes no conflict.

**CC0-1.0 for configuration.** These files are lists of paths, settings, and dependency names, with little or nothing to protect, so CC0-1.0 dedicates them to the public domain.

**Notebooks count as code.** They stay GPL, so code copied from them and then distributed stays GPL too. Each notebook keeps a header in its first Markdown cell, so a copied notebook still shows it, but reuse cannot parse that cell inside the notebook JSON; the `REUSE.toml` entry therefore overrides the file contents.

**`uv.lock` is CC0 and covered by `REUSE.toml`.** uv regenerates the file on every `uv add`, `uv lock`, or `uv sync` and drops any comments, so it cannot keep a header. It is a machine-generated list of other projects' package names, versions, and hashes, so claiming GPL-3.0 for it would protect nothing.

**`REUSE.toml` instead of `.license` files.** A `.license` file next to its file is valid REUSE, but keeping all such information in `REUSE.toml` means no file depends on a sidecar.

**The year is always `2025-present`.** It is the project's convention, and a per-file year would drift each time someone forgot to bump it.

**Every packaged file is GPL.** The sdist contains `pyproject.toml`, `README.md`, and the factory READMEs in `src/`, the wheel contains the factory READMEs, and both copy `README.md` into their metadata. Keeping all of these under GPL-3.0-only lets `pyproject.toml` declare `license = "GPL-3.0-only"` and ship only `LICENSE`. A new file inside `src/` or a new file named in `pyproject.toml` must be GPL too, or the `license` expression must grow.

<!-- REFERENCES -->

[REUSE specification]: https://reuse.software/spec/
[reuse tool documentation]: https://reuse.readthedocs.io/
