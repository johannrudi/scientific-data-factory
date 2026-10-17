---
# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: CC-BY-4.0

Title: "Keeping Files Licensed with the reuse Tool"
Author: Johann Rudi
Co-Authored-By: Claude Opus 5.5
Date: 2026-10-16
tags:
  - licensing
  - reuse
  - dev
---

# Keeping Files Licensed with the reuse Tool

Every tracked file in this repository states its copyright holder and license in a short **SPDX header**, two machine-readable tags at the top of the file, written in the file's own comment syntax:

```python
# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only
```

A license file at the root stays behind when someone copies a single module out of the tree. The header travels with the file, and all three licenses used here require anyone who redistributes the file to keep its notice. The [REUSE specification] standardizes the tags, and the `reuse` command line tool, a dev dependency of this project, writes and checks them. **You never write a header by hand: `reuse annotate` writes it, and `tests/test_license.py` fails until every file has one.**

This guide assumes you work in this repository with `uv` and run the test suite before handing in a change. Commands here were checked against reuse 6.2.0.

## Which license a file gets

The repository uses three licenses, chosen by what a file is:

| Files | License | Why |
|---|---|---|
| Python code in `src/`, `tests/`, `benchmarks/`, and the notebooks in `examples/` | `GPL-3.0-only` | GPL-3.0 is written for software. Anyone who distributes this code, or code built from it, must publish their source under the same license and keep the notices. |
| Markdown documentation: `README.md`, `AGENTS.md`, `tests/README.md`, the factory READMEs, `docs/` | `CC-BY-4.0` | Prose is a creative work, and the GPL's terms about source and object code fit it poorly. **CC-BY-4.0** allows any reuse that credits the author. The FSF lists it as compatible with GPLv3, so a snippet copied from the docs into the code causes no conflict. |
| Configuration: `pyproject.toml`, `.gitignore`, `REUSE.toml`, `uv.lock` | `CC0-1.0` | These files are lists of paths, settings, and dependency names, with little or nothing to protect. **CC0-1.0** dedicates them to the public domain. |

The example notebooks count as code on purpose: they stay GPL, so code copied from them and then distributed stays GPL too.

`pyproject.toml` declares the combination for the built package as `license = "GPL-3.0-only AND CC-BY-4.0 AND CC0-1.0"`, because the sdist and the wheel contain files under all three, the factory READMEs among them. Its `license-files` packages `LICENSE` and every text in `LICENSES/`.

> [!NOTE]
> Run `reuse` through `uv run` from the repository root. reuse lists the files to check through git, so files ignored by `.gitignore`, such as `generated_data/`, are never checked and need no header.

## Adding a file

### Step 1: Annotate the new file

Write the header into a new file with `reuse annotate`, passing the license from the table above with `-l`. It picks the comment syntax from the file extension and puts the header at the top, after a shebang line if there is one, or inside the YAML frontmatter of a Markdown file:

```sh
uv run reuse annotate -c "Johann Rudi <jrudi@vt.edu>" -y 2025-present -l GPL-3.0-only src/scientific_data_factory/new_module.py   # code, tests, notebooks
uv run reuse annotate -c "Johann Rudi <jrudi@vt.edu>" -y 2025-present -l CC-BY-4.0 docs/guides/dev/new_guide.md                  # Markdown
uv run reuse annotate -c "Johann Rudi <jrudi@vt.edu>" -y 2025-present -l CC0-1.0 new_config.toml                                 # configuration
```

The test only checks that each file has a header. It does not check which license the header names, so a Markdown file annotated with `GPL-3.0-only` passes; the table is the rule.

It reports one line per file:

```text
Successfully changed header of src/scientific_data_factory/new_module.py
```

Pass every new file of a change in one call. Running the command again on a file that already has the header replaces the header with an identical one, so annotating too many files does no harm. Keep the year as `2025-present` on every file: it is the project's convention, and a per-file year would drift each time someone forgot to bump it.

In a Python module, the header goes above the module docstring, separated by one blank line. Python still finds the docstring, because comments do not count as statements.

### Step 2: Check the repository

Run the license test, which runs `reuse lint` on the repository and fails on any file outside `third_party/` without a copyright or license tag:

```sh
uv run pytest tests/test_license.py
```

A missing header shows up as the file name under the problem kind:

```text
E       AssertionError: assert {'missing_cop...zz_probe.py']} == {}
```

For the full list, one problem per line, run reuse itself:

```sh
uv run reuse lint --lines
```

```text
src/zz_probe.py: no license identifier
src/zz_probe.py: no copyright notice
```

The plain `uv run reuse lint` ends with a summary that counts the files with copyright and license information against all files it checked. Until `third_party/SparseGridPoints/` is removed, that summary also ends with `Unfortunately, your project is not compliant with version 3.3 of the REUSE Specification :-(`, because those files have no header. The test skips that directory, so trust the test, not the last line of `reuse lint`. To check only the files you touched, use `lint-file`, which exits with status 1 on a problem:

```sh
uv run reuse lint-file src/scientific_data_factory/new_module.py README.md
```

---

## Covering files that cannot hold a header

Read this section when you add a file type without comment syntax (JSON, a binary file) or one whose tags reuse cannot parse.

### Where such files go: `REUSE.toml`

`REUSE.toml` at the root assigns copyright and license to files by path glob. It currently covers two cases:

- `examples/*.ipynb`: each notebook starts with a Markdown cell that holds the header, so a copied notebook still shows it. reuse cannot read that cell, because in the notebook JSON the tag line ends in `\n",` and reuse reports `invalid SPDX License Expression 'GPL-3.0-only\n",'`. The entry uses `precedence = "override"`, which tells reuse to take the information from `REUSE.toml` and ignore the file contents.
- `uv.lock`: TOML allows comments, but uv regenerates the file on every `uv add`, `uv lock`, or `uv sync` and drops them. The entry uses `precedence = "aggregate"`, which adds the information to whatever the file itself contains. Its license is `CC0-1.0`, a public domain dedication: the file is a machine-generated list of other projects' package names, versions, and hashes, so claiming GPL-3.0 for it would protect nothing.

Add a new `[[annotations]]` block in the same form for a new kind of file. For a new notebook, copy the first cell of an existing notebook; the glob already covers the file.

### Why `reuse annotate` writes a `.license` file

For an extension with no comment syntax, `reuse annotate` writes the header into a separate file next to it, for example `data.json.license`, and reports `Successfully changed header of data.json.license`. That is valid REUSE, but this repository keeps such information in `REUSE.toml`, so that no file depends on a sidecar. Delete the `.license` file and add a `REUSE.toml` entry instead.

---

## Things worth knowing

**Two copies of the GPL text.** `LICENSE` holds the GPL text for GitHub, which looks for a license file at the root. `LICENSES/` holds one text per license named in a tag, as the REUSE specification requires: `GPL-3.0-only.txt`, `CC-BY-4.0.txt`, and `CC0-1.0.txt`, each written by `uv run reuse download <identifier>`. The two GPL copies differ only in line wrapping. reuse ignores `LICENSE` itself, so it needs no header.

**A tag must name a license in `LICENSES/`.** A header with another identifier, for example `MIT`, fails lint with a missing license until you run `uv run reuse download MIT`. An unused file in `LICENSES/` fails lint as well, so remove the text when the last file using it goes.

**Changing the license of a file.** `reuse annotate -l` adds a license to the header; it never removes one. Run on a GPL file with `-l CC0-1.0`, it leaves two `SPDX-License-Identifier` lines, which reuse reads as both licenses applying. Edit the existing tag line instead, and download the new license text if `LICENSES/` lacks it. When you move a group of files to another license, also update the table above, the `license` expression in `pyproject.toml`, and the License section of `README.md`.

**Changing the copyright holder.** The holder appears in every header, in `REUSE.toml`, and in the annotate command in the docstring of `tests/test_license.py`. reuse treats a new `-c` the same way it treats a new `-l`: it adds a second copyright line next to the old one. Replace the old line in every file instead.

**After `third_party/` is gone.** Remove `EXCLUDED_DIRS` from `tests/test_license.py`, and `uv run reuse lint` then ends with `Congratulations! Your project is compliant with version 3.3 of the REUSE Specification :-)`.

## Learn more

- [REUSE specification], for the exact rules on headers, `REUSE.toml`, and the `LICENSES/` directory.
- [reuse tool documentation], for every `annotate` option, including custom header templates.
- [SPDX License List], for the identifiers that `-l` accepts.

<!-- REFERENCES -->

[REUSE specification]: https://reuse.software/spec/
[reuse tool documentation]: https://reuse.readthedocs.io/
[SPDX License List]: https://spdx.org/licenses/
