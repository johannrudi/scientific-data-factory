# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests that ``tests/README.md`` lists every test of this folder; also a script.

Under pytest, ``test_readme_lists_every_test`` fails while the README is out of
date. Run as a script from the repository root:

    uv run python tests/test_readme.py          # check README.md, exit 1 on a mismatch
    uv run python tests/test_readme.py --list   # print every test with its docstring

The check expects one section ``### `test_<name>.py` `` per test file and, below
it, one table row ``| `test_<function>` | ... |`` per test function of that file;
a test method of a ``Test*`` class is listed as ``TestClass.test_<method>``. Lines
inside fenced code blocks are ignored, and the order of the rows is not checked.
"""

import argparse
import ast
import re
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).parent
README = TESTS_DIR / "README.md"
SECTION = re.compile(r"^### `(test_\w+\.py)`")
ROW = re.compile(r"^\| `((?:Test\w*\.)?test_\w+)`")
FUNCTION_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)


def collect_tests(tests_dir: Path) -> dict[str, list[tuple[str, str]]]:
    """Collect the test functions and ``Test*`` class methods of every test file.

    Args:
        tests_dir: Folder with the ``test_*.py`` files.

    Returns:
        Per file name, in sorted order, the ``(test name, docstring)`` pairs in
        source order, with ``TestClass.test_method`` as the name of a method; a
        missing docstring is an empty string.
    """
    result: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(tests_dir.glob("test_*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        tests: list[tuple[str, str]] = []
        for node in tree.body:
            if isinstance(node, FUNCTION_TYPES) and node.name.startswith("test_"):
                tests.append((node.name, ast.get_docstring(node) or ""))
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                tests.extend(
                    (f"{node.name}.{item.name}", ast.get_docstring(item) or "")
                    for item in node.body
                    if isinstance(item, FUNCTION_TYPES)
                    and item.name.startswith("test_")
                )
        result[path.name] = tests
    return result


def parse_readme(readme: Path) -> list[tuple[str, list[str]]]:
    """Read the test file sections of the README and the tests they list.

    Args:
        readme: Path of the README.

    Returns:
        One ``(file name, test names)`` pair per test file section, in README
        order; a file with two sections appears twice.
    """
    sections: list[tuple[str, list[str]]] = []
    in_code = False
    in_section = False
    for line in readme.read_text().splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        elif in_code:
            continue
        elif line.startswith("#"):
            # end the current section at any heading; start one at a test file
            match = SECTION.match(line)
            in_section = match is not None
            if match:
                sections.append((match.group(1), []))
        elif in_section and (match := ROW.match(line)):
            sections[-1][1].append(match.group(1))
    return sections


def check(
    tests: dict[str, list[tuple[str, str]]], sections: list[tuple[str, list[str]]]
) -> list[str]:
    """Compare the collected tests with the README sections.

    Args:
        tests: Tests per file, as returned by ``collect_tests``.
        sections: Sections and their listed tests, as returned by
            ``parse_readme``.

    Returns:
        One message per problem; empty if the README matches the tests.
    """
    problems: list[str] = []
    listed_per_file: dict[str, list[str]] = {}
    for name, listed in sections:
        if name in listed_per_file:
            problems.append(f"{name}: more than one section in README.md")
        listed_per_file.setdefault(name, []).extend(listed)
    for name in sorted(set(tests) - set(listed_per_file)):
        problems.append(f"{name}: no section in README.md")
    for name in sorted(set(listed_per_file) - set(tests)):
        problems.append(f"{name}: section in README.md, but the file does not exist")
    for name in sorted(set(tests) & set(listed_per_file)):
        actual = [test for test, _ in tests[name]]
        listed = listed_per_file[name]
        for test in actual:
            if test not in listed:
                problems.append(f"{name}: {test} is not listed")
        for test in sorted(set(listed)):
            if test not in actual:
                problems.append(f"{name}: {test} is listed, but does not exist")
            if listed.count(test) > 1:
                problems.append(f"{name}: {test} is listed {listed.count(test)} times")
    return problems


def test_readme_lists_every_test() -> None:
    """Check that README.md has a section per test file and a row per test."""
    problems = check(collect_tests(TESTS_DIR), parse_readme(README))
    assert not problems, "tests/README.md is out of date:\n" + "\n".join(problems)


def main(argv: list[str] | None = None) -> int:
    """Print the tests or check the README.

    Args:
        argv: Command line arguments without the program name; ``None`` reads
            ``sys.argv``.

    Returns:
        Exit status: 0 if the README matches (or with ``--list``), 1 otherwise.
    """
    parser = argparse.ArgumentParser(
        description="List the tests and check that README.md matches them."
    )
    parser.add_argument(
        "--list", action="store_true", help="print every test with its docstring"
    )
    args = parser.parse_args(argv)
    tests = collect_tests(TESTS_DIR)

    if args.list:
        for name, functions in tests.items():
            print(f"=== {name}")
            for test, doc in functions:
                print(f"{test} | {doc.splitlines()[0] if doc else ''}")
        return 0

    problems = check(tests, parse_readme(README))
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        return 1
    n_tests = sum(len(functions) for functions in tests.values())
    print(f"README.md lists all {n_tests} tests of {len(tests)} test files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
