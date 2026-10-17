# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests that every tracked file carries copyright and license information.

The check runs ``reuse lint`` (https://reuse.software/) on the repository. Add
the header to a new file with:

    uv run reuse annotate -c "Johann Rudi <jrudi@vt.edu>" -y 2025-present -l GPL-3.0-only <file>
"""

import json
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).parent.parent
EXCLUDED_DIRS = ("third_party/",)


def test_every_file_is_licensed() -> None:
    """Check that ``reuse lint`` reports no problem outside ``EXCLUDED_DIRS``."""
    result = subprocess.run(
        [sys.executable, "-m", "reuse", "lint", "--json"],
        cwd=REPO_DIR,
        capture_output=True,
        text=True,
    )
    report = json.loads(result.stdout)
    problems = {
        kind: kept
        for kind, entries in report["non_compliant"].items()
        if (kept := [entry for entry in entries if not entry.startswith(EXCLUDED_DIRS)])
    }
    assert problems == {}
