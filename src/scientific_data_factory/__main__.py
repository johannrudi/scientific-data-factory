# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Entry point for ``python -m scientific_data_factory``."""

import sys

from scientific_data_factory.cli import main

if __name__ == "__main__":
    sys.exit(main())
