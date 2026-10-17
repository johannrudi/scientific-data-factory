# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Scientific data factory: synthetic training and test data for inverse problems."""

# NOTE: Keep this file small. Python runs it before every submodule import, so
# eager re-exports would load the whole package (and scipy) into every import
# and every spawned worker. Add public names lazily in the module-level
# __getattr__ below (PEP 562), so importing a submodule loads nothing else.


def __getattr__(name: str) -> str:
    """Return the package version on first access of ``__version__``.

    Args:
        name: Attribute name.

    Returns:
        The installed version of ``scientific-data-factory``, or ``"unknown"``
        if the package is not installed.

    Raises:
        AttributeError: If ``name`` is not ``__version__``.
    """
    if name != "__version__":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib.metadata import PackageNotFoundError, version

    # read the version from the installed package metadata
    try:
        return version("scientific-data-factory")
    except PackageNotFoundError:
        return "unknown"
