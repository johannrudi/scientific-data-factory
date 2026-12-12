# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""File naming for the generated arrays.

The names follow ``{name}[_{split}_N{n}[_R{r}]]_{datatype}[_{tag token}...].{ext}``,
with the tags of a stage's components (``provenance.stage_tag``).
The coordinate file of a grid axis is ``{name}_{axis}_{grid tag token}.{ext}``.
The names of MCMC runs follow ``{name}_mcmc_{run_name}_{datatype}.{ext}``, where
``datatype`` is one of ``MCMC_DATATYPES`` or an axis name.
Every token is validated, so ``_`` stays a safe separator.
"""

import re

DATATYPES = ("params", "states", "stats", "record")
MCMC_DATATYPES = ("observation", "logpost", "chain")
RESERVED_AXIS_NAMES = (*DATATYPES, "mcmc", *MCMC_DATATYPES)

_IDENTIFIER = re.compile(r"^[a-z0-9]+$")
_TAG_TOKEN = re.compile(r"^[a-z][a-z0-9.]*$")


def check_identifier(value: str, what: str) -> None:
    """Check that a value is a valid name token.

    Args:
        value: The string to check.
        what: Description of the value used in the error message.

    Raises:
        ValueError: If the value does not match ``^[a-z0-9]+$``.
    """
    if not _IDENTIFIER.match(value):
        raise ValueError(f"invalid {what} {value!r}: must match ^[a-z0-9]+$")


def check_axis_name(value: str) -> None:
    """Check that a value is a valid axis name.

    An axis name is a name token that starts with a letter and is not
    reserved, so its coordinate file cannot collide with another datatype.

    Args:
        value: The string to check.

    Raises:
        ValueError: If the value is not a name token, does not start with a
            letter, or is one of ``RESERVED_AXIS_NAMES``.
    """
    check_identifier(value, "axis name")
    if not value[0].isalpha():
        raise ValueError(f"invalid axis name {value!r}: must start with a letter")
    if value in RESERVED_AXIS_NAMES:
        raise ValueError(
            f"invalid axis name {value!r}: reserved names are {RESERVED_AXIS_NAMES}"
        )


def _check_tag(tag: tuple[str, ...]) -> None:
    """Check the tag tokens of a file name.

    Args:
        tag: Tag tokens.

    Raises:
        ValueError: If a token does not match ``^[a-z][a-z0-9.]*$``.
    """
    for token in tag:
        if not _TAG_TOKEN.match(token):
            raise ValueError(
                f"invalid tag token {token!r}: must match ^[a-z][a-z0-9.]*$"
            )


def file_name(
    name: str,
    datatype: str,
    *,
    tag: tuple[str, ...] = (),
    split: str | None = None,
    n_samples: int | None = None,
    n_replicas: int = 1,
    ext: str = "npy",
) -> str:
    """Return ``{name}[_{split}_N{n}[_R{r}]]_{datatype}[_{tag token}...].{ext}``.

    Args:
        name: Factory name.
        datatype: One of ``DATATYPES``.
        tag: Tag tokens of the stage's components, placed after the datatype.
        split: Split name; given together with ``n_samples`` or not at all.
        n_samples: Number of distinct parameter samples of the split.
        n_replicas: Replicas per sample; written as ``_R{r}`` only if above 1.
        ext: File extension without the dot.

    Returns:
        The file name.

    Raises:
        ValueError: If a token is invalid, split and ``n_samples`` are not given
            together, or a count is below 1.
    """
    check_identifier(name, "name")
    if datatype not in DATATYPES:
        raise ValueError(f"invalid datatype {datatype!r}: must be one of {DATATYPES}")
    if (split is None) != (n_samples is None):
        raise ValueError("split and n_samples must be given together or not at all")
    if split is not None:
        check_identifier(split, "split")
    if n_samples is not None and n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    if n_replicas < 1:
        raise ValueError(f"n_replicas must be at least 1, got {n_replicas}")
    _check_tag(tag)
    check_identifier(ext, "extension")

    replica_token = [f"R{n_replicas}"] if n_replicas > 1 else []
    if split is None:
        tokens = [name, datatype, *replica_token]
    else:
        tokens = [name, split, f"N{n_samples}", *replica_token, datatype]
    tokens += tag
    return "_".join(tokens) + f".{ext}"


def axis_file_name(
    name: str, axis: str, grid_tag: tuple[str, ...], ext: str = "npy"
) -> str:
    """Return ``{name}_{axis}_{grid tag token}.{ext}``, the coordinate file of an axis.

    Args:
        name: Factory name.
        axis: Axis name.
        grid_tag: Grid tokens, ``grid.tag()``.
        ext: File extension without the dot.

    Returns:
        The file name, e.g. ``fhn_timesteps_g1a2b3c4d.npy``.

    Raises:
        ValueError: If ``name`` or ``ext`` is not a valid name token, ``axis``
            is not a valid axis name, or a grid token is invalid.
    """
    check_identifier(name, "name")
    check_axis_name(axis)
    _check_tag(grid_tag)
    check_identifier(ext, "extension")
    return "_".join([name, axis, *grid_tag]) + f".{ext}"


def mcmc_file_name(name: str, run_name: str, datatype: str, ext: str = "npy") -> str:
    """Return ``{name}_mcmc_{run_name}_{datatype}.{ext}``.

    Args:
        name: Factory name.
        run_name: Name of the MCMC run.
        datatype: One of ``MCMC_DATATYPES``, or an axis name for the coordinate
            file of an observed axis.
        ext: File extension without the dot.

    Returns:
        The file name.

    Raises:
        ValueError: If ``name``, ``run_name``, or ``ext`` is not a valid name
            token, or ``datatype`` is neither one of ``MCMC_DATATYPES`` nor a
            valid axis name.
    """
    check_identifier(name, "name")
    check_identifier(run_name, "run name")
    if datatype not in MCMC_DATATYPES:
        try:
            check_axis_name(datatype)
        except ValueError as exc:
            raise ValueError(
                f"invalid datatype {datatype!r}: must be one of {MCMC_DATATYPES} "
                "or an axis name"
            ) from exc
    check_identifier(ext, "extension")
    return f"{name}_mcmc_{run_name}_{datatype}.{ext}"
