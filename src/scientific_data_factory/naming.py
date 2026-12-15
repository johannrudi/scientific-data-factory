# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""File naming for the generated arrays and the manifest.

The names follow `{name}[_{tag token}...]_{datatype}_{hash}.{ext}`, with the
tags and the sha256 of the file's spec view (`factory.SpecView`); the hash is
the first `HASH_LENGTH` hex digits of the sha256, so a name points to its
sidecar. The datatype is one of `DATATYPES` or, for the coordinate file of a
grid axis, the axis name.
The names of MCMC runs follow `{name}_mcmc_{run_name}_{datatype}.{ext}`, where
`datatype` is one of `MCMC_DATATYPES` or an axis name.
Every token is validated, so `_` stays a safe separator.
"""

import re

DATATYPES = ("prior_params", "states", "stats", "manifest")
MCMC_DATATYPES = ("observation", "logpost", "chain")
RESERVED_AXIS_NAMES = (*DATATYPES, "mcmc", *MCMC_DATATYPES)
HASH_LENGTH = 8

_IDENTIFIER = re.compile(r"^[a-z0-9]+$")
_TAG_TOKEN = re.compile(r"^[A-Za-z0-9]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def check_identifier(value: str, what: str) -> None:
    """Check that a value is a valid name token.

    Args:
        value: The string to check.
        what: Description of the value used in the error message.

    Raises:
        ValueError: If the value does not match `^[a-z0-9]+$`.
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
            letter, or is one of `RESERVED_AXIS_NAMES`.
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
        ValueError: If a token does not match `^[A-Za-z0-9]+$`.
    """
    for token in tag:
        if not _TAG_TOKEN.match(token):
            raise ValueError(f"invalid tag token {token!r}: must match ^[A-Za-z0-9]+$")


def file_name(
    name: str,
    datatype: str,
    *,
    tag: tuple[str, ...] = (),
    sha256: str,
    ext: str = "npy",
) -> str:
    """Return `{name}[_{tag token}...]_{datatype}_{hash}.{ext}`.

    Args:
        name: Factory name.
        datatype: One of `DATATYPES`, or an axis name for the coordinate file
            of an axis.
        tag: Tag tokens of the file's spec view, `SpecView.tag()`.
        sha256: Sha256 of the file's spec view, `SpecView.sha256()`; the
            name holds its first `HASH_LENGTH` hex digits.
        ext: File extension without the dot.

    Returns:
        The file name, e.g. `fhn_train_N200_states_7b20e4d1.npy`.

    Raises:
        ValueError: If `name` or `ext` is no valid name token, `datatype` is
            neither one of `DATATYPES` nor a valid axis name, a tag token is
            invalid, or `sha256` is no hex digest.
    """
    check_identifier(name, "name")
    if datatype not in DATATYPES:
        try:
            check_axis_name(datatype)
        except ValueError as exc:
            raise ValueError(
                f"invalid datatype {datatype!r}: must be one of {DATATYPES} or an "
                "axis name"
            ) from exc
    _check_tag(tag)
    if not _SHA256.match(sha256):
        raise ValueError(f"invalid sha256 {sha256!r}: expected 64 hex digits")
    check_identifier(ext, "extension")
    return "_".join([name, *tag, datatype, sha256[:HASH_LENGTH]]) + f".{ext}"


def mcmc_file_name(name: str, run_name: str, datatype: str, ext: str = "npy") -> str:
    """Return `{name}_mcmc_{run_name}_{datatype}.{ext}`.

    Args:
        name: Factory name.
        run_name: Name of the MCMC run.
        datatype: One of `MCMC_DATATYPES`, or an axis name for the coordinate
            file of an observed axis.
        ext: File extension without the dot.

    Returns:
        The file name.

    Raises:
        ValueError: If `name`, `run_name`, or `ext` is not a valid name
            token, or `datatype` is neither one of `MCMC_DATATYPES` nor a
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
