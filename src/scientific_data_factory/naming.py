"""File naming for the generated arrays.

The names follow ``{name}[_{split}_N{n}[_R{r}]]_{datatype}[_{tag token}...][_Nt{Nt}_dt{dt:g}].{ext}``.
The names of MCMC runs follow ``{name}_mcmc_{run_name}_{datatype}.{ext}``.
Every token is validated, so ``_`` stays a safe separator.
"""

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scientific_data_factory.spec import TimeGrid

DATATYPES = ("params", "states", "timesteps", "stats", "record")
MCMC_DATATYPES = ("timesteps", "observation", "logpost", "chain")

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


def file_name(
    name: str,
    datatype: str,
    *,
    tag: tuple[str, ...] = (),
    split: str | None = None,
    n_samples: int | None = None,
    n_replicas: int = 1,
    time_grid: "TimeGrid | None" = None,
    ext: str = "npy",
) -> str:
    """Return ``{name}[_{split}_N{n}[_R{r}]]_{datatype}[_{tag token}...][_Nt{Nt}_dt{dt:g}].{ext}``.

    Args:
        name: Factory name.
        datatype: One of ``DATATYPES``.
        tag: Model tag tokens, placed after the datatype.
        split: Split name; given together with ``n_samples`` or not at all.
        n_samples: Number of distinct parameter samples of the split.
        n_replicas: Replicas per sample; written as ``_R{r}`` only if above 1.
            Ignored for the ``timesteps`` datatype.
        time_grid: Time grid; adds the ``Nt`` and ``dt`` tokens.
        ext: File extension without the dot.

    Returns:
        The file name.

    Raises:
        ValueError: If a token is invalid, split and ``n_samples`` are not given
            together, a count is below 1, or ``dt`` has more than 6 significant
            digits and would collide under ``{:g}``.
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
    for token in tag:
        if not _TAG_TOKEN.match(token):
            raise ValueError(
                f"invalid tag token {token!r}: must match ^[a-z][a-z0-9.]*$"
            )
    check_identifier(ext, "extension")
    if time_grid is not None:
        dt = time_grid.dt
        if abs(float(f"{dt:g}") - dt) > 1e-9 * abs(dt):
            raise ValueError(
                f"dt={dt!r} would collide with another dt in the file name; "
                "use a dt with at most 6 significant digits"
            )

    replica_token = (
        [f"R{n_replicas}"] if n_replicas > 1 and datatype != "timesteps" else []
    )
    if split is None:
        tokens = [name, datatype, *replica_token]
    else:
        tokens = [name, split, f"N{n_samples}", *replica_token, datatype]
    tokens += list(tag)
    if time_grid is not None:
        tokens += [f"Nt{time_grid.Nt}", f"dt{time_grid.dt:g}"]
    return "_".join(tokens) + f".{ext}"


def mcmc_file_name(name: str, run_name: str, datatype: str, ext: str = "npy") -> str:
    """Return ``{name}_mcmc_{run_name}_{datatype}.{ext}``.

    Args:
        name: Factory name.
        run_name: Name of the MCMC run.
        datatype: One of ``MCMC_DATATYPES``.
        ext: File extension without the dot.

    Returns:
        The file name.

    Raises:
        ValueError: If ``name``, ``run_name``, or ``ext`` is not a valid name
            token, or ``datatype`` is not one of ``MCMC_DATATYPES``.
    """
    check_identifier(name, "name")
    check_identifier(run_name, "run name")
    if datatype not in MCMC_DATATYPES:
        raise ValueError(
            f"invalid datatype {datatype!r}: must be one of {MCMC_DATATYPES}"
        )
    check_identifier(ext, "extension")
    return f"{name}_mcmc_{run_name}_{datatype}.{ext}"
