# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Base of the configuration interfaces: frozen dataclasses behind an interface."""

from abc import ABC
from dataclasses import Field
from typing import Any, ClassVar, Self


class Frozen(ABC):
    """Base of every configuration interface; implementations are frozen dataclasses.

    An implementation is recorded in the spec hash or a sidecar and pickled into
    worker processes, so it must be immutable and serialize through its
    dataclass fields. Interfaces derive from ``Frozen`` and are not dataclasses
    themselves; each concrete class is decorated with
    ``@dataclass(frozen=True)``, which ``__new__`` checks.
    """

    # declared for the type checker: implementations are dataclass instances
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        """Return a new instance of a frozen dataclass.

        Args:
            *args: Positional arguments of the dataclass ``__init__``.
            **kwargs: Keyword arguments of the dataclass ``__init__``.

        Returns:
            The new, uninitialized instance.

        Raises:
            TypeError: If ``cls`` itself is not decorated with
                ``@dataclass(frozen=True)``.
        """
        params = cls.__dict__.get("__dataclass_params__")
        if params is None or not params.frozen:
            raise TypeError(
                f"{cls.__qualname__} must be decorated with @dataclass(frozen=True)"
            )
        return super().__new__(cls)
