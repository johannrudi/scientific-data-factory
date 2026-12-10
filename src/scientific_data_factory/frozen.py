# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Base of the configuration interfaces: frozen dataclasses behind an interface."""

from abc import ABC
from dataclasses import Field
from typing import Any, ClassVar, Self


class Frozen(ABC):
    """Base of every configuration interface.

    The configuration interfaces (e.g., `Model`, `Prior`) derive from `Frozen`.
    Every concrete class that implements one of them must be decorated with
    `@dataclass(frozen=True)`, and `__new__` checks this on each construction,
    because an implementation is:

    - recorded: the spec hash and the sidecars read its dataclass fields, so a
      missing decorator would drop fields from the record;
    - immutable: a spec must not change after it has been hashed;
    - pickled: worker processes receive it as a copy.

    An interface may itself be a frozen dataclass that owns the fields all its
    implementations share (e.g., `Grid.axes`). Python then rejects a non-frozen
    subclass, but not a subclass without the decorator; `__new__` catches that.
    An implementation that derives a shared field from its other fields declares
    it with `field(init=False)` and sets it in `__post_init__`; the spec hash
    skips such fields.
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
        del args, kwargs  # unused
        params = cls.__dict__.get("__dataclass_params__")
        if params is None or not params.frozen:
            raise TypeError(
                f"{cls.__qualname__} must be decorated with @dataclass(frozen=True)"
            )
        return super().__new__(cls)
