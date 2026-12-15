# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Storage-neutral array stores; `NpyStore` is the only implementation in M1."""

import hashlib
import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import DTypeLike

from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.summary import SummaryAccumulator
from scientific_data_factory.variables import Variable


@dataclass(frozen=True)
class ArrayInfo:
    """Description of a finished array, the `artifact` of its sidecar.

    The store fills the path, shape, dtype, sha256, and format; the stage
    adds the columns and the summary with `dataclasses.replace`.

    Attributes:
        path: Final path of the array.
        shape: Array shape.
        dtype: Name of the dtype.
        sha256: Checksum of the file.
        format: Format of the store that wrote the array.
        columns: One variable per entry along the column axis; empty for an
            array without a column axis.
        summary: Dataset summary, `None` if there is none; its lists align
            with `columns`.
    """

    path: Path
    shape: tuple[int, ...]
    dtype: str
    sha256: str
    format: str
    columns: tuple[Variable, ...] = ()
    summary: Mapping[str, Any] | None = None

    # --------------------------------------
    # ArrayInfo: Recorder interface
    # --------------------------------------

    def record(self) -> dict[str, Any]:
        """Return the description as JSON data, the `artifact` of a sidecar.

        Returns:
            Dict with `file` (the file name), `sha256`, `format`, `shape`,
            `dtype`, `columns` (each `{"name", "grid"}`), and `summary`.
        """
        return {
            "file": self.path.name,
            "sha256": self.sha256,
            "format": self.format,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "columns": [v.record() for v in self.columns],
            "summary": None if self.summary is None else dict(self.summary),
        }


def sha256_file(path: Path) -> str:
    """Return the sha256 of a file's bytes, read in 1 MiB chunks.

    Args:
        path: Path of the file.

    Returns:
        Hex digest.

    Raises:
        OSError: If the file cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


class ArrayWriter(Protocol):
    """Writer of one array in blocks of rows."""

    def write(self, rows: slice, block: np.ndarray) -> None:
        """Write a block of consecutive rows.

        Args:
            rows: Row slice with explicit start and stop.
            block: Data with `block.shape[0] == rows.stop - rows.start`.
        """
        ...

    def close(self) -> ArrayInfo:
        """Finalize the array and make it visible under its final name.

        Returns:
            Description of the finished array.
        """
        ...

    def abort(self) -> None:
        """Discard the incomplete array."""
        ...

    @property
    def info(self) -> ArrayInfo:
        """Description of the finished array, with its sha256.

        Raises:
            RuntimeError: If `close()` has not succeeded.
        """
        ...


class ArrayStore(Protocol):
    """Factory of array writers and readers."""

    format: str
    ext: str

    def create(
        self,
        path: Path,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        summary: SummaryAccumulator | None = None,
    ) -> ArrayWriter:
        """Create a writer for an array of the given shape and dtype.

        Args:
            path: Final path of the array.
            shape: Array shape.
            dtype: Array dtype.
            summary: Accumulator fed with the stored values of every written
                block (after the cast to the file dtype); not fed if `None`.

        Returns:
            A writer for the array.
        """
        ...

    def open(
        self, path: Path, *, n_rows: int | None = None, mmap: bool = False
    ) -> np.ndarray:
        """Return an array-like and check shape[0] == n_rows.

        Args:
            path: Path of the array.
            n_rows: Expected number of rows; not checked if `None`.
            mmap: Open as a read-only memory map.

        Returns:
            The array.
        """
        ...


class NpyWriter:
    """Writer for a `.npy` file that appears under its final name only on close."""

    def __init__(
        self,
        path: Path,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        summary: SummaryAccumulator | None = None,
    ) -> None:
        """Create the temporary memory map.

        Args:
            path: Final path of the array.
            shape: Array shape.
            dtype: Array dtype.
            summary: Accumulator fed with the stored values of every written
                block (after the cast to the file dtype); not fed if `None`.
        """
        self._path = path
        self._summary = summary
        self._tmp = path.with_name(path.name + ".tmp")
        self._shape = shape
        self._dtype = np.dtype(dtype)
        self._info: ArrayInfo | None = None
        self._array: np.memmap | None = np.lib.format.open_memmap(
            self._tmp, mode="w+", dtype=self._dtype, shape=shape
        )

    def write(self, rows: slice, block: np.ndarray) -> None:
        """Write a block of consecutive rows.

        Args:
            rows: Row slice with explicit start and stop.
            block: Data of shape `(rows.stop - rows.start, *shape[1:])`.

        Raises:
            ValueError: If the block shape does not match the slice.
        """
        if self._array is None:
            raise ValueError("writer is already closed")
        expected = (rows.stop - rows.start, *self._shape[1:])
        if block.shape != expected:
            raise ValueError(f"block has shape {block.shape}, expected {expected}")
        self._array[rows] = block
        if self._summary is not None:
            # feed the stored values, after the cast to the file dtype
            self._summary.update(self._array[rows])

    def close(self) -> ArrayInfo:
        """Flush the array, hash it, and move it to its final path.

        The sha256 is computed from the temporary file before the rename, so a
        failed hash leaves no file under the final name.

        Returns:
            Description of the finished array, with its sha256.
        """
        if self._array is not None:
            self._array.flush()
            self._array = None
        sha256 = sha256_file(self._tmp)
        os.replace(self._tmp, self._path)
        self._info = ArrayInfo(
            self._path, self._shape, self._dtype.name, sha256, NpyStore.format
        )
        return self._info

    def abort(self) -> None:
        """Delete the temporary file."""
        self._array = None
        self._tmp.unlink(missing_ok=True)

    @property
    def info(self) -> ArrayInfo:
        """Description of the finished array, with its sha256.

        Raises:
            RuntimeError: If `close()` has not succeeded.
        """
        if self._info is None:
            raise RuntimeError(f"array is not finished: {self._path}")
        return self._info


class NpyStore:
    """Array store for `.npy` files."""

    format = "npy"
    ext = "npy"

    def create(
        self,
        path: Path,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        summary: SummaryAccumulator | None = None,
    ) -> NpyWriter:
        """Create a writer and the parent directory.

        Args:
            path: Final path of the array.
            shape: Array shape.
            dtype: Array dtype.
            summary: Accumulator fed with the stored values of every written
                block (after the cast to the file dtype); not fed if `None`.

        Returns:
            A writer; the file appears at `path` on `close`.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        return NpyWriter(path, shape, dtype, summary=summary)

    def open(
        self, path: Path, *, n_rows: int | None = None, mmap: bool = False
    ) -> np.ndarray:
        """Load an array.

        Args:
            path: Path of the file.
            n_rows: Expected number of rows; not checked if `None`.
            mmap: Open as a read-only memory map.

        Returns:
            The array.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the number of rows differs from `n_rows`.
        """
        if not path.is_file():
            raise FileNotFoundError(f"array file not found: {path.resolve()}")
        array = np.load(path, allow_pickle=False, mmap_mode="r" if mmap else None)
        if n_rows is not None and array.shape[0] != n_rows:
            raise ValueError(
                f"array file {path.resolve()} has {array.shape[0]} rows, expected {n_rows}"
            )
        return array


@contextmanager
def writing(
    store: ArrayStore,
    path: Path,
    shape: tuple[int, ...],
    dtype: DTypeLike,
    summary: SummaryAccumulator | None = None,
) -> Generator[ArrayWriter]:
    """Yield a writer, closing it on success and aborting it on any exception.

    Args:
        store: Array store.
        path: Final path of the array.
        shape: Array shape.
        dtype: Array dtype.
        summary: Accumulator fed with the stored values of every written
            block (after the cast to the file dtype); not fed if `None`.

    Yields:
        The writer.
    """
    writer = store.create(path, shape, dtype, summary=summary)
    try:
        yield writer
        writer.close()
    except BaseException:
        writer.abort()
        raise


def factory_dir(save_dir: Path, spec: FactorySpec) -> Path:
    """Return the directory of a factory's files.

    Args:
        save_dir: Root output directory.
        spec: Factory spec.

    Returns:
        `save_dir / spec.name`.
    """
    return save_dir / spec.name
