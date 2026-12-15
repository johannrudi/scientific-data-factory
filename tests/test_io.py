# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the array store."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import DTypeLike

from helpers import shaped
from scientific_data_factory.io import ArrayInfo, NpyStore, sha256_file, writing
from scientific_data_factory.summary import SummaryAccumulator
from scientific_data_factory.variables import Variable, VariableLayout

DATA = np.arange(7 * 3 * 4, dtype=np.float32).reshape(7, 3, 4)


def leftovers(directory: Path) -> list[Path]:
    """Return the sorted entries of a directory, empty if it does not exist."""
    return sorted(directory.iterdir()) if directory.exists() else []


def test_blocks_equal_single_write(tmp_path: Path) -> None:
    """Check that blocks of different sizes give the same file as one write."""
    store = NpyStore()
    with writing(store, tmp_path / "one.npy", DATA.shape, np.float32) as w:
        w.write(slice(0, 7), DATA)
    with writing(store, tmp_path / "many" / "blocks.npy", DATA.shape, np.float32) as w:
        w.write(slice(0, 3), DATA[0:3])
        w.write(slice(3, 6), DATA[3:6])
        w.write(slice(6, 7), DATA[6:7])
    np.testing.assert_array_equal(store.open(tmp_path / "one.npy", n_rows=7), DATA)
    assert (tmp_path / "one.npy").read_bytes() == (
        tmp_path / "many" / "blocks.npy"
    ).read_bytes()
    assert [p.name for p in leftovers(tmp_path)] == ["many", "one.npy"]


def test_close_returns_info_and_hides_tmp(tmp_path: Path) -> None:
    """Check that the file appears under its final name only on close."""
    writer = NpyStore().create(tmp_path / "a.npy", (2, 2), np.float32)
    assert not (tmp_path / "a.npy").exists()
    writer.write(slice(0, 2), np.ones((2, 2), dtype=np.float32))
    info = writer.close()
    assert info.path == tmp_path / "a.npy"
    assert info.shape == (2, 2)
    assert info.dtype == "float32"
    assert [p.name for p in leftovers(tmp_path)] == ["a.npy"]


@pytest.mark.parametrize("how", ["abort", "exception"])
def test_incomplete_write_leaves_nothing(tmp_path: Path, how: str) -> None:
    """Check that abort and an exception inside writing leave no file."""
    path = tmp_path / "out" / "a.npy"
    block = np.ones((1, 2), dtype=np.float32)
    if how == "abort":
        writer = NpyStore().create(path, (2, 2), np.float32)
        writer.write(slice(0, 1), block)
        writer.abort()
    else:
        with (
            pytest.raises(RuntimeError, match="boom"),
            writing(NpyStore(), path, (2, 2), np.float32) as w,
        ):
            w.write(slice(0, 1), block)
            raise RuntimeError("boom")
    assert leftovers(tmp_path / "out") == []


def test_failing_close_leaves_nothing(tmp_path: Path) -> None:
    """Check that a failing close in writing removes the temporary file."""

    class FailingWriter:
        """Writer whose close raises after creating the temporary file."""

        def __init__(self, path: Path) -> None:
            """Create a temporary file next to path."""
            self.tmp = path.with_name(path.name + ".tmp")
            self.tmp.write_bytes(b"x")

        def write(self, rows: slice, block: np.ndarray) -> None:
            """Ignore the block."""

        def close(self) -> ArrayInfo:
            """Raise an error."""
            raise OSError("disk full")

        def abort(self) -> None:
            """Delete the temporary file."""
            self.tmp.unlink()

        @property
        def info(self) -> ArrayInfo:
            """Raise an error, as the array is never finished."""
            raise RuntimeError("array is not finished")

    class FailingStore:
        """Store returning failing writers."""

        format = "npy"
        ext = "npy"

        def create(
            self,
            path: Path,
            shape: tuple[int, ...],
            dtype: DTypeLike,
            summary: SummaryAccumulator | None = None,
        ) -> FailingWriter:
            """Return a failing writer."""
            return FailingWriter(path)

        def open(
            self, path: Path, *, n_rows: int | None = None, mmap: bool = False
        ) -> np.ndarray:
            """Raise an error, as the store is never read."""
            raise NotImplementedError

    with (
        pytest.raises(OSError, match="disk full"),
        writing(FailingStore(), tmp_path / "a.npy", (1,), np.float32),
    ):
        pass
    assert leftovers(tmp_path) == []


def test_write_rejects_wrong_block_shape(tmp_path: Path) -> None:
    """Check that write rejects a block that does not match the slice."""
    writer = NpyStore().create(tmp_path / "a.npy", (4, 2), np.float32)
    with pytest.raises(ValueError, match="shape"):
        writer.write(slice(0, 3), np.ones((2, 2), dtype=np.float32))
    writer.abort()


def test_open_checks_rows_and_existence(tmp_path: Path) -> None:
    """Check that open validates existence and the number of rows."""
    store = NpyStore()
    path = tmp_path / "a.npy"
    np.save(path, np.zeros((5, 2), dtype=np.float32), allow_pickle=False)
    assert store.open(path, n_rows=5).shape == (5, 2)
    assert isinstance(store.open(path, mmap=True), np.memmap)
    with pytest.raises(ValueError, match="a.npy"):
        store.open(path, n_rows=6)
    with pytest.raises(FileNotFoundError, match="nope.npy"):
        store.open(tmp_path / "nope.npy")


def test_summary_sees_every_block(tmp_path: Path) -> None:
    """Check that the accumulator passed as summary sees every written block."""
    variable_layout = VariableLayout(tuple(shaped(n, 4) for n in ("x", "y", "z")))
    fed = SummaryAccumulator(variable_layout)
    path = tmp_path / "a.npy"
    with writing(NpyStore(), path, DATA.shape, np.float32, summary=fed) as w:
        w.write(slice(0, 3), DATA[0:3])
        w.write(slice(3, 6), DATA[3:6])
        w.write(slice(6, 7), DATA[6:7])
    whole = SummaryAccumulator(variable_layout)
    whole.update(DATA)
    assert fed.result() == whole.result()


def test_summary_sees_stored_values(tmp_path: Path) -> None:
    """Check that the summary describes the values after the cast to the file dtype."""
    fed = SummaryAccumulator(VariableLayout((Variable("a"), Variable("b"))))
    block = np.array([[1.0, 1e300], [3.0, 2.0]], dtype=np.float64)
    with (
        np.errstate(over="ignore"),
        writing(NpyStore(), tmp_path / "a.npy", (2, 2), np.float32, summary=fed) as w,
    ):
        w.write(slice(0, 2), block)
    result = fed.result()
    assert result["count_nan"] == [0, 1]
    assert result["max"] == [3.0, 2.0]


def test_info_has_sha256_of_final_file(tmp_path: Path) -> None:
    """Check that writer.info after writing describes and hashes the final file."""
    path = tmp_path / "a.npy"
    with writing(NpyStore(), path, DATA.shape, np.float32) as w:
        w.write(slice(0, 7), DATA)
    info = w.info
    assert info.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert info.path == path
    assert info.shape == DATA.shape
    assert info.dtype == "float32"
    assert sha256_file(path) == info.sha256


def test_info_raises_before_close_and_after_abort(tmp_path: Path) -> None:
    """Check that writer.info raises inside the block and after an aborted write."""
    with writing(NpyStore(), tmp_path / "a.npy", (1, 2), np.float32) as w:
        with pytest.raises(RuntimeError, match="not finished"):
            _ = w.info
        w.write(slice(0, 1), np.ones((1, 2), dtype=np.float32))
    with (
        pytest.raises(ValueError, match="boom"),
        writing(NpyStore(), tmp_path / "b.npy", (1, 2), np.float32) as w,
    ):
        raise ValueError("boom")
    with pytest.raises(RuntimeError, match="not finished"):
        _ = w.info


def test_failing_hash_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a hash failing inside close leaves neither file nor tmp."""

    def fail(path: Path) -> str:
        """Raise an error."""
        raise OSError("read error")

    monkeypatch.setattr("scientific_data_factory.io.sha256_file", fail)
    path = tmp_path / "out" / "a.npy"
    with (
        pytest.raises(OSError, match="read error"),
        writing(NpyStore(), path, (1, 2), np.float32) as w,
    ):
        w.write(slice(0, 1), np.ones((1, 2), dtype=np.float32))
    assert leftovers(tmp_path / "out") == []
