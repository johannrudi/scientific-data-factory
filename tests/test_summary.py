"""Tests for the block-wise dataset summary."""

from typing import Any

import numpy as np
import pytest

from scientific_data_factory.summary import SummaryAccumulator


def reference(data: np.ndarray, axis: tuple[int, ...]) -> dict[str, Any]:
    """Return the summary of a whole array computed with numpy.

    Args:
        data: Array to summarize.
        axis: Axes pooled into each column.

    Returns:
        Dict with ``mean``, ``std``, ``min``, ``max`` over finite values and
        ``count_nan`` over non-finite values.
    """
    x = np.where(np.isfinite(data), data.astype(np.float64), np.nan)
    return {
        "mean": np.nanmean(x, axis=axis),
        "std": np.nanstd(x, axis=axis),
        "min": np.nanmin(x, axis=axis),
        "max": np.nanmax(x, axis=axis),
        "count_nan": np.count_nonzero(~np.isfinite(data), axis=axis).tolist(),
    }


def accumulate(
    data: np.ndarray, axis_pool: tuple[int, ...], block: int
) -> SummaryAccumulator:
    """Feed an array to an accumulator in blocks of rows.

    Args:
        data: Array whose first axis holds the rows.
        axis_pool: Axes pooled into each column.
        block: Number of rows per block.

    Returns:
        The fed accumulator.
    """
    column_axis = next(a for a in range(data.ndim) if a not in axis_pool)
    acc = SummaryAccumulator(data.shape[column_axis], axis_pool)
    for start in range(0, data.shape[0], block):
        acc.update(data[start : start + block])
    return acc


@pytest.mark.parametrize("block", [1, 3, 7, 50])
def test_blocks_equal_numpy_with_nan(block: int) -> None:
    """Check that block-wise results equal numpy on the full array with NaN."""
    rng = np.random.default_rng(0)
    data = (1e4 + rng.normal(size=(50, 4))).astype(np.float32)
    data[rng.random(size=data.shape) < 0.2] = np.nan
    data[3, 1] = np.inf
    data[5, 2] = -np.inf
    result = accumulate(data, (0,), block).result(["a", "b", "c", "d"])
    expected = reference(data, (0,))
    assert result["columns"] == ["a", "b", "c", "d"]
    assert result["count_nan"] == expected["count_nan"]
    assert all(isinstance(c, int) for c in result["count_nan"])
    for key in ("mean", "std", "min", "max"):
        assert all(isinstance(v, float) for v in result[key])
        np.testing.assert_allclose(result[key], expected[key], rtol=1e-10)


def test_state_pooling_over_samples_and_time() -> None:
    """Check that states are pooled over samples and timesteps per variable."""
    rng = np.random.default_rng(1)
    data = rng.normal(loc=[[[1.0], [-5.0]]], size=(9, 2, 30)).astype(np.float32)
    result = accumulate(data, (0, 2), 4).result(["u", "v"])
    expected = reference(data, (0, 2))
    assert result["count_nan"] == [0, 0]
    for key in ("mean", "std", "min", "max"):
        np.testing.assert_allclose(result[key], expected[key], rtol=1e-10)


def test_column_without_finite_values_gives_none() -> None:
    """Check that a column of only NaN gives None and counts every value."""
    acc = SummaryAccumulator(2, (0,))
    acc.update(np.array([[1.0, np.nan], [3.0, np.nan]]))
    acc.update(np.empty((0, 2)))
    result = acc.result(["a", "b"])
    assert result["mean"] == [2.0, None]
    assert result["std"] == [1.0, None]
    assert result["min"] == [1.0, None]
    assert result["max"] == [3.0, None]
    assert result["count_nan"] == [0, 2]
    assert acc.result(["a", "b"]) == result


def test_invalid_arguments_raise() -> None:
    """Check the validation of the constructor, update, and result."""
    with pytest.raises(ValueError, match="n_columns"):
        SummaryAccumulator(0, (0,))
    with pytest.raises(ValueError, match="empty"):
        SummaryAccumulator(2, ())
    with pytest.raises(ValueError, match="duplicates"):
        SummaryAccumulator(2, (0, 0))
    with pytest.raises(ValueError, match="column axis"):
        SummaryAccumulator(2, (0, 5))
    acc = SummaryAccumulator(2, (0, 2))
    with pytest.raises(ValueError, match="axes"):
        acc.update(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="columns"):
        acc.update(np.zeros((3, 4, 5)))
    with pytest.raises(ValueError, match="column names"):
        acc.result(["a"])
