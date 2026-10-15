"""Tests for the block-wise dataset summary."""

from typing import Any

import numpy as np
import pytest

from scientific_data_factory.summary import SummaryAccumulator
from scientific_data_factory.variables import Variable, VariableLayout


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
    data: np.ndarray, variable_layout: VariableLayout, block: int
) -> SummaryAccumulator:
    """Feed an array to an accumulator in blocks of rows.

    Args:
        data: Array whose first axis holds the rows.
        variable_layout: Layout of the flat vectors in ``data``.
        block: Number of rows per block.

    Returns:
        The fed accumulator.
    """
    acc = SummaryAccumulator(variable_layout)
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
    variable_layout = VariableLayout(tuple(Variable(n) for n in ("a", "b", "c", "d")))
    result = accumulate(data, variable_layout, block).result()
    expected = reference(data, (0,))
    assert [c["name"] for c in result["columns"]] == ["a", "b", "c", "d"]
    assert result["count_nan"] == expected["count_nan"]
    assert all(isinstance(c, int) for c in result["count_nan"])
    for key in ("mean", "std", "min", "max"):
        assert all(isinstance(v, float) for v in result[key])
        np.testing.assert_allclose(result[key], expected[key], rtol=1e-10)


def test_state_pooling_over_samples_and_time() -> None:
    """Check that states are pooled over samples and timesteps per variable."""
    rng = np.random.default_rng(1)
    data = rng.normal(loc=[[[1.0], [-5.0]]], size=(9, 2, 30)).astype(np.float32)
    variable_layout = VariableLayout((Variable("u", (30,)), Variable("v", (30,))))
    result = accumulate(data, variable_layout, 4).result()
    expected = reference(data, (0, 2))
    assert result["columns"] == [
        {"name": "u", "shape": [30]},
        {"name": "v", "shape": [30]},
    ]
    assert result["count_nan"] == [0, 0]
    for key in ("mean", "std", "min", "max"):
        np.testing.assert_allclose(result[key], expected[key], rtol=1e-10)


@pytest.mark.parametrize("shape", [(40, 9), (10, 4, 9)])
@pytest.mark.parametrize("block", [1, 3, 40])
def test_variable_pools_its_elements(shape: tuple[int, ...], block: int) -> None:
    """Check that each variable is pooled over its elements and the leading axes."""
    variable_layout = VariableLayout(
        (Variable("a"), Variable("w", (2, 3)), Variable("b", (2,)))
    )
    rng = np.random.default_rng(2)
    data = rng.normal(size=shape).astype(np.float32)
    data[rng.random(size=shape) < 0.1] = np.nan
    data[..., 4] = np.inf
    result = accumulate(data, variable_layout, block).result()
    assert result["columns"] == [
        {"name": "a", "shape": []},
        {"name": "w", "shape": [2, 3]},
        {"name": "b", "shape": [2]},
    ]
    flat = data.reshape(-1, 9)
    for k, s in enumerate(variable_layout.slices.values()):
        expected = reference(flat[:, s].reshape(-1), (0,))
        for key in ("mean", "std", "min", "max"):
            assert result[key][k] == pytest.approx(expected[key], rel=1e-10)
        assert result["count_nan"][k] == expected["count_nan"]
    assert result["count_nan"][1] == np.count_nonzero(~np.isfinite(flat[:, 1:7]))


def test_column_without_finite_values_gives_none() -> None:
    """Check that a column of only NaN gives None and counts every value."""
    acc = SummaryAccumulator(VariableLayout((Variable("a"), Variable("b"))))
    acc.update(np.array([[1.0, np.nan], [3.0, np.nan]]))
    acc.update(np.empty((0, 2)))
    result = acc.result()
    assert result["mean"] == [2.0, None]
    assert result["std"] == [1.0, None]
    assert result["min"] == [1.0, None]
    assert result["max"] == [3.0, None]
    assert result["count_nan"] == [0, 2]
    assert acc.result() == result


@pytest.mark.parametrize("shape", [(3, 7), (3, 4, 3), (8,)])
def test_block_without_trailing_n_values_raises(shape: tuple[int, ...]) -> None:
    """Check that a block whose trailing axes do not hold n_values entries raises."""
    acc = SummaryAccumulator(VariableLayout((Variable("a"), Variable("w", (7,)))))
    acc.update(np.zeros((3, 2, 4)))
    with pytest.raises(ValueError, match="trailing axes of 8 values"):
        acc.update(np.zeros(shape))
