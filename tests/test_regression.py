"""Baseline regression tests against the legacy generator code.

This is a migration test (plan 2026.001 M1, decision #48): it freezes what the
legacy FitzHugh-Nagumo, Lorenz-63 and AR(1) code produces, so that the port to
the ``scientific_data_factory`` package can be proven equivalent. It is deleted
at the end of M1 (plan step 12).

The adapters below are the only code that touches the legacy modules; step 7 and
step 8 of the plan rewire them to the new API, the frozen constants stay.

Run ``uv run python tests/test_regression.py`` to print the frozen constants
block for regeneration (paste it between the begin and end markers).
"""

# generated the frozen constants with Python 3.12.13, numpy 2.5.3, scipy 1.18.1

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

FHN_NT = 2000
FHN_DT = 0.2
FHN_THRESHOLD = 1.5
FHN_DELTA_THRESHOLD = 1.0
LORENZ_NT = 400
LORENZ_DT = 0.025
SUBSAMPLE = 100

# store rows as (alpha, beta), exact in float32 so saved float32 rows are unchanged
FHN_PARAMS = np.array(
    [
        [0.9375, 0.125],  # regular spiking, 29 spikes, rate 72.5 (inside stability)
        [0.25, 0.25],  # fast spiking, 45 spikes, rate 112.6 (outside stability)
        [0.9375, 0.5],  # no spike rate (NaN), 1 spike (inside stability)
        [-0.1875, 0.75],  # no spike rate (NaN), 0 spikes (outside stability)
    ]
)
# store rows as (sigma, rho, beta), exact in float32
LORENZ_PARAMS = np.array(
    [
        [10.0, 28.0, 2.625],  # nominal values rounded to dyadic numbers
        [16.0, 40.0, 1.5],
    ]
)
assert np.array_equal(FHN_PARAMS.astype(np.float32).astype(np.float64), FHN_PARAMS)
assert np.array_equal(
    LORENZ_PARAMS.astype(np.float32).astype(np.float64), LORENZ_PARAMS
)


def _load_legacy(name: str, relative_path: str) -> ModuleType:
    """Load a legacy module from its file path.

    Args:
        name: Name given to the loaded module.
        relative_path: Path of the file relative to the repository root.

    Returns:
        The executed module.

    Raises:
        ImportError: If the file cannot be loaded.
    """
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_legacy_fhn = _load_legacy("legacy_fhn", "FitzhughNagumo/FitzhughNagumo.py")
_legacy_lorenz = _load_legacy("legacy_lorenz", "Lorenz/Lorenz.py")
_legacy_ar1 = _load_legacy("legacy_ar1", "AR1/generate_2_states.py")


# -- adapters (rewired to the new API in steps 7 and 8) ------------------------


def fhn_simulate(param: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Simulate FitzHugh-Nagumo with the legacy code.

    Args:
        param: Row ``(alpha, beta)``; ``gamma`` and the stimulus keep their
            legacy driver values.
        ts: Float64 timesteps.

    Returns:
        Float64 trajectory of shape ``(2, Nt)``.
    """
    model = _legacy_fhn.FitzhughNagumo(
        np.array([0.7, 0.8, 3.0]), np.array([1, 1, 0]), -0.4
    )
    model.set_parameters(np.array(param, dtype=np.float64))
    return model.solve(float(ts[0]), ts)


def fhn_stats(state: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Compute the FitzHugh-Nagumo spike statistics with the legacy code.

    The state is cast to float32 first, as the legacy pipeline works on the
    saved float32 states.

    Args:
        state: Trajectory of shape ``(2, Nt)``.
        ts: Float64 timesteps.

    Returns:
        Float64 array ``(spike_rate, spike_duration)`` of shape ``(2,)``.
    """
    rate, duration = _legacy_fhn.FitzhughNagumo.compute_spike_rate_and_duration(
        state.astype(np.float32)[0], ts, FHN_THRESHOLD, FHN_DELTA_THRESHOLD
    )
    return np.array([rate, duration], dtype=np.float64)


def lorenz_simulate(param: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Simulate Lorenz-63 with the legacy code.

    Args:
        param: Row ``(sigma, rho, beta)``.
        ts: Float64 timesteps.

    Returns:
        Float64 trajectory of shape ``(3, Nt)``.
    """
    model = _legacy_lorenz.Lorenz63(
        np.array([10.0, 28.0, 8.0 / 3.0]),
        np.array([1, 1, 1]),
        np.array([0.0, 1.0, 1.0]),
    )
    model.set_parameters(np.array(param, dtype=np.float64))
    return model.solve(float(ts[0]), ts)


def ar1_simulate(
    param: np.ndarray, n_vars: int, Nt: int, dt: float, rng: np.random.Generator
) -> np.ndarray:
    """Simulate AR(1) noise with the legacy code.

    The legacy code draws from the global ``np.random`` state, so it is seeded
    from an integer drawn from ``rng``.

    Args:
        param: Row ``(rho, stddev)``.
        n_vars: Number of state variables.
        Nt: Number of timesteps.
        dt: Timestep length.
        rng: Generator that provides the seed.

    Returns:
        Float64 trajectory of shape ``(n_vars, Nt)``.
    """
    np.random.seed(int(rng.integers(2**32)))
    return _legacy_ar1.simulate_ar1(param, n_vars, Nt, dt)


# -- frozen constants ----------------------------------------------------------

# begin frozen constants
# fmt: off
FHN_STATE_SUB = np.array([[[0.0, 1.7633655526384664, 0.7695286719973438, 1.992639248221293, 1.0941182784764598, 0.6287713386080842, 1.368086118136257, -1.631475921917113, 1.6177059298102723, 0.4581052942626974, 1.8508176318641423, 0.9014407314783447, 2.076077074049086, 1.2057985724948797, -1.012705289822919, 1.4658982692435893, -0.9853049924426384, 1.7051355581386758, 0.6689553502913155, 1.937988571455585], [0.0, 0.4183154974039957, -0.29219470010451765, 1.0002693693105946, -0.31455918434116364, 1.6657676041941822, -0.1656380514487096, 0.6473846485201258, 0.1458344423976416, -0.17681616584062945, 0.6174207019611454, -0.3216949439236713, 1.2641813735490184, -0.27551310138786866, 1.4136526024975176, -0.06555883566830016, 0.1675239764587001, 0.30080209883965126, -0.2584056345899305, 0.8442095005955259]], [[0.0, -1.3838525895589533, 2.0068924940611312, 1.4793669937736948, -0.7066801926865417, -1.5080867834382, 1.8308558606447067, 1.5722747426178432, 0.27488834707345905, -1.6145772790328878, 0.5566765869282242, 1.6579597230801377, 0.7153258459312282, -1.7134525916983887, -0.40167949393637953, 1.7381915475329637, 0.9628959301385505, -1.8039106330511971, -0.8281953135348609, 1.8145086413835456], [0.0, 1.0380383736962264, 1.062018317994226, -0.10250784908741972, -0.486447185896746, 0.8867805153628556, 1.270114140838868, 0.02889103323291843, -0.5410184247173682, 0.7186679045227967, 1.4109904746750843, 0.1724812022104422, -0.5274194062322921, 0.53727008312007, 1.4229409354491853, 0.32843794371716367, -0.4788134289868272, 0.3412676593895898, 1.3675098983745397, 0.49665961049554086]], [[0.0, 1.068270667555158, 1.068065655595358, 1.068434980717543, 1.0684369418908382, 1.068438770784547, 1.0684383830198372, 1.0684379972743434, 1.0684379989198678, 1.0684380005653922, 1.0684380022109168, 1.0684380038564412, 1.0684380055019655, 1.0684380071474902, 1.0684380087930145, 1.068438010438539, 1.0684380120840635, 1.068438013729588, 1.0684380153751123, 1.068438017020637], [0.0, -0.2596683294749639, -0.2617590987317824, -0.2618744082290605, -0.26187533952429215, -0.2618763361144737, -0.2618762143280511, -0.26187609314880367, -0.26187608845744414, -0.2618760837660847, -0.26187607907472515, -0.26187607438336563, -0.26187606969200616, -0.26187606500064664, -0.2618760603092872, -0.26187605561792765, -0.2618760509265681, -0.26187604623520866, -0.26187604154384914, -0.2618760368524896]], [[0.0, -0.9335365248284829, -0.9687441034622785, -0.9710013384016022, -0.9700842512495137, -0.9713460466386685, -0.9847312927695947, -0.990402883062381, -0.9873038324221317, -0.9873737478116291, -0.9873791315269259, -0.987379898155218, -0.98738066478351, -0.987381387677033, -0.9873812880869863, -0.9873811884969398, -0.9873810889068932, -0.9873810707297097, -0.9873810718263814, -0.987381072923053], [0.0, 1.07225182779465, 1.0622397756165964, 1.0635734455401946, 1.0633521694521233, 1.0652983839560366, 1.0690357706724936, 1.065604949093682, 1.0664389168485011, 1.0665139303473734, 1.0665073573379777, 1.066507614246209, 1.0665078711544402, 1.066508114910691, 1.0665081113285406, 1.0665081077463903, 1.06650810416424, 1.0665081024901997, 1.0665081012678894, 1.066508100045579]]])
FHN_STATE_SUM = np.array([[1792.34929819981, 703.6366654628739], [301.25596552560285, 815.6330010120579], [2122.323909983663, -487.6678118193558], [-1982.6820142561432, 2122.4090912896863]])
FHN_STATS = np.array([[72.53626813406703, 5.075862068965517], [112.55627813906953, 2.5066666666666664], [np.nan, 4.0], [np.nan, 0.0]])
LORENZ_STATE_SUB = np.array([[[0.0, -7.244158440509919, -6.723665102588077, -6.743064066553773], [1.0, -6.572482951768251, -5.668964872528988, -4.356783683223679], [1.0, 26.53342082528494, 26.483587278038364, 28.183663070790452]], [[0.0, 2.276707987826271, 4.263573249139412, -13.079073952826999], [1.0, 2.930094560061731, 6.29024952385078, -17.757369146368305], [1.0, 31.300712306630267, 26.542465907021576, 34.90728979761411]]])
LORENZ_STATE_SUM = np.array([[-2885.2797487513712, -2930.9638610053507, 10395.363023070437], [513.340639298754, 537.3237597465708, 14721.21255849029]])
# fmt: on
# end frozen constants


def fhn_timesteps() -> np.ndarray:
    """Return the FitzHugh-Nagumo timesteps.

    Returns:
        Float64 array of shape ``(FHN_NT,)``.
    """
    return 0.0 + FHN_DT * np.arange(FHN_NT)


def lorenz_timesteps() -> np.ndarray:
    """Return the Lorenz-63 timesteps.

    Returns:
        Float64 array of shape ``(LORENZ_NT,)``.
    """
    return 0.0 + LORENZ_DT * np.arange(LORENZ_NT)


# -- tests ---------------------------------------------------------------------


@pytest.mark.parametrize("row", range(len(FHN_PARAMS)))
def test_fhn_states_match_frozen(row: int) -> None:
    """Check the FHN trajectory against its frozen subsample and sums."""
    state = fhn_simulate(FHN_PARAMS[row], fhn_timesteps())
    assert state.shape == (2, FHN_NT)
    np.testing.assert_array_equal(state[:, ::SUBSAMPLE], FHN_STATE_SUB[row])
    np.testing.assert_array_equal(state.sum(axis=-1), FHN_STATE_SUM[row])


@pytest.mark.parametrize("row", range(len(FHN_PARAMS)))
def test_fhn_stats_match_frozen(row: int) -> None:
    """Check the FHN spike statistics against their frozen values."""
    ts = fhn_timesteps()
    state = fhn_simulate(FHN_PARAMS[row], ts)
    np.testing.assert_array_equal(fhn_stats(state, ts), FHN_STATS[row])


@pytest.mark.parametrize("row", range(len(LORENZ_PARAMS)))
def test_lorenz_states_match_frozen(row: int) -> None:
    """Check the Lorenz trajectory against its frozen subsample and sums."""
    state = lorenz_simulate(LORENZ_PARAMS[row], lorenz_timesteps())
    assert state.shape == (3, LORENZ_NT)
    np.testing.assert_array_equal(state[:, ::SUBSAMPLE], LORENZ_STATE_SUB[row])
    np.testing.assert_array_equal(state.sum(axis=-1), LORENZ_STATE_SUM[row])


def test_ar1_statistics() -> None:
    """Check variance and lag-1 autocorrelation of a long AR(1) series."""
    rho, stddev, dt, Nt = 0.7, 0.07, 0.2, 200000
    rng = np.random.default_rng(0)
    series = ar1_simulate(np.array([rho, stddev]), 1, Nt, dt, rng)[0]
    assert series.shape == (Nt,)
    variance = float(np.var(series))
    assert variance == pytest.approx((stddev / dt) ** 2, rel=0.02)
    centered = series - series.mean()
    lag1 = float(np.sum(centered[:-1] * centered[1:]) / np.sum(centered**2))
    assert lag1 == pytest.approx(rho, abs=0.01)


# -- regeneration --------------------------------------------------------------


def _format_array(name: str, array: np.ndarray) -> str:
    """Format an array as a Python assignment with full-precision floats.

    Args:
        name: Name of the constant.
        array: Array to format.

    Returns:
        Source text of ``name = np.array(...)``.
    """
    return f"{name} = np.array({repr(array.tolist()).replace('nan', 'np.nan')})"


def print_constants() -> None:
    """Print the frozen constants block computed from the legacy code."""
    ts = fhn_timesteps()
    fhn_state = np.stack([fhn_simulate(p, ts) for p in FHN_PARAMS])
    fhn_stats_all = np.stack([fhn_stats(s, ts) for s in fhn_state])
    ts = lorenz_timesteps()
    lorenz_state = np.stack([lorenz_simulate(p, ts) for p in LORENZ_PARAMS])
    print("# begin frozen constants")
    print("# fmt: off")
    print(_format_array("FHN_STATE_SUB", fhn_state[:, :, ::SUBSAMPLE]))
    print(_format_array("FHN_STATE_SUM", fhn_state.sum(axis=-1)))
    print(_format_array("FHN_STATS", fhn_stats_all))
    print(_format_array("LORENZ_STATE_SUB", lorenz_state[:, :, ::SUBSAMPLE]))
    print(_format_array("LORENZ_STATE_SUM", lorenz_state.sum(axis=-1)))
    print("# fmt: on")
    print("# end frozen constants")


if __name__ == "__main__":
    print_constants()
