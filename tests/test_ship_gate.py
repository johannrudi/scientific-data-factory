"""Ship gate: the full FHN pipeline through the CLI matches the legacy code.

This is a migration test (plan 2026.001 M1, decision #48): it runs the ``fhn``
factory's ``states`` and ``stats`` stages through ``cli.main`` on the frozen
FHN parameter rows of ``test_regression.py`` and compares the saved files with
the constants frozen from the legacy code. It is deleted at the end of M1 (plan
step 12).
"""

from pathlib import Path

import numpy as np

from scientific_data_factory import cli, stages
from scientific_data_factory.factories.fhn import SPEC
from test_regression import FHN_PARAMS, FHN_STATE_SUB, FHN_STATS, SUBSAMPLE


def test_fhn_pipeline_matches_legacy(tmp_path: Path) -> None:
    """Check saved FHN states, stats, and timesteps against the frozen values."""
    # write the frozen parameter rows where the params stage would put them
    run = stages.RunSettings(
        split="gate",
        n_samples=4,
        n_replicas=1,
        time_grid=SPEC.time_grid,
        seed=SPEC.seed,
        save_dir=tmp_path,
    )
    params_file = stages.params_path(SPEC, run)
    assert params_file.name == "fhn_gate_N4_params.npy"
    params_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(params_file, FHN_PARAMS.astype(np.float32), allow_pickle=False)

    # run the states and stats stages through the CLI
    for stage in ("states", "stats"):
        argv = ["fhn", stage, "--split", "gate", "--n-samples", "4"]
        assert cli.main([*argv, "--save-dir", str(tmp_path)]) == 0

    states = np.load(stages.states_path(SPEC, run), allow_pickle=False)
    stats = np.load(stages.stats_path(SPEC, run), allow_pickle=False)
    timesteps = np.load(stages.timesteps_path(SPEC, run), allow_pickle=False)

    assert states.dtype == np.float32
    assert states.shape == (4, 2, 2000)
    np.testing.assert_array_equal(
        states[:, :, ::SUBSAMPLE], FHN_STATE_SUB.astype(np.float32)
    )
    assert stats.dtype == np.float32
    np.testing.assert_array_equal(stats, FHN_STATS.astype(np.float32))
    np.testing.assert_array_equal(timesteps, np.arange(0.0, 400.0, 0.2))
