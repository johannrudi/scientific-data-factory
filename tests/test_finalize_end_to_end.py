# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""End-to-end test of ``finalize``: reproducible across split orders, detects tampering.

The short time grid (``--nt 250``) keeps the test fast; it still gives ``NaN`` spike
rates, non-constant statistics, and the warning for a validation subset too small for the
representative index set.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scientific_data_factory import cli
from scientific_data_factory.sidecar import ProvenanceError

RECORD = "fhn_record_nt250_dt0.2_gc1dbbf4c.json"
N = ["--n-samples", "20", "--nt", "250"]


def load_record(directory: Path) -> dict[str, Any]:
    """Return the fhn record of a save directory without the run-specific fields.

    Args:
        directory: Save directory of the run.

    Returns:
        The record without ``activity.started``, ``duration_s``, and ``command``.
    """
    record = json.loads((directory / "fhn" / RECORD).read_text())
    for key in ("started", "duration_s", "command"):
        del record["activity"][key]
    return record


def npy_bytes(directory: Path) -> dict[str, bytes]:
    """Return the bytes of every ``.npy`` file of the fhn directory.

    Args:
        directory: Save directory of the run.

    Returns:
        File content per file name.
    """
    return {p.name: p.read_bytes() for p in (directory / "fhn").glob("*.npy")}


def test_finalize_is_reproducible_and_detects_tampering(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that the split order does not change the record and tampering raises."""
    dir1 = tmp_path / "all"
    dir2 = tmp_path / "stages"
    assert cli.main(["fhn", "all", *N, "--save-dir", str(dir1)]) == 0
    err = capsys.readouterr().err
    # run the splits in the reverse order of all
    for split in ("train", "test"):
        for stage in ("params", "states", "stats"):
            argv = ["fhn", stage, "--split", split, *N, "--save-dir", str(dir2)]
            assert cli.main(argv) == 0
    assert cli.main(["fhn", "finalize", *N, "--save-dir", str(dir2)]) == 0

    arrays1 = npy_bytes(dir1)
    arrays2 = npy_bytes(dir2)
    assert sorted(arrays1) == sorted(arrays2)
    for name, content in arrays1.items():
        assert content == arrays2[name], name

    record = load_record(dir1)
    assert record == load_record(dir2)

    # the scales come from rows [0, 16) of the train files
    files = dir1 / "fhn"
    scales = record["scales"]
    params = np.load(files / "fhn_train_N20_params.npy")[:16].astype(np.float64)
    states = np.load(files / "fhn_train_N20_states_nt250_dt0.2_gc1dbbf4c.npy")[
        :16
    ].astype(np.float64)
    for datatype, array, axis in [
        ("params", params, (0,)),
        ("states", states, (0, 2)),
    ]:
        scale = scales[datatype]
        np.testing.assert_allclose(
            -np.array(scale["add"]), np.mean(array, axis=axis), rtol=1e-12
        )
        np.testing.assert_allclose(
            1 / np.array(scale["mult"]), np.std(array, axis=axis), rtol=1e-12
        )
    stats = np.load(files / "fhn_train_N20_stats_nt250_dt0.2_gc1dbbf4c.npy")[
        :16
    ].astype(np.float64)
    # keep the NaN-aware path covered: some spike rates must be NaN
    assert np.isnan(stats[:, 0]).any()
    scale = scales["stats"]
    for col, constant in enumerate(scale["constant"]):
        if constant:
            continue
        np.testing.assert_allclose(
            -scale["add"][col], np.nanmean(stats[:, col]), rtol=1e-12
        )
        np.testing.assert_allclose(
            1 / scale["mult"][col], np.nanstd(stats[:, col]), rtol=1e-12
        )

    # the 4 validation rows cannot hold 20 distinct nearest samples
    assert "warning: subset validation:" in err
    assert "no representative index set" in err
    assert "representative" not in record["index_sets"].get("validation", {})

    # flip the last byte of the train states, in the data area after the header
    path = files / "fhn_train_N20_states_nt250_dt0.2_gc1dbbf4c.npy"
    content = bytearray(path.read_bytes())
    content[-1] ^= 0xFF
    path.write_bytes(bytes(content))
    with pytest.raises(ProvenanceError, match="changed after it was written"):
        cli.main(["fhn", "finalize", *N, "--save-dir", str(dir1)])
